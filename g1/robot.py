"""G1 with parallel grippers (mass-matched to the rubber hands) + head camera + table scene, driven by the SuperMimic
tracker. Body joints keep the tracker's 29-DoF interface; gripper fingers are extra joints/actuators.

Gripper: in each wrist_yaw_link, the rubber-hand paddle (visual + capsule collision) is replaced by a palm box and two
20 g fingers sliding along the link y-axis (opening 0-8 cm). The link's own mass/COM are reduced/shifted so that link +
fingers keep the original 0.2546 kg and COM (inertia kept; fingers add ~1e-5 kg m^2).
"""

import math
import re
import threading

import mujoco
import numpy as np
import torch

from g1.motion_utils import slerp
from g1.tracker import DECIMATION, DT, FOOT_RE, FUTURE, G1_XML, HISTORY, Q0, TrackedG1, joint_params, load_policy, proj_grav, quat_to_rpy

FINGER_MASS = 0.02
FINGER_X = 0.125  # finger geom center along the wrist link x-axis
TCP_X = 0.135  # grasp point (between the finger pads)
MAX_HALF_OPEN = 0.04  # each finger travels 0..4 cm -> width 0..8 cm
TABLE = {"x": 1.25, "y": 0.0, "half": (0.30, 0.50), "height": 0.70}  # top surface at 0.70 m
TABLE.update(name="table 1", yaw=0.0)  # yaw = heading of a robot standing in front of it
TABLE2 = {"x": 0.30, "y": 1.75, "half": (0.50, 0.30), "height": 0.70, "name": "table 2", "yaw": math.pi / 2}
# low table to the robot's right: half as high, only reachable in a squat (LOW: stand further back, knees need room)
TABLE3 = {"x": 0.30, "y": -1.55, "half": (0.40, 0.25), "height": 0.35, "name": "the low table", "yaw": -math.pi / 2, "low": True}
TABLES = [TABLE]  # tables of the current scene (LocoManipDemo adds TABLE2 for --scene two)


def table_local(t, p):
    """World xy -> (depth beyond the table's front edge, left offset from its centre line), seen by a robot facing it."""
    c, s = math.cos(t["yaw"]), math.sin(t["yaw"])
    dx, dy = p[0] - t["x"], p[1] - t["y"]
    return c * dx + s * dy + table_half(t)[0], -s * dx + c * dy


def table_world(t, depth, left):
    c, s = math.cos(t["yaw"]), math.sin(t["yaw"])
    f = depth - table_half(t)[0]
    return np.array([t["x"] + c * f - s * left, t["y"] + s * f + c * left])


def table_half(t):
    """(half depth, half width) as seen from the front."""
    hx, hy = t["half"]
    return (hx, hy) if abs(math.cos(t["yaw"])) > 0.7 else (hy, hx)


def over_table_one(t, p, margin):
    return abs(p[0] - t["x"]) < t["half"][0] + margin and abs(p[1] - t["y"]) < t["half"][1] + margin


def over_table(p, margin):
    return any(over_table_one(t, p, margin) for t in TABLES)


def top_z(p):
    """Height of the table top under (or nearest to) the point p."""
    return min(TABLES, key=lambda t: math.hypot(max(0.0, abs(p[0] - t["x"]) - t["half"][0]), max(0.0, abs(p[1] - t["y"]) - t["half"][1])))["height"]


def rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


CAM_W, CAM_H, CAM_FOVY = 512, 384, 90.0
OBJ_PRIORITY = 2
WRIST_CAM_POS = (0.02, 0.0, 0.075)  # in the wrist_yaw_link frame (above the back of the hand)
WRIST_FOVY, WRIST_W, WRIST_H = 100.0, 384, 288
# While the arm controller drives an arm, the balance policy sees that arm exactly on a reference shrunk this far towards the default
# pose. Showing it the real arm commands, or nothing at all, makes the torso sway or tremble (report, ablation table).
HIDE_SHRINK = 0.5
TILT_FREE = 0.1  # well above a table only this share of the finger-tilt error counts (wrists stay off their stops)
GRIP_KP = 600
NOSLIP_ITER = 5  # without it a firmly held object creeps ~0.3 cm/s out of the pads (soft contacts)
MIN_TCP_ABOVE_TABLE = 0.033  # pads reach 3 cm past the TCP: keep the fingertips off the table top


def _add_gripper(spec, side):
    link = spec.body(f"{side}_wrist_yaw_link")
    # drop the rubber-hand paddle (its mass stays in the link inertial, re-split below)
    for g in list(link.geoms):
        if g.name == f"{side}_hand_collision" or (g.meshname and "rubber_hand" in g.meshname):
            spec.delete(g)
    m0, c0 = link.mass, np.array(link.ipos)
    f_com = np.array([FINGER_X, 0.0, 0.0]) * 2  # sum of both finger COMs (symmetric in y)
    link.mass = m0 - 2 * FINGER_MASS
    link.ipos = list((m0 * c0 - FINGER_MASS * f_com) / link.mass)
    # palm (visual + collision, massless: its mass is the link's)
    link.add_geom(
        name=f"{side}_palm_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.022, 0.045, 0.02],
        pos=[0.075, 0, 0],
        rgba=[0.15, 0.15, 0.18, 1],
        contype=1,
        conaffinity=1,
        condim=1,
        density=0,
        group=2,
    )
    link.add_site(name=f"{side}_tcp", pos=[TCP_X, 0, 0], size=[0.008, 0, 0], rgba=[1, 0.2, 0.2, 0.6], group=4)
    # eye-in-hand camera above the back of the hand, aimed just beyond the grasp point (sees the fingers + grasp region)
    cpos = np.array(WRIST_CAM_POS)
    fwd = np.array([TCP_X + 0.03, 0, 0]) - cpos
    fwd /= np.linalg.norm(fwd)
    xr = np.array([0, -1.0, 0])  # image right = hand -y
    up = np.cross(-fwd, xr)  # camera y (image up) = z_cam x x_cam with z_cam = -fwd
    link.add_camera(name=f"{side}_wrist_cam", pos=list(cpos), xyaxes=[*xr, *up], fovy=WRIST_FOVY)
    for k, ysgn in (("a", 1.0), ("b", -1.0)):
        fb = link.add_body(name=f"{side}_finger_{k}", pos=[0, 0, 0])
        fb.add_joint(
            name=f"{side}_finger_{k}_joint", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, ysgn, 0], range=[0.002, MAX_HALF_OPEN], armature=0.01, damping=2.0
        )
        fb.add_geom(
            name=f"{side}_finger_{k}_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.03, 0.005, 0.013],
            pos=[FINGER_X, ysgn * 0.005, 0],
            mass=FINGER_MASS,
            rgba=[0.85, 0.85, 0.9, 1],
            contype=1,
            conaffinity=1,
            condim=4,
            friction=[1.5, 0.02, 0.002],
            group=2,
        )
        a = spec.add_actuator(name=f"{side}_finger_{k}_act", target=f"{side}_finger_{k}_joint")
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = GRIP_KP
        a.biasprm[1], a.biasprm[2] = -GRIP_KP, -8.0
        a.ctrllimited, a.ctrlrange = True, [0.002, MAX_HALF_OPEN]
        a.forcelimited, a.forcerange = True, [-30.0, 30.0]


def build_locomanip_model(objects, plate_xy, seed=0):
    """objects: list of dicts {name, kind ('cube'|'can'), rgba, xy}; plate_xy: plate center on the table (world), or a list of
    disks {name, rgba, xy}. The tables are those in TABLES."""
    disks = plate_xy if isinstance(plate_xy[0], dict) else [{"name": "plate", "rgba": [0.2, 0.4, 0.95, 1], "xy": plate_xy}]
    spec = mujoco.MjSpec.from_file(G1_XML)
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations, spec.option.ls_iterations = 10, 20
    spec.option.noslip_iterations = NOSLIP_ITER
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1024, 768
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.25, 0.32, 0.4],
        rgb2=[0.15, 0.2, 0.26],
        width=300,
        height=300,
    )
    mat = spec.add_material(name="grid")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [10, 10]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    spec.worldbody.add_light(pos=[0.6, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    for g in spec.geoms:  # robot collisions exactly as in training (mjlab FULL_COLLISION, eval foot friction)
        if g.name and g.name.endswith("_collision"):
            g.contype, g.conaffinity = 1, 1
            foot = bool(FOOT_RE.match(g.name))
            g.condim = 3 if foot else 1
            g.priority = 1 if foot else 0
            if foot:
                g.friction[0] = 1.0
    for side in ("left", "right"):
        _add_gripper(spec, side)
    # head camera on the torso (G1 head ~0.42 m above torso_link), looking forward-down 45 deg
    torso = spec.body("torso_link")
    s45 = math.sin(math.radians(45))
    torso.add_camera(name="head", pos=[0.07, 0, 0.42], xyaxes=[0, -1, 0, s45, 0, s45], fovy=CAM_FOVY)
    # table (static) + plate (static, on the table) + objects (free)
    for it, tb in enumerate(TABLES):
        tx, ty, (hx, hy), th = tb["x"], tb["y"], tb["half"], tb["height"]
        spec.worldbody.add_geom(
            name="table_top" if it == 0 else f"table_top{it + 1}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx, hy, 0.02],
            pos=[tx, ty, th - 0.02],
            rgba=[0.55, 0.4, 0.28, 1],
            friction=[0.8, 0.01, 0.001],
            priority=OBJ_PRIORITY,
            condim=3,
        )
        for sx in (-1, 1):
            for sy in (-1, 1):
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.025, 0.025, (th - 0.04) / 2],
                    pos=[tx + sx * (hx - 0.04), ty + sy * (hy - 0.04), (th - 0.04) / 2],
                    rgba=[0.4, 0.3, 0.2, 1],
                )
    for p in disks:
        th = top_z(p["xy"])
        spec.worldbody.add_geom(
            name=p["name"],
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.08, 0.004, 0],
            pos=[p["xy"][0], p["xy"][1], th + 0.004],
            rgba=p["rgba"],
            priority=OBJ_PRIORITY,
            condim=4,
            friction=[1.0, 0.02, 0.002],
        )
    for o in objects:
        th = top_z(o["xy"])
        if o["kind"] == "cube":
            half_h = 0.025
            b = spec.worldbody.add_body(name=o["name"], pos=[o["xy"][0], o["xy"][1], th + half_h + 0.002])
            b.add_freejoint()
            b.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.025, 0.025, 0.025],
                mass=0.08,
                rgba=o["rgba"],
                condim=4,
                friction=[1.5, 0.02, 0.002],
                priority=OBJ_PRIORITY,
            )
        else:  # can
            half_h = o.get("half_h", 0.05)
            b = spec.worldbody.add_body(name=o["name"], pos=[o["xy"][0], o["xy"][1], th + half_h + 0.002])
            b.add_freejoint()
            b.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.028, half_h, 0],
                mass=0.12,
                rgba=o["rgba"],
                condim=6 if half_h < 0.05 else 4,
                friction=[1.5, 0.02, 0.002],
                priority=OBJ_PRIORITY,
            )
        o["half_h"] = half_h
    for g in spec.geoms:  # objects, disks and finger pads: stiffer contacts, so that a held object does not creep out of the hand
        if (g.name or "").endswith("_pad") or g.priority == OBJ_PRIORITY:
            g.solref, g.solimp = [0.01, 1.0], [0.95, 0.99, 0.001, 0.5, 2]
    # tracker actuators on the 29 body joints (identical to sm_tracker.build_model)
    hinge = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for j in hinge:
        kp, kd, eff, arm = joint_params(j.name)
        j.armature = arm
        a = spec.add_actuator(name=j.name, target=j.name)
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[1], a.biasprm[2] = -kp, -kd
        a.inheritrange, a.ctrllimited = 0.0, False
        a.forcelimited = True
        a.forcerange[:] = [-eff, eff]
    return spec.compile()


class GripperG1(TrackedG1):
    """TrackedG1 on the gripper model: the tracker sees exactly its 29 body joints (by address), fingers are extra.
    Optional per-joint arm override (IK mode): target angle + gravity feed-forward replace the tracker's arm targets."""

    def __init__(self, model, policy=None, record=False, fps=25):
        self.data_lock = threading.Lock()
        self.m, self.d = model, mujoco.MjData(model)
        self.policy = policy or load_policy()
        hinge = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        self.names = [model.joint(i).name for i in hinge]
        assert len(self.names) == 29
        self.jq = np.array([model.jnt_qposadr[i] for i in hinge])
        self.jd = np.array([model.jnt_dofadr[i] for i in hinge])
        self.act = np.array([model.actuator(n).id for n in self.names])
        self.q0 = np.array([next((v for p, v in Q0.items() if re.fullmatch(p, n)), 0.0) for n in self.names])
        self.scale = np.array([0.25 * joint_params(n)[2] / joint_params(n)[0] for n in self.names])
        self.kp = np.array([joint_params(n)[0] for n in self.names])
        self.kd = np.array([joint_params(n)[1] for n in self.names])
        self.fing = {s: [model.actuator(f"{s}_finger_{k}_act").id for k in "ab"] for s in ("left", "right")}
        self.fingq = {s: [model.jnt_qposadr[model.joint(f"{s}_finger_{k}_joint").id] for k in "ab"] for s in ("left", "right")}
        self.pelvis = model.body("pelvis").id
        self.feet = {s: model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        self.tcp = {s: model.site(f"{s}_tcp").id for s in ("left", "right")}
        self.record, self.fps, self.frames, self._r = record, fps, [], None
        self.arm_vel = {}  # joint index -> commanded velocity (feed-forward against the actuator damping)
        self.arm_override = {}  # joint index (0..28) -> target angle (only used if override_mode)
        self.override_mode = False  # default: IK arm angles are injected into the tracker's REFERENCE instead
        self.grip_cmd = {"left": MAX_HALF_OPEN * 2, "right": MAX_HALF_OPEN * 2}

    # Share of the arm motor override (the rest is the tracker policy's own arm target, which follows the same reference).
    # Overriding the arms while WALKING breaks the policy's balance: 34 cm stance error / drift vs 4 cm.
    ovr_w = 1.0
    z_fall = 0.45  # pelvis height that counts as fallen (lower while squatting)
    ovr_side = {"left": 1.0, "right": 1.0}  # keyframe mode: only the working arm (both arms overridden -> 0/8 placements)

    def body_qpos(self):
        return np.concatenate([self.d.qpos[:7], self.d.qpos[self.jq]])

    def reset(self, root_pos, root_quat, joint_pos, *a, **k):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:3], self.d.qpos[3:7] = root_pos, root_quat
        self.d.qpos[self.jq] = joint_pos
        for s in ("left", "right"):
            self.d.qpos[self.fingq[s]] = MAX_HALF_OPEN
            self.d.ctrl[self.fing[s]] = MAX_HALF_OPEN
        self.d.ctrl[self.act] = joint_pos
        mujoco.mj_forward(self.m, self.d)
        self.last_action = np.zeros(29)
        o = self._obs_now()
        self.hist = [o.copy() for _ in range(HISTORY)]
        self.t = 0.0
        self.frames = []
        self.arm_override = {}
        if self.record:
            self._grab()

    def _obs_now(self):
        d = self.d
        q, v, la = d.qpos[self.jq] - self.q0, d.qvel[self.jd].copy(), self.last_action.copy()
        w = self._hide_w()
        if w is not None and self._ref0 is not None:
            q, v = (1 - w) * q + w * self._ref0[0], (1 - w) * v + w * self._ref0[1]
        return [q, v, d.qvel[3:6].copy(), proj_grav(d.qpos[3:7].copy()), la]

    _ref0 = None

    def _hide_w(self):
        """Per joint: share by which the arms are hidden from the balance policy (it sees them exactly on their reference)."""
        if not self.arm_override:
            return None
        w = np.zeros(29)
        for i in self.arm_override:
            w[i] = self.ovr_w * self.ovr_side["left" if self.names[i].startswith("left") else "right"]
        return w

    def set_grip(self, side, width):
        self.grip_cmd[side] = float(np.clip(width, 0.004, 2 * MAX_HALF_OPEN))
        self.d.ctrl[self.fing[side]] = self.grip_cmd[side] / 2

    def grip_width(self, side):
        return float(sum(self.d.qpos[self.fingq[side]]))

    def step(self, goal):
        w = self._hide_w()
        g = np.array(goal, float).reshape(FUTURE, -1)
        if w is not None:  # arms halfway to the default pose, as far as the policy knows
            g[:, :29] *= 1 - HIDE_SHRINK * w
            g[:, 29:58] *= 1 - HIDE_SHRINK * w
            goal = g.reshape(-1)
        self._ref0 = (g[min(1, FUTURE - 1), :29].copy(), g[1, 29:58].copy())
        a = self.policy(torch.as_tensor(self._obs_hist(), dtype=torch.float32)[None], torch.as_tensor(goal, dtype=torch.float32)[None])[0].numpy().astype(float)
        self.last_action = a
        tgt = self.q0 + self.scale * a
        if self.arm_override:
            mujoco.mj_forward(self.m, self.d)
            idx = np.array(list(self.arm_override.keys()))
            want = np.array(list(self.arm_override.values()))
            # gravity/bias feed-forward so the soft PD (kp~14-17 N m/rad) does not sag: target += tau_bias / kp
            w = self.ovr_w * np.array([self.ovr_side["left" if self.names[i].startswith("left") else "right"] for i in idx])
            want = want + self.kd[idx] / self.kp[idx] * np.array([self.arm_vel.get(i, 0.0) for i in idx])
            tgt[idx] = (1 - w) * tgt[idx] + w * (want + self.d.qfrc_bias[self.jd[idx]] / self.kp[idx])
        self.d.ctrl[self.act] = tgt
        with self.data_lock:  # the Claude thread snapshots d for its cameras: never copy it mid-step
            for _ in range(DECIMATION):
                mujoco.mj_step(self.m, self.d)
        self.t += DT
        self.hist = self.hist[1:] + [self._obs_now()]
        if self.record and (len(self.frames) < round(self.t * self.fps) + 1):
            self._grab()
        return a

    def fallen(self):
        r, p, _ = quat_to_rpy(self.d.qpos[3:7])
        return self.d.qpos[2] < self.z_fall or abs(r) > 0.8 or abs(p) > 0.8

    def head_image(self):
        if getattr(self, "_rh", None) is None:
            self._rh = mujoco.Renderer(self.m, CAM_H, CAM_W)
        self._rh.update_scene(self.d, camera="head")
        return self._rh.render().copy()

    def _grab(self):
        if self._r is None:
            self._r = mujoco.Renderer(self.m, 384, 512)
            self.cam = mujoco.MjvCamera()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.cam.trackbodyid = self.pelvis
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.6, 135, -22
        self._r.update_scene(self.d, self.cam)
        ext = self._r.render().copy()
        hd = self.head_image()
        from PIL import Image

        hd_small = np.asarray(Image.fromarray(hd).resize((512, 384)))
        self.frames.append(np.hstack([ext, hd_small]))


ARM_JOINTS = {
    s: [
        f"{s}_shoulder_pitch_joint",
        f"{s}_shoulder_roll_joint",
        f"{s}_shoulder_yaw_joint",
        f"{s}_elbow_joint",
        f"{s}_wrist_roll_joint",
        f"{s}_wrist_pitch_joint",
        f"{s}_wrist_yaw_joint",
    ]
    for s in ("left", "right")
}


def hand_frame(robot_yaw, approach="forward_down"):
    """Desired TCP rotation (columns = hand x (approach), y (finger closing axis), z) in world for a given robot yaw."""
    f = np.array([math.cos(robot_yaw), math.sin(robot_yaw), 0.0])
    lat = np.array([-math.sin(robot_yaw), math.cos(robot_yaw), 0.0])
    if approach == "down":
        x = np.array([0, 0, -1.0])
    elif approach == "forward":
        x = f
    else:  # forward_down
        x = 0.45 * f + np.array([0, 0, -0.9])
    x = x / np.linalg.norm(x)
    y = lat - np.dot(lat, x) * x
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


class ArmIK:
    """50 Hz task-space reach controller for one arm: DLS IK on the robot's ACTUAL state (scratch copy), following a
    min-jerk path from the current TCP pose to the target; result is written into GripperG1.arm_override."""

    def __init__(self, rob, side):
        self.rob, self.side, self.m = rob, side, rob.m
        self.sd = mujoco.MjData(rob.m)
        self.active, self.q_cmd = False, None
        self._configure(False)

    WAIST = ["waist_yaw_joint", "waist_pitch_joint"]
    WAIST_LIM = np.array([[-0.5, 0.5], [-0.05, 0.4]])  # yaw, pitch (forward lean +)
    WAIST_W = 0.6  # waist column weight (< 1: prefer the arm, lean only when needed)

    def _configure(self, use_waist):
        """Joint set for this arm's IK: 7 arm joints (+ waist yaw/pitch for whole-body reach). Arm joints are driven by
        motor override + reference; waist joints only through the tracker reference (it keeps balance)."""
        rob = self.rob
        names = ARM_JOINTS[self.side] + (self.WAIST if use_waist else [])
        self.use_waist = use_waist
        self.jidx = [rob.names.index(n) for n in names]  # indices into the 29 body joints
        self.dof = rob.jd[self.jidx]
        self.qadr = rob.jq[self.jidx]
        rng = rob.m.jnt_range[[rob.m.joint(n).id for n in names]].copy()
        if use_waist:
            rng[7:] = self.WAIST_LIM
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        self.colw = np.ones(len(names))
        self.colw[7:] = self.WAIST_W

    def _activate(self):
        """First target after idle: choose joint set (waist if no other arm owns it) and initialise from the live pose."""
        rob, d = self.rob, self.rob.d
        mujoco.mj_forward(self.m, d)
        owner = getattr(rob, "waist_owner", None)
        use_waist = getattr(rob, "waist_ik", False) and (owner is None or owner == self.side)
        if use_waist:
            rob.waist_owner = self.side
        self._configure(use_waist)
        self.q_cmd = d.qpos[self.qadr].copy()
        arm_rest = [0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0] if self.side == "right" else [0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
        self.q_rest = np.array(arm_rest + [0.0] * (len(self.jidx) - 7))
        self.corr = np.zeros(3)
        self.qdot = np.zeros(len(self.jidx))

    REACH = 0.58  # max shoulder -> TCP distance used to clamp targets (G1 arm + gripper ~0.6 m)
    VMAX = 2.5  # rad/s cap on commanded arm joint speed
    CORR_MAX = 0.08  # m, clamp on the outer-loop TCP correction

    # ---- smooth reach (keyframe mode): plan a straight TCP line ONCE on the averaged body pose, play it back with velocity
    # feed-forward, and add a slowly varying joint offset J^+ * delta that removes the measured TCP error. Nothing is re-solved
    # against the swaying body, so the command is smooth by construction (bench/smooth.py).
    smooth = False
    KI, FB_TAU = 2.0, 0.15
    FB_FROM = 0.3  # path fraction from which feedback is active

    def _avg_body(self):
        q = self.rob.d.qpos
        if getattr(self, "_qavg", None) is None or self.rob.t - self._tavg > 0.1:
            self._qavg = q.copy()
        self._tavg = self.rob.t
        self._qavg += DT / (0.2 + DT) * (q - self._qavg)
        self._qavg[3:7] /= np.linalg.norm(self._qavg[3:7])
        return self._qavg

    # working range for reaches (right arm; mirrored left): keeps the elbow out of the chest and the wrist off its stops
    RLIM = np.array([[-2.6, 1.0], [-1.6, 0.25], [-1.2, 0.8], [-1.0, 1.9], [-1.5, 1.5], [-1.0, 1.58], [-1.3, 1.3]])
    NULL = 0.015

    def _reach_limits(self):
        L = self.RLIM if self.side == "right" else np.sort(self.RLIM * self.MIRROR[:, None], axis=1)
        return np.maximum(self.lo[:7], L[:, 0]), np.minimum(self.hi[:7], L[:, 1])

    def _self_hits(self, body, Q):
        """Number of poses in Q (list of arm angles) in which this arm (or its gripper) touches the robot's own body."""
        if not hasattr(self, "_armb"):
            nm = [self.m.body(self.m.geom_bodyid[g]).name for g in range(self.m.ngeom)]
            mine = ("shoulder_yaw", "elbow", "wrist", "finger")
            self._armb = np.array([n.startswith(self.side) and any(k in n for k in mine) for n in nm])
            other = "left" if self.side == "right" else "right"
            self._bodyb = np.array([(any(k in n for k in ("torso", "pelvis", "waist", "hip", "knee", "head")) or n.startswith(other)) for n in nm])
        sd, hits = self.sd, 0
        sd.qpos[:] = body
        for q in Q:
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, sd)
            mujoco.mj_comPos(self.m, sd)
            mujoco.mj_collision(self.m, sd)
            hits += any((self._armb[c.geom1] and self._bodyb[c.geom2]) or (self._armb[c.geom2] and self._bodyb[c.geom1]) for c in sd.contact[: sd.ncon])
        return hits

    WROT = 0.12  # m/rad, weight of hand orientation against position

    def _ik_step(self, body, q, p, R, n, w=None):
        """n damped steps from q towards (p, R) staying in the current arm branch; also returns the position error."""
        w = self.WROT if w is None else w
        sd, site = self.sd, self.rob.tcp[self.side]
        q_nom, (lo, hi) = self._nominal(), self._reach_limits()
        # well above the table the finger tilt is free: insisting on the grasp tilt up there twists the wrist to its stops
        k = 1 - (1 - TILT_FREE) * float(np.clip((p[2] - top_z(p) - 0.055) / 0.055, 0, 1))
        sd.qpos[:] = body
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(n):
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, sd)
            mujoco.mj_comPos(self.m, sd)
            Rc = sd.site_xmat[site].reshape(3, 3)
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            mujoco.mj_jacSite(self.m, sd, jp, jr, site)
            Wr = w * (np.eye(3) - (1 - k) * np.outer(R[:, 1], R[:, 1]))
            A = np.vstack([jp[:, self.dof], Wr @ jr[:, self.dof]])
            Ap = A.T @ np.linalg.inv(A @ A.T + 0.02**2 * np.eye(6))
            z = self.NULL * (q_nom - q)
            dq = Ap @ np.r_[p - sd.site_xpos[site], Wr @ er] + z - Ap @ (A @ z)
            q_new = q + dq  # reach limits; a joint that starts outside them may only move back in
            q = np.clip(np.clip(q_new, np.minimum(lo, q), np.maximum(hi, q)), self.lo, self.hi)
        sd.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, sd)
        return q, float(np.linalg.norm(p - sd.site_xpos[site]))

    def _plan_smooth(self, p1, R1, duration, seed=None):
        body = self._avg_body().copy()
        q0 = self.q_cmd.copy()
        sd, site = self.sd, self.rob.tcp[self.side]
        sd.qpos[:] = body
        sd.qpos[self.qadr] = q0
        mujoco.mj_kinematics(self.m, sd)
        p0, a, b = sd.site_xpos[site].copy(), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(a, sd.site_xmat[site].copy())
        mujoco.mju_mat2Quat(b, np.asarray(R1, float).flatten())
        N = 30
        s = np.linspace(0, 1, N + 1)
        low = p0[2] < top_z(p1) + 0.05 and over_table(p1, 0.06) and np.linalg.norm(p1[:2] - p0[:2]) > 0.06
        sz, sxy = (np.clip(s / 0.6, 0, 1), np.clip((s - 0.35) / 0.65, 0, 1)) if low else (s, s)  # from below the edge: up first
        q, Q, P, M = q0.copy(), [q0.copy()], [p0], np.zeros(9)
        for i in range(1, N + 1):
            p = np.r_[p0[:2] + sxy[i] * (p1[:2] - p0[:2]), p0[2] + sz[i] * (p1[2] - p0[2])]
            mujoco.mju_quat2Mat(M, slerp(a, b, s[i]))
            q, err = self._ik_step(body, q, p, M.reshape(3, 3), 3)
            Q.append(q.copy())
            P.append(p)
        hits = self._self_hits(body, Q[3::3])
        self.plan_kind = "line"
        if err > 0.01 or hits:  # the straight line leaves the workspace or runs into the body: best joint-space alternative
            cand = [(err + 0.05 * hits, "line", Q, P)]
            seeds = [self._nominal(), q0, 0.5 * (q0 + self._nominal())] + ([np.asarray(seed, float)] if seed is not None else [])
            for q1 in seeds:
                for _ in range(2):
                    q1, e1 = self._ik_step(body, q1, p1, R1, 40)
                q1, e1 = self._ik_step(body, q1, p1, R1, 25, w=0.04)  # position first
                for via in (None, self._nominal()):  # directly, or through the relaxed posture (clear of the chest)
                    if via is None:
                        Qj = [q0 + x * (q1 - q0) for x in s]
                    else:
                        Qj = [(1 - x) ** 2 * q0 + 2 * x * (1 - x) * via + x**2 * q1 for x in s]  # smooth curve, no corner
                    h = self._self_hits(body, Qj[3::3])
                    cand.append(
                        (
                            e1 + 0.05 * h + 0.004 * np.abs(q1 - q0).max() + (0.004 if via is not None else 0.0),
                            "joint" if via is None else "via",
                            Qj,
                            [p0 + x * (p1 - p0) for x in s],
                        )
                    )
            _, self.plan_kind, Q, P = min(cand, key=lambda c: c[0])
            sd.qpos[:] = body
            sd.qpos[self.qadr] = Q[-1]
            mujoco.mj_kinematics(self.m, sd)
            err = float(np.linalg.norm(p1 - sd.site_xpos[site]))
        self.target_err_cm, self.Qp, self.Pp = 100 * err, np.array(Q), np.array(P)
        rate = np.abs(np.diff(self.Qp, axis=0)).max() * N * 1.875  # peak joint speed for T = 1 s
        self.t0, self.T = self.rob.t, max(0.4, duration, rate / self.VMAX)
        self.delta, self.ef = np.zeros(3), np.zeros(3)

    def _update_smooth(self):
        self._avg_body()
        x = float(np.clip((self.rob.t - self.t0) / self.T, 0, 1))
        s = 10 * x**3 - 15 * x**4 + 6 * x**5
        f = s * (len(self.Qp) - 1)
        i = min(int(f), len(self.Qp) - 2)
        a = f - i
        q, p = (1 - a) * self.Qp[i] + a * self.Qp[i + 1], (1 - a) * self.Pp[i] + a * self.Pp[i + 1]
        if x >= self.FB_FROM and self.rob.ovr_w > 0.5:  # no feedback while the balance policy drives the arm
            self.ef += DT / (self.FB_TAU + DT) * (p - self.tcp() - self.ef)
            self.delta += self.KI * DT * np.clip(self.ef, -0.05, 0.05)
            self.delta = np.clip(self.delta, -self.CORR_MAX, self.CORR_MAX)
        if np.abs(self.delta).max() > 1e-5:
            sd = self.sd
            sd.qpos[:] = self._qavg
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, sd)
            mujoco.mj_comPos(self.m, sd)
            jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, sd, jp, jr, self.rob.tcp[self.side])
            A = np.vstack([jp[:, self.dof], 0.12 * jr[:, self.dof]])
            q = q + A.T @ np.linalg.solve(A @ A.T + 0.03**2 * np.eye(6), np.r_[self.delta, 0, 0, 0])
        q = np.clip(q, self.lo, self.hi)
        q = self.q_cmd + np.clip(q - self.q_cmd, -self.VMAX * DT, self.VMAX * DT)
        self.qdot, self.q_cmd = (q - self.q_cmd) / DT, q
        self._write_override()

    def _write_override(self):
        if self.rob.override_mode:
            for i, v, w in zip(self.jidx[:7], self.q_cmd[:7], self.qdot[:7]):
                self.rob.arm_override[i] = float(v)
                self.rob.arm_vel[i] = float(w) if self.smooth else 0.0

    def ref_frames(self, n):
        """Arm joint angles for the next n reference frames: constant-velocity extrapolation of the command."""
        qd = getattr(self, "qdot", np.zeros(len(self.jidx)))
        if len(qd) != len(self.jidx):
            qd = np.zeros(len(self.jidx))
        return np.clip(self.q_cmd[None] + qd[None] * DT * np.arange(n)[:, None], self.lo, self.hi)

    CORR_GAIN = 0.04

    # relaxed reach-over-the-table posture (right arm); mirrored for the left. Null-space target and first IK seed.
    Q_REACH = np.array([-0.68, -0.19, -0.13, 0.32, 0.17, 1.40, -0.03])
    MIRROR = np.array([1, -1, -1, 1, -1, 1, -1.0])

    def _nominal(self):
        q = self.Q_REACH if self.side == "right" else self.Q_REACH * self.MIRROR
        return np.concatenate([q, np.zeros(len(self.jidx) - 7)])

    def _solve(self, p, R, q_init, iters=60, body=None):
        """DLS IK at body pose `body` (default: live). Joints at a limit are removed from the step (no clipping stalls);
        the last third drops the orientation weight so the POSITION is met even if the exact hand orientation is not."""
        sd, site = self.sd, self.rob.tcp[self.side]
        sd.qpos[:] = self.rob.d.qpos if body is None else body
        q, q_nom = np.clip(np.array(q_init, float), self.lo, self.hi), self._nominal()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for it in range(iters):
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, sd)
            mujoco.mj_comPos(self.m, sd)
            ep = p - sd.site_xpos[site]
            Rc = sd.site_xmat[site].reshape(3, 3)
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            mujoco.mj_jacSite(self.m, sd, jp, jr, site)
            w = 0.25 if it < 2 * iters / 3 else 0.06
            free = np.ones(len(q), bool)
            for _ in range(3):  # active set: freeze joints that sit on a limit and would be pushed further into it
                A = np.vstack([jp[:, self.dof], w * jr[:, self.dof]]) * (self.colw * free)[None]
                Ap = A.T @ np.linalg.inv(A @ A.T + 0.02**2 * np.eye(6))
                dq = self.colw * free * (Ap @ np.concatenate([ep, w * er]) + (np.eye(len(q)) - Ap @ A) @ (0.05 * (q_nom - q)))
                bad = free & (((q <= self.lo + 1e-4) & (dq < 0)) | ((q >= self.hi - 1e-4) & (dq > 0)))
                if not bad.any():
                    break
                free &= ~bad
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        sd.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, sd)
        Rc = sd.site_xmat[site].reshape(3, 3)
        err = np.linalg.norm(p - sd.site_xpos[site]) + 0.03 * np.linalg.norm(Rc - R)
        return q, err

    def _best(self, p, R, seeds, body=None):
        """Deterministic multi-start. Score = pose error + distance from the relaxed posture + limit proximity (+ a little
        continuity): a contorted branch is left at the next planned move instead of being kept because it is 'close'."""
        q_nom, mid, half = self._nominal(), 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo)
        sols = [self._solve(p, R, c, iters=60, body=body) for c in [q_nom] + [np.asarray(x, float) for x in seeds]]
        cost = lambda q: (
            0.01 * np.linalg.norm(q - q_nom)
            + 0.02 * np.clip(np.abs(q - mid) / half - 0.95, 0, 1).sum() / 0.05 * 0.5
            + 0.003 * np.linalg.norm(q - np.asarray(seeds[0], float))
        )
        best = min(sols, key=lambda r: r[1] + cost(r[0]))
        self.last_solve_err = best[1]
        return best[0]

    def set_joint_target(self, q_goal, duration, goal_p=None, integral=True):
        """Joint-space keyframe: min-jerk to the 7 arm angles q_goal (no TCP feedback). integral=True adds a slow joint
        integral on the measured angles. goal_p: TCP position the keyframe was meant to reach (for error reporting only)."""
        mujoco.mj_forward(self.m, self.rob.d)
        self.body_rel = None
        if not self.active:
            self._activate()
        q = np.clip(np.asarray(q_goal, float), self.lo[:7], self.hi[:7])
        self.Qp = None
        self.jgoal, self.jq0 = q, self.q_cmd[:7].copy()
        self.jint, self.jint_on = np.zeros(7), integral
        self.goal = self.tcp() if goal_p is None else np.asarray(goal_p, float).copy()
        self.t0, self.T = self.rob.t, max(0.3, duration, 1.9 * float(np.abs(q - self.jq0).max()) / self.VMAX)
        self.active = True

    def _update_joint(self):
        s = float(np.clip((self.rob.t - self.t0) / self.T, 0, 1))
        sm = 10 * s**3 - 15 * s**4 + 6 * s**5
        if self.jint_on and s >= 0.85:
            meas = self.rob.d.qpos[self.qadr[:7]]
            self.jint = np.clip(self.jint + 0.04 * (self.jgoal - meas), -0.35, 0.35)
        q = self.q_cmd.copy()
        q[:7] = np.clip(self.jq0 + sm * (self.jgoal - self.jq0) + self.jint, self.lo[:7], self.hi[:7])
        q = self.q_cmd + np.clip(q - self.q_cmd, -self.VMAX * DT, self.VMAX * DT)
        self.qdot, self.q_cmd = (q - self.q_cmd) / DT, q
        self._write_override()

    def moving(self):
        """True while the arm is still executing a timed move (or is anchored to a walking body)."""
        return self.active and (self.body_rel is not None or self.rob.t < self.t0 + self.T)

    def set_target(self, pos, R, duration, seed=None):
        self.jgoal = None
        d = self.rob.d
        mujoco.mj_forward(self.m, d)
        self.body_rel = None
        if not self.active:
            self._activate()
        p0 = d.site_xpos[self.rob.tcp[self.side]].copy()
        p1 = np.asarray(pos, float).copy()
        sh = d.xpos[self.m.body(f"{self.side}_shoulder_pitch_link").id]
        r = p1 - sh
        reach = self.REACH + (0.10 if self.use_waist else 0.0)  # waist lean adds ~10 cm
        if np.linalg.norm(r) > reach:  # unreachable -> closest reachable point
            p1 = sh + r / np.linalg.norm(r) * reach
        th = top_z(p1)
        if over_table(p1, 0.02):  # over the table: fingertips stay above it
            p1[2] = max(p1[2], th + MIN_TCP_ABOVE_TABLE)
        self.R1, self.goal = np.asarray(R, float), p1.copy()
        self.Qp = None
        if self.smooth:
            self._plan_smooth(p1, self.R1, duration, seed)
            self.active = True
            return p1
        q_goal = self._best(p1, self.R1, ([np.asarray(seed, float)] if seed is not None else []) + [self.q_cmd, self.q_rest])
        sd = self.sd
        sd.qpos[:] = d.qpos
        sd.qpos[self.qadr] = q_goal
        mujoco.mj_kinematics(self.m, sd)
        self.target_err_cm = float(100 * np.linalg.norm(sd.site_xpos[self.rob.tcp[self.side]] - p1))  # kinematic reachability
        # joint-space path; for long horizontal moves go through a raised waypoint (keeps the hand off the table edge)
        self.qway = [self.q_cmd.copy()]
        if np.linalg.norm(p1[:2] - p0[:2]) > 0.05:
            via = np.array([0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), max(p0[2], p1[2]) + 0.06])
            self.qway.append(self._best(via, self.R1, [0.5 * (self.q_cmd + q_goal), self.q_cmd]))
        self.qway.append(q_goal)
        seg = np.array([np.linalg.norm(self.qway[i + 1] - self.qway[i]) for i in range(len(self.qway) - 1)]) + 1e-6
        self.cum = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
        self.t0, self.T = self.rob.t, max(0.3, duration, float(seg.sum()) / self.VMAX)
        self.p1 = p1
        self.active = True
        return p1

    def _qpath(self, s):
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.qway) - 2))
        a = (s - self.cum[i]) / max(1e-9, self.cum[i + 1] - self.cum[i])
        return self.qway[i] + np.clip(a, 0, 1) * (self.qway[i + 1] - self.qway[i])

    def release(self):
        self.active = False
        self.jgoal = None
        self.body_rel = None
        for i in self.jidx[:7]:
            self.rob.arm_override.pop(i, None)
        if getattr(self.rob, "waist_owner", None) == self.side:
            self.rob.waist_owner = None

    def track_body(self, rel_pos, approach, R_fn):
        """Body-anchored target (while the robot walks): TCP held at rel_pos = [forward, left, z] relative to the ACTUAL
        pelvis (z absolute height); re-solved every step so the hand moves with the body."""
        self.jgoal = None
        if not self.active:
            self._activate()
        self.body_rel, self.body_approach, self.R_fn = np.asarray(rel_pos, float), approach, R_fn
        self.active = True

    def _body_goal(self):
        d = self.rob.d
        if getattr(self, "anchor_fn", None) is not None:  # smooth planned pelvis (actual one sways +-5 cm per step)
            xy, yaw = self.anchor_fn()
        else:
            xy, yaw = d.qpos[:2], quat_to_rpy(d.qpos[3:7])[2]
        c, s_ = math.cos(yaw), math.sin(yaw)
        r = self.body_rel
        return np.array([xy[0] + c * r[0] - s_ * r[1], xy[1] + s_ * r[0] + c * r[1], r[2]]), self.R_fn(yaw, self.body_approach)

    def error(self):
        return float(np.linalg.norm(self.tcp() - self.goal)) if self.active else 0.0

    def update(self, iters=2):
        if not self.active:
            return
        if getattr(self, "jgoal", None) is not None:
            self._update_joint()
            return
        if getattr(self, "Qp", None) is not None:
            self._update_smooth()
            return
        if getattr(self, "body_rel", None) is not None:  # body-anchored: track the moving target directly
            self.goal, self.R1 = self._body_goal()
            q_t, _ = self._solve(self.goal, self.R1, self.q_cmd, iters=8)
            q = self.q_cmd + np.clip(q_t - self.q_cmd, -self.VMAX * DT, self.VMAX * DT)
            self.qdot = (q - self.q_cmd) / DT
            self.q_cmd = q
            if self.rob.override_mode:
                for i, v in zip(self.jidx[:7], q[:7]):
                    self.rob.arm_override[i] = float(v)
            return
        s = float(np.clip((self.rob.t - self.t0) / self.T, 0, 1))
        sm = 10 * s**3 - 15 * s**4 + 6 * s**5  # min-jerk along the joint-space path
        q = self._qpath(sm)
        if s >= 0.85:  # end of the move: close the loop on the ACTUAL TCP (tracker/model mismatch, body sway)
            self.corr = np.clip(self.corr + self.CORR_GAIN * (self.goal - self.tcp()), -self.CORR_MAX, self.CORR_MAX)
            q_fix, _ = self._solve(self.goal + self.corr, self.R1, self.qway[-1], iters=6)
            self.qway[-1] = q_fix
            q = self._qpath(sm)
        q = self.q_cmd + np.clip(q - self.q_cmd, -self.VMAX * DT, self.VMAX * DT)
        self.qdot = (q - self.q_cmd) / DT
        self.q_cmd = q
        if self.rob.override_mode:
            for i, v in zip(self.jidx[:7], q[:7]):
                self.rob.arm_override[i] = float(v)

    def tcp(self):
        return self.rob.d.site_xpos[self.rob.tcp[self.side]].copy()
