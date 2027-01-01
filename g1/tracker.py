"""CPU MuJoCo port of the SuperMimic whole-body tracker (CuboiLeo/SuperMimic-Reproduced, e8 BONES-SEED 100k).

Mirrors the training env (mjlab @8bb2bc9 + SuperMimic-Reproduced @3602aed):
  * robot: mjlab G1 (xmls/g1.xml), <position> actuators kp/kd from reflected rotor inertia (10 Hz, zeta=2),
    effort limits, ctrl not limited; full collisions (feet condim 3, priority 1, friction 1.0 = eval setting)
  * sim: dt 5 ms, decimation 4 (50 Hz policy), implicitfast, pyramidal cone, newton, 10 iters / 20 ls iters
  * action: q_target = q0 + G1_ACTION_SCALE * a  (q0 = mjlab KNEES_BENT keyframe)
  * policy obs: 10-step history, term-major [joint_pos_rel 29, joint_vel 29, base_ang_vel_b 3, projected_gravity 3,
    last_action 29] (oldest first; filled with the first obs at reset)
  * goal: 10 reference frames starting at the current time, each [q_ref-q0 29, qd_ref 29, grav(ref pelvis) 3,
    ang_vel_ref in ref pelvis frame 3, lin_vel_ref in ref heading frame 3, ref pelvis height 1]
Policy network re-implemented from policy/nets.py (MIT) so no third-party code is imported.
"""

import math
import os
import pathlib
import re

import mujoco
import numpy as np
import torch
import torch.nn as nn

from g1.paths import THIRD_PARTY

G1_XML = os.path.join(THIRD_PARTY, "mjlab", "src", "mjlab", "asset_zoo", "robots", "unitree_g1", "xmls", "g1.xml")
CKPT = os.path.join(THIRD_PARTY, "ckpt", "policy_only.pt")
DT_PHYS, DECIMATION = 0.005, 4
DT = DT_PHYS * DECIMATION  # 0.02 s
FUTURE, HISTORY = 10, 10


# ---------------- mjlab G1 actuator constants ----------------
def _refl(rotor, gear):
    return rotor[0] * (gear[1] * gear[2]) ** 2 + rotor[1] * gear[2] ** 2 + rotor[2]


ARM = {
    "5020": _refl((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16)),
    "7520_14": _refl((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22)),
    "7520_22": _refl((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
    "4010": _refl((0.068e-4, 0.0, 0.0), (1, 5, 5)),
}
W, ZETA = 10 * 2.0 * 3.1415926535, 2.0
EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
GROUPS = [  # (regexes, motor, multiplier)
    ([r".*_elbow_joint", r".*_shoulder_pitch_joint", r".*_shoulder_roll_joint", r".*_shoulder_yaw_joint", r".*_wrist_roll_joint"], "5020", 1),
    ([r".*_hip_pitch_joint", r".*_hip_yaw_joint", r"waist_yaw_joint"], "7520_14", 1),
    ([r".*_hip_roll_joint", r".*_knee_joint"], "7520_22", 1),
    ([r".*_wrist_pitch_joint", r".*_wrist_yaw_joint"], "4010", 1),
    ([r"waist_pitch_joint", r"waist_roll_joint"], "5020", 2),
    ([r".*_ankle_pitch_joint", r".*_ankle_roll_joint"], "5020", 2),
]
Q0 = {
    r".*_hip_pitch_joint": -0.312,
    r".*_knee_joint": 0.669,
    r".*_ankle_pitch_joint": -0.363,
    r".*_elbow_joint": 0.6,
    r"left_shoulder_roll_joint": 0.2,
    r"left_shoulder_pitch_joint": 0.2,
    r"right_shoulder_roll_joint": -0.2,
    r"right_shoulder_pitch_joint": 0.2,
}
FOOT_RE = re.compile(r"^(left|right)_foot[1-7]_collision$")


def joint_params(name):
    for pats, motor, mult in GROUPS:
        if any(re.fullmatch(p, name) for p in pats):
            arm = ARM[motor] * mult
            kp, kd, eff = arm * W**2, 2 * ZETA * arm * W, EFFORT[motor] * mult
            return kp, kd, eff, arm
    raise KeyError(name)


def build_model():
    spec = mujoco.MjSpec.from_file(G1_XML)
    spec.option.timestep = DT_PHYS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations, spec.option.ls_iterations = 10, 20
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
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    for g in spec.geoms:  # FULL_COLLISION
        if g.name and g.name.endswith("_collision"):
            g.contype, g.conaffinity = 1, 1
            foot = bool(FOOT_RE.match(g.name))
            g.condim = 3 if foot else 1
            g.priority = 1 if foot else 0
            if foot:
                g.friction[0] = 1.0  # eval protocol (training randomizes 0.3-1.2)
    joints = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for j in joints:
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
    m = spec.compile()
    names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    q0 = np.array([next((v for p, v in Q0.items() if re.fullmatch(p, n)), 0.0) for n in names])
    scale = np.array([0.25 * joint_params(n)[2] / joint_params(n)[0] for n in names])
    return m, names, q0, scale


# ---------------- rotations (wxyz) ----------------
def quat_conj(q):
    return q * np.array([1, -1, -1, -1])


def quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        -1,
    )


def quat_rot_inv(q, v):
    """Rotate v by the inverse of q (world -> body)."""
    qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], -1)
    return quat_mul(quat_mul(quat_conj(q), qv), q)[..., 1:]


def yaw_quat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], -1)


def proj_grav(q):
    return quat_rot_inv(q, np.broadcast_to(np.array([0.0, 0.0, -1.0]), q.shape[:-1] + (3,)))


def rotvec(q):
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-9, v / np.maximum(s, 1e-12) * ang, 2 * v)


def rpy_to_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_to_rpy(q):
    w, x, y, z = q
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


# ---------------- reference motion ----------------
class Reference:
    """Pelvis + joint reference sampled at 50 Hz, with velocities computed like mjlab/SuperMimic."""

    def __init__(self, root_pos, root_quat, joint_pos):
        self.root_pos, self.joint_pos = np.asarray(root_pos, float), np.asarray(joint_pos, float)
        q = np.asarray(root_quat, float)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        for i in range(1, len(q)):  # hemisphere continuity
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.root_quat = q
        n = len(q)
        self.root_lin_vel = np.gradient(self.root_pos, DT, axis=0) if n > 1 else np.zeros_like(self.root_pos)
        self.joint_vel = np.gradient(self.joint_pos, DT, axis=0) if n > 1 else np.zeros_like(self.joint_pos)
        av = np.zeros((n, 3))
        if n > 2:
            av[1:-1] = rotvec(quat_mul(q[2:], quat_conj(q[:-2]))) / (2 * DT)
            av[0], av[-1] = av[1], av[-2]
        self.root_ang_vel = av

    def __len__(self):
        return len(self.root_pos)

    def goal(self, frame, q0):
        idx = np.clip(np.arange(frame, frame + FUTURE), 0, len(self) - 1)
        q = self.root_quat[idx]
        feat = np.concatenate(
            [
                self.joint_pos[idx] - q0,
                self.joint_vel[idx],
                proj_grav(q),
                quat_rot_inv(q, self.root_ang_vel[idx]),
                quat_rot_inv(yaw_quat(q), self.root_lin_vel[idx]),
                self.root_pos[idx, 2:3],
            ],
            -1,
        )
        return feat.reshape(-1)


def load_lafan_csv(path, input_fps=30.0):
    """LAFAN1 G1-retargeted CSV (pos m, quat xyzw, 29 joints rad) -> Reference at 50 Hz (same resampling as SuperMimic)."""
    raw = np.loadtxt(path, delimiter=",")
    n_in = len(raw)
    dur = (n_in - 1) / input_fps
    t = np.arange(math.floor(dur / DT + 1e-6) + 1) * DT
    ph = t / dur * (n_in - 1)
    i0 = np.clip(np.floor(ph).astype(int), 0, n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    b = (ph - i0)[:, None]
    pos = raw[i0, 0:3] * (1 - b) + raw[i1, 0:3] * b
    jp = raw[i0, 7:] * (1 - b) + raw[i1, 7:] * b
    qin = raw[:, [6, 3, 4, 5]]
    qa, qb = qin[i0], qin[i1]
    qb = np.where(np.sum(qa * qb, -1, keepdims=True) < 0, -qb, qb)
    quat = qa * (1 - b) + qb * b  # nlerp (adequate at 30->50 Hz)
    return Reference(pos, quat, jp)


# ---------------- policy ----------------
class _MLP(nn.Module):
    def __init__(self, i, hidden, o):
        super().__init__()
        layers, d = [], i
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, o))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _Enc(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mlp = _MLP(c["goal_dim"], c["encoder_hidden"], c["latent_dim"])
        self.register_buffer("scale", torch.zeros(c["goal_dim"]))


class _Dec(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mlp = _MLP(c["latent_dim"] + 930, c["decoder_hidden"], 29)
        self.register_buffer("scale", torch.zeros(930))


class _Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoders = nn.ModuleDict({"motion": _Enc(c)})
        self.decoder = _Dec(c)

    @torch.no_grad()
    def forward(self, obs_hist, goal):
        e, d = self.encoders["motion"], self.decoder
        z = torch.tanh(e.mlp(goal * e.scale))
        return d.mlp(torch.cat([z, obs_hist * d.scale], -1))


def load_policy(path=CKPT):
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    pol = _Policy(ck["config"]["policy"])
    pol.load_state_dict(ck["policy"])
    pol.eval()
    torch.set_num_threads(4)
    return pol


# ---------------- tracked robot ----------------
class TrackedG1:
    """G1 driven by the SuperMimic tracker; call step(goal) once per 20 ms."""

    def __init__(self, policy=None, record=False, fps=50):
        self.m, self.names, self.q0, self.scale = build_model()
        self.d = mujoco.MjData(self.m)
        self.policy = policy or load_policy()
        self.pelvis = self.m.body("pelvis").id
        self.feet = {s: self.m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        self.record, self.fps, self.frames, self._r = record, fps, [], None

    def reset(self, root_pos, root_quat, joint_pos, root_lin_vel=None, root_ang_vel_w=None, joint_vel=None):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = root_pos, root_quat, joint_pos
        if root_lin_vel is not None:
            self.d.qvel[:3] = root_lin_vel
            self.d.qvel[3:6] = quat_rot_inv(np.asarray(root_quat), np.asarray(root_ang_vel_w))
            self.d.qvel[6:] = joint_vel
        self.d.ctrl[:] = joint_pos
        mujoco.mj_forward(self.m, self.d)
        self.last_action = np.zeros(29)
        o = self._obs_now()
        self.hist = [o.copy() for _ in range(HISTORY)]
        self.t = 0.0
        self.frames = []
        if self.record:
            self._grab()

    def _obs_now(self):
        d = self.d
        return [d.qpos[7:] - self.q0, d.qvel[6:].copy(), d.qvel[3:6].copy(), proj_grav(d.qpos[3:7].copy()), self.last_action.copy()]

    def _obs_hist(self):
        return np.concatenate([np.concatenate([h[k] for h in self.hist]) for k in range(5)])

    def step(self, goal):
        a = self.policy(torch.as_tensor(self._obs_hist(), dtype=torch.float32)[None], torch.as_tensor(goal, dtype=torch.float32)[None])[0].numpy().astype(float)
        self.last_action = a
        self.d.ctrl[:] = self.q0 + self.scale * a
        for _ in range(DECIMATION):
            mujoco.mj_step(self.m, self.d)
        self.t += DT
        self.hist = self.hist[1:] + [self._obs_now()]
        if self.record and (len(self.frames) < round(self.t * self.fps) + 1):
            self._grab()
        return a

    def pelvis_rpy(self):
        return quat_to_rpy(self.d.qpos[3:7])

    def fallen(self):
        r, p, _ = self.pelvis_rpy()
        return self.d.qpos[2] < 0.45 or abs(r) > 0.8 or abs(p) > 0.8

    def _grab(self):
        if self._r is None:
            self._r = mujoco.Renderer(self.m, 360, 480)
            self.cam = mujoco.MjvCamera()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.cam.trackbodyid = self.pelvis
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.0, 120, -15
        self._r.update_scene(self.d, self.cam)
        self.frames.append(self._r.render().copy())

    def save_video(self, path):
        if self.frames:
            import imageio

            imageio.mimsave(path, self.frames, fps=self.fps, macro_block_size=8)
