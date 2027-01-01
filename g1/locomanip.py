#!/usr/bin/env python3
"""Real-time humanoid LOCO-MANIPULATION: language -> Claude (head-camera image + proprioception -> keyframes, gripper and
optionally hand targets) -> MotionBricks (in-betweening) -> SuperMimic tracker -> G1 with parallel grippers.

Arm-control modes (compare with --mode):
  ik       : keyframes may give hand (TCP) targets; a 50 Hz IK controller on the ACTUAL robot state drives the arm
             (IK angles injected into the tracker reference + arm motor override with gravity feed-forward).
  keyframe : no IK; arms move only through joint angles in keyframes (Claude does the kinematics itself).

  .venv/bin/python -m g1.locomanip --mode ik --model opus-5.6 --seed 0
"""

import argparse
import base64
import io
import json
import math
import os
import subprocess
import sys
import threading
import time

import mujoco
import numpy as np

import g1.robot as GL
from g1.action_space import COMPS, SPACES, ArmActions
from g1.body_interface import BodyInterface
from g1.paths import ROOT
from g1.prompts import ACT_ABS, ACT_DELTA, ACT_REL, COMP_TEXT, KF_SHARED, MANIP_COMMON, MANIP_IK, MANIP_KF, TWO_TABLES
from g1.robot import ARM_JOINTS, CAM_FOVY, CAM_H, CAM_W, MAX_HALF_OPEN, TABLE, WRIST_FOVY, WRIST_H, WRIST_W, ArmIK, GripperG1, build_locomanip_model, hand_frame
from g1.text2motion import MODELS, Demo
from g1.tracker import DT, quat_to_rpy, rpy_to_quat

UNLATCH = 0.15  # m/s, pelvis speed at which a standing robot counts as stepping again
COM_AHEAD = 0.04  # m, centre of mass ahead of the ankles when standing
STANCE_TOL, STANCE_WAIT = 0.05, int(4.0 / DT)
# Walks are planned as one segment per left-right stride (SEG_S seconds) at WALK_V m/s, passed through without stopping: a single
# keyframe per walk makes MotionBricks cover any distance in one huge stride.
WALK_V, SEG_S = 0.3, 1.07
STRIDE_POSE = 1.5  # share of the ideal split stance in the keyframes a walk passes through (0 = feet together)
CARRY_POSE = (0.30, 0.15, 0.88, math.radians(20))  # hand ahead of / beside the pelvis, height, fingers below horizontal: elbow at the side
REST_V, REST_T = 0.12, 0.6  # "at rest" after a walking stage
YAW_G = 1.5  # heading errors are over-corrected by this factor
BACK_EXT0, BACK_EXT1 = 0.08, 0.12  # backward walks are planned longer by EXT0 + EXT1 * distance (tracker lag)
FIXES, FIX_EXT = 6, 0.12  # corrective steps after a walk, planned FIX_EXT longer
HAND_N = 25  # steps to take the arm motors over from the balance policy
SQUAT_COM = 0.12  # m, centre of mass ahead of the ankles in a squat
SQUAT_J = [f"{s}_{n}" for s in ("left", "right") for n in ("hip_pitch", "knee", "ankle_pitch")] + ["waist_pitch"]
SQ_FB = 2.0  # heading feedback gain in a squat (a reaching arm twists the body)
SQUAT_Z, SQUAT_PITCH, SQUAT_T = 0.40, 0.5, 2.2  # commanded pelvis height / pitch / duration (the tracker settles ~8 cm higher)
SQUAT_HAND = (0.46, 0.17, 0.20, math.radians(50))  # hand ahead of / beside the squatting pelvis, above the low table top, fingers down
OUT = os.path.join(ROOT, "results")
F_PX = (CAM_H / 2) / math.tan(math.radians(CAM_FOVY) / 2)


class LocoManipDemo(BodyInterface, Demo):
    def __init__(self, args):
        self.pos_fb, self.pos_fb_vmax, self.pos_fb_lat = 1.5, 0.3, 3.0  # outer position loop (tracker is velocity-only)
        if args.mode == "keyframe":
            self.pos_fb_td = 0.4
            self.pos_fb_vmax = 0.5
        self._anchor, self._anc_off = (np.zeros(2), 0.0), np.zeros(3)
        self.auto_reach = False  # automatic corrective steps (tracker executes short steps unreliably -> off by default)
        _front = TABLE["x"] - TABLE["half"][0]
        self.two = getattr(args, "scene", "one") == "two"
        GL.TABLES[:] = [GL.TABLE, GL.TABLE2, GL.TABLE3] if self.two else [GL.TABLE]
        self.fb_clip = (
            self._clip_to_tables if self.two else (lambda xy: np.array([min(xy[0], _front - 0.20), xy[1]]))
        )  # position loop never pulls into the table
        rng = np.random.default_rng(args.seed)
        tx, (hx, hy) = TABLE["x"], TABLE["half"]
        front = tx - hx
        pts = []
        tries = 0
        while len(pts) < 3:
            tries += 1
            if tries % 300 == 0:  # the first two can leave no room for the third: start over instead of looping forever
                pts = []
            p = np.array([front + rng.uniform(0.07, 0.16), rng.uniform(-0.30, 0.30)])
            if all(np.linalg.norm(p - q) > 0.17 for q in pts):
                pts.append(p)
        self.objects = [
            {"name": "red_cube", "kind": "cube", "rgba": [0.9, 0.1, 0.1, 1], "xy": list(pts[0])},
            {"name": "green_can", "kind": "can", "rgba": [0.1, 0.75, 0.2, 1], "xy": list(pts[1])},
        ]
        self.plate = list(pts[2])
        self.disks = [{"name": "plate", "rgba": [0.2, 0.4, 0.95, 1], "xy": self.plate}]
        if self.two:
            self._two_table_scene(rng)
        self.events, self.placed_on = {}, {}
        for k_, v_ in (("action", "abs_joint"), ("comp", "none")):
            if not hasattr(args, k_):
                setattr(args, k_, v_)
        # legacy keyframe mode = abs_joint + no compensation, played through MotionBricks only
        self.new_kf = args.mode == "keyframe" and not (args.action == "abs_joint" and args.comp == "none")
        if self.new_kf:
            args.keep_moving = False  # stop and wait between replies: never coast into the table while Claude thinks
        super().__init__(args)
        if self.new_kf:
            args.queue_s = -0.8  # look only after the motion has finished and the hand has settled
        # Claude command with image input (stream-json) and the manipulation prompt
        i = self.cmd.index("--system-prompt")
        fw = (WRIST_H / 2) / math.tan(math.radians(WRIST_FOVY) / 2)
        sysp = self.cmd[i + 1] + MANIP_COMMON.format(
            th=TABLE["height"],
            fx=front,
            bx=tx + hx,
            ly=-hy,
            ry=hy,
            w=CAM_W,
            h=CAM_H,
            fov=CAM_FOVY,
            f=F_PX,
            cx=CAM_W // 2,
            cy=CAM_H // 2,
            fw=fw,
            ww=WRIST_W,
            wh=WRIST_H,
        )
        sysp += (
            MANIP_IK
            if args.mode == "ik"
            else MANIP_KF.format(arm_joints=", ".join(n.removesuffix("_joint") for n in ARM_JOINTS["right"]), geom=self._arm_geometry())
        )
        if self.new_kf:
            act = {"delta_eef": ACT_DELTA, "rel_joint": ACT_REL, "abs_joint": ACT_ABS}[args.action]
            sysp = self.cmd[i + 1] + MANIP_COMMON.format(
                th=TABLE["height"],
                fx=front,
                bx=tx + hx,
                ly=-hy,
                ry=hy,
                w=CAM_W,
                h=CAM_H,
                fov=CAM_FOVY,
                f=F_PX,
                cx=CAM_W // 2,
                cy=CAM_H // 2,
                fw=fw,
                ww=WRIST_W,
                wh=WRIST_H,
            )
            sysp += act.format(arm_joints=", ".join(n.removesuffix("_joint") for n in ARM_JOINTS["right"]), geom=self._arm_geometry())
            tip = "raise both hands above table height (z >= 0.8) BEFORE the last step to the table, otherwise they catch on its edge; keep the idle arm low and out of the camera view"
            assert tip in sysp
            sysp = sysp.replace(
                tip,
                "use ONE hand; raise only that hand above table height (z >= 0.8) BEFORE the last step to the table, and never command the idle arm (raising it as well makes the body sway and grasps miss)",
            )
            sysp += KF_SHARED.format(comp=COMP_TEXT[args.comp], maxx=front - 0.20, gz=TABLE["height"] + 0.035)
        if self.two:
            sysp += TWO_TABLES.format(
                objs=", ".join(o["name"] for o in self.objects),
                disks=", ".join(p["name"] for p in self.disks),
                zl=GL.TABLE3["height"],
                low_items=", ".join(o["name"] for o in self.objects + self.disks if GL.top_z(o["xy"]) == GL.TABLE3["height"]),
            )
        if self.new_kf:
            sysp += self.body_prompt()
        base = [a for a in self.cmd[:i] if a not in ("--output-format", "json")]
        self.cmd = base + ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--system-prompt", sysp]
        self.ik = {s: ArmIK(self.rob, s) for s in ("left", "right")}
        for ik_ in self.ik.values():
            ik_.anchor_fn = lambda: self._anchor
            if self.new_kf:
                ik_.smooth = True
                ik_.CORR_GAIN = 0.02  # half the old TCP feedback gain: 12/16 -> 15/16 scripted placements
        self.schedule, self.release_blend, self.hand_plan = [], {}, {}
        self.obj_ids = {o["name"]: self.rob.m.body(o["name"]).id for o in self.objects}
        self.z_rest = {o["name"]: GL.top_z(o["xy"]) + o["half_h"] for o in self.objects}
        self._scratch = mujoco.MjData(self.rob.m)
        self.arm = ArmActions(self, args.action, args.comp) if self.new_kf else None
        self._r_llm = None

    # ---------------- two-table scene ----------------
    def _two_table_scene(self, rng):
        """Three objects and two disks per table in shuffled, jittered slots 18 cm apart."""
        C = {
            "red": [0.9, 0.1, 0.1, 1],
            "green": [0.1, 0.75, 0.2, 1],
            "yellow": [0.95, 0.8, 0.1, 1],
            "purple": [0.6, 0.2, 0.8, 1],
            "orange": [1.0, 0.5, 0.05, 1],
            "white": [0.92, 0.92, 0.92, 1],
            "blue": [0.2, 0.4, 0.95, 1],
            "pink": [1.0, 0.5, 0.7, 1],
        }
        self.objects, self.disks = [], []
        for t, items in (
            (GL.TABLE, ("red_cube", "green_can", "yellow_cube", "blue_disk", "orange_disk")),
            (GL.TABLE2, ("purple_cube", "orange_can", "white_cube", "green_disk", "pink_disk")),
        ):
            for n, left in zip(items, rng.permutation([-0.36, -0.18, 0.0, 0.18, 0.36])):
                col, kind = n.split("_")
                xy = list(GL.table_world(t, 0.12 + rng.uniform(-0.02, 0.02), left + rng.uniform(-0.01, 0.01)))
                (self.disks if kind == "disk" else self.objects).append(
                    {"name": n, "kind": kind, "rgba": C[col], "xy": xy, **({"half_h": 0.035} if kind == "can" else {})}
                )
        t = GL.TABLE3  # low table (drawn last: the layouts of the other two tables stay the same for a given seed)
        for n, left in zip(("blue_cube", "pink_can", "yellow_disk", "purple_disk"), rng.permutation([-0.27, -0.09, 0.09, 0.27])):
            col, kind = n.split("_")
            xy = list(GL.table_world(t, 0.12 + rng.uniform(-0.02, 0.02), left + rng.uniform(-0.01, 0.01)))
            (self.disks if kind == "disk" else self.objects).append(
                {"name": n, "kind": kind, "rgba": C[col], "xy": xy, **({"half_h": 0.035} if kind == "can" else {})}
            )
        self.plate = self.disks[0]["xy"]

    def _clip_to_tables(self, xy):
        """Nearest point at least 0.20 m in front of every table the pelvis is in front of."""
        xy = np.array(xy, float)
        for t in GL.TABLES:
            depth, left = GL.table_local(t, xy)
            front = -0.29 if t.get("low") else -0.20
            if depth > front and abs(left) < GL.table_half(t)[1] + 0.15 and depth < GL.table_half(t)[0]:
                xy = GL.table_world(t, front, left)
        return xy

    # ---------------- robot / model ----------------
    def make_robot(self, args):
        m = build_locomanip_model(self.objects, self.disks if self.two else self.plate)
        rob = GripperG1(m, self.net, record=args.headless, fps=25)
        rob.override_mode = args.mode == "ik" or (self.new_kf and args.comp != "none")
        return rob

    latch_v = 0.10
    _stand_n = 0

    def rob_qpos(self):
        return self.rob.body_qpos()

    def _arm_geometry(self):
        m, d = self.rob.m, mujoco.MjData(self.rob.m)
        d.qpos[2], d.qpos[3] = 0.76, 1.0
        d.qpos[self.rob.jq] = self.rob.q0
        mujoco.mj_forward(m, d)
        out = {}
        for s in ("right", "left"):
            p = lambda b: [round(float(v), 3) for v in d.xpos[m.body(b).id] - d.xpos[self.rob.pelvis]]
            out[s] = {
                "shoulder": p(f"{s}_shoulder_pitch_link"),
                "elbow": p(f"{s}_elbow_link"),
                "wrist": p(f"{s}_wrist_roll_link"),
                "tcp": [round(float(v), 3) for v in d.site_xpos[self.rob.tcp[s]] - d.xpos[self.rob.pelvis]],
            }
        return json.dumps(out)

    # ---------------- observation (+ head image) ----------------
    def augment_obs(self, obs):
        rob = self.rob
        with self.lock, rob.data_lock:
            mujoco.mj_copyData(self._scratch, rob.m, rob.d)
            k = self.k
        sd = self._scratch
        mujoco.mj_forward(rob.m, sd)
        if self._r_llm is None:
            self._r_llm = mujoco.Renderer(rob.m, CAM_H, CAM_W)
        self._r_llm.update_scene(sd, camera="head")
        head = self._r_llm.render().copy()
        if getattr(self, "_r_wrist", None) is None:
            self._r_wrist = mujoco.Renderer(rob.m, WRIST_H, WRIST_W)
        fw = (WRIST_H / 2) / math.tan(math.radians(WRIST_FOVY) / 2)
        self._wrist_imgs, self._wrist_pose = {}, {}
        for side in ("left", "right"):
            cid = rob.m.camera(f"{side}_wrist_cam").id
            self._r_wrist.update_scene(sd, camera=cid)
            img = self._r_wrist.render().copy()
            Rw, pw = sd.cam_xmat[cid].reshape(3, 3), sd.cam_xpos[cid]
            v = sd.site_xpos[rob.tcp[side]] - pw  # project the TCP into the wrist image
            xc, yc, zc = Rw.T @ v
            if zc < -1e-3:
                u, vv = int(WRIST_W / 2 + fw * xc / -zc), int(WRIST_H / 2 - fw * yc / -zc)
                for du in range(-14, 15):
                    for a_, b_ in ((u + du, vv), (u, vv + du)):
                        if 0 <= a_ < WRIST_W and 0 <= b_ < WRIST_H and abs(du) > 3:
                            img[b_, a_] = (255, 0, 255)
            self._wrist_imgs[side] = img
            self._wrist_pose[side] = {
                "pos": [round(float(x), 3) for x in pw],
                "right": [round(float(x), 3) for x in Rw[:, 0]],
                "down": [round(float(x), 3) for x in -Rw[:, 1]],
                "forward": [round(float(x), 3) for x in -Rw[:, 2]],
            }
        self._img = head
        cam = rob.m.camera("head").id
        Rc = sd.cam_xmat[cam].reshape(3, 3)
        yaw = quat_to_rpy(sd.qpos[3:7])[2]
        c, s = math.cos(yaw), math.sin(yaw)
        hands = {}
        for side in ("left", "right"):
            tcp = sd.site_xpos[rob.tcp[side]]
            rel = tcp[:2] - sd.qpos[:2]
            touch = [False, False]
            for con in sd.contact[: sd.ncon]:
                for j, kk in enumerate("ab"):
                    g = rob.m.geom(f"{side}_finger_{kk}_pad").id
                    if g in (con.geom1, con.geom2):
                        touch[j] = True
            hands[side] = {
                "tcp_world": [round(float(v), 3) for v in tcp],
                "tcp_robot_frame": [round(c * rel[0] + s * rel[1], 3), round(-s * rel[0] + c * rel[1], 3), round(float(tcp[2]), 3)],
                "grip_width": round(float(sum(sd.qpos[rob.fingq[side]])), 3),
                "finger_touch": all(touch),
                "holding": bool(all(touch) and float(sum(sd.qpos[rob.fingq[side]])) > 0.012 and rob.grip_cmd[side] < 0.03),
                "arm_joints": {n.removesuffix("_joint"): round(float(sd.qpos[rob.jq[rob.names.index(n)]]), 2) for n in ARM_JOINTS[side]},
            }
            if self.args.mode == "ik":
                hands[side]["hand_target_active"] = self.ik[side].active
                if self.ik[side].active:
                    hands[side]["target"] = [round(float(x), 3) for x in self.ik[side].goal]
                    hands[side]["target_ik_error_cm"] = round(getattr(self.ik[side], "target_err_cm", 0.0), 1)
                    hands[side]["tcp_error_cm"] = round(100 * self.ik[side].error(), 1)
        if self.arm is not None:
            with self.lock:
                self.arm.on_observation(sd.qpos)
            for side in ("left", "right"):
                h, ik = hands[side], self.ik[side]
                if ik.active:
                    if getattr(ik, "Qp", None) is not None:
                        h["unreachable_by_cm"] = round(ik.target_err_cm, 1) if ik.target_err_cm > 1.5 else 0
                    h["tcp_error_cm"] = round(100 * float(np.linalg.norm(sd.site_xpos[rob.tcp[side]] - ik.goal)), 1)
                if self.args.action != "delta_eef":
                    jp, _ = self.arm.jacobian(sd.qpos, side)
                    h["jacobian_cm_per_0.1rad"] = {n: [round(10 * float(v), 1) for v in jp[:, i]] for i, n in enumerate(self.arm.short[side])}
                    h["approach_dir"] = [round(float(v), 2) for v in sd.site_xmat[rob.tcp[side]].reshape(3, 3)[:, 0]]
            parts = set()
            for con in sd.contact[: sd.ncon]:
                g = [rob.m.geom(x).name for x in (con.geom1, con.geom2)]
                b = [rob.m.body(rob.m.geom_bodyid[x]).name for x in (con.geom1, con.geom2)]
                for i_ in (0, 1):  # table top or a table leg (unnamed world geom) against a robot part
                    if b[i_] == "world" and g[i_] not in ("floor", *(p["name"] for p in self.disks)) and b[1 - i_] not in self.obj_ids:
                        parts.add(b[1 - i_].removesuffix("_link"))
            obs["table_contact"] = sorted(parts)
        obs["hands"] = hands
        obs["wrist_cams"] = self._wrist_pose
        obs["your_notes"] = getattr(self, "notes", "")
        obs["camera"] = {
            "pos": [round(float(v), 3) for v in sd.cam_xpos[cam]],
            "right": [round(float(v), 3) for v in Rc[:, 0]],
            "down": [round(float(v), 3) for v in -Rc[:, 1]],
            "forward": [round(float(v), 3) for v in -Rc[:, 2]],
        }
        full = obs.pop("robot", None) or {}
        obs["robot"] = {
            **({k_: full[k_] for k_ in ("pelvis_rpy", "body_part_heights", "motion_now", "joints") if k_ in full} if self.new_kf else {}),
            "down": self.down,
            "pelvis": [round(float(v), 3) for v in sd.qpos[:3]],
            "yaw": round(yaw, 3),
            "vel_xy": [round(float(v), 2) for v in sd.qvel[:2]],
        }
        if self.new_kf:
            self._obs_k = k
            obs["robot"]["interface"] = self._iface
            if self._blocked:
                obs["robot"]["blocked_by"], self._blocked = self._blocked, None
        if self.two and self._iface == "hands":
            obs["robot"]["commanded_pelvis"] = [round(float(v), 3) for v in (*self._cmd_pel[0], self._cmd_z)]
            obs["robot"]["squatting"] = self._cmd_z < 0.68
        return obs

    def spawn_claude(self, obs):
        from PIL import Image

        def png(a):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}

        content = [
            {"type": "text", "text": "Image 1: HEAD camera."},
            png(self._img),
            {"type": "text", "text": "Image 2: LEFT wrist camera (magenta crosshair = left TCP)."},
            png(self._wrist_imgs["left"]),
            {"type": "text", "text": "Image 3: RIGHT wrist camera (magenta crosshair = right TCP)."},
            png(self._wrist_imgs["right"]),
            {"type": "text", "text": f"State: {json.dumps(obs, separators=(',', ':'))}"},
        ]
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE, text=True, env=self.claude_env)
        return p, json.dumps(msg) + "\n"

    def parse_result(self, out):
        res = out.get("result", "")
        self._incomplete, self._blocked, self.say_tag, nxt = False, None, "", None
        import re as _re

        m = _re.search(r"\{.*\}", res, _re.S)
        if m:
            try:
                rep = json.loads(m.group(0))
                n, nxt = rep.get("notes"), rep.get("next")
                self.say_tag = f", {rep['interface']}" if rep.get("interface") in ("hands", "body") else ""
                if isinstance(n, str):
                    self.notes = n[:400]
                    self.log.append({"t": round(self.k * DT, 2), "event": "notes", "notes": self.notes})
            except (ValueError, AttributeError):
                pass
        self._next = nxt
        return res

    _cmd_pel, _cmd_z, _sq_from = (np.zeros(2), 0.0), 0.76, None  # _sq_from: stance the robot squatted down from

    def _anchor_stance(self, k):
        """The robot stands (possibly a few cm off the plan): accept this stance as the reference, so the position loop does
        not keep pushing a standing robot - that push plus an arm motion is what made it stumble backwards."""
        n = self.queued_end()
        ref, act = self.chain.q[min(k, len(self.chain.q) - 1)], self.robot_qpos
        if np.linalg.norm(self.chain.q[n][:2] - ref[:2]) > 0.03 or np.linalg.norm(act[:2] - ref[:2]) > 0.20:
            return  # a walk is queued, or far off: leave the plan alone
        yaw = quat_to_rpy(act[3:7])[2] if self._cmd_z > 0.68 else self._cmd_pel[1]  # squatting: do not accept the twist of a reaching arm
        dxy, quat = act[:2] - ref[:2], rpy_to_quat(0, quat_to_rpy(ref[3:7])[1], yaw)  # (squatting: the pelvis stays pitched)
        # stopped with the weight on the heels: ask for a pelvis position that brings it over the feet, else it tips backwards
        m, D, h = self.rob.m, self.rob.d, np.array([math.cos(yaw), math.sin(yaw)])
        feet = np.mean([D.xpos[m.body(f"{s}_ankle_roll_link").id][:2] for s in ("left", "right")], 0)
        ahead = float((D.subtree_com[m.body("pelvis").id][:2] - feet) @ h)
        dxy = dxy + h * float(np.clip(COM_AHEAD - ahead, 0.0, 0.08))
        for i in range(max(0, k - 8), len(self.chain.q)):
            q = self.chain.q[i] = self.chain.q[i].copy()
            q[:2] += dxy
            q[3:7] = quat
        self._anc_off = np.zeros(3)

    def _append(self, kfd, my_id, blend_now=False, anchor=None):
        """Resolve the arm action to a TCP/joint goal before the keyframe is queued."""
        if self.arm is not None:
            r = self._route_kf(kfd, my_id, blend_now, anchor)
            if r is not None:
                return r
        if self.arm is not None:
            with self.lock:
                k0 = (self.k + 15) if (blend_now and self.queued_end() > self.k + 15) else max(self.queued_end(), self.k)
                k0 = min(k0, len(self.chain.q) - 1)
                if kfd.get("frame") == "robot":
                    q, _ = self._from_robot_frame(kfd, self.chain.q[k0] if anchor is None else anchor)
                else:
                    q, _ = self._to_ref_frame(kfd, self.stand, self.stand)  # world == reference frame (position loop)
                # does this keyframe move the body? (compared with the last commanded AND the reference stance)
                yaw_t = quat_to_rpy(q[3:7])[2]
                near = lambda xy, yw: np.linalg.norm(q[:2] - xy) < 0.05 and abs((yaw_t - yw + math.pi) % (2 * math.pi) - math.pi) < 0.1
                qe = self.chain.q[self.queued_end()]
                still = near(*self._cmd_pel) or (self._sq_from is not None and near(*self._sq_from)) or near(qe[:2], quat_to_rpy(qe[3:7])[2])
                here = still
                still = still and abs(q[2] - self._cmd_z) < 0.03 and max(map(abs, kfd.get("rp", [0, 0]))) < 0.05
                low = q[2] < 0.68
                body_only = self.new_kf and not still and (low or self._cmd_z < 0.68) and not self.down
            if body_only:  # squat / stand up, before or after a walk
                pel = (q[:2].copy(), yaw_t)
                if self._cmd_z < 0.68 and (not here or not low) and not self._squat(None, my_id):
                    return False
                if not here and not self._append({**kfd, "frame": "world", "pos": [*pel[0], 0.76], "yaw": pel[1]}, my_id):
                    return False
                if low:
                    return self._squat(float(q[2]), my_id)
                if kfd.get("grip"):
                    self.schedule.append((self.k + 1, self.k + 2, {"grip": kfd["grip"]}))
                return True
            with self.lock:
                kfd["_arm"] = self.arm.resolve(kfd, q, still)
                self._cmd_pel, self._cmd_z = (q[:2].copy(), yaw_t), float(q[2])
                if still and not self.down and my_id == self.instr_id and not (blend_now and self.queued_end() > self.k + 2):
                    # arm-only keyframe: keep the body reference constant instead of generating a new "standing" motion
                    k0 = max(self.queued_end(), self.k)
                    hold = self.chain.q[min(k0, len(self.chain.q) - 1)].copy()
                    self.chain.q = self.chain.q[: k0 + 1] + [hold.copy() for _ in range(int(round(kfd["dt"] / DT)))]
                    self.planned_end = len(self.chain.q) - 1
                    self.on_segment(kfd, k0 + 1, self.planned_end)
                    entry = {**kfd, "until_t": round(self.planned_end * DT, 2)}
                    self.queued_kf.append(entry)
                    self.instr_kfs.append(entry)
                    self._last_anchor = self.chain.q[k0].copy() if anchor is None else anchor
                    return True
            if not still and not self.down:
                return self._append_walk(kfd, q, my_id, blend_now, anchor)
        return super()._append(kfd, my_id, blend_now=blend_now, anchor=anchor)

    # ---- closed-loop walking: turn, check the heading, walk in small steps, check the position, correct - every stage is planned
    # from the robot's REAL pose. (Planned in one go, a walk that starts while the heading still lags runs off sideways.)
    realtime = True  # False in benchmarks, which step the simulation themselves
    _segs, _walk_on, _walk_goal = None, False, None

    def walking(self):
        return self.new_kf and not self.down and self._iface == "hands" and (self._walk_on or self._stand_n < 10)

    @staticmethod
    def _wrap(x):
        return (x + math.pi) % (2 * math.pi) - math.pi

    def _pose(self):
        q = self.robot_qpos
        return q[:2].copy(), quat_to_rpy(q[3:7])[2]

    def _route(self, a, ya, b, yb):
        """Stages from pose (a, ya) to (b, yb): ("turn", yaw) on the spot, ("leg", xy, yaw or None) straight in small steps."""
        out, dyaw = [], self._wrap(yb - ya)
        cur = np.array(a, float)
        if abs(dyaw) > 0.5:  # room to turn: step back from a table edge first
            for t in GL.TABLES:
                depth, left = GL.table_local(t, cur)
                if -0.45 < depth < 0.1 and abs(left) < GL.table_half(t)[1] + 0.25 and abs(self._wrap(ya - t["yaw"])) < 0.8:
                    cur = GL.table_world(t, -0.50, left)
                    out.append(("leg", cur, None))
        L = float(np.linalg.norm(b - cur))
        head = math.atan2(*(b - cur)[::-1])
        off0, off1 = abs(self._wrap(head - ya)), abs(self._wrap(head - yb))
        if abs(dyaw) < 0.25 and (L < 0.8 or off1 < 0.8):
            out.append(("leg", b, yb))
        elif min(off0, off1) > 0.9 and L > 0.6:  # neither heading suits the direction of travel: walk facing it
            out += [("turn", head), ("leg", b, None), ("turn", yb)]
        elif off1 <= off0 or L < 0.1:
            out += [("turn", yb), ("leg", b, yb)]
        else:
            out += [("leg", b, None), ("turn", yb)]
        return out

    def _rebase(self):
        """The reference continues from the robot's real pose. Returns it."""
        with self.lock:
            xy, yaw = self._pose()
            k = self.k
            dxy = xy - self.chain.q[min(k, len(self.chain.q) - 1)][:2]
            for i in range(max(0, k - 8), len(self.chain.q)):
                q = self.chain.q[i] = self.chain.q[i].copy()
                q[:2] += dxy
                q[3:7] = rpy_to_quat(0, 0, yaw)
            self._anc_off = np.zeros(3)
        return xy, yaw

    def _advance_until(self, cond, timeout, my_id):
        """Wait (or, in benchmarks, simulate) until cond(); False if interrupted."""
        t0 = self.k
        while not cond() and self.k - t0 < timeout / DT:
            if my_id != self.instr_id or self.down or self.stop_ev.is_set():
                return False
            if self.realtime:
                time.sleep(0.02)
            else:
                self.control_step()
        return my_id == self.instr_id and not self.down

    def _stage(self, poses, j, my_id):
        """Queue [(xy, yaw, seconds)] and wait until executed and the body is at rest."""
        for i, (p, y, dt) in enumerate(poses):
            v = (np.asarray(poses[i + 1][0]) - p) / poses[i + 1][2] if i + 1 < len(poses) else (0.0, 0.0)
            if not super()._append(
                {
                    "dt": dt,
                    "pos": [float(p[0]), float(p[1]), self._cmd_z],
                    "yaw": float(y),
                    "rp": [0.0, 0.0],
                    "v": [float(v[0]), float(v[1])],
                    "j": {**j, **self._split(p, y, v, dt)},
                    "frame": "world",
                },
                my_id,
            ):
                return False
        n = [0]

        def rest():
            n[0] = n[0] + 1 if float(np.linalg.norm(self._v_slow)) < REST_V else 0
            return n[0] >= 4

        lost = lambda: float(np.linalg.norm(self.robot_qpos[:2] - self.chain.q[min(self.k, len(self.chain.q) - 1)][:2])) > 0.5
        if not self._advance_until(lambda: self.k >= self.queued_end() or lost(), 30, my_id):
            return False
        if lost():  # stumbled or blocked, away from the plan: stop here; the caller plans again from the real pose
            self.log.append({"t": round(self.k * DT, 2), "event": "walk_lost"})
            xy, yaw = self._rebase()
            if not super()._append(
                {"dt": 1.07, "pos": [*map(float, xy + 0.3 * self.vel), self._cmd_z], "yaw": yaw, "rp": [0.0, 0.0], "v": [0.0, 0.0], "j": j, "frame": "world"},
                my_id,
                blend_now=True,
            ):
                return False
            if not self._advance_until(lambda: self.k >= self.queued_end(), 5, my_id):
                return False
        return self._advance_until(rest, REST_T, my_id)

    def _split(self, p, yaw, v, dt):
        """Leg joints of a mid-stride keyframe: left foot half a step ahead, right foot half a step behind. One segment is then a
        full left-right stride; with the feet together at every keyframe the robot limps (the same foot always leads)."""
        f = float((GL.rot2(-yaw) @ np.asarray(v, float))[0])
        if abs(f) < 0.1:
            return {}
        a = float(np.clip(STRIDE_POSE * abs(f) * dt / 4 / 0.68, 0.0, 0.3))  # foot offset = quarter stride, leg ~0.68 m
        q0 = {n: float(self.rob.q0[i]) for n, i in self.J.items()}
        return {
            "left_hip_pitch": q0["left_hip_pitch"] - a,
            "left_ankle_pitch": q0["left_ankle_pitch"] + a,
            "right_hip_pitch": q0["right_hip_pitch"] + a,
            "right_ankle_pitch": q0["right_ankle_pitch"] - a,
        }

    def _turn_to(self, yaw, j, my_id):
        for i in range(5):
            xy, y = self._rebase()
            d = self._wrap(yaw - y)
            if abs(d) < (0.15 if i == 0 else 0.3):  # the last ~0.2 rad are not executed on the spot; the next leg takes them out
                break
            d = float(np.clip(d + math.copysign(0.15, d), -1.7, 1.7))
            if not self._stage([(xy, y + d, 1.07 if abs(d) < 0.5 else (1.6 if abs(d) < 1.0 else 2.13))], j, my_id):
                return False
        return True

    def _leg_to(self, p, yaw, j, my_id, tol=None):
        tol, gain, prev = STANCE_TOL if tol is None else tol, [1.0, 1.0], (0.0, 0.0)
        for i in range(1 + FIXES):
            xy, y = self._rebase()
            e = np.asarray(p, float) - xy
            L = float(np.linalg.norm(e))
            dy = 0.0 if yaw is None else self._wrap(yaw - y)
            if L < tol * (1.0 if i < 3 else 1.6) and (abs(dy) < 0.25 or i > 1):
                break
            if i and yaw is not None and abs(dy) > 0.35:
                if not self._turn_to(yaw, j, my_id):
                    return False
                continue
            # the tracker stops short: plan that much longer
            f, l = GL.rot2(-y) @ e
            # (how much varies: over-plan less after an overshoot, more after falling short again)
            for ax, v in enumerate((f, l)):
                if i and abs(v) > 0.02:
                    gain[ax] = gain[ax] * 0.3 if v * prev[ax] < 0 else min(1.6, gain[ax] * 1.25)
            prev = (f, l)
            # continuous forward walks hardly fall short; backward ones and short corrective steps do
            ext = (BACK_EXT0 + BACK_EXT1 * abs(f) if f < -0.35 else FIX_EXT + 0.12 * abs(f)) if f < 0 else (0.10 if f < 0.35 else 0.06)
            f += gain[0] * math.copysign(min(ext, 2.0 * abs(f)), f)
            l += gain[1] * math.copysign(min(0.08 + 0.10 * abs(l), 1.2 * abs(l)), l)
            to = xy + GL.rot2(y) @ np.array([f, l])
            n = max(1, math.ceil(math.hypot(f, l) / WALK_V / SEG_S - 0.15))
            if not self._stage([(xy + (to - xy) * m / n, y + YAW_G * dy * m / n, SEG_S) for m in range(1, n + 1)], j, my_id):
                return False
        return True

    def _append_walk(self, kfd, q, my_id, blend_now, anchor):
        """Blocks the calling (Claude / skill) thread until the robot stands at the new stance."""
        goal, yaw_g = np.array(self.fb_clip(q[:2]), float), quat_to_rpy(q[3:7])[2]  # a stance inside a table is never reached
        self._cmd_pel = (goal.copy(), yaw_g)
        with self.lock:
            if my_id != self.instr_id:
                return False
            entry = {**kfd, "until_t": round((self.k * DT) + 5, 2)}
            n_q = len(self.queued_kf)
            self._segs, self._walk_on, self._walk_goal = [], True, (goal, yaw_g)
            kfd["_walk"] = True
            a, ya = self._pose()
            if kfd.get("_arm") is not None and (np.linalg.norm(goal - a) > 0.35 or abs(self._wrap(yaw_g - ya)) > 0.5 or kfd.get("carry")):
                self._carry_pose(
                    kfd["_arm"], goal, yaw_g, force=bool(kfd.get("carry")), sides=kfd["carry"] if isinstance(kfd.get("carry"), (list, tuple)) else ()
                )
            k = self.k + 1
            for s, ik in self.ik.items():  # an arm that is done hangs down again once the robot has left the table
                if (
                    s not in self.arm.working
                    and self.arm.used[s]
                    and ik.active
                    and self.rob.grip_cmd[s] > 0.03
                    and kfd.get("_arm", {}).get(s, {"hold": 1}).get("hold")
                ):
                    self.arm.used[s] = False
                    kfd.get("_arm", {}).pop(s, None)
                    self.schedule.append((k + 70, k + 71, {"_arm": {s: "release"}}))
            self.schedule.append((k, k + 100, kfd))  # arm / gripper commands start with the walk; exact hand goal at its end
            self._stand_n = 0
        try:
            n_i = len(self.instr_kfs)
            ok = self._advance_until(lambda: not self.schedule or min(e[0] for e in self.schedule) > k, 3, my_id)
            with self.lock:
                for hp in self.hand_plan.values():
                    hp["k_settle"] = 10**9
            j = kfd.get("j", {})
            a, ya = self._pose()
            for st in self._route(a, ya, goal, yaw_g) if ok else []:
                ok = self._turn_to(st[1], j, my_id) if st[0] == "turn" else self._leg_to(st[1], st[2], j, my_id, None if st[1] is goal else 0.12)
                if not ok:
                    break
            if ok and float(np.linalg.norm(self._pose()[0] - goal)) > 1.6 * STANCE_TOL:
                ok = self._leg_to(goal, yaw_g, j, my_id)
            with self.lock:
                if my_id == self.instr_id:
                    del self.queued_kf[n_q:], self.instr_kfs[n_i:]
                    entry["until_t"] = round(self.k * DT, 2)
                    self.queued_kf.append(entry)
                    self.instr_kfs.append(entry)
        finally:
            with self.lock:
                self._segs, self._walk_on, self._walk_goal = None, False, None
                for hp in self.hand_plan.values():
                    hp["k_settle"] = min(hp["k_settle"], self.k)
        if ok:  # standing: the arm motors are handed over before the next keyframe (typically a reach) starts
            ok = self._advance_until(lambda: self._stand_n >= 10, STANCE_WAIT * DT + 1, my_id)
        self._last_anchor = self.chain.q[min(self.k, len(self.chain.q) - 1)].copy()
        return ok

    def restance(self, my_id):
        """The body drifted from its commanded stance: walk back to it. Blocks."""
        if self._cmd_z < 0.68:  # squatting: stand up, step, squat again
            z = self._cmd_z
            return self._squat(None, my_id) and self.restance(my_id) and self._squat(z, my_id)
        return self._append_walk(
            {
                "dt": 1.0,
                "pos": [*self._cmd_pel[0], self._cmd_z],
                "yaw": self._cmd_pel[1],
                "rp": [0, 0],
                "v": [0, 0],
                "j": {},
                "frame": "world",
                "_arm": self._hold_arm(),
            },
            np.r_[self._cmd_pel[0], self._cmd_z, rpy_to_quat(0, 0, self._cmd_pel[1])],
            my_id,
            False,
            None,
        )

    def _carry_pose(self, arm, xy, yaw, force=False, sides=()):
        """Working hand close to the body for a walk that ends at (xy, yaw), instead of stretched out over the table."""
        for s in dict.fromkeys((*(self.arm.working or (() if sides else ("right",))), *sides)):
            g = arm.get(s)
            if g == "release" or (g is None and not force) or (g is not None and not g.get("hold")):
                continue
            f, l, z, a = CARRY_POSE
            p = np.array([*(np.asarray(xy) + GL.rot2(yaw) @ np.array([f, -l if s == "right" else l])), z])
            fw, lat = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            x = math.cos(a) * fw + np.array([0, 0, -math.sin(a)])
            g = {**(g or self.arm.state[s]), "p": p, "R": np.column_stack([x, lat, np.cross(x, lat)]), "xy": np.array(xy, float), "yaw": yaw, "hold": False}
            arm[s] = g
            self.arm.used[s] = True
            self.arm.state[s] = {k: v for k, v in g.items() if k != "hold"}

    # ---------------- squatting ----------------
    def _squat_pose(self, z, pitch, waist=0.0):
        """Leg joints and pelvis offset (forward, from the standing pose) for pelvis height z and pitch with the feet flat where
        they are and the centre of mass over them. Returns ({joint: angle}, pelvis ahead of the ankles)."""
        m, sd, rob = self.rob.m, self._scratch, self.rob
        legs = [[rob.jq[self.J[f"{s}_{n}"]] for s in ("left", "right")] for n in ("hip_pitch", "knee", "ankle_pitch")]
        foot, pel = m.body("left_ankle_roll_link").id, m.body("pelvis").id

        def out(u):
            sd.qpos[:] = rob.d.qpos
            sd.qpos[:7] = [u[3], 0, u[4], *rpy_to_quat(0, u[5], 0)]
            sd.qpos[rob.jq] = rob.q0
            for a, v in zip(legs, u[:3]):
                sd.qpos[a] = v
            sd.qpos[rob.jq[self.J["waist_pitch"]]] = u[6]
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            return np.array([sd.xpos[foot][0], sd.xpos[foot][2], quat_to_rpy(sd.xquat[foot])[1], sd.subtree_com[pel][0] - sd.xpos[foot][0]])

        u0 = np.array([*[float(rob.q0[self.J[f"left_{n}"]]) for n in ("hip_pitch", "knee", "ankle_pitch")], 0.0, 0.76, 0.0, 0.0])
        goal = out(u0)
        ankle = goal[0]
        if z > 0.74:
            return {n: float(self.rob.q0[self.J[n]]) for n in SQUAT_J}, -float(ankle)
        goal[3] = SQUAT_COM
        u = u0.copy()
        for f in np.linspace(0.1, 1.0, 10):  # continuation from standing
            u[4:] = u0[4:] + f * (np.array([z, pitch, waist]) - u0[4:])
            for _ in range(4):
                e = goal - out(u)
                J = np.column_stack([(out(u + 1e-4 * np.eye(7)[i]) - out(u)) / 1e-4 for i in range(4)])
                u[:4] += np.clip(np.linalg.solve(J, e), -0.3, 0.3)
        j = {f"{s}_{n}": float(v) for n, v in zip(("hip_pitch", "knee", "ankle_pitch"), u[:3]) for s in ("left", "right")}
        return {**j, "waist_pitch": waist}, float(u[3] - ankle)

    def _squat(self, z, my_id):
        """Squat down to pelvis height z (None: stand up) where the robot stands: feet planted, reference computed directly.
        A hand in use moves along to a pose above the low table (up: to the carry pose). Blocks until the body is at rest."""
        down = z is not None
        z = float(np.clip(z, SQUAT_Z, 0.68)) if down else 0.76
        depth = (0.76 - z) / (0.76 - SQUAT_Z)
        T = max(1.2, SQUAT_T * (depth if down else (0.76 - self._cmd_z) / (0.76 - SQUAT_Z)))
        with self.lock:
            if my_id != self.instr_id or self.down:
                return False
            if down and self._cmd_z > 0.68:
                self._sq_from = self._cmd_pel
            rob, D, m = self.rob, self.rob.d, self.rob.m
            j, ahead = self._squat_pose(z, SQUAT_PITCH * depth)
            yaw = quat_to_rpy(D.qpos[3:7])[2]
            if abs(self._wrap(yaw - self._cmd_pel[1])) < 0.35:  # the feet stand as the walk left them; the body turns to the told heading
                yaw = self._wrap(self._cmd_pel[1])
            feet = np.mean([D.xpos[m.body(f"{s}_ankle_roll_link").id][:2] for s in ("left", "right")], 0)
            k = min(self.k, len(self.chain.q) - 1)
            a = self.chain.q[k].copy()
            a[:2] = D.qpos[:2] if self._stand_n < 10 else a[:2]
            b, pa, pb = a.copy(), quat_to_rpy(a[3:7])[1], SQUAT_PITCH * depth
            b[:2], b[2] = feet + ahead * np.array([math.cos(yaw), math.sin(yaw)]), z
            for n, v in j.items():
                b[7 + self.J[n]] = v
            N, c = int(T / DT), self.chain.q[: k + 1]
            for i in range(1, N + 1):
                s = i / N
                s = 10 * s**3 - 15 * s**4 + 6 * s**5
                x = a + s * (b - a)
                x[3:7] = rpy_to_quat(0, pa + s * (pb - pa), yaw)
                c.append(x)
            self.chain.q, self.planned_end = c, len(c) - 1
            self.epoch += 1
            self._walk_on, self._stand_n = True, 0
            self._cmd_pel, self._cmd_z = ((b[:2].copy(), yaw) if down else self._sq_from or (b[:2].copy(), yaw)), z
            rob.z_fall = 0.30
            self.yaw_fb = SQ_FB if down else 1.0
            for s in self.arm.working or ("right",):
                ik = self.ik[s]
                if not self.arm.used[s]:
                    continue
                f, l, h, tilt = SQUAT_HAND if down else CARRY_POSE
                l = -l if s == "right" else l
                p = np.array([*(b[:2] + GL.rot2(yaw) @ np.array([f, l])), GL.TABLE3["height"] + h + 0.8 * (z - SQUAT_Z) if down else h])
                fw, lat = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
                x = math.cos(tilt) * fw + np.array([0, 0, -math.sin(tilt)])
                R = np.column_stack([x, lat, np.cross(x, lat)])
                body = D.qpos.copy()  # expected body pose at the end
                body[:2], body[2], body[3:7] = b[:2], z + 0.08 * depth, rpy_to_quat(0, pb, yaw)
                body[rob.jq] = b[7:]
                if not ik.active:
                    ik._activate()
                q = ik._best(p, R, [ik.q_cmd, ik.q_rest], body=body)
                ik.set_joint_target(q[:7], 0.9 * T, goal_p=p, integral=False)
                self.arm.state[s] = {"q": q[:7], "p": p, "R": R, "xy": b[:2].copy(), "yaw": yaw}
                self.hand_plan[s] = {"world": p, "approach": None, "R": R, "k_settle": 10**9, "fixes": 99, "last_fix": self.k}
                ik.body_rel, ik.R_fn, ik.body_approach = np.array([f, l, p[2]]), (lambda _y, _a: R), None
        still = [0]

        def rest():
            still[0] = still[0] + 1 if float(np.linalg.norm(self._v_slow)) < 0.05 else 0
            return still[0] >= 10

        try:
            ok = self._advance_until(lambda: self.k >= self.planned_end, T + 3, my_id) and self._advance_until(rest, 2.0, my_id)
        finally:
            with self.lock:
                self._walk_on = False
                for hp in self.hand_plan.values():
                    hp["k_settle"] = min(hp["k_settle"], self.k)
                if not down:
                    self._sq_from, self.rob.z_fall = None, 0.45
        self.log.append({"t": round(self.k * DT, 2), "event": "squat" if down else "stand_up", "ok": ok, "pelvis_z": round(float(self.rob.d.qpos[2]), 3)})
        return ok and self._advance_until(lambda: self._stand_n >= 10, 3, my_id)

    def _hold_arm(self):
        """Arm command for corrective steps: working hand raised in front of the chest (walking with a contorted arm made the
        robot run away), both hands otherwise fixed relative to the body."""
        with self.lock:
            self.arm.on_observation(self.rob.d.qpos)
            (gx, gy), yaw = self._cmd_pel
            q = np.r_[gx, gy, self._cmd_z, rpy_to_quat(0, 0, yaw), self.robot_qpos[7:]]
            out = self.arm.resolve({"j": {}}, q, False)
            self._carry_pose(out, (gx, gy), yaw)
        return out

    def _to_ref_frame(self, kfd, rq, refq):
        # the position loop keeps the reference frame equal to the world: do not re-anchor on the momentary tracking error
        if not self.new_kf:
            return super()._to_ref_frame(kfd, rq, refq)
        q, v = super()._to_ref_frame(kfd, self.stand, self.stand)
        return (self._keep_off_tables(q) if self._iface == "body" else q), v

    def _from_robot_frame(self, kfd, anchor):
        q, v = super()._from_robot_frame(kfd, anchor)
        return (self._keep_off_tables(q) if self._iface == "body" else q), v

    # ---------------- keyframe extras: gripper + hand targets ----------------
    def on_segment(self, kfd, k_start, k_end):
        if self._segs is not None:
            self._segs.append((k_start, k_end))
            return
        if kfd.get("grip") or kfd.get("hands") or kfd.get("_arm") or kfd.get("_hold"):
            self.schedule.append((k_start, k_end, kfd))

    def pre_step(self, k):
        rob = self.rob
        due = sorted((e for e in self.schedule if e[0] <= k), key=lambda e: e[0])
        # smart close: a "close" waits (<= 2.5 s, e.g. for a corrective step) until that hand's IK target is reached within 1.2 cm
        held = []
        for e in due:
            g = e[2].get("grip") or {}
            wait = [
                s_
                for s_, v in g.items()
                if s_ in self.ik
                and (v == "close" or (not isinstance(v, str) and float(v) < 0.03))
                and self.ik[s_].active
                and self.ik[s_].error() > 0.012
                and k - e[0] < int(2.5 / DT)
            ]
            if wait or any(h[0] < e[0] for h in held):  # later grip/hand actions wait behind a held close
                held.append(e)
        due = [e for e in due if e not in held]
        self.schedule = [e for e in self.schedule if e[0] > k] + held
        for k_start, k_end, kfd in due:
            for side, v in (kfd.get("grip") or {}).items():
                if side in ("left", "right"):
                    w = 0.0 if v == "close" else (2 * MAX_HALF_OPEN if v == "open" else float(v))
                    rob.set_grip(side, w)
                    if w < 0.03:  # log the grasp geometry at every close (diagnostics; privileged)
                        tcp = rob.d.site_xpos[rob.tcp[side]]
                        cube = min((rob.d.xpos[b] for b in self.obj_ids.values()), key=lambda x: np.linalg.norm(x - tcp))
                        self.log.append(
                            {
                                "t": round(k * DT, 2),
                                "event": "close",
                                "side": side,
                                "tcp": [round(float(x), 3) for x in tcp],
                                "ik_goal": [round(float(x), 3) for x in getattr(self.ik[side], "goal", [0, 0, 0])],
                                "cube": [round(float(x), 3) for x in cube],
                                "tcp_to_cube_cm": round(100 * float(np.linalg.norm(tcp - cube)), 1),
                            }
                        )
            for side, q in (kfd.get("_hold") or {}).items():  # free full-body motion with an object in this hand
                self.ik[side].set_joint_target(np.array(q), 0.95 * (k_end - k_start) * DT, integral=False)
            if kfd.get("_arm"):
                q_s, q_e = self.chain.q[min(k_start, len(self.chain.q) - 1)], self.chain.q[min(k_end, len(self.chain.q) - 1)]
                self.arm._choose_primary(kfd["_arm"])
                for side, g in kfd["_arm"].items():
                    self.arm.execute(side, g, bool(kfd.get("_walk") or np.linalg.norm(q_e[:2] - q_s[:2]) > 0.05), k_start, k_end)
            if self.args.mode == "ik":
                for side, spec in (kfd.get("hands") or {}).items():
                    if side not in ("left", "right"):
                        continue
                    if spec == "release" or (isinstance(spec, dict) and spec.get("release")):
                        if self.ik[side].active:
                            self.ik[side].release()
                            self.release_blend[side] = [self.ik[side].q_cmd.copy(), 0]
                        continue
                    try:
                        p = np.array(spec["pos"], float)[:3]
                    except (KeyError, TypeError, ValueError):
                        continue
                    yaw = quat_to_rpy(rob.d.qpos[3:7])[2]
                    if kfd.get("frame") == "robot":
                        c, s = math.cos(yaw), math.sin(yaw)
                        p[:2] = rob.d.qpos[:2] + np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])
                    approach = spec.get("approach", "forward_down")
                    # does the body move during this segment? (planned pelvis displacement)
                    q_s, q_e = self.chain.q[min(k_start, len(self.chain.q) - 1)], self.chain.q[min(k_end, len(self.chain.q) - 1)]
                    moving = np.linalg.norm(q_e[:2] - q_s[:2]) > 0.05
                    if moving:
                        # anchor the hand to the body for the walk: target relative to where the planned pelvis ENDS
                        self.ik[side].track_body(self._world_to_body(p, k_end), approach, hand_frame)
                        self.hand_plan[side] = {"world": p, "approach": approach, "k_settle": k_end, "fixes": 0, "last_fix": -(10**9)}
                    else:
                        self.ik[side].set_target(p, hand_frame(yaw, approach), (k_end - k_start) * DT)
                        # static body: corrective steps may start as soon as the robot stands still
                        self.hand_plan[side] = {"world": p, "approach": approach, "k_settle": k - 40, "fixes": 0, "last_fix": -(10**9)}
                    self.release_blend.pop(side, None)
        if self.new_kf and rob.override_mode:  # arm motors are taken from the policy only while standing (see ovr_w)
            n = len(self.chain.q) - 1
            plan_v = np.linalg.norm(self.chain.q[min(k + 25, n)][:2] - self.chain.q[min(k, n)][:2]) / 0.5
            v = float(np.linalg.norm(getattr(self, "_v_slow", np.zeros(2))))
            if self._iface == "body":  # free full-body motion: the tracker policy drives everything
                self._stand_n, self._restand = 0, False
            elif self.down or self._walk_on or plan_v > 0.08 or (self._stand_n >= 10 and v > UNLATCH):
                # a walk, a fall, or the body really started stepping: the balance policy gets the arm back at once
                self._restand = self._stand_n >= 10 and plan_v <= 0.08 or getattr(self, "_restand", False)
                self._stand_n = 0
            elif self._stand_n < 10:
                self._stand_n = self._stand_n + 1 if v < self.latch_v else 0
                # not where it was told to stand: leave the arm to the balance policy and let the position loop finish first
                off = float(np.linalg.norm(rob.d.qpos[:2] - self._cmd_pel[0]))
                self._stand_wait = getattr(self, "_stand_wait", 0) + 1 if self._stand_n else 0
                if off > STANCE_TOL and self._stand_wait < 15:
                    self._stand_n = min(self._stand_n, 8)
                if self._stand_n == 10:
                    self._anchor_stance(k)
                    if getattr(self, "_restand", False):  # stood up again after a stumble: re-plan the reach from here
                        for ik in self.ik.values():
                            if ik.active and getattr(ik, "Qp", None) is not None:
                                ik.set_target(ik.goal, ik.R1, 0.8)
                    self._restand = False
            walking = self._stand_n < 10
            if self._cmd_z > 0.68:
                self.yaw_fb = 1.0
            rob.ovr_w = float(np.clip(rob.ovr_w + (-1 / 10 if walking else 1 / HAND_N), 0, 1))
        self._v_slow = 0.9 * getattr(self, "_v_slow", np.zeros(2)) + 0.1 * rob.d.qvel[:2]
        # body settled after a walking segment: switch body-anchored hand targets to the exact world target
        for side, hp in list(self.hand_plan.items()):
            ik = self.ik[side]
            if not ik.active:
                self.hand_plan.pop(side)
                continue
            settled = k >= hp["k_settle"]
            if settled and self.new_kf:  # plan the world-frame reach only once the pelvis has really stopped (or after 2 s)
                hp["n_still"] = hp.get("n_still", 0) + 1 if float(np.linalg.norm(self._v_slow)) < 0.06 else 0
                settled = hp["n_still"] >= 10 or k >= hp["k_settle"] + 100
            if getattr(ik, "body_rel", None) is not None and settled:
                yaw = quat_to_rpy(rob.d.qpos[3:7])[2]
                ik.set_target(hp["world"], hp["R"] if hp.get("R") is not None else hand_frame(yaw, hp["approach"]), 0.8)
            # whole-body reach: settled, world target out of reach -> short corrective step toward it
            elif (
                self.auto_reach
                and getattr(ik, "body_rel", None) is None
                and k > hp["k_settle"] + 50
                and hp["fixes"] < 4
                and k - hp["last_fix"] > 125
                and not self.down
                and self.queued_end() <= k + 2
                and float(np.linalg.norm(rob.d.qvel[:2])) < 0.08
            ):
                sh = rob.d.xpos[rob.m.body(f"{side}_shoulder_pitch_link").id]
                dxy = hp["world"][:2] - sh[:2]
                dist = float(np.linalg.norm(dxy))
                far = 0.46 if ik.use_waist else 0.38  # with waist lean the arm reaches further
                if getattr(ik, "target_err_cm", 0.0) > 1.5 or dist > far:
                    # small, re-checked steps: the tracker does not execute short repositioning steps precisely (50-150 %)
                    shift = dxy / max(dist, 1e-6) * min(0.12, max(0.0, dist - (far - 0.05)))
                    if np.linalg.norm(shift) > 0.02:
                        hp["fixes"] += 1
                        hp["last_fix"] = k
                        self.events.setdefault("reach_corrections", 0)
                        self.events["reach_corrections"] += 1
                        threading.Thread(target=self._reach_step, args=(side, shift), daemon=True).start()
        # body-anchored hand targets follow the planned pelvis (reference frame == world thanks to the position loop)
        # (+ slowly filtered reference->actual offset: tracker lag / standing deadband, without the per-step sway)
        qk = self.chain.q[min(k, len(self.chain.q) - 1)]
        ryaw = float(quat_to_rpy(qk[3:7])[2])
        raw = np.array([*(rob.d.qpos[:2] - qk[:2]), (quat_to_rpy(rob.d.qpos[3:7])[2] - ryaw + math.pi) % (2 * math.pi) - math.pi])
        self._anc_off = raw.copy() if self.down else 0.98 * self._anc_off + 0.02 * raw
        self._anchor = (np.array(qk[:2], float) + self._anc_off[:2], ryaw + float(self._anc_off[2]))
        # IK: inject the arm angles into the tracker reference (and the motor override is applied in rob.step)
        for side, ik in self.ik.items():
            if ik.active:
                ik.update()
                fr = ik.ref_frames(16)
                for n, i in enumerate(ik.jidx):
                    for j in range(16):
                        if k + j < len(self.chain.q):
                            q = self.chain.q[k + j] = self.chain.q[k + j].copy()
                            q[7 + i] = fr[j, n]
            elif side in self.release_blend:  # ease the arm from the last IK pose back to the planned motion over 0.6 s
                q_ik, n_done = self.release_blend[side]
                a = min(1.0, (n_done + 1) / 30.0)
                for n, i in enumerate(ik.jidx):
                    for j in range(16):
                        if k + j < len(self.chain.q):
                            q = self.chain.q[k + j] = self.chain.q[k + j].copy()
                            aj = min(1.0, a + j / 30.0)
                            q[7 + i] = (1 - aj) * q_ik[n] + aj * q[7 + i]
                self.release_blend[side][1] += 1
                if a >= 1.0:
                    self.release_blend.pop(side)
        # torso hold: the tracker leans the torso back (~0.3 rad) when an arm reaches forward, which pulls the hand ~5-10 cm
        # short. Integral loop on the waist-pitch REFERENCE keeps the actual torso upright while a hand target is active.
        wp = rob.names.index("waist_pitch_joint")
        act_p = float(rob.d.qpos[rob.jq[wp]])
        bias = getattr(self, "waist_bias", 0.0)
        if (
            getattr(self, "torso_hold", False)
            and not self.down
            and float(np.linalg.norm(rob.d.qvel[:2])) < 0.1
            and any(ik.active and not ik.use_waist for ik in self.ik.values())
            and all(getattr(ik, "body_rel", None) is None for ik in self.ik.values())
        ):
            bias = float(np.clip(bias + 0.03 * (0.0 - act_p), -0.1, 0.6))
        else:
            bias *= 0.97
        self.waist_bias = bias
        applied = self.__dict__.setdefault("_wb_applied", {})  # frame -> bias already added (keep it idempotent)
        for j in range(16):
            f = k + j
            if f < len(self.chain.q):
                delta = bias - applied.get(f, 0.0)
                if abs(delta) > 1e-6:
                    q = self.chain.q[f] = self.chain.q[f].copy()
                    q[7 + wp] += delta
                    applied[f] = bias
        applied.pop(k - 1, None)
        if k % 10 == 0:
            self._check_task(k)

    def _reach_step(self, side, shift):
        """Corrective step (whole-body reach): move the pelvis by `shift` (world xy) while the hand target stays active;
        never into the table (pelvis kept >= 0.2 m in front of its edge)."""
        with self.lock:
            k = self.k
            qe = self.chain.q[min(k + 15, len(self.chain.q) - 1)].copy()
            quat_to_rpy(self.chain.q[k][3:7])[2]
            act = self.robot_qpos.copy()
        quat_to_rpy(act[3:7])[2]
        front = TABLE["x"] - TABLE["half"][0]
        # step target from the ACTUAL pelvis, clamped off the table; the tracker executes small repositioning steps only
        # ~50 %, so the reference asks for twice the shift
        goal_w = act[:2] + 2.0 * np.asarray(shift)
        goal_w[0] = min(goal_w[0], front - 0.20)
        tgt = self.stand.copy()
        tgt[:2] = goal_w  # reference frame == world (position loop keeps them aligned)
        tgt[3:7] = qe[3:7]
        tgt[7:] = qe[7:]
        if float(np.linalg.norm(goal_w - act[:2])) < 0.02:
            return  # already as close as allowed
        self._last_reach_k = k
        self._splice(np.tile(tgt, (4, 1)), 8, k + 15)  # 8 tokens ~ 1.07 s
        self.log.append({"t": round(k * DT, 2), "event": "reach_step", "side": side, "shift": [round(float(x), 3) for x in shift]})
        with self.lock:
            hp = self.hand_plan.get(side)
            if hp:
                hp["k_settle"] = self.planned_end  # re-aim precisely once the step is done
                if self.ik[side].active:
                    # hover 6 cm above the target while stepping (do not sweep through the object), descend once settled
                    hov = np.array(hp["world"], float) + np.array([0.0, 0.0, 0.06])
                    self.ik[side].track_body(self._world_to_body(hov, self.planned_end), hp["approach"], hand_frame)

    def _world_to_body(self, p, k_end):
        """World point -> [forward, left, z] relative to the planned pelvis at frame k_end (mapped to the world frame)."""
        if self._walk_goal is not None:  # closed-loop walk: the pelvis ends at its commanded stance
            (gx, gy), yw = self._walk_goal
            c, s = math.cos(yw), math.sin(yw)
            return [c * (p[0] - gx) + s * (p[1] - gy), -s * (p[0] - gx) + c * (p[1] - gy), float(p[2])]
        q_e = self.chain.q[min(k_end, len(self.chain.q) - 1)]  # reference frame ~ world (position loop) + filtered offset
        end_yaw = quat_to_rpy(q_e[3:7])[2] + float(self._anc_off[2])
        ce, se = math.cos(end_yaw), math.sin(end_yaw)
        dxy = np.asarray(p[:2]) - (q_e[:2] + self._anc_off[:2])
        return [ce * dxy[0] + se * dxy[1], -se * dxy[0] + ce * dxy[1], float(p[2])]

    def _check_task(self, k):
        d = self.rob.d
        t = round(k * DT, 2)
        for name, bid in self.obj_ids.items():
            p = d.xpos[bid]
            if p[2] > self.z_rest[name] + 0.05:
                self.events.setdefault(f"{name}_lifted", t)
            if p[2] < GL.top_z(p) - 0.1:
                self.events.setdefault(f"{name}_knocked_off", t)
            on_disk = next((g["name"] for g in self.disks if np.hypot(p[0] - g["xy"][0], p[1] - g["xy"][1]) < 0.08), None)
            half_h = next(o["half_h"] for o in self.objects if o["name"] == name)
            on = on_disk is not None and abs(p[2] - (GL.top_z(p) + half_h + 0.008)) < 0.02
            held = any(
                self.rob.m.geom_bodyid[c.geom1] == bid or self.rob.m.geom_bodyid[c.geom2] == bid
                for c in d.contact[: d.ncon]
                if any(self.rob.m.geom(f"{s}_finger_{kk}_pad").id in (c.geom1, c.geom2) for s in ("left", "right") for kk in "ab")
            )
            if on and not held and np.linalg.norm(d.cvel[bid][3:]) < 0.05:
                self.events.setdefault(f"{name}_placed", t)
                self.placed_on[name] = on_disk
            else:
                self.placed_on.pop(name, None)
        x = d.qpos[0]
        if x > TABLE["x"] - TABLE["half"][0] - 0.45:
            self.events.setdefault("reached_table", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ik", "keyframe"], default="ik")
    ap.add_argument("--action", choices=SPACES, default="abs_joint", help="arm action space (keyframe mode)")
    ap.add_argument("--comp", choices=COMPS, default="task", help="end-effector error compensation (keyframe mode)")
    ap.add_argument("--model", default="opus-5.6", choices=list(MODELS))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--task", default="pick up the red cube and put it on the blue plate")
    ap.add_argument("--queue-s", type=float, default=6.0)
    ap.add_argument("--scene", choices=["one", "two"], default="one")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.headless, args.keep_moving, args.script = True, True, [f"0:{args.task}"]
    os.makedirs(OUT, exist_ok=True)
    from g1 import text2motion

    text2motion.CLAUDE_TIMEOUT_S = 45  # image calls sometimes take ~30 s
    demo = LocoManipDemo(args)
    target = "red_cube" if "cube" in args.task else "green_can"
    import threading

    threading.Thread(target=demo.llm_loop, daemon=True).start()
    threading.Thread(target=demo.settle_loop, daemon=True).start()
    demo.submit(args.task)
    T, start = int(args.duration / DT), time.perf_counter()
    for k in range(T):
        demo.control_step()
        if f"{target}_placed" in demo.events and k * DT > demo.events[f"{target}_placed"] + 2.0:
            break
        sl = start + (k + 1) * DT - time.perf_counter()
        if sl > 0:
            time.sleep(sl)
    wall = time.perf_counter() - start
    demo.stop_ev.set()
    tag = f"{args.tag}{args.mode}_" + (f"{args.action}_{args.comp}_" if demo.new_kf else "") + f"{args.model}_s{args.seed}"
    demo.rob.save_video(os.path.join(OUT, tag + ".mp4"))
    calls = [e for e in demo.log if e["event"] == "claude"]
    res = {
        "mode": args.mode,
        "action": args.action,
        "comp": args.comp,
        "model": args.model,
        "seed": args.seed,
        "task": args.task,
        "success": f"{target}_placed" in demo.events,
        "events": demo.events,
        "sim_s": round(demo.k * DT, 1),
        "rtf": round(demo.k * DT / wall, 2),
        "calls": len(calls),
        "latency_mean_s": round(float(np.mean([c["latency_s"] for c in calls])), 2) if calls else None,
        "cost": round(sum(c.get("cost", 0) for c in calls), 3),
        "objects": demo.objects,
        "plate": demo.plate,
    }
    json.dump({"result": res, "log": demo.log}, open(os.path.join(OUT, tag + ".json"), "w"), indent=1, default=str)
    print(json.dumps(res, default=str), flush=True)
    # macOS CGL contexts are bound to the thread that created them (one renderer lives in the Claude thread):
    # skip interpreter teardown, which would try to close them from the main thread and block forever
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
