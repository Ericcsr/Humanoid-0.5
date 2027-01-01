"""Arm action spaces for keyframe loco-manipulation, and end-effector (EE) error compensation.

Every action space is resolved to the same thing: the arm angles q (7) and the world TCP pose (p, R) the keyframe MEANS.
  abs_joint : kf["j"]      absolute arm angles; TCP = FK(commanded pelvis keyframe, commanded joints)
  rel_joint : kf["dj"]     {joint: delta rad} added to the arm angles; TCP = FK(body as observed, q + dq)
  delta_eef : kf["dhand"]  {side: [dx, dy, dz]} metres, world axes, added to the TCP; q from IK
Relative actions chain over the keyframes of one reply. Their base is always the MEASURED state in the observation the
policy saw (so "object minus reported TCP" is the right delta even if the arm was still moving). In the relative spaces an arm that is not mentioned holds
its pose with respect to the body, so walking carries the hand along.

Compensation (how the resolved keyframe is executed):
  none  : arm angles only enter the tracker reference (soft PD: gravity sag, waist lean and stance error all remain)
  joint : + direct motor targets with gravity feed-forward and a joint integral (removes sag; waist/stance error remain)
  task  : + feedback on the measured TCP towards p (removes waist lean and stance error too)
"""

import math

import mujoco
import numpy as np

from g1.robot import ARM_JOINTS, hand_frame
from g1.tracker import DT, quat_to_rpy

SPACES, COMPS = ("abs_joint", "rel_joint", "delta_eef"), ("none", "joint", "task")
MAX_DQ, MAX_DP = 1.5, 0.45  # per-keyframe caps


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class ArmActions:
    def __init__(self, demo, space, comp):
        assert space in SPACES and comp in COMPS
        self.demo, self.space, self.comp = demo, space, comp
        rob = demo.rob
        self.m, self.sd = rob.m, mujoco.MjData(rob.m)
        self.idx = {s: [rob.names.index(n) for n in ARM_JOINTS[s]] for s in ARM_JOINTS}
        self.short = {s: [n.removesuffix("_joint") for n in ARM_JOINTS[s]] for s in ARM_JOINTS}
        self.state = {s: None for s in ARM_JOINTS}  # chained goal: dict(q, p, R, xy, yaw)
        self.used = {s: False for s in ARM_JOINTS}  # arm has been commanded (else the motion model owns it)
        self.goal, self.first = {s: None for s in ARM_JOINTS}, {s: True for s in ARM_JOINTS}
        self.obs_qpos = None
        self.working = ()  # arms under direct task-space control: those that move or hold something

    # ---- kinematics
    def fk(self, qpos_full, side, q7):
        sd, rob = self.sd, self.demo.rob
        sd.qpos[:] = qpos_full
        sd.qpos[rob.jq[self.idx[side]]] = q7
        mujoco.mj_kinematics(self.m, sd)
        i = rob.tcp[side]
        return sd.site_xpos[i].copy(), sd.site_xmat[i].reshape(3, 3).copy()

    def jacobian(self, qpos_full, side):
        """(3x7 position, 3x7 rotation) TCP Jacobian in world axes."""
        sd, rob = self.sd, self.demo.rob
        sd.qpos[:] = qpos_full
        mujoco.mj_kinematics(self.m, sd)
        mujoco.mj_comPos(self.m, sd)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, sd, jp, jr, rob.tcp[side])
        dof = rob.jd[self.idx[side]]
        return jp[:, dof], jr[:, dof]

    # ---- observation snapshot: base of the next reply's relative actions
    def on_observation(self, qpos_full):
        self.obs_qpos = np.array(qpos_full, float)
        rob, d = self.demo.rob, self.demo
        ref = d.chain.q[min(d.k, len(d.chain.q) - 1)]  # planned pelvis at the observation: carries the hand by planned
        for s in self.idx:  # displacement, not by the momentary stance error
            self.goal[s] = self.state[s]  # what the arm was last told (used by "hold")
            q = self.obs_qpos[rob.jq[self.idx[s]]].copy()
            p, R = self.fk(self.obs_qpos, s, q)
            self.state[s] = {"q": q, "p": p, "R": R, "xy": np.array(ref[:2], float), "yaw": quat_to_rpy(ref[3:7])[2]}
            self.first[s] = True

    # ---- resolve one keyframe -> {side: goal}
    def resolve(self, kfd, q_target, still):
        """q_target: 36-d qpos of the keyframe (world frame). Returns {side: {q, p, R, moving} | "release"}."""
        rob, out = self.demo.rob, {}
        xy, yaw = np.array(q_target[:2], float), quat_to_rpy(q_target[3:7])[2]
        for s in self.idx:
            st = self.state[s]
            names = self.short[s]
            if self.space == "abs_joint":
                if not any(n in kfd["j"] for n in names):
                    if self.used[s]:
                        out[s], self.used[s] = "release", False
                    continue
                full = self.demo.rob.d.qpos.copy()
                full[:7] = q_target[:7]
                full[rob.jq] = q_target[7:]
                q = np.array(q_target[7:])[self.idx[s]]
                p, R = self.fk(full, s, q)
                self.used[s] = True
                self.state[s] = {"q": q, "p": p, "R": R, "xy": xy, "yaw": yaw}
                out[s] = dict(self.state[s])
                continue
            dq, dp = np.zeros(7), np.zeros(3)
            given = False
            if self.space == "rel_joint":
                for n, v in (kfd.get("dj") or {}).items():
                    n = str(n).removesuffix("_joint")
                    if n in names:
                        dq[names.index(n)] = float(np.clip(float(v), -MAX_DQ, MAX_DQ))
                        given = True
            else:
                v = (kfd.get("dhand") or {}).get(s)
                if isinstance(v, dict):
                    v = v.get("d") or v.get("pos")
                if v is not None:
                    dp = np.array([float(x) for x in v][:3])
                    n = np.linalg.norm(dp)
                    dp *= min(1.0, MAX_DP / max(n, 1e-9))
                    given = True
            if not given and not self.used[s]:
                continue
            if not given and self.first[s] and self.goal[s] is not None:
                st = self.goal[s]  # hold the commanded goal, not the momentary measured pose
            self.first[s] = False
            # body motion of this keyframe carries the hand along
            q, p, R = st["q"].copy(), st["p"].copy(), st["R"].copy()
            if not still:
                A = Rz(yaw - st["yaw"])
                p = np.array([*xy, 0.0]) + A @ (p - np.array([*st["xy"], 0.0]))
                R, dp = A @ R, A @ dp
                bxy, byaw = xy, yaw
            else:
                bxy, byaw = st["xy"], st["yaw"]
            if self.space == "rel_joint":
                lo, hi = self.demo.ik[s].lo[:7], self.demo.ik[s].hi[:7]
                q2 = np.clip(q + dq, lo, hi)
                full = self.obs_qpos.copy()
                p0, R0 = self.fk(full, s, q)
                p1, R1 = self.fk(full, s, q2)
                A = R @ R0.T  # maps the observed-body frame to the (possibly transported) goal frame
                p, R, q = p + A @ (p1 - p0), A @ R1, q2
            elif given:
                p = p + dp
                R = hand_frame(byaw, ((kfd.get("approach") or {}).get(s, "forward_down")) if isinstance(kfd.get("approach"), dict) else "forward_down")
            self.used[s] = True
            self.state[s] = {"q": q, "p": p, "R": R, "xy": bxy, "yaw": byaw}
            out[s] = {**self.state[s], "hold": not given}
        return out

    def _choose_primary(self, kfd_arm):
        """Working arms = those holding an object and those this keyframe moves (one or both)."""
        rob = self.demo.rob
        moved = [s for s, g in kfd_arm.items() if g != "release" and not g.get("hold")]
        held = [s for s in self.idx if rob.grip_cmd[s] < 0.03 and rob.grip_width(s) > 0.012]
        new = tuple(s for s in ("right", "left") if s in held or s in moved)
        if not new:
            return
        for old in set(self.working) - set(new):
            ik = self.demo.ik.get(old)
            if ik is not None and ik.active:  # hand the previous arm back to the policy in its current pose
                ik.set_joint_target(ik.q_cmd[:7], 0.3, goal_p=ik.goal, integral=False)
                self.demo.hand_plan.pop(old, None)
        self.working = new
        rob.ovr_side = {s: float(s in new) for s in self.idx}

    @property
    def primary(self):
        return self.working[0] if self.working else None

    # ---- execute a resolved goal (called at the segment start, inside the control loop)
    def execute(self, side, g, moving, k, k_end):
        d, ik = self.demo, self.demo.ik[side]
        T = (k_end - k) * DT
        if g == "release":
            if ik.active:
                q = ik.q_cmd.copy()
                ik.release()
                d.release_blend[side] = [q, 0]
            d.hand_plan.pop(side, None)
            return
        if g.get("hold") and not moving and ik.active:
            return
        d.release_blend.pop(side, None)
        if self.comp == "task" and side not in self.working:  # idle arm: joint pose through the reference only, no feedback
            if g.get("hold") and ik.active:
                return
            q = g["q"]
            if self.space == "delta_eef":
                if not ik.active:
                    ik._activate()
                p = g["p"] if not moving else d.rob.d.qpos[:3] * [1, 1, 0] + (g["p"] - np.array([*g["xy"], 0.0]))
                q = ik._best(p, g["R"], [ik.q_cmd, ik.q_rest])
            ik.set_joint_target(q, T, goal_p=g["p"], integral=False)
            return
        joint_exec = self.comp != "task"
        if joint_exec:
            q = g["q"]
            if self.space == "delta_eef" and not g.get("hold"):  # open-loop IK at the current body pose
                if not ik.active:
                    ik._activate()
                q = ik._best(g["p"], g["R"], [ik.q_cmd, ik.q_rest])
            elif self.space == "delta_eef" and ik.active:
                q = ik.q_cmd.copy() if getattr(ik, "jgoal", None) is None else ik.jgoal
            ik.set_joint_target(q, T, goal_p=g["p"], integral=self.comp == "joint")
            return
        yaw_g, R_g = g["yaw"], g["R"]
        R_fn = lambda yaw, _a: Rz(yaw - yaw_g) @ R_g
        if moving and g.get("hold") and ik.active:
            ik.set_joint_target(ik.q_cmd[:7], 0.3, integral=False)  # arm angles fixed during the walk, TCP feedback after it
            ik.body_rel, ik.R_fn, ik.body_approach = np.asarray(d._world_to_body(g["p"], k_end), float), R_fn, None
            d.hand_plan[side] = {"world": g["p"], "approach": None, "R": R_g, "k_settle": k_end, "fixes": 99, "last_fix": k}
        elif moving and ik.smooth:  # one smooth joint move to the pose relative to the pelvis, then TCP feedback once settled
            if not ik.active:
                ik._activate()
            rel, x = np.asarray(d._world_to_body(g["p"], k_end), float), d.rob.d.qpos
            yaw = quat_to_rpy(x[3:7])[2]
            p = np.r_[x[:2], 0] + Rz(yaw) @ rel
            q = ik._best(p, R_fn(yaw, None), [ik.q_cmd, ik.q_rest])
            ik.set_joint_target(q[:7], 0.8 * T, integral=False)
            ik.body_rel, ik.R_fn, ik.body_approach = rel, R_fn, None
            d.hand_plan[side] = {"world": g["p"], "approach": None, "R": R_g, "k_settle": k_end, "fixes": 99, "last_fix": k}
        elif moving:
            ik.track_body(d._world_to_body(g["p"], k_end), None, R_fn)
            d.hand_plan[side] = {"world": g["p"], "approach": None, "R": R_g, "k_settle": k_end, "fixes": 99, "last_fix": k}
        else:
            ik.set_target(g["p"], R_g, T, seed=g["q"] if self.space != "delta_eef" else None)
            d.hand_plan[side] = {"world": g["p"], "approach": None, "R": R_g, "k_settle": k - 40, "fixes": 99, "last_fix": k}
