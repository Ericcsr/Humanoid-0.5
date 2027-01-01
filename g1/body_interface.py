"""The second control interface of the loco-manipulation robot: free full-body keyframes (text-to-motion).

Every reply of the policy names its interface:
  "hands" : IK. Pelvis goal + hand displacements in metres, closed-loop walking and squatting, exact gripper control.
  "body"  : full-body keyframes (pelvis pose, velocity, any joints) -> MotionBricks -> tracker. Gestures, dance, exercise, getting up.
BodyInterface is mixed into LocoManipDemo and holds the hand-over between the two. An object in a gripper stays there in both.
"""

import numpy as np

import g1.robot as GL
from g1.prompts import BODY_INTERFACE
from g1.text2motion import Demo
from g1.tracker import DT, quat_to_rpy, rpy_to_quat

QUEUE_BODY, QUEUE_HANDS = 6.0, -0.8  # s of motion left when the policy is asked again (hands: only after everything has settled)
CLEAR, BACK = 0.42, 0.58  # m from a table edge: closer than CLEAR, step back to BACK before free motion
HOLD_SPEED, HOLD_SWING = 1.2, 0.8  # rad/s, rad: arm that holds an object: mean joint speed, smallest change of pose it follows
KEEP_OFF = 0.24  # m, free walking stops before the pelvis comes closer to a table than this


def edge_dist(t, p):
    """Distance of a point to a table footprint (negative inside)."""
    e = np.abs(np.asarray(p, float)[:2] - (t["x"], t["y"])) - np.array(t["half"])
    return float(np.linalg.norm(np.maximum(e, 0)) + min(0.0, e.max()))


class BodyInterface:
    _iface, _next, _incomplete, _blocked, _obs_k, _stale_k = "hands", None, False, None, -1, None

    def body_prompt(self):
        r = lambda t: f"{t['name']} x {t['x'] - t['half'][0]:.2f}..{t['x'] + t['half'][0]:.2f}, y {t['y'] - t['half'][1]:.2f}..{t['y'] + t['half'][1]:.2f}"
        return BODY_INTERFACE.format(tables="; ".join(map(r, GL.TABLES)), q=QUEUE_BODY)

    def _holds(self, s):
        return self.rob.grip_cmd[s] < 0.03 and self.rob.grip_width(s) > 0.012

    def _set_iface(self, name):
        self._iface, self._body_j = name, {}
        self.args.queue_s = QUEUE_BODY if name == "body" else QUEUE_HANDS
        self.rob.z_fall = 0.35 if name == "body" else 0.45

    # ---- hands -> body
    def _enter_body(self, my_id):
        if not self.down:
            if self._cmd_z < 0.68 and not self._squat(None, my_id):
                return False
            xy, yaw = self._pose()
            t = min(GL.TABLES, key=lambda t: edge_dist(t, xy))
            if edge_dist(t, xy) < CLEAR:  # arms and knees need room: step back from the table (arms come close to the body)
                d = GL.rot2(t["yaw"]) @ np.array([-1.0, 0.0])
                goal = xy + d * (BACK - edge_dist(t, xy))
                if not self._append(
                    {
                        "dt": 2.0,
                        "pos": [*map(float, goal), 0.76],
                        "yaw": yaw,
                        "rp": [0.0, 0.0],
                        "v": [0.0, 0.0],
                        "j": {},
                        "frame": "world",
                        **({"carry": True} if any(self.arm.used.values()) else {}),
                    },
                    my_id,
                ):
                    return False
        with self.lock:
            if my_id != self.instr_id:
                return False
            self._set_iface("body")
            self.schedule = [e for e in self.schedule if e[2].get("grip")]
            keep = tuple(s for s in ("right", "left") if self._holds(s) and not self.down)
            for s, ik in self.ik.items():
                self.hand_plan.pop(s, None)
                if s in keep:
                    ik.set_joint_target(self.rob.d.qpos[self.rob.jq[self.arm.idx[s]]] if not ik.active else ik.q_cmd[:7], 0.3, integral=False)
                    self.arm.used[s] = True
                else:
                    self._free_arm(s)
            self.arm.working = keep
            self.rob.ovr_side = {s: float(s in keep) for s in self.ik}
            self._walk_on, self._walk_goal, self._segs, self._sq_from = False, None, None, None
        self.log.append({"t": round(self.k * DT, 2), "event": "interface", "to": "body", "holding": keep})
        return True

    def _free_arm(self, s):
        """The motion model owns this arm from now on (0.6 s blend from the present pose)."""
        ik = self.ik[s]
        if ik.active:
            q = ik.q_cmd.copy()
            ik.release()
            self.release_blend[s] = [q, 0]
        self.arm.used[s] = False

    def _append_body(self, kfd, my_id, blend_now, anchor):
        if self._iface != "body" and not self._enter_body(my_id):
            return False
        if self._blocked:
            return False
        self.args.queue_s = QUEUE_HANDS if self._next == "hands" else QUEUE_BODY
        kfd = {k: v for k, v in kfd.items() if k not in ("dhand", "dj", "hands")}
        for s in self.arm.idx:  # an arm with an object stays with the arm controller: smooth, and not re-interpreted by the motion model
            if not self._holds(s) or self.down:
                continue
            names, ik = self.arm.short[s], self.ik[s]
            new = {n: a for n, a in kfd["j"].items() if n in names}
            old = self._body_j.get(s)
            if old is None:
                old = dict(zip(names, map(float, ik.q_cmd[:7] if ik.active else self.rob.d.qpos[self.rob.jq[self.arm.idx[s]]])))
            if new:
                q = {**old, **new}
                move = max(abs(q[n] - old[n]) for n in names)
                if move > HOLD_SWING:  # one raise or lowering, not a swing back and forth: those work the object out of the fingers
                    kfd["dt"] = float(np.clip(move / HOLD_SPEED, kfd["dt"], 2.13))
                    self._body_j[s] = old = q
                    kfd.setdefault("_hold", {})[s] = [q[n] for n in names]
            kfd["j"] = {**{n: a for n, a in kfd["j"].items() if n not in names}, **old}
        return Demo._append(self, kfd, my_id, blend_now=blend_now, anchor=anchor)

    def _keep_off_tables(self, q):
        """Free walking: cut the straight way to q short before a table. Called while the keyframe is resolved (lock held)."""
        k0 = min(max(self.queued_end(), self.k), len(self.chain.q) - 1)
        a, b = self.chain.q[k0][:2], q[:2].copy()
        for t in GL.TABLES:
            d0 = edge_dist(t, a)
            for f in np.linspace(0, 1, 41)[1:]:
                d = edge_dist(t, a + f * (b - a))
                if d < KEEP_OFF and d < d0 - 0.02:
                    q[:2] = a + max(0.0, f - 0.05) * (b - a)
                    self._blocked, self._incomplete, b = t["name"], True, q[:2].copy()
                    break
        return q

    # ---- body -> hands
    def _enter_hands(self, my_id, observed=True):
        """Finish the free motion, stand still, and hand the arms to the task-space controller. False if interrupted or down."""
        if self.down or not self._advance_until(lambda: self.k >= self.queued_end(), 25, my_id):
            return False
        with self.lock:
            qe = self.chain.q[self.queued_end()].copy()
            legs = float(np.abs(qe[7:22] - self.stand[7:22]).max())
        tilt = max(map(abs, quat_to_rpy(qe[3:7])[:2]))
        if legs > 0.25 or tilt > 0.15 or abs(qe[2] - 0.76) > 0.04:
            tgt = self.stand.copy()
            tgt[:2], tgt[3:7] = qe[:2], rpy_to_quat(0, 0, quat_to_rpy(qe[3:7])[2])
            self._splice(np.tile(tgt, (4, 1)), 14 if abs(qe[2] - 0.76) > 0.1 or tilt > 0.4 else 8, self.queued_end(), my_id)
        n = [0]

        def rest():
            n[0] = n[0] + 1 if self.k >= self.queued_end() and float(np.linalg.norm(self._v_slow)) < 0.08 else 0
            return n[0] >= 15

        if not self._advance_until(rest, 8, my_id) and (self.down or my_id != self.instr_id):
            return False
        xy, yaw = self._rebase()
        with self.lock:
            self._set_iface("hands")
            self._cmd_pel, self._cmd_z, self._sq_from, self._stand_n, self._restand = (xy.copy(), yaw), 0.76, None, 0, False
            for s, ik in self.ik.items():
                if self._holds(s):
                    self.arm.used[s] = True  # keeps its pose until told otherwise
            obs = self.arm.obs_qpos
            moved = (
                obs is None
                or np.linalg.norm(obs[:2] - xy) > 0.03
                or max(np.linalg.norm(self.arm.fk(obs, s, obs[self.rob.jq[self.arm.idx[s]]])[0] - self.rob.d.site_xpos[self.rob.tcp[s]]) for s in self.ik)
                > 0.05
            )
            self._stale_k = self._obs_k if observed and moved else None
            self.arm.on_observation(self.rob.d.qpos)
        self.log.append({"t": round(self.k * DT, 2), "event": "interface", "to": "hands"})
        return True

    def _route_kf(self, kfd, my_id, blend_now, anchor):
        """-> None (continue with the hands interface) or the result of the append."""
        body = kfd.pop("iface", "hands") == "body"
        if body or self.down:
            if not body and (kfd.get("dhand") or kfd.get("grip")):
                self._incomplete = True
                return False
            return self._append_body(kfd, my_id, blend_now, anchor)
        if self._iface == "body" and not self._enter_hands(my_id):
            self._incomplete = True
            return False
        if kfd.get("dhand") and self._stale_k is not None and self._stale_k == self._obs_k:
            self._incomplete = True  # computed while the robot was still moving: ask again with fresh images
            return False
        return None
