#!/usr/bin/env python3
"""Interactive real-time demo:  you (natural language)  ->  Claude (full-body keyframes)  ->  MotionBricks
(keyframe in-betweening)  ->  SuperMimic tracker (50 Hz)  ->  G1 in MuJoCo, live.

Interactive (opens a MuJoCo window; type instructions in this terminal):
    ./run_viewer.sh --model sonnet-5.6
  commands:  any instruction ("walk forward two meters", "turn left and wave")  |  stop  |  reset  |  quit
  (after a fall it keeps listening - e.g. 'get up'; 'reset' teleports it back to standing)

Headless test with scripted instructions (records results/text2motion.mp4):
    .venv/bin/python -m g1.text2motion --headless --script "0:walk forward two meters" "9:turn to face left and wave your right arm"
"""

import argparse
import json
import math
import os
import queue
import re
import subprocess
import threading
import time

import numpy as np

from g1.inbetween import KeyframeChain, MBInbetween
from g1.paths import ROOT
from g1.prompts import SYSTEM
from g1.tracker import DT, TrackedG1, load_policy, quat_to_rpy, rpy_to_quat

MODELS = {
    "sonnet-5.6": "global.anthropic.claude-sonnet-5-6",
    "opus-5.6": "global.anthropic.claude-opus-5-6",
    "opus-5.5": "global.anthropic.claude-opus-5-5",
    "sonnet-5.5": "global.anthropic.claude-sonnet-5-5",
    "fable-5.2": "global.anthropic.claude-fable-5-2[1m]",
}
OUT = os.path.join(ROOT, "results")
CLAUDE_TIMEOUT_S = 30


def claude_launch():
    """(binary, env, extra_args) for headless Claude Code calls that work from ANY terminal, not just inside a session.
    Optional settings of this machine come from claude_env.json: "env" (gateway, region), "binary" (path of the real
    executable if `claude` is a wrapper that ignores --model; may be a glob, newest match wins) and "path" (directories
    added to PATH). A minimal settings file keeps only the user's apiKeyHelper (no unrelated user rules)."""
    import glob

    cfg_path = os.path.join(ROOT, "claude_env.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    binary = os.environ.get("CLAUDE_CODE_EXECPATH")
    if not binary or not os.path.exists(binary):
        cands = sorted(glob.glob(os.path.expanduser(cfg.get("binary", ""))), key=os.path.getmtime)
        binary = cands[-1] if cands else "claude"
    env = dict(os.environ)
    for d in [*(os.path.expanduser(p) for p in cfg.get("path", [])), os.path.dirname(binary)]:
        if os.path.isdir(d) and d not in env.get("PATH", "").split(":"):
            env["PATH"] = d + ":" + env.get("PATH", "")
    for k, v in cfg.get("env", {}).items():
        env.setdefault(k, v)
    extra = []
    try:
        helper = json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("apiKeyHelper")
    except (OSError, ValueError):
        helper = None
    if helper:
        mpath = os.path.join(ROOT, ".cc_min_settings.json")
        json.dump({"apiKeyHelper": helper}, open(mpath, "w"))
        extra = ["--setting-sources", "", "--settings", mpath]
    return binary, env, extra


BODY_PARTS = {
    "head_torso": "torso_link",
    "left_hand": "left_wrist_yaw_link",
    "right_hand": "right_wrist_yaw_link",
    "left_knee": "left_knee_link",
    "right_knee": "right_knee_link",
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
}
HOLD_AFTER_INTERRUPT = 15
SPLICE_LEAD = 15  # frames (0.3 s): new plans are blended in this far ahead of the current frame
SETTLE_WHEN_LEFT = 20  # frames (0.4 s): if the plan ends this soon while moving, extend it (continue / ease to stand)
CONTINUE_SEG_S = 1.2  # each momentum-continuation segment while Claude is still thinking
CONTINUE_MAX_S = 8.0  # cap on continuation per wait (e.g. if Claude keeps failing), then ease to a stop
MAX_CONTINUE_SPEED = 1.2  # frames (0.3 s) of already-planned motion kept when a new instruction arrives


def parse_reply(text, names):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "", False
    try:
        j = json.loads(m.group(0))
        kfs = []
        raw = j.get("kf") or []
        iface = j.get("interface")  # loco-manipulation only: "hands" (IK) or "body" (free full-body keyframes)
        if iface not in ("hands", "body"):
            iface = "body" if any(k.get("j") or k.get("rpy") for k in raw) and not any(k.get("dhand") for k in raw) else "hands"
        for k in raw[: 8 if j.get("interface") == "body" else 4]:
            kfs.append(
                {
                    "dt": float(np.clip(float(k["dt"]), 0.8, 2.13)),
                    "pos": [float(v) for v in k["pos"]][:3],
                    "yaw": float((k.get("rpy") or [0, 0, k.get("yaw", 0.0)])[2]) if k.get("rpy") else float(k.get("yaw", 0.0)),
                    "rp": [float(x) for x in k["rpy"][:2]] if k.get("rpy") else [0.0, 0.0],
                    "v": [float(x) for x in (k.get("v") or [0, 0])][:2],
                    "j": {str(n).removesuffix("_joint"): float(a) for n, a in (k.get("j") or {}).items() if str(n).removesuffix("_joint") in names},
                    **({"grip": k["grip"]} if isinstance(k.get("grip"), dict) else {}),
                    **({"hands": k["hands"]} if isinstance(k.get("hands"), dict) else {}),
                    **({"dj": k["dj"]} if isinstance(k.get("dj"), dict) else {}),
                    **({"dhand": k["dhand"]} if isinstance(k.get("dhand"), dict) else {}),
                }
            )
        frame = "robot" if str(j.get("frame", "world")).lower().startswith("robot") else "world"
        for k in kfs:
            k["frame"], k["iface"] = frame, iface
        return kfs, str(j.get("say", ""))[:200], bool(j.get("done", False))
    except (ValueError, KeyError, TypeError, IndexError):
        return None, "", False


class Demo:
    def __init__(self, args):
        self.args = args
        print("loading tracker + MotionBricks ...", flush=True)
        self.net, self.mb = load_policy(), MBInbetween(threads=6)
        self.rob = self.make_robot(args)
        self.jn = [n.removesuffix("_joint") for n in self.rob.names]
        self.J = {n: i for i, n in enumerate(self.jn)}
        # by NAME: models with extra joints (gripper fingers) interleave them with the 29 body joints
        rng_ = self.rob.m.jnt_range[[self.rob.m.joint(n).id for n in self.rob.names]]
        self.lo, self.hi = rng_[:, 0], rng_[:, 1]
        self.stand = np.concatenate([[0, 0, 0.76, 1, 0, 0, 0], self.rob.q0])
        self.rob.reset(self.stand[:3], self.stand[3:7], self.stand[7:])
        self.chain = KeyframeChain(self.mb, self.stand)
        self.lock, self.stop_ev, self.wake = threading.Lock(), threading.Event(), threading.Event()
        self.k, self.robot_qpos, self.vel = 0, self.stand.copy(), np.zeros(2)
        self.instr, self.instr_id, self.done, self.history = None, 0, True, []
        self.instr_kfs, self.queued_kf, self.log = [], [], []
        self.last_lat = None
        self.thinking_since = None
        self.fallen = False  # kept for compatibility; control and instructions continue after a fall
        self.down, self.down_since, self.getups = False, None, []  # fall / get-up bookkeeping
        from collections import deque

        self.hist = deque([self.stand.copy()] * 12, maxlen=12)  # actual robot qpos, last 12 control frames
        self.epoch = 0  # incremented whenever the planned motion is truncated (new instruction / stop / reset)
        sysp = SYSTEM.format(
            queue=args.queue_s,
            defaults=json.dumps({n: round(float(v), 3) for n, v in zip(self.jn, self.rob.q0) if abs(v) > 1e-6}),
            limits=json.dumps({n: [round(float(a), 2), round(float(b), 2)] for n, a, b in zip(self.jn, self.lo, self.hi)}),
        )
        binary, self.claude_env, minimal = claude_launch()
        self.cmd = [
            binary,
            "-p",
            *minimal,
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--effort",
            args.effort,
            "--model",
            MODELS[args.model],
            "--system-prompt",
            sysp,
        ]

    # ---------------- hooks for subclasses (e.g. loco-manipulation) ----------------
    def make_robot(self, args):
        return TrackedG1(self.net, record=args.headless, fps=25)

    def rob_qpos(self):
        """36-d body qpos (pelvis pose + 29 joints)."""
        return self.rob.d.qpos.copy()

    def walking(self):
        return False

    def augment_obs(self, obs):
        return obs

    def spawn_claude(self, obs):
        """Start a Claude call; returns (Popen, stdin_text or None)."""
        p = subprocess.Popen(
            self.cmd + [f"State: {json.dumps(obs, separators=(',', ':'))}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            stdin=subprocess.DEVNULL,
            env=self.claude_env,
        )
        return p, None

    def parse_result(self, out):
        """Returns the reply text from the CLI output."""
        return out.get("result", "")

    def on_segment(self, kfd, k_start, k_end):
        """Called when a keyframe segment is spliced into the plan (frames k_start..k_end)."""

    def pre_step(self, k):
        """Called every control step before the reference is built (lock held)."""

    # ---------------- operator input ----------------
    def submit(self, text):
        text = text.strip()
        if not text:
            return
        t_now = self.k * DT
        if text.lower() in ("stop", "halt", "freeze"):
            with self.lock:
                self.instr, self.done = None, True
                self.instr_id += 1
            threading.Thread(target=self._ease_to_stand, kwargs={"at": "now"}, daemon=True).start()
            self._say(f"[t={t_now:5.1f}s] stopping (easing into a standing pose)")
            return
        with self.lock:
            if self.instr:
                self.history.append(self.instr)
            self.instr, self.done = text, False
            self.instr_id += 1
            self.instr_kfs = []
            if self.down or self._mismatch_locked():
                self._resync_locked()  # plan from the robot's ACTUAL pose (e.g. lying on the ground)
            # otherwise keep executing the current motion; the new plan is blended in when it arrives
        self.log.append({"t": round(t_now, 2), "event": "instruction", "text": text})
        self.wake.set()

    def _say(self, s):
        print(s, flush=True)

    def _mismatch_locked(self):
        """True if the robot's actual pose is far from the reference at the current frame (fallen, tripped, pushed)."""
        ref = self.chain.q[min(self.k, len(self.chain.q) - 1)]
        act = self.robot_qpos
        dz = abs(ref[2] - act[2])
        dq = abs(float(np.dot(ref[3:7], act[3:7])))
        ang = 2 * math.acos(min(1.0, dq))
        return dz > 0.12 or ang > 0.45

    def _resync_locked(self):
        """Replace the reference from now on with the robot's actual recent pose history (caller holds the lock)."""
        H = [h.copy() for h in self.hist]
        start = max(0, self.k - len(H) + 1)
        self.chain.q = self.chain.q[:start] + H[-(self.k - start + 1) :]
        self.planned_end = len(self.chain.q) - 1
        self.epoch += 1

    def _splice(self, tgt4, ntok, k_at, check_id=None):
        """In-between from the motion around frame k_at to the 4-frame target tgt4 and splice it in there
        (replacing whatever was planned after k_at). Returns True if applied."""
        with self.lock:
            epoch = self.epoch
            k0 = int(max(k_at, self.k + 6))
            k0 = min(k0, len(self.chain.q) - 1)
            ctx = self.chain._context(k0)
        dense30, _ = self.mb.inbetween(ctx, tgt4, ntok)
        dense50 = self.chain._resample(dense30, 30.0, DT)
        with self.lock:
            if epoch != self.epoch or (check_id is not None and check_id != self.instr_id):
                return False
            if self.k < k0 - 4:
                self.chain.q = self.chain.q[: k0 - 4] + list(dense50)
            else:  # we fell behind while generating: start from the current frame
                self.chain.q = self.chain.q[: self.k + 1] + list(dense50)
            self.planned_end = len(self.chain.q) - 1
        return True

    def _plan_velocity_locked(self, k, window=25):
        """Pelvis xy velocity of the planned motion averaged over the `window` frames before frame k (m/s);
        0.5 s averages out the stride-to-stride speed oscillation of walking."""
        q = self.chain.q
        i1 = min(k, len(q) - 1)
        i0 = max(0, i1 - window)
        return (q[i1][:2] - q[i0][:2]) / max(1, i1 - i0) / DT

    def _ease_to_stand(self, at="end"):
        """Append (at='end') or blend in now (at='now') a short segment that decelerates into the default standing pose."""
        with self.lock:
            if self.down:
                return
            k_at = (self.k + SPLICE_LEAD) if at == "now" else self.queued_end()
            k_at = min(k_at, len(self.chain.q) - 1)
            qe = self.chain.q[k_at].copy()
            v = self._plan_velocity_locked(k_at)
        tgt = self.stand.copy()
        tgt[:2] = qe[:2] + v * 0.45  # come to rest a little ahead, as momentum carries the body
        tgt[2] = self.stand[2]
        tgt[3:7] = rpy_to_quat(0, 0, quat_to_rpy(qe[3:7])[2])
        self._splice(np.tile(tgt, (4, 1)), 6, k_at)  # 6 tokens = 0.8 s

    def _continue_momentum(self, at="end", v=None):
        """Keep walking in the current direction at the current speed (pass-through keyframe): appended at the end of
        the queue (at='end') or blended in 0.3 s from now, replacing the rest of the plan (at='now')."""
        with self.lock:
            if self.down:
                return
            k_at = (self.k + SPLICE_LEAD) if at == "now" else self.queued_end()
            k_at = min(k_at, len(self.chain.q) - 1)
            qe = self.chain.q[k_at].copy()
            v = self._plan_velocity_locked(k_at) if v is None else np.asarray(v, float)
        sp = float(np.linalg.norm(v))
        if sp > MAX_CONTINUE_SPEED:
            v = v * (MAX_CONTINUE_SPEED / sp)
        tgt = self.stand.copy()
        tgt[:2] = qe[:2] + v * CONTINUE_SEG_S
        tgt[3:7] = rpy_to_quat(0, 0, quat_to_rpy(qe[3:7])[2])
        tgt4 = np.tile(tgt, (4, 1))
        for jj in range(4):
            tgt4[jj, :2] += v * (jj - 3) / 30.0
        self._splice(tgt4, int(round(CONTINUE_SEG_S * 30 / 4)), k_at)

    def settle_loop(self):
        """If the planned motion is about to run out while the body is still moving:
        - an instruction is still being processed (Claude thinking) -> keep moving (momentum continuation), so the new
          plan can blend in from a moving state instead of the robot stopping to wait;
        - nothing pending -> ease into a standing stop instead of freezing mid-stride."""
        last_end, cont_s, cont_id = -1, 0.0, None
        while not self.stop_ev.is_set():
            time.sleep(0.05)
            with self.lock:
                qe, k = self.queued_end(), self.k
                speed = float(np.linalg.norm(self._plan_velocity_locked(qe))) if qe > 5 else 0.0
                down = self.down
                pending = self.instr is not None and not self.done
                iid = self.instr_id
            if iid != cont_id:
                cont_s, cont_id = 0.0, iid  # reset the continuation budget for each new instruction
            if down:
                continue
            # (a) a new instruction is pending and the robot is moving, but the rest of the old plan brakes to a stop
            #     within ~1.2 s: replace that braking with "keep going at the current velocity" (blended 0.3 s ahead)
            with self.lock:
                awaiting_first_reply = pending and not self.instr_kfs  # old plan still belongs to the previous instruction
            if awaiting_first_reply and cont_s < CONTINUE_MAX_S and getattr(self.args, "keep_moving", True):
                with self.lock:
                    v_now = self._plan_velocity_locked(min(k + SPLICE_LEAD, qe))
                    v_end = float(np.linalg.norm(self._plan_velocity_locked(qe, window=15)))
                sp_now = float(np.linalg.norm(v_now))
                if sp_now > 0.25 and v_end < 0.6 * sp_now and qe - k < 60:
                    self._continue_momentum(at="now", v=v_now)
                    cont_s += CONTINUE_SEG_S
                    continue
            if qe == last_end or not (k < qe <= k + SETTLE_WHEN_LEFT) or speed < 0.15:
                continue
            # (b) plan runs out while still moving: keep moving if something is pending, otherwise ease to a stop
            if pending and cont_s < CONTINUE_MAX_S and getattr(self.args, "keep_moving", True):
                self._continue_momentum(at="end")
                cont_s += CONTINUE_SEG_S
            else:
                self._ease_to_stand(at="end")
            last_end = qe  # the end we just handled (the queue now ends later, so the next extension is allowed)

    @staticmethod
    def _last_json(stdout):
        """CLI output: a single JSON object (--output-format json) or JSON lines (stream-json): return the result."""
        txt = stdout.strip()
        try:
            return json.loads(txt)
        except ValueError:
            res = None
            for line in txt.splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") == "result":
                    res = e
            if res is None:
                raise ValueError(f"no result in CLI output: {txt[-200:]}")
            return res

    def queued_end(self):
        """Last frame of real planned motion (excludes hold padding added by the control loop)."""
        return min(getattr(self, "planned_end", 7), len(self.chain.q) - 1)

    # ---------------- Claude thread ----------------
    def _to_ref_frame(self, kfd, rq, refq):
        dyaw = quat_to_rpy(refq[3:7])[2] - quat_to_rpy(rq[3:7])[2]
        c, s = math.cos(dyaw), math.sin(dyaw)
        Rm = np.array([[c, -s], [s, c]])
        q = self.stand.copy()
        q[0:3] = kfd["pos"]
        for n, a in kfd["j"].items():
            q[7 + self.J[n]] = float(np.clip(a, self.lo[self.J[n]], self.hi[self.J[n]]))
        q[:2] = Rm @ (q[:2] - rq[:2]) + refq[:2]
        rp = kfd.get("rp", [0.0, 0.0])
        q[3:7] = rpy_to_quat(rp[0], rp[1], kfd["yaw"] + dyaw)
        return q, Rm @ np.array(kfd["v"])

    def _from_robot_frame(self, kfd, anchor):
        """Keyframe given relative to `anchor` (a planned qpos in the reference frame): pos=[forward,left,z], yaw relative."""
        ay = quat_to_rpy(anchor[3:7])[2]
        c, s_ = math.cos(ay), math.sin(ay)
        Rm = np.array([[c, -s_], [s_, c]])
        q = self.stand.copy()
        q[:2] = anchor[:2] + Rm @ np.array(kfd["pos"][:2])
        q[2] = kfd["pos"][2]
        for n, a in kfd["j"].items():
            q[7 + self.J[n]] = float(np.clip(a, self.lo[self.J[n]], self.hi[self.J[n]]))
        rp = kfd.get("rp", [0.0, 0.0])
        q[3:7] = rpy_to_quat(rp[0], rp[1], ay + kfd["yaw"])
        return q, Rm @ np.array(kfd["v"])

    def _append(self, kfd, my_id, blend_now=False, anchor=None):
        with self.lock:
            if my_id != self.instr_id:
                return False
            if self.queued_end() <= self.k + 2 and self._mismatch_locked():
                self._resync_locked()
            epoch = self.epoch
            if blend_now and self.queued_end() > self.k + SPLICE_LEAD:
                k0 = self.k + SPLICE_LEAD  # cut the previous motion 0.3 s ahead and blend the new plan in from there
            else:
                k0 = max(self.queued_end(), self.k)
            ctx = self.chain._context(k0)
            if kfd.get("frame") == "robot":
                if anchor is None:  # all keyframes of one reply share the pose where the reply starts executing
                    anchor = self.chain.q[k0].copy()
                q, v = self._from_robot_frame(kfd, anchor)
            else:
                q, v = self._to_ref_frame(kfd, self.robot_qpos.copy(), self.chain.q[min(self.k, k0)].copy())
        tgt = np.tile(q, (4, 1))
        for jj in range(4):
            tgt[jj, :2] += v * (jj - 3) / 30.0
        dense30, _ = self.mb.inbetween(ctx, tgt, int(round(kfd["dt"] * 30 / 4)))
        dense50 = self.chain._resample(dense30, 30.0, DT)
        with self.lock:
            if my_id != self.instr_id or epoch != self.epoch:
                return False  # interrupted while generating
            if self.k < k0 - 4:  # normal case: splice at the context start (replaces any hold padding)
                k_start = k0 - 4
                self.chain.q = self.chain.q[: k0 - 4] + list(dense50)
            else:  # queue ran dry while generating: robot is holding the context pose -> start now
                k_start = self.k + 1
                self.chain.q = self.chain.q[: self.k + 1] + list(dense50)
            self.planned_end = len(self.chain.q) - 1
            self.on_segment(kfd, k_start, self.planned_end)
            entry = {**kfd, "until_t": round((len(self.chain.q) - 1) * DT, 2)}
            if kfd.get("frame") == "robot":  # world-frame position for markers / logs
                entry["pos_world_ref"] = [round(float(x), 2) for x in q[:2]]
            self.queued_kf.append(entry)
            self.instr_kfs.append(entry)
        self._last_anchor = anchor
        return True

    def llm_loop(self):
        while not self.stop_ev.is_set():
            with self.lock:
                active = self.instr is not None and not self.done
                queued_left = self.queued_end() * DT - self.k * DT
                fresh = not self.instr_kfs
            if not active or (queued_left > self.args.queue_s and not fresh) or self.walking():
                self.wake.wait(0.05)
                self.wake.clear()
                continue
            with self.lock:
                my_id, instr, hist = self.instr_id, self.instr, self.history[-3:]
                rq, k = self.robot_qpos.copy(), self.k
                kfs_so_far = [{kk: e[kk] for kk in ("iface", "dt", "pos", "yaw", "rp", "v", "j") if kk in e} for e in self.instr_kfs]
                queued_until = max(self.queued_end() * DT, k * DT)
            r, p, y = quat_to_rpy(rq[3:7])
            with self.lock:
                bh = {n: round(float(self.rob.d.xpos[self.rob.m.body(b).id][2]), 2) for n, b in BODY_PARTS.items()}
                down = self.down
            obs = {
                "t": round(k * DT, 2),
                "current_instruction": instr,
                "earlier_instructions": hist,
                "robot": {
                    "down": down,
                    "pelvis": [round(float(x), 2) for x in rq[:3]],
                    "pelvis_rpy": [round(r, 2), round(p, 2), round(y, 2)],
                    "vel_xy": [round(float(x), 2) for x in self.vel],
                    "body_part_heights": bh,
                    "motion_now": "moving" if float(np.linalg.norm(self.vel)) > 0.15 else "still",
                    "joints": {n: round(float(v), 2) for n, v in zip(self.jn, rq[7:])},
                },
                "queued_motion_ends_at_t": round(queued_until, 2),
                "keyframes_already_queued_for_this_instruction": kfs_so_far,
                "last_reply_latency_s": self.last_lat,
            }
            t0 = time.time()
            self.thinking_since = t0
            try:
                obs = self.augment_obs(obs)
                proc, stdin_text = self.spawn_claude(obs)
                if stdin_text is not None:
                    threading.Thread(target=lambda p=proc, s_=stdin_text: (p.stdin.write(s_), p.stdin.close()), daemon=True).start()
                bufs = {"out": [], "err": []}  # drain both pipes continuously (large stream-json output must not block)
                readers = [
                    threading.Thread(target=lambda f=f, b=b: b.append(f.read()), daemon=True)
                    for f, b in ((proc.stdout, bufs["out"]), (proc.stderr, bufs["err"]))
                ]
                for r in readers:
                    r.start()
                while proc.poll() is None:  # a newer instruction cancels this call immediately
                    if my_id != self.instr_id:
                        proc.kill()
                        break
                    if time.time() - t0 > CLAUDE_TIMEOUT_S:
                        proc.kill()
                        raise subprocess.TimeoutExpired(self.cmd[0], CLAUDE_TIMEOUT_S)
                    time.sleep(0.02)
                for r in readers:
                    r.join(timeout=5)
                stdout, stderr = "".join(bufs["out"]), "".join(bufs["err"])
                if my_id != self.instr_id:
                    self.thinking_since = None
                    self.log.append({"t": round(self.k * DT, 2), "event": "claude_cancelled", "after_s": round(time.time() - t0, 2)})
                    continue
                pr = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
                out = self._last_json(pr.stdout)
                res = self.parse_result(out)
                kfs, say, done = parse_reply(res, set(self.jn))
                cost = out.get("total_cost_usd", 0.0) or 0.0
                if out.get("is_error") or kfs is None:
                    say = f"(error: Claude returned no usable keyframes: {res.strip()[:160]})"
            except subprocess.TimeoutExpired:
                kfs, say, done, cost = None, f"(error: Claude call timed out after {CLAUDE_TIMEOUT_S} s - check network/login)", False, 0.0
            except Exception as e:
                kfs, say, done, cost = None, f"(error: {str(e)[:160]} {(locals().get('pr').stderr[-160:] if locals().get('pr') else '')})", False, 0.0
            finally:
                self.thinking_since = None
            lat = time.time() - t0
            self.last_lat = round(lat, 1)
            first_reply = not kfs_so_far
            n_ok, self._last_anchor = 0, None
            for i, kfd in enumerate(kfs or []):
                n_ok += self._append(kfd, my_id, blend_now=(first_reply and i == 0), anchor=self._last_anchor)
            with self.lock:
                stale = my_id != self.instr_id
                if not stale and done and not getattr(self, "_incomplete", False):
                    self.done = True
            self.log.append(
                {
                    "t": round(self.k * DT, 2),
                    "event": "claude",
                    "latency_s": round(lat, 2),
                    "n_kf": n_ok,
                    "say": say,
                    "done": done,
                    "stale": stale,
                    "cost": cost,
                    "kf": kfs,
                }
            )
            if not stale:
                self._say(f"[t={self.k * DT:5.1f}s] Claude ({lat:.1f}s{getattr(self, 'say_tag', '')}): {say}  [{n_ok} keyframe(s){', done' if done else ''}]")
            if kfs is None and not stale:
                time.sleep(2.0)  # back off on errors instead of hammering a failing endpoint

    # ---------------- 50 Hz real-time control loop ----------------
    def control_step(self):
        with self.lock:
            while len(self.chain.q) < self.k + 16:
                self.chain.q.append(self.chain.q[-1].copy())  # queue empty -> hold last pose
            self.pre_step(self.k)
            k = self.k
            lo = max(0, k - 10)
            ref = self.chain.reference(lo, k + 60)
            if getattr(self, "pos_fb", 0) and not self.down:
                self._pos_feedback(ref, k - lo)
        self.rob.step(ref.goal(k - lo, self.rob.q0))
        d = self.rob.d
        with self.lock:
            self.k, self.robot_qpos, self.vel = k + 1, self.rob_qpos(), d.qvel[:2].copy()
            self.hist.append(self.robot_qpos.copy())
            if self.k % 5 == 0:
                self.trace = getattr(self, "trace", []) + [
                    (round(self.k * DT, 2), float(d.qpos[0]), float(d.qpos[1]), float(np.linalg.norm(d.qvel[:2])), float(quat_to_rpy(d.qpos[3:7])[2]))
                ]
        r, p, _ = quat_to_rpy(d.qpos[3:7])
        t = self.k * DT
        if not self.down and self.rob.fallen():
            self.down, self.down_since = True, t
            self.log.append({"t": round(t, 2), "event": "down"})
            self._say(f"[t={t:5.1f}s] robot is DOWN (pelvis z={d.qpos[2]:.2f} m) - still listening; try e.g. 'get up'")
        elif self.down and d.qpos[2] > 0.68 and abs(r) < 0.3 and abs(p) < 0.3:
            took = t - self.down_since
            self.down = False
            self.getups.append(took)
            self.log.append({"t": round(t, 2), "event": "up", "took_s": round(took, 2)})
            self._say(f"[t={t:5.1f}s] robot is back UP after {took:.1f} s on the ground")
        return False

    def _pos_feedback(self, ref, k):
        """The tracker only sees root velocity/height, so position & heading lag never close by themselves.
        Outer loop: add a clipped velocity proportional to the (reference - actual) pose error."""
        dq = self.rob.d.qpos
        tgt = ref.root_pos[k, :2].copy()
        if getattr(self, "fb_clip", None):
            tgt = self.fb_clip(tgt)  # e.g. never pull the pelvis into furniture
        e = tgt - dq[:2]
        ey = (quat_to_rpy(ref.root_quat[k])[2] - quat_to_rpy(dq[3:7])[2] + math.pi) % (2 * math.pi) - math.pi
        td = getattr(self, "pos_fb_td", 0.0)
        if td:  # brake for the distance the body will still coast (tracker lag): prevents overshooting the stance
            e = e - np.clip(td * (self.rob.d.qvel[:2] - ref.root_lin_vel[k : k + 12, :2].mean(0)), -0.3, 0.3)
        yw = quat_to_rpy(dq[3:7])[2]
        c, s = math.cos(yw), math.sin(yw)
        el = np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1]])  # error in the robot heading frame
        vl = el * np.array([self.pos_fb, self.pos_fb * getattr(self, "pos_fb_lat", 1.0)])  # tracker is lazier sideways
        v = np.array([c * vl[0] - s * vl[1], s * vl[0] + c * vl[1]])
        n = float(np.linalg.norm(v))
        if n > self.pos_fb_vmax:
            v *= self.pos_fb_vmax / n
        w = float(np.clip(self.pos_fb * getattr(self, "yaw_fb", 1.0) * ey, -0.5, 0.5))
        ref.root_lin_vel = ref.root_lin_vel.copy()
        ref.root_ang_vel = ref.root_ang_vel.copy()
        ref.root_lin_vel[k : k + 12, :2] += v
        ref.root_ang_vel[k : k + 12, 2] += w
        self.fb_err = (float(np.linalg.norm(e)), float(ey))

    def manual_reset(self):
        with self.lock:
            self.rob.reset(self.stand[:3], self.stand[3:7], self.stand[7:])
            self.chain = KeyframeChain(self.mb, self.stand)
            self.k, self.instr, self.done = 0, None, True
            self.instr_id += 1
            self.epoch += 1
            self.planned_end = 7
            self.instr_kfs = []
            self.robot_qpos = self.stand.copy()
            self.fallen = False
            self.down, self.down_since = False, None
            self.hist.extend([self.stand.copy()] * 12)
        self.reset_clock = True
        self._say("reset: standing at the origin, facing +x")

    def draw_markers(self, viewer):
        """Green spheres at queued keyframe pelvis targets (world frame as Claude specified them)."""
        import mujoco

        scn = viewer.user_scn
        scn.ngeom = 0
        with self.lock:
            kfs = [e for e in self.instr_kfs if e["until_t"] >= self.k * DT][-6:]
        for e in kfs:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.05, 0, 0]),
                np.array([*(e.get("pos_world_ref") or e["pos"][:2]), 0.05]),
                np.eye(3).flatten(),
                np.array([0.2, 0.9, 0.3, 0.7]),
            )
            scn.ngeom += 1

    def run(self):
        th = threading.Thread(target=self.llm_loop, daemon=True)
        th.start()
        threading.Thread(target=self.settle_loop, daemon=True).start()
        a = self.args
        if a.headless:
            script = sorted((float(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in a.script)
            T = int(a.duration / DT)
            start = time.perf_counter()
            for k in range(T):
                while script and script[0][0] <= k * DT:
                    t_s, txt = script.pop(0)
                    if txt == "__push__":  # test hook: topple the robot
                        with self.lock:
                            self.rob.d.qvel[0:2] += np.array([3.0, 1.5])
                            self.rob.d.qvel[3:5] += np.array([9.0, 6.0])
                        self._say(f"[t={k * DT:5.1f}s] (test) pushing the robot over")
                        continue
                    self._say(f"[t={k * DT:5.1f}s] OPERATOR: {txt}")
                    self.submit(txt)
                self.control_step()
                sl = start + (k + 1) * DT - time.perf_counter()
                if sl > 0:
                    time.sleep(sl)
            wall = time.perf_counter() - start
            self.stop_ev.set()
            os.makedirs(OUT, exist_ok=True)
            self.rob.save_video(os.path.join(OUT, "text2motion.mp4"))
            json.dump(self.log, open(os.path.join(OUT, "text2motion_log.json"), "w"), indent=1, default=str)
            json.dump(getattr(self, "trace", []), open(os.path.join(OUT, "text2motion_trace.json"), "w"))
            cost = sum(e.get("cost", 0) for e in self.log)
            print(f"sim {self.k * DT:.1f}s / wall {wall:.1f}s (RTF {self.k * DT / wall:.2f}), cost ${cost:.3f}; video -> {OUT}/text2motion.mp4")
            return
        import mujoco.viewer

        inputs = queue.Queue()

        def read_stdin():
            print(
                "\nType instructions for the robot (e.g. 'walk forward two meters', 'turn left and wave'); 'stop' halts, 'reset' teleports it back to standing, 'quit' exits. After a fall it keeps listening (try 'get up')."
            )
            while not self.stop_ev.is_set():
                try:
                    line = input("> ")
                except EOFError:
                    line = "quit"
                inputs.put(line)
                if line.strip().lower() in ("quit", "exit"):
                    break

        threading.Thread(target=read_stdin, daemon=True).start()
        with mujoco.viewer.launch_passive(self.rob.m, self.rob.d) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.rob.pelvis
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.5, 120, -15
            start, k = time.perf_counter(), 0
            while viewer.is_running() and not self.stop_ev.is_set():
                while not inputs.empty():
                    line = inputs.get()
                    if line.strip().lower() in ("quit", "exit"):
                        self.stop_ev.set()
                        break
                    if line.strip().lower() == "reset":
                        self.manual_reset()
                        start, k = time.perf_counter(), 0
                        continue
                    self.submit(line)
                self.control_step()
                k += 1
                if k % 2 == 0:
                    self.draw_markers(viewer)
                    viewer.sync()
                sl = start + k * DT - time.perf_counter()
                if sl > 0:
                    time.sleep(sl)
                elif sl < -0.5:  # fell behind badly (e.g. window dragged): resync the clock
                    start = time.perf_counter() - k * DT
        self.stop_ev.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet-5.6", choices=list(MODELS))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--queue-s", type=float, default=6.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument(
        "--no-keep-moving",
        dest="keep_moving",
        action="store_false",
        help="finish the previous motion (stopping at its end) instead of continuing while Claude thinks",
    )
    ap.add_argument("--script", nargs="*", default=[], help='headless: "t_seconds:instruction" ...')
    ap.add_argument("--duration", type=float, default=30.0)
    Demo(ap.parse_args()).run()


if __name__ == "__main__":
    main()
