"""Naturalness of carrying walks: python -m bench.gait SEED  (VID=path, TR=npz path). Picks nothing: right hand in the carry pose, gripper closed.
Legs: backward 0.7 m, forward 1.1 m, sideways 0.45 m. Metrics are over the main walking part of each leg."""

import json
import math
import os
import sys

import numpy as np

import g1.robot as GL
from bench import common as B
from g1.skills import Skills
from g1.tracker import DT, quat_to_rpy

seed = int(sys.argv[1])
VID, TR = os.environ.get("VID"), os.environ.get("TR")
d = B.make_demo(seed, bool(VID))
d.fb_clip = lambda p: np.array(p, float)
if VID:
    d.rob._grab()
    d.rob.cam.distance, d.rob.cam.elevation, d.rob.cam.azimuth = 2.6, -10, 90
sk = Skills(d, lambda s: B.run(d, max(s, DT)), lambda s: None)
sk.my_id = d.instr_id
D, m = d.rob.d, d.rob.m
F = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
TB = m.body("torso_link").id
tr = []
o = d.control_step


def cs():
    o()
    y = quat_to_rpy(D.qpos[3:7])
    R = GL.rot2(-y[2])
    q = d.chain.q[min(d.k, len(d.chain.q) - 1)]
    h = D.site_xpos[d.rob.tcp["right"]]
    hl = D.site_xpos[d.rob.tcp["left"]]
    ty = quat_to_rpy(D.xquat[TB])
    r = lambda p: np.r_[R @ (p[:2] - D.qpos[:2]), p[2]]
    tr.append(
        np.r_[D.qpos[:3], y, D.xpos[F[0]], D.xpos[F[1]], r(h), r(hl), ty, q[:3], d.rob.ovr_w]
    )  # 0:3 pel 3:6 rpy 6:9 lf 9:12 rf 12:15 hand 15:18 lhand 18:21 torso 21:24 ref


d.control_step = cs


def stats(T, u):
    f = T[:, :2] @ u
    v = np.gradient(f, DT)
    s0 = np.flatnonzero(np.abs(f - f[0]) > 0.05)[0]
    e0 = np.flatnonzero(np.abs(f - f[-1]) > 0.05)[-1]
    W = T[s0 : e0 + 1]
    vv = np.convolve(v, np.ones(10) / 10, "same")[s0 : e0 + 1]
    L = []
    for i in (6, 9):
        p = T[:, i : i + 2]
        w = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] / DT
        st = w < 0.12
        last = None
        k = 0
        while k < len(p):
            j = k
            while j < len(p) and st[j]:
                j += 1
            if j - k >= 3:
                c = p[k:j].mean(0)
                if last is not None and np.linalg.norm(c - last) > 0.03:
                    L.append(100 * np.linalg.norm(c - last))
                last = c
            k = max(j, k + 1)
    hp = lambda x: x - np.array([np.convolve(np.pad(c, 25, "edge"), np.ones(51) / 51, "valid") for c in x.T]).T
    return {
        "s": round(len(W) * DT, 1),
        "v": round(float(np.abs(vv).mean()), 2),
        "stopgo%": round(100 * float((np.abs(vv) < 0.3 * np.abs(vv).mean()).mean())),
        "v_cv": round(float(vv.std() / np.abs(vv).mean()), 2),
        "back%": round(100 * float((vv * np.sign(f[-1] - f[0]) < -0.02).mean())),
        "hand_cm": round(100 * float(np.linalg.norm(hp(W[:, 12:15]).std(0))), 1),
        "hand_rng": round(100 * float(np.ptp(W[:, 12:15], 0).max())),
        "torso_deg": round(math.degrees(float(np.linalg.norm(hp(W[:, 18:20]).std(0)))), 1),
        "pitch": round(math.degrees(W[:, 19].mean())),
        "bob_cm": round(100 * float(np.ptp(W[:, 2])), 1),
        "lift_cm": round(100 * float(max(np.ptp(T[:, 8]), np.ptp(T[:, 11])))),
        "stride": round(float(np.mean(L or [0]))),
        "smax": round(max(L, default=0)),
        "n": len(L),
        "limp": round(abs(float(np.ptp(T[:, 8]) - np.ptp(T[:, 11]))) / max(1e-3, float(np.ptp(T[:, 8]) + np.ptp(T[:, 11]))), 2),
    }


B.run(d, 0.5)
d._cmd_pel = (np.zeros(2), 0.0)
sk.stance = (np.zeros(2), 0.0)
rng = np.random.default_rng(seed)
sk.move_hand([0.30, -0.15, 0.90], 1.6, 0.3, grip={"right": "close"})
R = {}
at = np.zeros(2)
J = rng.uniform(-0.1, 0.1, 3)
for name, mv in (("back", [-0.7 + J[1], 0]), ("fwd", [1.1 + J[0], 0]), ("side", [0, 0.45 + J[2]])):
    at = at + mv
    n0 = len(tr)
    d.wk = len(tr)
    sk.stance = (at.copy(), 0.0)
    try:
        sk.send([{"dt": 2.1, "carry": True}], 0.2)
    except Exception as e:
        R[name] = str(e)
        break
    T = np.array(tr[n0:])
    u = np.array(mv) / np.linalg.norm(mv)
    R[name] = {**stats(T, u), "err": np.round(100 * (D.qpos[:2] - at)).astype(int).tolist(), "tot_s": round(len(T) * DT, 1)}
print(json.dumps({"seed": seed, "down": d.down, **R}), flush=True)
if TR:
    np.savez(TR, tr=np.array(tr))
if VID:
    d.rob.save_video(VID)
os._exit(0)
