"""Free full-body motion and the hand-over to/from the hand interface, no Claude: python -m bench.body SEED CASE (VID=)."""

import json
import os
import sys

import numpy as np

from bench import common as B
from g1.skills import Skills
from g1.tracker import DT, quat_to_rpy

seed, case = int(sys.argv[1]), sys.argv[2]
VID = os.environ.get("VID")
d = B.make_demo(seed, bool(VID))
D = d.rob.d
if VID:
    d.rob._grab()
    d.rob.cam.distance, d.rob.cam.elevation, d.rob.cam.azimuth = 3.2, -20, 200
said = []
sk = Skills(d, lambda s: B.run(d, max(s, DT)), said.append)
hi = {"z": [9, 0], "lh": 0.0, "rh": 0.0, "fell": False}
o = d.control_step


def cs():
    o()
    hi["z"] = [min(hi["z"][0], D.qpos[2]), max(hi["z"][1], D.qpos[2])]
    hi["fell"] |= d.down
    hi["lh"], hi["rh"] = max(hi["lh"], D.site_xpos[d.rob.tcp["left"]][2]), max(hi["rh"], D.site_xpos[d.rob.tcp["right"]][2])


d.control_step = cs


def body(kfs, frame="robot", settle=1.0):
    d._blocked = None
    anchor = None
    n = 0
    for i, k in enumerate(kfs):
        k = {"yaw": 0.0, "rp": [0.0, 0.0], "v": [0.0, 0.0], "j": {}, "frame": frame, "iface": "body", "pos": [0, 0, 0.76], **k}
        n += d._append(k, d.instr_id, blend_now=False, anchor=anchor)
        anchor = d._last_anchor
    B.run(d, max(0, d.queued_end() - d.k) * DT + settle)
    return n


def wave(s):
    sg = 1 if s == "left" else -1
    return [{"dt": 0.8, "j": {f"{s}_shoulder_pitch": -2.6, f"{s}_shoulder_roll": 0.35 * sg, f"{s}_elbow": e}} for e in (0.2, 0.9, 0.2, 0.9)] + [{"dt": 1.2}]


SQ = [
    {"dt": 1.6, "pos": [0, 0, 0.5], "j": {f"{s}_{n}": v for s in ("left", "right") for n, v in (("hip_pitch", -1.4), ("knee", 2.0), ("ankle_pitch", -0.75))}},
    {"dt": 1.6},
]


def cmd(t):
    d.instr = t
    r = sk.run(t, d.instr_id)
    return bool(r)


def pose():
    return [round(float(x), 2) for x in (*D.qpos[:2], quat_to_rpy(D.qpos[3:7])[2])]


B.run(d, 0.5)
R = {"seed": seed, "case": case}
if case == "gesture":
    body(wave("right"))
    R["wave_r"] = round(hi["rh"], 2)
    body(wave("left"))
    R["wave_l"] = round(hi["lh"], 2)
    body(SQ)
    R["squat_z"] = round(hi["z"][0], 2)
    body([{"dt": 1.6, "rp": [0, 0.6], "pos": [-0.1, 0, 0.72], "j": {"left_hip_pitch": -0.8, "right_hip_pitch": -0.8}}, {"dt": 1.6}])
    R["pose"] = pose()
    R["then_pick"] = cmd("put the green can on the pink disk")
elif case == "walk":  # world-frame loop through the free space between the tables: ends (-0.6, 0.6)
    P = [(-0.3, 0.5, 2.2), (-0.7, 0.9, 2.6), (-1.3, 0.6, -2.6), (-1.4, -0.2, -1.6), (-0.7, -0.6, 0.0), (-0.2, 0.0, 0.0)]
    for i, (x, y, w) in enumerate(P):
        nx = P[min(i + 1, len(P) - 1)]
        v = [(nx[0] - x) * 0.4, (nx[1] - y) * 0.4] if i < len(P) - 1 else [0, 0]
        body([{"dt": 2.0, "pos": [x, y, 0.76], "yaw": w, "v": v}], "world", 0.0 if i < len(P) - 1 else 1.5)
        R.setdefault("err_cm", []).append(round(100 * float(np.hypot(D.qpos[0] - x, D.qpos[1] - y))))
    R["pose"] = pose()
    R["blocked_n"] = body([{"dt": 2.0, "pos": [1.0, 0, 0.76]}, {"dt": 2.0, "pos": [2.0, 0, 0.76]}, {"dt": 2.0, "pos": [3, 0, 0.76]}])
    R["blocked"], R["stop"] = d._blocked, pose()
    R["then_pick"] = cmd("put the red cube on the green disk")
elif case == "carry":  # gesture with an object in the hand, next to the table, then put it down
    R["pick"] = cmd("pick up the red cube")
    body(wave("left"))
    R["wave_l"], R["still_held"] = round(hi["lh"], 2), sk.holding()
    R["pose"] = pose()
    hi["rh"] = 0
    body([{"dt": 1.6, "j": {"right_shoulder_pitch": -2.4, "right_elbow": 0.3}}, {"dt": 1.6, "j": {"left_shoulder_pitch": -2.4}}])
    R["raised"], R["held2"] = round(hi["rh"], 2), sk.holding()
    R["place"] = cmd("put it on the green disk")
elif case == "low":  # from the squat at the low table (hand over it) straight into a gesture
    R["pick"] = cmd("put the pink can on the purple disk")
    R["z"] = round(float(D.qpos[2]), 2)
    body(wave("right"))
    R["wave_r"], R["pose"] = round(hi["rh"], 2), pose()
    R["then"] = cmd("put the green can on the pink disk")
elif case == "cheer":  # object swung overhead, held there, lowered, then a walk and a place
    n = "green_can" if seed % 2 == 0 else "red_cube"
    R["pick"] = cmd(f"pick up the {n.replace('_', ' ')}")
    A = "right_shoulder_pitch right_shoulder_roll right_elbow left_shoulder_pitch left_shoulder_roll left_elbow".split()
    log = R["held"] = []
    rel = lambda: D.site_xmat[d.rob.tcp["right"]].reshape(3, 3).T @ (D.xpos[d.obj_ids[n]] - D.site_xpos[d.rob.tcp["right"]]) * 100
    chk = lambda t: log.append((t, round(d.k * DT), sk.holding().get("right") == n, rel().round(1).tolist()))  # cm in the hand frame (x = along the fingers)
    J = lambda *v: dict(zip(A, v))
    chk("picked")
    for i, k in enumerate(
        [{"dt": 1.4, "j": J(-2.5, -0.5, 0.3, -2.5, 0.5, 0.3)}, *[{"dt": 0.8, "j": J(-2.6, -0.5, e, -2.6, 0.5, e)} for e in (0.9, 0.2, 0.9, 0.2)]]
    ):
        body([k], settle=0)
        chk(f"swing{i}")
    B.run(d, 20)
    chk("20 s overhead")
    body([{"dt": 1.6, "j": J(0.2, -0.2, 0.9, 0.2, 0.2, 0.6)}])
    chk("lowered")
    R["place"] = cmd("put it on the pink disk")
R.update(
    fell=hi["fell"],
    off=[k for k in d.events if "knocked" in k],
    t=round(d.k * DT),
    said=[s for s in said if "error" in s],
    iface=[e["to"] for e in d.log if e.get("event") == "interface"],
)
print(json.dumps(R), flush=True)
if VID:
    d.rob.save_video(VID)
os._exit(0)
