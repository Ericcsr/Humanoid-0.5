"""Squat ability: python -m bench.squat Z PITCH FWD  -> stand still, squat to pelvis height Z (torso pitch PITCH rad), hold 4 s, stand up."""

import json
import os
import sys

import numpy as np

from bench import common as B
from g1.tracker import DT, quat_to_rpy

z, pit = float(sys.argv[1]), float(sys.argv[2])
T = float(sys.argv[3]) if len(sys.argv) > 3 else 2.13
VID = os.environ.get("VID")
d = B.make_demo(1, bool(VID))
D = d.rob.d
q = lambda: D.qpos
if VID:
    d.rob._grab()
    d.rob.cam.azimuth, d.rob.cam.elevation = 90, -8
B.run(d, 0.6)
d._cmd_pel = (np.zeros(2), 0.0)
tr = []
o = d.control_step


def cs():
    o()
    r = quat_to_rpy(q()[3:7])
    tb = quat_to_rpy(D.xquat[d.rob.m.body("torso_link").id])
    tr.append([*q()[:3], r[1], tb[1], np.linalg.norm(D.qvel[:2]), D.site_xpos[d.rob.tcp["right"]][2], D.xpos[d.rob.m.body("right_shoulder_pitch_link").id][2]])


d.control_step = cs
n = lambda: len(tr)
W = 0.0
from g1.tracker import rpy_to_quat

d.rob.fallen = lambda: D.qpos[2] < 0.2
base = [None]


def sq(z, p, w):
    j, dx = d._squat_pose(z, p, w)
    c = d.chain.q
    a = c[-1].copy()
    b = a.copy()
    base[0] = a[0] if base[0] is None else base[0]
    b[0] = base[0] + dx
    b[2] = z
    pp = quat_to_rpy(a[3:7])[1]
    for k_, v in j.items():
        b[7 + d.J[k_]] = v
    print({k_: round(v, 2) for k_, v in j.items() if "right" not in k_}, round(dx, 3), file=sys.stderr)
    for i in range(1, int(T / DT) + 1):
        s = i / int(T / DT)
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        x = a + s * (b - a)
        x[3:7] = rpy_to_quat(0, pp + s * (p - pp), 0)
        c.append(x)
    d.planned_end = len(c) - 1


K = {"yaw": 0, "v": [0, 0], "j": {}, "frame": "world"}
sq(z, pit, W)
B.run(d, T + 1.5)
i = n()
B.run(d, 3)
t = np.array(tr[i:])
h = {
    "z": t[:, 2].mean(),
    "zsd": t[:, 2].std(),
    "x": t[:, 0].mean(),
    "xr": np.ptp(t[:, 0]),
    "pitch": t[:, 3].mean(),
    "torso": t[:, 4].mean(),
    "v": t[:, 5].mean(),
    "shoulder": t[:, 7].mean(),
}
sq(0.76, 0, 0)
B.run(d, T + 2)
print(
    json.dumps(
        {
            "cmd": [z, pit],
            **{k: round(float(v), 3) for k, v in h.items()},
            "up_z": round(float(q()[2]), 3),
            "up_x": round(float(q()[0]), 3),
            "down": d.down,
            "zmin": round(min(x[2] for x in tr), 3),
        }
    ),
    flush=True,
)
if VID:
    d.rob.save_video(VID)
os._exit(0)
