"""Stance accuracy + stride of the small-step walks between random stances at both tables: python -m bench.walk SEED"""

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
d = B.make_demo(seed)
sk = Skills(d, lambda s: B.run(d, max(s, DT)), lambda s: None)
sk.my_id = d.instr_id
D, m = d.rob.d, d.rob.m
F = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
tr = []
o = d.control_step


def cs():
    o()
    tr.append(np.r_[D.xpos[F[0]][:2], D.xpos[F[1]][:2]])


d.control_step = cs
B.run(d, 0.5)
rng = np.random.default_rng(seed)
E = []
tm = []
for ti in (0, 0, 1, 1, 0):
    t = GL.TABLES[ti]
    pel, yaw = GL.table_world(t, 0.12 - 0.36, rng.uniform(-0.36, 0.36) + 0.12), t["yaw"]
    t0 = d.k
    try:
        sk.go(pel, yaw)
    except Exception as ex:
        E.append(str(ex))
        break
    e = GL.rot2(-yaw) @ (D.qpos[:2] - pel)
    E.append(
        [round(100 * float(e[0]), 1), round(100 * float(e[1]), 1), round(math.degrees((quat_to_rpy(D.qpos[3:7])[2] - yaw + math.pi) % (2 * math.pi) - math.pi))]
    )
    tm.append(round((d.k - t0) * DT))
st = B.strides(np.array(tr))
print(
    json.dumps({"seed": seed, "err": E, "s": tm, "stride": [round(float(np.mean(st))), round(float(np.percentile(st, 95))), round(max(st))], "down": d.down}),
    flush=True,
)
os._exit(0)
