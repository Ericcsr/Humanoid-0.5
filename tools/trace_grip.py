"""python -m tools.trace_grip SEED T0 T1 "cmd"...: gripper orientation, finger contacts and nearest-object pose (two-table run)"""

import os
import runpy
import sys

import numpy as np

import g1.locomanip as L
from g1.tracker import DT

t0, t1 = float(sys.argv[2]), float(sys.argv[3])
C = L.LocoManipDemo
o = C.control_step


def cs(s):
    o(s)
    t = s.k * DT
    if s.k % 10 == 0 and t0 < t < t1:
        D, m = s.rob.d, s.rob.m
        i = s.rob.tcp["right"]
        tc = D.site_xpos[i]
        R = D.site_xmat[i].reshape(3, 3)
        n = min(s.obj_ids, key=lambda n: np.linalg.norm(D.xpos[s.obj_ids[n]] - tc))
        b = s.obj_ids[n]
        nm = lambda g: m.body(m.geom_bodyid[g]).name
        con = []
        for c in D.contact[: D.ncon]:
            a = (nm(c.geom1), nm(c.geom2))
            if any(x == n or "right_" in x and "ankle" not in x for x in a):
                con.append(f"{a[0].replace('right_', '')}[{c.geom1}]~{a[1].replace('right_', '')} d{c.dist * 1000:.1f}")
        print(
            round(t, 1),
            "x",
            R[:, 0].round(2),
            "y",
            R[:, 1].round(2),
            "tcp",
            tc.round(3),
            n,
            D.xpos[b].round(3),
            "zz",
            round(D.xmat[b][8], 2),
            "g",
            round(s.rob.grip_width("right"), 3),
            round(s.rob.grip_cmd["right"], 3),
            sorted(set(con)),
            flush=True,
        )


C.control_step = cs
seed, cmds = sys.argv[1], sys.argv[4:]
sys.argv = ["bench.commands", seed, *cmds]
os.environ["V"] = "1"
runpy.run_module("bench.commands", run_name="__main__")
