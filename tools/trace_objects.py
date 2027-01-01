"""python -m tools.trace_objects SEED "cmd"...: reports whenever an object that is not held tips, moves or is touched by the robot"""

import os
import runpy
import sys

import g1.locomanip as L
from g1.tracker import DT

C = L.LocoManipDemo
o = C.control_step
last = {}


def cs(s):
    o(s)
    D, m = s.rob.d, s.rob.m
    nm = lambda g: m.body(m.geom_bodyid[g]).name
    for n, b in s.obj_ids.items():
        T = sorted({nm(c.geom1 if nm(c.geom2) == n else c.geom2) for c in D.contact[: D.ncon] if n in (nm(c.geom1), nm(c.geom2))} - {"world", n})
        st = (round(float(D.xmat[b][8]), 0), tuple(T))
        if last.get(n) != st:
            last[n] = st
            tc = D.site_xpos[s.rob.tcp["right"]]
            if s.k > 50:
                print(
                    round(s.k * DT, 1),
                    n,
                    D.xpos[b].round(3),
                    "zz",
                    round(D.xmat[b][8], 2),
                    "touch",
                    T,
                    "tcp",
                    tc.round(3),
                    "pel",
                    D.qpos[:2].round(2),
                    "grip",
                    round(s.rob.grip_cmd["right"], 2),
                    "st",
                    s._stand_n,
                    flush=True,
                )


C.control_step = cs
seed, cmds = sys.argv[1], sys.argv[2:]
sys.argv = ["bench.commands", seed, *cmds]
os.environ["V"] = "1"
runpy.run_module("bench.commands", run_name="__main__")
