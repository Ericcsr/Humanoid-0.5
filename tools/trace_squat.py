"""python -m tools.trace_squat SEED "cmd"...: squat trace - object/hand in the pelvis frame, leg contacts with the low table"""

import os
import runpy
import sys

import numpy as np

import g1.locomanip as L
import g1.robot as GL
from g1.tracker import DT, quat_to_rpy

C = L.LocoManipDemo
o = C.control_step


def cs(s):
    o(s)
    D, m = s.rob.d, s.rob.m
    if s.k % 25 == 0 and s._cmd_z < 0.68:
        y = quat_to_rpy(D.qpos[3:7])
        R = GL.rot2(-y[2])
        ik = s.ik["right"]
        T = m.geom("table_top3").id
        rel = lambda p: np.r_[R @ (p[:2] - D.qpos[:2]), p[2]].round(3)
        con = sorted({m.body(m.geom_bodyid[a + b - T]).name for a, b in ((c.geom1, c.geom2) for c in D.contact[: D.ncon]) if T in (a, b)} - set(s.obj_ids))
        ft = np.mean([D.xpos[m.body(f"{x}_ankle_roll_link").id] for x in ("left", "right")], 0)
        print(
            round(s.k * DT, 1),
            "depth pel",
            round(GL.table_local(GL.TABLE3, D.qpos[:2])[0], 3),
            "feet",
            round(GL.table_local(GL.TABLE3, ft)[0], 3),
            "z",
            round(D.qpos[2], 2),
            "yaw err",
            round(y[2] - GL.TABLE3["yaw"], 2),
            "goal",
            rel(ik.goal),
            "tcp",
            rel(D.site_xpos[s.rob.tcp["right"]]),
            "unr",
            round(getattr(ik, "target_err_cm", 0), 1),
            "st",
            s._stand_n,
            con,
            flush=True,
        )


C.control_step = cs
seed, cmds = sys.argv[1], sys.argv[2:]
sys.argv = ["bench.commands", seed, *cmds]
os.environ["V"] = "1"
runpy.run_module("bench.commands", run_name="__main__")
