"""Both arms at once: python -m bench.dual SEED (VID=, TR=1). Two cubes on table 1 left and right of the robot; reach, grasp, lift, hold, walk to
table 2, put both on the two disks there. Upper-body metrics are taken during the standing arm motions."""

import json
import os
import sys

import numpy as np

import g1.robot as GL
from bench import common as B
from g1.locomanip import LocoManipDemo
from g1.skills import SkillError, Skills
from g1.tracker import DT, quat_to_rpy

seed = int(sys.argv[1])
VID = os.environ.get("VID")
S = ("left", "right")
SG = {"left": 1, "right": -1}
ONE = os.environ.get("ONE")
rng = np.random.default_rng(1000 + seed)
o0 = LocoManipDemo._two_table_scene


def scene(self, r):
    o0(self, r)
    lay = {}
    a = {s: (0.12 + rng.uniform(-0.02, 0.02), SG[s] * rng.uniform(0.12, 0.21)) for s in S}
    b = {s: (0.12 + rng.uniform(-0.02, 0.02), SG[s] * rng.uniform(0.12, 0.2)) for s in S}
    lay.update(
        red_cube=(GL.TABLE, a["left"]),
        yellow_cube=(GL.TABLE, a["right"]),
        green_disk=(GL.TABLE2, b["left"]),
        pink_disk=(GL.TABLE2, b["right"]),
        green_can=(GL.TABLE, (0.12, 0.42)),
        blue_disk=(GL.TABLE, (0.4, 0.2)),
        orange_disk=(GL.TABLE, (0.4, -0.2)),
        purple_cube=(GL.TABLE2, (0.4, 0.2)),
        orange_can=(GL.TABLE2, (0.4, -0.2)),
        white_cube=(GL.TABLE2, (0.4, 0)),
    )
    for x in self.objects + self.disks:
        if x["name"] in lay:
            t, p = lay[x["name"]]
            x["xy"] = list(GL.table_world(t, *p))


LocoManipDemo._two_table_scene = scene
d = B.make_demo(seed, bool(VID))
D, m = d.rob.d, d.rob.m
if VID:
    d.rob._grab()
    d.rob.cam.distance, d.rob.cam.elevation, d.rob.cam.azimuth = 2.2, -15, 215
sk = Skills(d, lambda s: B.run(d, max(s, DT)), lambda s: None)
sk.my_id = d.instr_id
tcp = lambda s: D.site_xpos[d.rob.tcp[s]].copy()
pos = lambda n: D.xpos[d.obj_ids[n]].copy()
OBJ = {"left": "red_cube", "right": "yellow_cube"}
DISK = {"left": "green_disk", "right": "pink_disk"}
F = [m.body(f"{s}_ankle_roll_link").id for s in S]
TB = m.body("torso_link").id
tr = []
o = d.control_step


def cs():
    o()
    tr.append(
        np.r_[
            D.qpos[:3],
            quat_to_rpy(D.qpos[3:7]),
            quat_to_rpy(D.xquat[TB]),
            tcp("left"),
            tcp("right"),
            D.xpos[F[0]][:2],
            D.xpos[F[1]][:2],
            D.qpos[d.rob.jq[12:29]],
            d._stand_n >= 10,
        ]
    )


d.control_step = cs
SEG = []


def mv(tgt, dt, settle=0.8, **k):
    n = len(tr)
    sk.send([{"dt": dt, "dhand": {s: list(np.asarray(p) - tcp(s)) for s, p in tgt.items()}, **k}], settle)
    SEG.append((n, len(tr), {s: np.linalg.norm(tcp(s) - p) for s, p in tgt.items()}))


def go(t):
    c = (0.12 - 0.33, 0.0)
    sk.stance = (d._cmd_pel[0].copy(), d._cmd_pel[1])
    sk.go(GL.table_world(t, *c), t["yaw"], use)


R = {"seed": seed}
th = 0.70
use = [ONE] if ONE else list(S)
opn = {s: "open" for s in use}
cl = {s: "close" for s in use}
B.run(d, 0.5)
d._cmd_pel = (np.zeros(2), 0.0)
sk.stance = (np.zeros(2), 0.0)
try:
    go(GL.TABLE)
    mv({s: [*pos(OBJ[s])[:2], th + 0.155] for s in use}, 1.4, grip=opn)
    mv({s: [*pos(OBJ[s])[:2], th + 0.155] for s in use}, 1.0)
    mv({s: [*pos(OBJ[s])[:2], th + 0.035] for s in use}, 1.2)
    R["pre_cm"] = {s: round(100 * float(np.linalg.norm(tcp(s)[:2] - pos(OBJ[s])[:2])), 1) for s in use}
    sk.send([{"dt": 0.8, "grip": cl}], 0.3)
    mv({s: [*tcp(s)[:2], th + 0.165] for s in use}, 1.4)
    R["grasp"] = [int(pos(OBJ[s])[2] > th + 0.08) for s in use]
    n1 = len(tr)
    go(GL.TABLE2)
    off = lambda s: np.array([*(sk.disk_xy(DISK[s]) - (pos(OBJ[s]) - tcp(s))[:2])])
    mv({s: [*off(s), th + 0.18] for s in use}, 1.4)
    mv({s: [*off(s), th + 0.18] for s in use}, 1.0)
    mv({s: [*off(s), th + 0.047] for s in use}, 1.4)
    sk.send([{"dt": 0.8, "grip": opn}], 0.1)
    mv({s: tcp(s) + [0, 0, 0.15] for s in use}, 1.4)
except SkillError as e:
    R["err"] = str(e)
B.run(d, 0.6)
T = np.array(tr)
hp = lambda x: x - np.array([np.convolve(np.pad(c, 12, "edge"), np.ones(25) / 25, "valid") for c in x.T]).T
R["placed"] = [int(d.placed_on.get(OBJ[s]) == DISK[s]) for s in use]
W = [T[a:b] for a, b, _ in SEG]
deg = lambda f: round(float(np.degrees(np.mean([f(w) for w in W]))), 2)
cm = lambda f: round(100 * float(np.mean([f(w) for w in W])), 2)
rest = round(float(np.degrees(np.mean([np.abs(np.gradient(w[-30:, 6:9], DT, axis=0)).mean() for w in W]))), 2)
wr = [np.degrees(np.abs(w[:, 22 + 7 * i + j] - (0.17 * SG[s] * -1 if j == 4 else 0)).max()) for w in W for i, s in enumerate(S) if s in use for j in (4, 6)]
aj = np.degrees(np.mean([np.abs(np.diff(w[:, 22 + 7 * i : 29 + 7 * i], axis=0)).sum() for w in W for i, s in enumerate(S) if s in use]))
R.update(
    rest_vel=rest,
    wrist=round(float(np.mean(wr)), 1),
    wrist_max=round(float(np.max(wr))),
    travel=round(float(aj)),
    end_cm=round(100 * float(np.median([e for _, _, E in SEG for e in E.values()])), 2),
    end_max=round(100 * max(e for _, _, E in SEG for e in E.values()), 1),
    torso_rng=[deg(lambda w: np.ptp(w[:, i])) for i in (6, 7, 8)],
    torso_vel=deg(lambda w: np.abs(np.gradient(w[:, 6:9], DT, axis=0)).mean()),
    torso_hf=deg(lambda w: hp(w[:, 6:9]).std(0).max()),
    pel_rng=cm(lambda w: np.ptp(w[:, :2], axis=0).max()),
    hand_hf=cm(lambda w: max(hp(w[:, 9 + 3 * i : 12 + 3 * i]).std(0).max() for i, s in enumerate(S) if s in use)),
    lean=deg(lambda w: w[-25:, 7].mean()),
    seg_err=[round(100 * max(E.values()), 1) for _, _, E in SEG],
    steps=int(sum(np.ptp(w[:, 15:19], axis=0).max() > 0.03 for w in W)),
    unlatch=int(sum((np.diff(w[:, -1]) < 0).sum() for w in W)),
    t=round(d.k * DT),
    fell=bool(d.down),
)
print(json.dumps(R), flush=True)
if VID:
    d.rob.save_video(VID)
os._exit(0)
