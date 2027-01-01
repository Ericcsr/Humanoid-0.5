"""Free scripted pick & place through the keyframe interface (no Claude): python -m bench.pick SPACE COMP SEED. Perception = truth +
N(0, 1 cm) per look; the policy re-looks between replies like Claude does. Prints stage results + where the cube is lost."""

import json
import os
import sys

import numpy as np

from bench import common as B
from g1.robot import TABLE
from g1.tracker import DT

space, comp, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
NOISE, GZ, STX = 0.01, 0.035, 0.33
VID = os.environ.get("VID")
d = B.make(space, comp, seed, record=bool(VID))
rng = np.random.default_rng(100 + seed)
memo = {}
D, th = d.rob.d, TABLE["height"]
cid = d.obj_ids["red_cube"]
tcp = lambda: D.site_xpos[d.rob.tcp["right"]].copy()
see = lambda p: np.asarray(p)[:2] + rng.normal(0, NOISE, 2)
tl, orig = [], d.control_step


def cs():
    orig()
    if d.k % 10 == 0:
        tl.append(
            (
                round(d.k * DT, 2),
                tcp(),
                D.xpos[cid].copy(),
                d.rob.grip_width("right"),
                D.qpos[:2].copy(),
                d.rob.grip_cmd["right"],
                np.round(getattr(d.ik["right"], "goal", np.zeros(3)), 3),
                getattr(d.ik["right"], "body_rel", None) is not None,
                d.chain.q[min(d.k, len(d.chain.q) - 1)][:2].copy(),
            )
        )


d.control_step = cs


def look(settle=2.0):
    """observe, then stand for LATENCY s before acting (Claude's thinking time), like the real loop"""
    B.run(d, settle)
    B.observe(d)


def act(p, pel, base=None):
    """action to bring the TCP to p from `base` (chained goal inside one reply)"""
    if base is None:
        return B.action(d, np.asarray(p, float), pel, memo)
    if space == "delta_eef":
        return {"dhand": {"right": list(np.asarray(p) - base)}}
    if space == "abs_joint":
        return B.action(d, np.asarray(p, float), pel, {})
    j, _ = d.arm.jacobian(D.qpos, "right")
    dq = j.T @ np.linalg.solve(j @ j.T + 4e-4 * np.eye(3), np.asarray(p) - base)
    return {"dj": dict(zip(B.SHORT, dq))}


def reply(steps, pel, settle=0.6):
    """steps: list of (p, dt, grip). First action from the measured TCP, later ones chained."""
    base, k = None, []
    for p, dt, g in steps:
        a = act(p, pel, base) if p is not None else (k[-1]["a"] if space == "abs_joint" else {})
        k.append({"a": a, "kf": {"dt": dt, "pos": [*pel, 0.76], **a, **({"grip": {"right": g}} if g else {})}})
        base = np.asarray(p, float) if p is not None else base
    B.send(d, [x["kf"] for x in k], settle=settle)


holding = lambda: d.rob.grip_width("right") > 0.035 and np.linalg.norm(tcp() - D.xpos[cid]) < 0.045
stance = lambda o: [min(o[0] - STX, 0.75), o[1] + 0.12]
B.run(d, 0.5)
B.observe(d)
c = see(D.xpos[cid])
pel = stance(c)
for _ in range(3 if space == "rel_joint" else 1):
    look(0.2)
    reply([([0.33, -0.2, 0.95], 1.6, "open")], [0, 0])
look(0.2)
if space == "abs_joint":
    reply([([pel[0] + 0.33, pel[1] - 0.17, 0.95], 2.1, None)], pel, 2.0)
else:
    B.send(d, [{"dt": 2.1, "pos": [*pel, 0.76]}], settle=2.0)
res = {"space": space, "comp": comp, "seed": seed, "attempts": 0}
for att in range(4):
    if d.down or "red_cube_knocked_off" in d.events:
        break
    for _ in range(2 if space == "delta_eef" else 3):
        look(1.0)
        c = see(D.xpos[cid])
        reply([([*c, th + 0.13], 1.2, "open")], pel)
    look(1.0)
    c = see(D.xpos[cid])
    g = np.array([*c, th + GZ])
    res["attempts"] += 1
    if space == "rel_joint":  # linear steps: approach in two looks
        reply([([*c, th + 0.07], 1.2, None)], pel)
        look(0.5)
    n0 = len(tl)
    reply([(g, 1.2, None), (None, 0.8, "close"), (g + [0, 0, 0.13], 1.4, None)], pel)
    res.setdefault("grasp_off_cm", []).append(round(100 * float(min(np.linalg.norm(t[1] - t[2]) for t in tl[n0:])), 1))
    look(1.0)
    if holding():
        res["lift"] = True
        break
if res.get("lift"):
    n0 = len(tl)
    p0 = D.xpos[cid] - tcp()
    B.run(d, 3.0)
    w = np.array([t[1] for t in tl[n0:]])
    res["hold_sway_cm"] = round(100 * float(w.std(0).max()), 1)
    res["creep_cm"] = round(100 * float(np.linalg.norm(D.xpos[cid] - tcp() - p0)), 1)
    pp = np.array(d.plate)
    pel2 = stance(pp)
    if abs(pel2[1] - pel[1]) < 0.12:
        pel2 = pel
    if pel2 is not pel:
        if space == "abs_joint":
            reply([([pel2[0] + 0.36, pel2[1] - 0.12, th + 0.16], 2.0, None)], pel2, 1.5)
        else:
            B.send(d, [{"dt": 2.1, "pos": [*pel2, 0.76]}], settle=1.5)
    n0 = len(tl)
    B.run(d, 2.0)
    res["walk_sway_cm"] = round(100 * float(np.array([t[1] for t in tl[n0:]]).std(0).max()), 1)
    res["held_after_walk"] = bool(holding())
    for _ in range(2 if space == "delta_eef" else 3):
        look(1.0)
        c = see(pp)
        reply([([*c, th + 0.15], 1.4, None)], pel2)
    res["held_at_plate"] = bool(holding())
    look(1.0)
    g = np.array([*see(pp), th + 0.045])
    reply([(g, 1.4, None), (None, 0.8, "open"), (g + [0, 0, 0.14], 1.2, None)], pel2, 2.0)
x = np.array([t[4][0] for t in tl if 7.5 < t[0] < 14])  # pelvis while the first reaches are made: does the robot step back?
res["back_step_cm"] = round(100 * float((np.maximum.accumulate(x) - x).max()), 1)
res.update(
    success="red_cube_placed" in d.events,
    down=d.down,
    events={k: v for k, v in d.events.items()},
    t=round(d.k * DT, 1),
    cube_to_plate_cm=round(100 * float(np.hypot(*(D.xpos[cid][:2] - np.array(d.plate)))), 1),
)
print(json.dumps(res), flush=True)
if VID:
    d.rob.save_video(VID)
os._exit(0)
