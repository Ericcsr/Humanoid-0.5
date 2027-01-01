"""Smoothness/efficiency of delta-EEF moves while standing (no Claude). Per move: path ratio (TCP path / straight line), joint travel
ratio (sum|dq| / |q_end-q_start|), direction reversals, time to settle within 1 cm, overshoot, high-frequency hand motion.
Each is given for the actual hand; 'cmd' = commanded arm angles on a FIXED body, i.e. what the controller itself asks for."""

import json
import os
import sys

import numpy as np

from bench import common as B
from g1.tracker import DT

sd = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(sd)
d = B.make("delta_eef", "task")
D = d.rob.d
ik = d.ik["right"]
arm = d.arm
tcp = lambda: D.site_xpos[d.rob.tcp["right"]].copy()
B.run(d, 0.5)
B.observe(d)
B.send(d, [{"dt": 1.6, "pos": [0, 0, 0.76], "dhand": {"right": list(np.array([0.33, -0.2, 0.95]) - tcp())}}])
B.observe(d)
B.send(d, [{"dt": 2.1, "pos": [0.7, 0, 0.76]}], settle=2.5)
c = np.array([1.03 + rng.uniform(-0.03, 0.04), rng.uniform(-0.26, -0.09)])
q = np.array([1.03 + rng.uniform(-0.03, 0.03), c[1] + 0.15 * (1 if c[1] < -0.17 else -1)])
stance = 100 * (D.qpos[:2] - [0.7, 0])
M = [
    ("hover", [*c, 0.86], 1.2),
    ("fix", [*(c + rng.normal(0, 0.02, 2)), 0.85], 1.2),
    ("lower", [*c, 0.737], 1.2),
    ("lift", [*c, 0.87], 1.4),
    ("across", [*q, 0.87], 1.4),
    ("lower2", [*q, 0.75], 1.4),
    ("raise", [*q, 0.89], 1.2),
]
R = {}
fb = D.qpos.copy()
for name, p, dt in M:
    B.observe(d)
    p0 = tcp()
    p = np.array(p)
    k = {"yaw": 0.0, "rp": [0, 0], "v": [0, 0], "j": {}, "frame": "world", "dt": dt, "pos": [0.7, 0, 0.76], "dhand": {"right": list(p - p0)}}
    d._append(k, d.instr_id)
    X, C, Q, W = [], [], [], []
    for _ in range(int((dt + 2.4) / DT)):
        d.control_step()
        X.append(tcp())
        C.append(arm.fk(fb, "right", ik.q_cmd[:7])[0])
        Q.append(ik.q_cmd[:7].copy())
        W.append(D.qpos[ik.qadr[:7]].copy())
    X, C, Q, W = map(np.array, (X, C, Q, W))
    L = np.linalg.norm(p - p0)
    pl = lambda A: np.linalg.norm(np.diff(A, axis=0), axis=1).sum()
    e = np.linalg.norm(X - p, axis=1)
    bad = np.where(e > 0.01)[0]
    hp = lambda A: 1000 * (A[7:-7] - np.array([np.convolve(A[:, i], np.ones(15) / 15, "valid") for i in range(A.shape[1])]).T).std(0).max()
    rev = lambda A: int(sum((np.diff(np.sign(v[np.abs(v) > 0.08])) != 0).sum() for v in (np.diff(A, axis=0) / DT).T))
    u = (p - p0) / max(L, 1e-6)
    dev = np.linalg.norm((X - p0) - ((X - p0) @ u)[:, None] * u, axis=1).max()
    R[name] = [
        pl(X) / max(L, 0.03),
        pl(C) / max(L, 0.03),
        np.abs(np.diff(Q, axis=0)).sum() / max(0.15, np.abs(Q[-1] - Q[0]).sum()),
        rev(W),
        rev(Q),
        100 * dev,
        (bad[-1] + 1) * DT if len(bad) else 0,
        hp(X),
        hp(C),
        100 * e[-25:].mean(),
    ]
    KIND = globals().setdefault("KIND", [])
    KIND.append(f"{name}:{getattr(ik, 'plan_kind', '')}:{ik.target_err_cm:.1f}")
H = ["path/L", "cmd path/L", "joint travel", "reversals", "cmd rev", "dev cm", "settle s", "HF mm", "cmd HF mm", "final cm"]
if os.environ.get("V"):
    print("plans", KIND)
    print(" " * 8, *[f"{h:>12s}" for h in H])
    for n, r in R.items():
        print(f"{n:8s}", *[f"{x:12.2f}" for x in r])
print(
    json.dumps(
        {
            "names": H,
            "mean": np.mean(list(R.values()), 0).round(3).tolist(),
            "max": np.max(list(R.values()), 0).round(2).tolist(),
            "stance_cm": np.round(stance, 1).tolist(),
            "down": d.down,
        }
    ),
    flush=True,
)
os._exit(0)
