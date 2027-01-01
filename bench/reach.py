"""TCP error when reaching points over the table, per look: python -m bench.reach SPACE COMP SEED"""

import json
import os
import sys

import numpy as np

from bench import common as B


def bench_reach(space, comp, seed=1, looks=3):
    d = B.make(space, comp)
    memo = {}
    pel = [0.72, 0.03, 0.76]
    tcp = lambda: d.rob.d.site_xpos[d.rob.tcp["right"]].copy()
    B.run(d, 0.5)
    B.observe(d)
    # approach with the hand raised first (same for all spaces)
    for p, pl in (([0.33, -0.2, 0.95], [0.02, 0, 0.76]),) * (3 if space == "rel_joint" else 1):
        B.observe(d)
        B.send(d, [{"dt": 1.6, "pos": pl, **B.action(d, p, pl, memo)}])
    B.observe(d)
    hold = B.action(d, tcp(), [0.02, 0, 0.76], {}) if space != "abs_joint" else B.action(d, [0.33 + 0.7, -0.17, 0.95], pel, {})
    B.send(d, [{"dt": 2.1, "pos": pel, **hold}], settle=2.0)
    errs, stds, pe = [], [], []
    rng = np.random.default_rng(seed)
    T = [[1.04 + rng.uniform(0, 0.07), rng.uniform(-0.24, -0.04), z] for z in (0.86, 0.80, 0.86, 0.78, 0.84, 0.80)]
    for p in T:
        row = []
        for _ in range(looks):
            B.observe(d)
            B.send(d, [{"dt": 1.2, "pos": pel, **B.action(d, p, pel, memo)}], settle=0.8)
            tr = []
            for _ in range(20):
                d.control_step()
                tr.append(tcp())
                pe.append(d.rob.d.qpos[:2] - np.array(pel[:2]))
            row.append(100 * float(np.linalg.norm(np.mean(tr, 0) - p)))
            stds.append(100 * float(np.std(tr, 0).max()))
        errs.append(row)
    e = np.array(errs)
    return {
        "space": space,
        "comp": comp,
        "seed": seed,
        "err_cm_by_look_mean": e.mean(0).round(1).tolist(),
        "err_cm_by_look_max": e.max(0).round(1).tolist(),
        "jitter_cm": round(float(np.mean(stds)), 2),
        "pelvis_err_cm": [round(100 * float(v), 1) for v in (np.mean(pe, 0)[0], np.mean(pe, 0)[1], np.abs(pe).max())],
        "pelvis": d.rob.d.qpos[:3].round(3).tolist(),
        "down": d.down,
    }


if __name__ == "__main__":
    print(json.dumps(bench_reach(sys.argv[1], sys.argv[2], int(sys.argv[3]))), flush=True)
    os._exit(0)
