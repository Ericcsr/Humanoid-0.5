"""Runs a benchmark over many layouts in parallel and prints one summary: python -m bench.suite NAME [--seeds 900-909] [-j 5] [--out FILE]

  regular  : three typed commands between the two normal tables            low   : four commands that need a squat at the low table
  pair     : four two-handed commands                                      dual  : both arms reach, grasp, carry, place + upper-body metrics
  body     : free motion, each case followed by pick & place               gait  : smoothness of walks with the hand in the carry pose
  walk     : stance accuracy after walks                                   pick  : one-table pick & place (needs --space / --comp to compare action spaces)
Every simulation takes ~2 GB of memory: choose -j accordingly.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

COMMANDS = {
    "regular": ["put the red cube on the green disk", "move the orange can to table 1", "put the yellow cube on the pink disk"],
    "low": [
        "put the pink can on the purple disk",
        "put the blue cube on the orange disk",
        "put the green can on the yellow disk",
        "pick up the purple cube then go to the low table",
    ],
    "pair": [
        "put the red cube on the green disk and the yellow cube on the pink disk",
        "pick up the purple cube and the white cube",
        "put them on the blue disk and the orange disk",
        "pick up the green can then put it on the low table",
    ],
}
BODY_CASES = ("gesture", "walk", "carry", "low", "cheer")


def jobs(name, seeds, a):
    if name in COMMANDS:
        return [["bench.commands", str(s), *COMMANDS[name]] for s in seeds]
    if name == "body":
        return [["bench.body", str(s), c] for c in BODY_CASES for s in seeds]
    if name == "pick":
        return [["bench.pick", a.space, a.comp, str(s)] for s in seeds]
    return [[f"bench.{name}", str(s)] for s in seeds]


def run(job):
    with tempfile.TemporaryFile("w+") as err:
        p = subprocess.run(["nice", "-n", "5", sys.executable, "-m", *job], stdout=subprocess.PIPE, stderr=err, text=True)
        lines = [x for x in p.stdout.splitlines() if x.startswith("{")]
        if lines:
            return json.loads(lines[-1])
        err.seek(0)
        return {"crashed": " ".join(job), "error": err.read().strip().splitlines()[-1:]}


def mean(R, k):
    return np.round(np.mean([r[k] for r in R], 0), 2).tolist()


def summary(name, R):
    fell = sum(bool(r.get("fell") or r.get("down")) for r in R)
    print(f"{name}: {len(R)} runs, {fell} with a fall")
    if name in COMMANDS:
        print(
            f"  commands done {sum(sum(r['ok']) for r in R)}/{sum(len(r['ok']) for r in R)}, mean {mean(R, 't')} s, strides mean {mean(R, 'stride_mean_cm')} max {max(r['stride_max_cm'] for r in R)} cm"
        )
        for r in R:
            if not all(r["ok"]):
                print("  seed", r["seed"], r["ok"], [s for s in r["said"] if "error" in s], r["off_table"])
    elif name == "dual":
        print(
            f"  placed {sum(sum(r['placed']) for r in R)}/{sum(len(r['placed']) for r in R)}",
            {k: mean(R, k) for k in ("end_cm", "wrist", "travel", "torso_rng", "torso_vel", "rest_vel", "pel_rng", "t")},
        )
    elif name == "gait":
        for leg in ("fwd", "back", "side"):
            X = [r[leg] for r in R if isinstance(r.get(leg), dict)]
            print(f"  {leg:5s}", {k: round(float(np.mean([x[k] for x in X])), 2) for k in ("v", "stopgo%", "stride", "smax", "torso_deg", "hand_cm")})
    elif name == "walk":
        E = np.array([e[:2] for r in R for e in r["err"] if not isinstance(e, str)], float)
        print(f"  stance error mean {np.hypot(*E.T).mean():.1f} max {np.hypot(*E.T).max():.1f} cm, strides mean/p95/max {mean(R, 'stride')} cm")
    elif name == "pick":
        print(
            f"  placed {sum(bool(r['success'] and r.get('held_at_plate')) for r in R)}/{len(R)}, grasp attempts {mean(R, 'attempts')}, back-step {mean(R, 'back_step_cm')} cm"
        )
    elif name == "body":
        for c in BODY_CASES:
            X = [r for r in R if r["case"] == c]
            done = [all(r[k] for k in ("then_pick", "pick", "place", "then") if k in r) for r in X]
            print(f"  {c:8s} manipulation done {sum(done)}/{len(X)}, falls {sum(r['fell'] for r in X)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=[*COMMANDS, "dual", "body", "gait", "walk", "pick"])
    ap.add_argument("--seeds", default="900-904", help="e.g. 900-909 or 3,7,12")
    ap.add_argument("-j", type=int, default=5, help="simulations at the same time")
    ap.add_argument("--space", default="delta_eef")
    ap.add_argument("--comp", default="task")
    ap.add_argument("--out", help="write all results as JSON lines")
    a = ap.parse_args()
    seeds = [s for part in a.seeds.split(",") for s in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]
    with ThreadPoolExecutor(a.j) as ex:
        R = list(ex.map(run, jobs(a.name, seeds, a)))
    for r in R:
        if "crashed" in r:
            print("CRASHED", r["crashed"], r["error"])
    R = [r for r in R if "crashed" not in r]
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in R)
    if R:
        summary(a.name, R)


if __name__ == "__main__":
    main()
