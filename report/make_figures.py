"""Figures and table numbers of the report from data/*.jsonl: uv run --no-project --with matplotlib,numpy python report/make_figures.py"""

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"none": "#257de0", "joint": "#f47230", "task": "#00b894"}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 8, "svg.fonttype": "none", "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED})
plt.rcParams.update({"xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def load(name):
    groups = defaultdict(list)
    with open(os.path.join(HERE, "data", name + ".jsonl")) as f:
        for line in f:
            r = json.loads(line)
            groups[r["variant"]].append(r)
    return groups


def wilson(k, n, z=1.96):
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


def save(fig, name):
    fig.savefig(os.path.join(HERE, "figures", name + ".svg"), bbox_inches="tight", pad_inches=0.02)


def action_spaces():
    R = load("pick")
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    print("PICK  variant, success, attempts, offset cm, seconds")
    for i, sp in enumerate(("abs_joint", "rel_joint", "delta_eef")):
        for j, c in enumerate(COLOR):
            r = R[f"{sp}_{c}"]
            ok = [bool(x["success"] and x.get("held_at_plate")) for x in r]
            k, n = sum(ok), len(ok)
            lo, hi = wilson(k, n)
            x = i + (j - 1) * 0.27
            ax.bar(x, 100 * k / n, 0.245, color=COLOR[c], label=f"compensation: {c}" if i == 0 else None)
            ax.plot([x, x], [100 * lo, 100 * hi], color=INK, lw=0.8)
            ax.text(x + 0.02, 100 * hi + 2, f"{k}/{n}", ha="center", fontsize=7)
            good = [x for x, o in zip(r, ok) if o] or [{}]
            val = lambda q: np.mean([g[q] for g in good if g.get(q) is not None] or [np.nan])
            print(
                f"  {sp}_{c}",
                f"{k}/{n}",
                *(round(float(v), 2) for v in (np.mean([x["attempts"] for x in r]), val("cube_to_plate_cm"), val("t"))),
                sum(bool(x["down"]) for x in r),
            )
    ax.set_xticks(range(3), ["absolute joints", "relative joints", "delta end-effector"], color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("placed (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, handleheight=1)
    save(fig, "action_spaces")


def upper_body():
    R = load("dual")
    print("DUAL  variant, placed, then means")
    for v, r in R.items():
        print(
            f"  {v}",
            f"{sum(sum(x['placed']) for x in r)}/{2 * len(r)}",
            {k: round(float(np.mean([x[k] for x in r])), 2) for k in KEYS},
            "falls",
            sum(x["fell"] for x in r),
        )


KEYS = ("torso_vel", "rest_vel", "wrist", "travel", "end_cm", "pel_rng", "torso_hf", "t")


def gait():
    R = load("gait")
    print("GAIT  variant, leg, n, means")
    for v, r in R.items():
        for leg in ("fwd", "back", "side"):
            X = [x[leg] for x in r if isinstance(x.get(leg), dict)]
            print(
                f"  {v:7s} {leg:5s} {len(X)}",
                {k: round(float(np.mean([x[k] for x in X])), 2) for k in ("v", "stopgo%", "stride", "smax", "torso_deg", "hand_cm")},
                "falls",
                sum(bool(x.get("down")) for x in r),
            )


def system05():
    print("SYSTEM 0.5  variant, commands done, runs with a fall, mean seconds")
    for v, r in load("system05").items():
        ok = [o for x in r for o in x["ok"]]
        print(f"  {v:15s} {sum(ok)}/{len(ok)}", f"{sum(x['fell'] for x in r)}/{len(r)}", round(float(np.mean([x["t"] for x in r]))))


def commands():
    print("COMMANDS  set, done, falls, mean seconds")
    for name in ("regular", "low", "pair", "body"):
        with open(os.path.join(HERE, "data", f"commands_{name}.jsonl")) as f:
            R = [json.loads(line) for line in f]
        ok = [o for r in R for o in (r["ok"] if "ok" in r else [all(r[k] for k in ("then_pick", "pick", "place", "then") if k in r)])]
        print(f"  {name:8s} {sum(ok)}/{len(ok)}", sum(bool(r["fell"]) for r in R), round(float(np.mean([r["t"] for r in R]))))


if __name__ == "__main__":
    action_spaces()
    upper_body()
    gait()
    commands()
    system05()
