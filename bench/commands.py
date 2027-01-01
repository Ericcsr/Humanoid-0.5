"""Typed commands through the scripted policy, headless: python -m bench.commands SEED "command" ["command" ...]
VID=path records a video, V=1 prints progress."""

import json
import os
import sys

import numpy as np

from bench import common as B
from g1.skills import Skills
from g1.tracker import DT


class CommandRun:
    """One layout of the three-table scene with the scripted policy and bookkeeping of feet, falls, squats and leg-table contacts."""

    def __init__(self, seed, video=None, verbose=False):
        self.seed, self.video = seed, video
        self.d = d = B.make_demo(seed, bool(video))
        if video:
            B.camera(d, 3.4, -28, 200)
        self.said, self.feet, self.squats, self.leg, self.fell = [], [], [], 0, False
        self.skills = Skills(d, lambda s: B.run(d, max(s, DT)), lambda s: self._say(s, verbose))
        m = d.rob.m
        self.foot = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.low_top = m.geom("table_top3").id
        self.leg_bodies = {b for b in range(m.nbody) if any(k in m.body(b).name for k in ("hip", "knee", "ankle"))}
        self._step = d.control_step
        d.control_step = self.step
        B.run(d, 0.5)

    def _say(self, s, verbose):
        self.said.append(f"{self.d.k * DT:.0f}s {s}")
        if verbose:
            print(self.said[-1], "pelvis", self.d.rob.d.qpos[:2].round(2), flush=True)

    def step(self):
        self._step()
        d, D, m = self.d, self.d.rob.d, self.d.rob.m
        self.feet.append(np.r_[D.xpos[self.foot[0]][:2], D.xpos[self.foot[1]][:2]])
        self.fell |= d.down
        self.leg += any(
            self.low_top in (c.geom1, c.geom2) and (m.geom_bodyid[c.geom1] in self.leg_bodies or m.geom_bodyid[c.geom2] in self.leg_bodies)
            for c in D.contact[: D.ncon]
        )
        if d._cmd_z < 0.68 and not d._walk_on:  # squatting: pelvis heights and drift per squat
            q = self.squats
            if not q or q[-1]["k"] < d.k - 5:
                q.append({"z": [], "at": D.qpos[:2].copy(), "drift": 0.0})
            q[-1]["k"] = d.k
            q[-1]["z"].append(D.qpos[2])
            q[-1]["drift"] = max(q[-1]["drift"], float(np.linalg.norm(D.qpos[:2] - q[-1]["at"])))

    def command(self, text):
        self.d.instr = text
        return bool(self.skills.run(text, self.d.instr_id))

    def result(self, ok):
        d, st = self.d, B.strides(np.array(self.feet))
        return {
            "seed": self.seed,
            "ok": ok,
            "down": d.down,
            "fell": self.fell,
            "squats": len(self.squats),
            "sq_z": round(float(np.mean([z for q in self.squats for z in q["z"]] or [0])), 3),
            "sq_drift": round(100 * max([q["drift"] for q in self.squats] or [0])),
            "leg_s": round(self.leg * DT, 1),
            "t": round(d.k * DT),
            "placed_on": d.placed_on,
            "stride_max_cm": round(max(st, default=0)),
            "stride_mean_cm": round(float(np.mean(st or [0]))),
            "off_table": [k for k in d.events if "knocked" in k],
            "said": self.said,
        }


def main():
    r = CommandRun(int(sys.argv[1]), os.environ.get("VID"), bool(os.environ.get("V")))
    print(json.dumps(r.result([r.command(c) for c in sys.argv[2:]])), flush=True)
    if r.video:
        r.d.rob.save_video(r.video)
    os._exit(0)


if __name__ == "__main__":
    main()
