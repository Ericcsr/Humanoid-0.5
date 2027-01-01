"""Interrupting a squat: python -m bench.interrupt SEED T  -> "pick up the pink can" is cancelled T s after "squatting down", then "pick up
the red cube"."""

import json
import os
import sys

from bench.commands import CommandRun
from g1.tracker import DT


def main():
    seed, T = int(sys.argv[1]), float(sys.argv[2])
    r = CommandRun(seed)
    d, step, at = r.d, r.d.control_step, [None]

    def stepped():
        step()
        if at[0] is None and any("squatting" in s for s in r.said):
            at[0] = d.k
        if at[0] is not None and d.k == at[0] + int(T / DT):
            d.instr_id += 1

    d.control_step = stepped
    first = r.command("pick up the pink can")
    k = d.k
    second = r.command("pick up the red cube")
    print(
        json.dumps({"seed": seed, "T": T, "first": first, "second": second, "sec": round((d.k - k) * DT, 1), "fell": r.fell, "said": r.said[-4:]}), flush=True
    )
    os._exit(0)


if __name__ == "__main__":
    main()
