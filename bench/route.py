"""Which interface does Claude choose? One call per instruction from the same start state (~$0.03 each): python -m bench.route [MODEL]"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from bench import common as B
from g1.text2motion import parse_reply

CASES = [
    ("wave with your right hand", "body"),
    ("do two squats", "body"),
    ("take a bow", "body"),
    ("walk in a small circle", "body"),
    ("dance for me", "body"),
    ("turn around and walk one meter away", "body"),
    ("raise both arms like you won a race", "body"),
    ("pick up the red cube", "hands"),
    ("put the green can on the pink disk", "hands"),
    ("tidy up: bring the yellow cube to the low table", "hands"),
    ("move the red cube and the yellow cube to the other table, one per hand", "hands"),
    ("go to table 2 and grab something orange", "hands"),
    ("wave at me, then put the red cube on the green disk", "body"),
    ("pick up the green can, then lift it high and celebrate", "hands"),
    ("point at the red cube", "either"),
]
d = B.make_demo(model=(sys.argv[1:] or ["sonnet-5.6"])[0])
B.run(d, 0.5)
jn = set(d.jn)
q = d.robot_qpos
obs0 = d.augment_obs(
    {
        "t": 0.5,
        "current_instruction": "",
        "earlier_instructions": [],
        "robot": {"pelvis_rpy": [0, 0, 0], "motion_now": "still", "joints": {n: round(float(v), 2) for n, v in zip(d.jn, q[7:])}},
        "queued_motion_ends_at_t": 0.5,
        "keyframes_already_queued_for_this_instruction": [],
        "last_reply_latency_s": None,
    }
)


def ask(c):
    t0 = time.time()
    p, s = d.spawn_claude({**obs0, "current_instruction": c[0]})
    try:
        out, err = p.communicate(s, timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        return c, None, "timeout", 0, 60
    r = d._last_json(out)
    txt = r.get("result", "")
    k, say, done = parse_reply(txt, jn)
    return c, k, txt, r.get("total_cost_usd", 0), time.time() - t0


with ThreadPoolExecutor(4) as ex:
    R = list(ex.map(ask, CASES))
ok = 0
for c, k, txt, cost, t in R:
    i = k[0]["iface"] if k else None
    good = i is not None and c[1] in (i, "either")
    ok += good
    print(
        "ok " if good else "BAD",
        f"{t:4.1f}s",
        c[0],
        "->",
        i,
        "n",
        len(k or []),
        "next",
        '"next"' in txt,
        "|",
        (parse_reply(txt, jn)[1] or txt[:200]),
        flush=True,
    )
print("correct", ok, "/", len(R), "cost %.2f" % sum(r[3] for r in R), flush=True)
os._exit(0)
