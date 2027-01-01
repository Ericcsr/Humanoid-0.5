"""Records a run as states instead of pictures, so that it can be rendered later from any camera (tools/render.py):
  python -m tools.record OUT claude SEED "instruction" ["instruction" ...]     Claude in the loop, real time, costs ~$0.15 per instruction
  python -m tools.record OUT run MODULE ARGS...                                any benchmark that records with VID=, e.g. run bench.commands 900 "..."
Writes OUT.npz (qpos at 30 Hz, planned segments, Claude's replies) and OUT.mjb (the MuJoCo model)."""

import json
import os
import runpy
import sys
import threading
import time

import mujoco
import numpy as np

try:
    import g1.locomanip as LM
    import g1.robot as GL
except ImportError:  # also records the flat development version (archive/flat_modules), which still has the ablation switches
    import g1_locomanip as GL
    import locomanip_demo as LM

DT = 0.02
states, times, segments, last = [], [], [], {}


def grab(rob):
    if rob._r is None:
        rob._r, rob.cam = True, mujoco.MjvCamera()
    states.append(rob.d.qpos.copy())
    times.append(rob.t)
    last["rob"] = rob
    rob.frames.append(0)


def dump(rob, path):
    info = {"log": last["demo"].log, "segments": segments, "placed_on": getattr(last["demo"], "placed_on", {})} if "demo" in last else {}
    np.savez_compressed(
        path + ".npz", qpos=np.array(states[-len(rob.frames) :], np.float32), t=np.array(times[-len(rob.frames) :]), info=json.dumps(info, default=str)
    )
    mujoco.mj_saveModel(rob.m, path + ".mjb", None)


on_segment = LM.LocoManipDemo.on_segment


def log_segment(demo, kf, k0, k1):
    last["demo"] = demo
    segments.append({"k0": k0, "k1": k1, "pose": [round(float(x), 4) for x in demo.chain.q[-1]], "dhand": kf.get("dhand"), "grip": kf.get("grip")})
    return on_segment(demo, kf, k0, k1)


def claude(out, seed, tasks):
    from bench import common as B
    from g1 import text2motion

    text2motion.CLAUDE_TIMEOUT_S = 45
    d = last["demo"] = B.make_demo(seed, True)
    d._say = lambda s: print(s, flush=True)
    d.realtime = True  # only this loop steps the simulation, not the Claude thread
    for f in (d.llm_loop, d.settle_loop):
        threading.Thread(target=f, daemon=True).start()
    start = time.perf_counter() - d.k * DT
    for task in tasks:
        d.submit(task)
        quiet, limit = 0, d.k + int(240 / DT)
        while quiet < 2.0 / DT and d.k < limit:
            d.control_step()
            quiet = quiet + 1 if d.done and not d.walking() and d.queued_end() <= d.k + 2 else 0
            time.sleep(max(0, start + d.k * DT - time.perf_counter()))
    d.stop_ev.set()
    print(
        json.dumps({"seed": seed, "t": round(d.k * DT), "placed_on": d.placed_on, "down": d.down, "cost": round(sum(e.get("cost", 0) for e in d.log), 3)}),
        flush=True,
    )
    dump(d.rob, out)


if __name__ == "__main__":
    out, mode = os.path.abspath(sys.argv[1]), sys.argv[2]
    GL.GripperG1._grab = grab
    GL.GripperG1.save_video = lambda rob, path: dump(rob, out)
    LM.LocoManipDemo.on_segment = log_segment
    if mode == "claude":
        claude(out, int(sys.argv[3]), sys.argv[4:])
    else:
        os.environ["VID"] = out
        sys.argv = sys.argv[3:]
        runpy.run_module(sys.argv[0].removesuffix(".py"), run_name="__main__", alter_sys=False)
    sys.stdout.flush()
    os._exit(0)
