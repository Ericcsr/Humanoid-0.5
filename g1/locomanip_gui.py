#!/usr/bin/env python3
"""Interactive pick & place with the G1: three tables, eight objects, six coloured disks (local Tkinter window, real time).

    .venv/bin/python loco_gui.py            # --seed N for another layout, --walk-speed 0.3 (m/s)

Type e.g. "put the red cube on the green disk", "pick up the green can", "put it on the blue disk", "move the orange can to
table 1", "go to table 2", several joined with "then". Two policies (switch in the window):
  Scripted : instant and free; takes object positions from the simulator.
  Claude   : Claude reads the robot's cameras and writes the keyframes itself (any wording; ~10 s and a few cents per step). It chooses
             the interface for every reply: "hands" (inverse kinematics, for objects) or "body" (free full-body keyframes: wave, dance, squat ...).
Stop halts, Reset puts robot and objects back. Drag the view to orbit, scroll to zoom.
"""

import argparse
import os
import tempfile
import threading
import time
import tkinter as tk

import numpy as np

from g1 import locomanip, text2motion
from g1.action_space import ArmActions
from g1.gui import App, GuiDemo  # sets the Tk library paths: before tkinter
from g1.locomanip import LocoManipDemo
from g1.robot import MAX_HALF_OPEN, ArmIK
from g1.skills import Skills
from g1.text2motion import MODELS
from g1.tracker import DT

QUICK = [
    "put the red cube on the green disk",
    "put the yellow cube on the blue disk",
    "move the orange can to table 1",
    "pick up the green can",
    "put it on the pink disk",
    "put the red cube on the green disk and the yellow cube on the pink disk",
    "pick up the red cube and the yellow cube",
    "put the blue cube on the purple disk",
    "move the blue cube to table 1",
    "put the red cube on the low table",
    "go to table 2",
    "wave at me, then put the red cube on the green disk",
    "do two squats",
    "dance for me",
]


class LocoGui(GuiDemo, LocoManipDemo):
    def __init__(self, args):
        super().__init__(args)
        self.policy, self._skill_th = args.policy, None
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.6, 205, -30
        self.skills = Skills(self, self._wait_sim, lambda s: self._say(f"[t={self.k * DT:5.1f}s] {s}"))

    def _say(self, s):
        super()._say(s)
        if self.args.autotest is not None:
            print(s, flush=True)

    def _wait_sim(self, sec):
        k1, my = self.k + max(1, int(round(sec / DT))), self.skills.my_id
        while self.k < k1 and my == self.instr_id and not self.stop_ev.is_set():
            time.sleep(0.01)

    def submit(self, text):
        t = text.strip()
        if self.policy == "claude" or not t or t.lower() in ("stop", "halt", "freeze"):
            return LocoManipDemo.submit(self, text)
        with self.lock:
            self.instr, self.done, self.instr_kfs = t, True, []  # done: the Claude thread stays idle
            self.instr_id += 1
            my_id, prev = self.instr_id, self._skill_th
        self.log.append({"t": round(self.k * DT, 2), "event": "instruction", "text": t})

        def work():
            if prev is not None:
                prev.join()  # a replaced command stops at its next check
            if my_id != self.instr_id:
                return
            ok = self.skills.run(t, my_id)
            self.log.append({"t": round(self.k * DT, 2), "event": "skill", "text": t, "ok": ok, "placed_on": dict(self.placed_on)})
            with self.lock:
                if my_id == self.instr_id:
                    self.instr = None

        self._skill_th = threading.Thread(target=work, daemon=True)
        self._skill_th.start()

    def manual_reset(self):
        with self.lock:
            self.instr_id += 1  # stops a running command before the world is reset
        if self._skill_th is not None:
            self._skill_th.join(timeout=2)
        super().manual_reset()
        with self.lock:
            smooth, gain = self.ik["right"].smooth, self.ik["right"].CORR_GAIN
            self.ik = {s: ArmIK(self.rob, s) for s in ("left", "right")}
            for ik in self.ik.values():
                ik.anchor_fn, ik.smooth, ik.CORR_GAIN = (lambda: self._anchor), smooth, gain
            self.arm = ArmActions(self, self.args.action, self.args.comp)
            self.schedule, self.release_blend, self.hand_plan, self.events, self.placed_on = [], {}, {}, {}, {}
            self._cmd_pel, self._stand_n, self._stand_wait, self._restand = (np.zeros(2), 0.0), 0, 0, False
            self._cmd_z, self._sq_from = 0.76, None
            self._set_iface("hands")
            self._next, self._blocked, self._incomplete, self._stale_k = None, None, False, None
            self._segs, self._walk_on, self._walk_goal = None, False, None
            self._anc_off, self._v_slow, self.notes = np.zeros(3), np.zeros(2), ""
            self.rob.grip_cmd = {s: 2 * MAX_HALF_OPEN for s in ("left", "right")}
            self.rob.arm_vel, self.rob.ovr_w = {}, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["scripted", "claude"], default="scripted")
    ap.add_argument("--model", default="sonnet-5.6", choices=list(MODELS))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--seed", type=int, default=0, help="object layout")
    ap.add_argument("--walk-speed", type=float, default=0.3, help="m/s; higher = longer strides (0.3 -> ~20 cm per step)")
    ap.add_argument("--autotest", nargs="*", default=None, help='testing: "seconds:instruction" ... ("N:__quit__" closes)')
    a = ap.parse_args()
    locomanip.WALK_V = float(np.clip(a.walk_speed, 0.1, 0.5))
    text2motion.CLAUDE_TIMEOUT_S = 45
    a.mode, a.action, a.comp, a.scene, a.queue_s, a.keep_moving, a.script, a.duration, a.tag = "keyframe", "delta_eef", "task", "two", 6.0, False, [], 0, ""
    demo = LocoGui(a)
    for f in (demo.llm_loop, demo.settle_loop, demo.sim_loop):
        threading.Thread(target=f, daemon=True).start()
    root = tk.Tk()
    auto = [(float(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in (a.autotest or [])]
    names = ", ".join(o["name"].replace("_", " ") for o in demo.objects)
    app = App(
        root,
        demo,
        auto,
        title="G1 pick & place - three tables",
        quick=QUICK,
        keep_moving=False,
        hint=f"Objects: {names}. Disks: blue, orange (table 1), green, pink (table 2), yellow, purple (low table). Tell the robot what to do, e.g. "
        "'put the red cube on the green disk', and press Enter. Join steps with 'then'. With Claude selected it also does free motion: 'wave', 'dance for me', 'do two squats', 'walk in a circle'.",
    )
    pol = tk.StringVar(value=demo.policy)
    for text, v in (("Scripted (instant, free)", "scripted"), ("Claude (cameras)", "claude")):
        tk.Radiobutton(
            app.top,
            text=text,
            value=v,
            variable=pol,
            command=lambda: setattr(demo, "policy", pol.get()),
            fg="#c8d0e0",
            bg="#1e1f24",
            selectcolor="#2a2c33",
            activebackground="#1e1f24",
        ).pack(side="left", padx=4)
    root.mainloop()
    if a.autotest is not None:
        print("\n".join(getattr(app, "dbg", [])))
        for e in demo.log:
            if e["event"] in ("skill", "claude"):
                print({k: v for k, v in e.items() if k != "kf"})
        print("frames", app.n_frames_shown, "cost", round(sum(e.get("cost", 0) for e in demo.log), 3), "placed", demo.placed_on, "down", demo.down)
        if demo.frame is not None:
            from PIL import Image

            Image.fromarray(demo.frame).save(os.path.join(tempfile.gettempdir(), "loco_gui.png"))
    import sys

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
