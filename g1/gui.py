#!/usr/bin/env python3
"""GUI for the real-time language -> Claude -> MotionBricks -> SuperMimic -> G1 demo (Tkinter, local window only).

    .venv/bin/python text2motion_gui.py              # default model: Sonnet 5.6
    .venv/bin/python text2motion_gui.py --model opus-5.6

Type an instruction and press Enter. Buttons: Stop (freeze now), Reset (stand at origin), quick commands.
After a fall control continues and it keeps accepting instructions (try "get up"); Reset teleports it back to standing.
Drag the 3D view to orbit, scroll to zoom. The simulation runs in real time in a background thread.
"""

import argparse
import os
import queue
import sys
import threading
import time

# The venv's Tcl/Tk lookup uses the venv prefix; point it at the base interpreter's libraries (mise Python).
for _var, _dir in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
    _p = os.path.join(sys.base_prefix, "lib", _dir)
    if os.path.isdir(_p):
        os.environ.setdefault(_var, _p)
import tkinter as tk
from tkinter import ttk

import mujoco
import numpy as np
from PIL import Image, ImageTk

from g1.text2motion import MODELS, Demo
from g1.tracker import DT

W, H, FPS = 800, 560, 25
QUICK = [
    "get up",
    "walk forward two meters",
    "turn to face left",
    "wave your right arm above your head",
    "squat down, then stand back up",
    "walk in a small circle",
    "walk back to where you started, facing forward",
    "stand normally with arms relaxed",
]


class GuiDemo(Demo):
    def __init__(self, args):
        args.headless = False
        super().__init__(args)
        self.msgs = queue.Queue()
        self.frame, self.frame_lock = None, threading.Lock()
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.rob.pelvis
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.5, 120, -15
        self.rtf, self.cost = 1.0, 0.0

    def _say(self, s):  # Claude / system messages -> GUI log
        tag = "claude" if "Claude (" in s else ("err" if "error" in s.lower() or "fell" in s.lower() else "sys")
        self.msgs.put((tag, s))

    def set_model(self, name):
        i = self.cmd.index("--model")
        self.cmd[i + 1] = MODELS[name]
        self.msgs.put(("sys", f"[t={self.k * DT:5.1f}s] model -> {name}"))

    def reset(self):
        self.manual_reset()  # the ONLY way back to standing after a fall

    # ---------------- simulation + rendering thread ----------------
    def sim_loop(self):
        self.rob.m.vis.global_.offwidth, self.rob.m.vis.global_.offheight = max(W, 640), max(H, 480)
        renderer = mujoco.Renderer(self.rob.m, H, W)
        start, n, frames = time.perf_counter(), 0, 0
        t_rtf, n_rtf = time.perf_counter(), 0
        self.reset_clock = False
        while not self.stop_ev.is_set():
            if self.reset_clock:
                start, n, self.reset_clock = time.perf_counter(), 0, False
            self.control_step()  # control continues after a fall: the operator can ask it to get up
            n += 1
            n_rtf += 1
            if n % int(round(1 / (FPS * DT))) == 0:
                with self.lock:
                    renderer.update_scene(self.rob.d, self.cam)
                    kfs = [e for e in self.instr_kfs if e["until_t"] >= self.k * DT][-6:]
                scn = renderer.scene
                for e in kfs:  # queued keyframe targets
                    if scn.ngeom >= scn.maxgeom:
                        break
                    mujoco.mjv_initGeom(
                        scn.geoms[scn.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.05, 0, 0]),
                        np.array([*(e.get("pos_world_ref") or e["pos"][:2]), 0.05]),
                        np.eye(3).flatten(),
                        np.array([0.2, 0.9, 0.3, 0.8]),
                    )
                    scn.ngeom += 1
                img = renderer.render()
                with self.frame_lock:
                    self.frame = img.copy()
                frames += 1
            now = time.perf_counter()
            if now - t_rtf > 1.0:
                self.rtf, t_rtf, n_rtf = n_rtf * DT / (now - t_rtf), now, 0
            sl = start + n * DT - time.perf_counter()
            if sl > 0:
                time.sleep(sl)
            elif sl < -0.5:
                start = time.perf_counter() - n * DT


class App:
    def __init__(self, root, demo, autotest=None, title=None, quick=None, hint=None, keep_moving=True):
        self.root, self.d = root, demo
        root.title(title or "G1 language control - Claude -> MotionBricks -> SuperMimic (real time)")
        root.configure(bg="#1e1f24")
        style = ttk.Style()
        style.theme_use("clam")
        left = tk.Frame(root, bg="#1e1f24")
        left.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        right = tk.Frame(root, bg="#1e1f24")
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.view = tk.Label(left, bg="black", width=W, height=H)
        self.view.pack()
        self.view.bind("<B1-Motion>", self.orbit)
        self.view.bind("<ButtonPress-1>", lambda e: setattr(self, "_drag", (e.x, e.y)))
        self.view.bind("<MouseWheel>", self.zoom)
        self.status = tk.Label(left, text="", anchor="w", fg="#c8d0e0", bg="#1e1f24", font=("Menlo", 12))
        self.status.pack(fill="x", pady=(6, 0))

        top = tk.Frame(right, bg="#1e1f24")
        top.pack(fill="x")
        tk.Label(top, text="Model:", fg="#c8d0e0", bg="#1e1f24", font=("Helvetica", 13)).pack(side="left")
        self.model = tk.StringVar(value=demo.args.model)
        mb = ttk.Combobox(top, textvariable=self.model, values=list(MODELS), state="readonly", width=12)
        mb.pack(side="left", padx=6)
        mb.bind("<<ComboboxSelected>>", lambda e: demo.set_model(self.model.get()))
        self.keep = tk.BooleanVar(value=getattr(demo.args, "keep_moving", True))
        self.top = top
        cb = tk.Checkbutton(
            top,
            text="keep moving while Claude thinks",
            variable=self.keep,
            fg="#c8d0e0",
            bg="#1e1f24",
            selectcolor="#2a2c33",
            activebackground="#1e1f24",
            command=lambda: setattr(demo.args, "keep_moving", bool(self.keep.get())),
        )
        if keep_moving:
            cb.pack(side="left", padx=10)
        ttk.Button(top, text="Stop", command=lambda: self.send("stop")).pack(side="right", padx=2)
        ttk.Button(top, text="Reset", command=demo.reset).pack(side="right", padx=2)

        self.log = tk.Text(
            right,
            width=58,
            height=24,
            wrap="word",
            bg="#121317",
            fg="#d8dde8",
            insertbackground="white",
            font=("Helvetica", 13),
            relief="flat",
            padx=8,
            pady=6,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True, pady=6)
        for tag, col in (("you", "#ffd479"), ("claude", "#8fd6ff"), ("sys", "#9aa3b2"), ("err", "#ff7b7b")):
            self.log.tag_configure(tag, foreground=col)

        qf = tk.Frame(right, bg="#1e1f24")
        qf.pack(fill="x")
        for i, q in enumerate(quick or QUICK):
            ttk.Button(qf, text=q, command=lambda q=q: self.send(q)).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        qf.columnconfigure(0, weight=1)
        qf.columnconfigure(1, weight=1)

        ef = tk.Frame(right, bg="#1e1f24")
        ef.pack(fill="x", pady=(8, 0))
        self.entry = tk.Entry(ef, font=("Helvetica", 15), bg="#2a2c33", fg="white", insertbackground="white", relief="flat")
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self.send(self.entry.get()))
        ttk.Button(ef, text="Send", command=lambda: self.send(self.entry.get())).pack(side="left", padx=(6, 0))
        self.entry.focus_set()
        self.write("sys", hint or "Type an instruction for the robot and press Enter (e.g. 'walk forward two meters, then wave').")
        self.photo = None
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.autotest = sorted(autotest or [])
        self.t0 = time.time()
        self.n_frames_shown = 0
        root.after(40, self.tick)

    def write(self, tag, s):
        self.log.configure(state="normal")
        self.log.insert("end", s + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def send(self, text):
        text = text.strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.write("you", f"[t={self.d.k * DT:5.1f}s] YOU: {text}")
        if text.lower() == "reset":
            self.d.reset()
            return
        self.d.submit(text)

    def orbit(self, e):
        x0, y0 = getattr(self, "_drag", (e.x, e.y))
        self.d.cam.azimuth -= 0.4 * (e.x - x0)
        self.d.cam.elevation = float(np.clip(self.d.cam.elevation - 0.3 * (e.y - y0), -80, 10))
        self._drag = (e.x, e.y)

    def zoom(self, e):
        self.d.cam.distance = float(np.clip(self.d.cam.distance * (0.9 if e.delta > 0 else 1.1), 1.0, 12.0))

    def tick(self):
        d = self.d
        while not d.msgs.empty():
            self.write(*d.msgs.get())
        with d.frame_lock:
            fr = d.frame
        if fr is not None:
            self.photo = ImageTk.PhotoImage(Image.fromarray(fr))
            self.view.configure(image=self.photo)
            self.n_frames_shown += 1
        with d.lock:
            queued = max(0.0, d.queued_end() * DT - d.k * DT)
            instr = d.instr or "-"
            state = "idle" if d.instr is None or (d.done and queued < 0.05) else ("executing" if d.done else "planning")
            if d.down:
                state = f"DOWN {d.k * DT - (d.down_since or 0):.0f}s - say 'get up' or Reset"
        d.cost = sum(e.get("cost", 0) for e in d.log)
        ts = d.thinking_since
        think = f"Claude thinking... {time.time() - ts:4.1f}s" if ts else f"last reply {d.last_lat or 0:.1f}s"
        self.status.configure(text=f"t={d.k * DT:6.1f}s   RTF {d.rtf:4.2f}   queued {queued:4.1f}s   {think}   cost ${d.cost:.3f}   [{state}] {instr[:36]}")
        el = time.time() - self.t0
        if self.autotest is not None and el - getattr(self, "_last_dbg", -9) >= 5:
            self._last_dbg = el
            with d.lock:
                x = float(d.robot_qpos[0])
                nq = len(d.chain.q)
            self.dbg = getattr(self, "dbg", []) + [
                f"wall {el:5.1f}s sim {d.k * DT:5.1f}s RTF {d.rtf:4.2f} buffer {nq} frames "
                f"queued {queued:4.1f}s x={x:+.2f} z={float(d.robot_qpos[2]):.2f} [{state}]"
            ]
        while self.autotest and self.autotest[0][0] <= el:
            t_s, txt = self.autotest.pop(0)
            if txt == "__quit__":
                self.close()
                return
            if txt == "__push__":  # test hook: shove the pelvis to force a fall
                with self.d.lock:
                    self.d.rob.d.qvel[0:2] += np.array([3.0, 1.5])
                    self.d.rob.d.qvel[3:5] += np.array([9.0, 6.0])  # strong roll/pitch spin -> topple
                self.write("sys", "(test) pushing the robot over")
                continue
            self.send(txt)
        self.root.after(40, self.tick)

    def close(self):
        self.d.stop_ev.set()
        self.root.after(100, self.root.destroy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet-5.6", choices=list(MODELS))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--queue-s", type=float, default=6.0)
    ap.add_argument(
        "--no-keep-moving",
        dest="keep_moving",
        action="store_false",
        help="finish the previous motion (stopping at its end) instead of continuing while Claude thinks",
    )
    ap.add_argument("--autotest", nargs="*", default=None, help='testing: "seconds:instruction" ... ("N:__quit__" closes)')
    args = ap.parse_args()
    args.script, args.duration = [], 0
    demo = GuiDemo(args)
    threading.Thread(target=demo.llm_loop, daemon=True).start()
    threading.Thread(target=demo.settle_loop, daemon=True).start()
    threading.Thread(target=demo.sim_loop, daemon=True).start()
    root = tk.Tk()
    auto = [(float(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in (args.autotest or [])]
    app = App(root, demo, auto)
    root.mainloop()
    if args.autotest is not None:  # print a summary for automated checks
        log = demo.log
        print("\n".join(getattr(app, "dbg", [])))
        print(
            f"frames shown {app.n_frames_shown}, sim t {demo.k * DT:.1f}s, RTF {demo.rtf:.2f}, claude calls "
            f"{sum(e['event'] == 'claude' for e in log)}, keyframes {len(demo.queued_kf)}, cost ${sum(e.get('cost', 0) for e in log):.3f}"
        )
        for e in log:
            if e["event"] == "claude" and not e.get("stale"):
                print(f"  t={e['t']:5.1f} ({e['latency_s']}s) {e['say']}  [{e['n_kf']} kf]")


if __name__ == "__main__":
    main()
