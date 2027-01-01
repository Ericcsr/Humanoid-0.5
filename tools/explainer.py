"""Method explainer video from recorded runs (tools/record.py) and the report's data:
  python -m tools.explainer RUN_DIR OUT.mp4 [--still SCENE:SECONDS OUT.png]
RUN_DIR needs the runs place, cheer (Claude), gait_final, gait_onekf (bench.gait) and with05, without05 (bench.commands 900); gait_onekf and
without05 come from the development version, which still has the switches to turn parts of System 0.5 off."""

import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from g1.paths import ROOT
from tools.render import FPS, Run, font, panel, wrap, writer

W, H = 1280, 720
INK, GREY, BLUE, ORANGE, GREEN, CORAL = (25, 25, 25), (105, 110, 120), (37, 125, 224), (244, 114, 48), (0, 160, 128), (200, 92, 50)
DT = 0.02
RUNS = ""


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def at(run, t):
    """Recorded frame at time t."""
    return int(np.searchsorted(run.t, t))


def canvas():
    return Image.new("RGB", (W, H), (250, 251, 253))


def text(img, xy, s, size=26, fill=INK, bold=False, width=None, center=False, gap=1.35):
    d, f = ImageDraw.Draw(img), font(size, bold)
    y = xy[1]
    for ln in wrap(d, s, f, width) if width else s.split("\n"):
        d.text((xy[0] - (d.textlength(ln, font=f) / 2 if center else 0), y), ln, font=f, fill=fill)
        y += size * gap
    return y


def blend(a, b, k):
    return Image.blend(a, b, ease(k)) if k < 1 else b


def title(img, n, s):
    text(img, (56, 36), s, 36, bold=True)
    if n:
        d = ImageDraw.Draw(img)
        for i in range(7):
            d.ellipse((W - 214 + 24 * i, 52, W - 204 + 24 * i, 62), fill=CORAL if i == n - 1 else (212, 216, 223))


def sub(img, s):
    """Explanation at the bottom, in place of a voice."""
    d, f = ImageDraw.Draw(img), font(25)
    lines = wrap(d, s, f, W - 190)
    y = H - 40 - 34 * len(lines)
    img = panel(img, (56, y - 14, W - 56, H - 24), fill=(255, 255, 255, 235))
    for i, ln in enumerate(lines):
        text(img, (W / 2, y + 34 * i), ln, 25, center=True)
    return img


def pick(t, steps):
    return [s for t0, s in steps if t >= t0][-1]


def arrow(d, a, b, fill, w=4, head=13):
    a, b = np.array(a, float), np.array(b, float)
    u = (b - a) / max(1e-6, np.linalg.norm(b - a))
    n = np.array([-u[1], u[0]])
    d.line([tuple(a), tuple(b - u * head * 0.8)], fill=fill, width=w)
    d.polygon([tuple(b), tuple(b - u * head + n * head * 0.55), tuple(b - u * head - n * head * 0.55)], fill=fill)


# ---------------- 3D helpers
def connector(scene, a, b, rgba, width=0.008, kind=mujoco.mjtGeom.mjGEOM_ARROW):
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, kind, width, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def ball(scene, p, r, rgba, flat=False):
    g = scene.geoms[scene.ngeom]
    size = np.array([r, r * 0.5, 0.002]) if flat else np.full(3, r)
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID if flat else mujoco.mjtGeom.mjGEOM_SPHERE,
        size,
        np.asarray(p, float),
        np.eye(3).flatten(),
        np.array(rgba, np.float32),
    )
    scene.ngeom += 1


class Ghosts:
    """Further copies of the robot in other poses, tinted."""

    def __init__(self, run):
        self.run, self.d, self.opt, self.pert = run, mujoco.MjData(run.m), mujoco.MjvOption(), mujoco.MjvPerturb()
        root = run.m.body("pelvis").id
        self.robot = {g for g in range(run.m.ngeom) if run.m.body_rootid[run.m.geom_bodyid[g]] == run.m.body_rootid[root]}
        self.jq = [
            run.m.jnt_qposadr[j]
            for j in range(run.m.njnt)
            if "finger" not in run.m.joint(j).name and run.m.body_rootid[run.m.jnt_bodyid[j]] == run.m.body_rootid[root]
        ]

    def add(self, scene, pose36, shift, tint, alpha):
        m, d = self.run.m, self.d
        d.qpos[:] = self.run.q[0]
        d.qpos[:3] = np.asarray(pose36[:3]) + shift
        d.qpos[3:7] = pose36[3:7]
        d.qpos[self.jq[1:]] = pose36[7:]
        mujoco.mj_forward(m, d)
        n0 = scene.ngeom
        mujoco.mjv_addGeoms(m, d, self.opt, self.pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        k = n0
        for i in range(n0, scene.ngeom):
            g = scene.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in self.robot:
                g.rgba[:] = (*tint, alpha)
            else:
                g.rgba[3] = 0
            k += 1


# ---------------- scenes: generator functions of (duration)
def s_title():
    r = Run(RUNS + "/cheer", W, H)
    r.cam.azimuth, r.cam.elevation, r.cam.distance = 160, -14, 3.0
    for i in range(int(5.5 * FPS)):
        t = i / FPS
        r.cam.azimuth = 168 - 2.5 * t
        q = at(r, 112.5 + 1.5 * t)
        az = math.radians(r.cam.azimuth)
        r.cam.lookat[:] = (r.q[q, 0] - 0.75 * math.sin(az), r.q[q, 1] + 0.75 * math.cos(az), 0.95)  # robot right of the title
        img = Image.fromarray(r.image(q, follow=False))
        k = ease(t / 0.8)
        img = panel(img, (56, 70, 660, 330), fill=(255, 255, 255, int(228 * k)))
        if k > 0.6:
            text(img, (84, 94), "Humanoid-0.5", 46, bold=True)
            text(img, (84, 146), "Fluid agentic humanoid control needs a System 0.5", 23)
            text(
                img,
                (84, 200),
                "The missing layer between an agent that answers every ten seconds and a body that must balance fifty times a second.",
                22,
                GREY,
                width=540,
            )
        yield img


def s_gap():
    for i in range(int(10.5 * FPS)):
        t = i / FPS
        img = canvas()
        title(img, 1, "Two layers that cannot talk to each other")
        d = ImageDraw.Draw(img)
        x0, x1, span = 370, 1200, 20.0
        now = min(span, 2.6 * t)
        X = lambda s: x0 + (x1 - x0) * s / span
        rows = (
            (190, "System 2", "the agent: a reply in 6–11 s", CORAL),
            (330, "Keyframes", "one pose per 1–2 s", GREEN),
            (470, "System 0", "balance: 50 actions per second", BLUE),
        )
        for y, a, b, c in rows:
            text(img, (70, y - 24), a, 27, bold=True)
            text(img, (70, y + 10), b, 19, GREY)
            d.line((x0, y, x1, y), fill=(222, 226, 232), width=3)
        for s in np.arange(0, now, 0.1):
            d.line((X(s), 455, X(s), 485), fill=BLUE, width=2)
        for a in (0.0, 9.5):
            if now > a:
                d.rounded_rectangle((X(a), 168, max(X(a) + 2, X(min(now, a + 8.6))), 212), 8, fill=(247, 222, 210))
                text(img, (X(a) + 14, 178), "thinking" if now < a + 8.6 else "reply", 19, CORAL)
        for a in (8.6, 18.1):
            if now > a and t > 3.6:
                for j in range(5):
                    s = a + 0.35 + 1.5 * j
                    if s < span:
                        d.ellipse((X(s) - 9, 321, X(s) + 9, 339), fill=GREEN)
                        arrow(d, (X(min(a, span)), 214), (X(s), 318), (160, 215, 200), 2, 9)
        img = sub(
            img,
            pick(
                t,
                [
                    (0, "System 2 is an agent like Claude. It sees and decides, but a reply takes seconds. System 0 keeps the robot upright and cannot wait."),
                    (4.8, "The agent can write sparse keyframes, a second or two apart. Something has to turn them into motion that System 0 can follow."),
                ],
            ),
        )
        yield img


def s_chain():
    says = [
        (0, "System 2: Claude looks through the head and wrist cameras and replies with one to eight keyframes."),
        (3.6, "System 0: SuperMimic, a pretrained tracking policy, follows a continuous motion and keeps the robot upright."),
        (7.2, "System 0.5 connects them. MotionBricks, also pretrained, adds footsteps, weight shifts and arm swing between keyframes."),
        (11.2, "Our controllers correct hands, strides and squats from measurements. No images, no task knowledge, no training."),
    ]

    def box(img, x, y, w, h, k, color, head, body, on):
        fade = lambda c: tuple(int(250 + (v - 250) * k) for v in c)
        ImageDraw.Draw(img).rounded_rectangle((x, y, x + w, y + h), 14, fill=(255, 255, 255), outline=fade(color), width=5 if on else 2)
        text(img, (x + w / 2, y + 16), head, 25, fade(INK), True, center=True)
        text(img, (x + w / 2, y + 55), body, 17, fade(GREY), center=True)

    for i in range(int(16 * FPS)):
        t = i / FPS
        img = canvas()
        title(img, 2, "System 0.5")
        d = ImageDraw.Draw(img)
        show = lambda t0: ease((t - t0) / 0.6)
        line = (120, 126, 136)
        if show(7.2) > 0:
            k = show(7.2)
            d.rounded_rectangle(
                (372, 132, 812, 512),
                18,
                fill=tuple(int(250 + (v - 250) * k) for v in (232, 248, 243)),
                outline=tuple(int(250 + (v - 250) * k) for v in GREEN),
                width=3,
            )
            text(img, (592, 146), "System 0.5", 28, GREEN, True, center=True)
            box(img, 402, 196, 380, 112, k, GREEN, "MotionBricks", "keyframes → continuous motion, 30 Hz".replace("→", "to"), t < 11.2)
            arrow(d, (306, 252), (396, 252), line, 3)
            arrow(d, (788, 252), (868, 252), line, 3)
            text(img, (318, 222), "poses", 17, GREY)
        if show(0.2) > 0:
            text(img, (186, 150), "System 2", 28, CORAL, True, center=True)
            box(img, 66, 196, 240, 112, show(0.2), CORAL, "Claude", "3 cameras + state\na reply in 6–11 s", t < 3.6)
        if show(3.6) > 0:
            text(img, (1044, 150), "System 0", 28, BLUE, True, center=True)
            box(img, 874, 196, 340, 112, show(3.6), BLUE, "SuperMimic", "tracks the motion and balances\n50 actions per second", 3.6 <= t < 7.2)
        if show(11.2) > 0:
            box(img, 402, 370, 380, 112, show(11.2), GREEN, "Hands, strides, squats", "corrected from measurements, 50 Hz", True)
            arrow(d, (592, 366), (592, 314), GREEN)
            d.line([(186, 310), (186, 426), (390, 426)], fill=GREEN, width=4)
            arrow(d, (370, 426), (398, 426), GREEN)
            d.line([(786, 426), (1044, 426), (1044, 326)], fill=GREEN, width=4)
            arrow(d, (1044, 340), (1044, 312), GREEN)
            text(img, (200, 394), "hand displacements", 17, GREY)
            text(img, (838, 394), "arm motors, standing", 17, GREY)
        yield sub(img, pick(t, says))


def s_keyframes():
    r = Run(RUNS + "/place", W, H)
    gh = Ghosts(r)
    seg = r.info["segments"][:5]
    r.cam.azimuth, r.cam.elevation, r.cam.distance = 180, -24, 4.7
    t0, t1 = seg[0]["k0"] * DT, seg[-1]["k1"] * DT
    for i in range(int(13 * FPS)):
        t = i / FPS
        run_t = t0 + (t - 4.5) * (t1 - t0 + 0.5) / 8.0
        shown = min(5, int(t / 0.7) + 1)
        active = next((j for j, s in enumerate(seg) if run_t < s["k1"] * DT), 4) if t > 4.5 else None

        def extra(scene, run):
            for j, s in enumerate(seg[:shown]):
                on = j == active
                gh.add(scene, s["pose"], np.array([-1.9, 1.15 * j - 2.3, 0.0]), (0.15, 0.49, 0.88) if not on else (0.96, 0.45, 0.19), 0.45 if not on else 0.8)

        # the robot stands in front of the row of keyframes; tables are left out of view
        r.cam.lookat[:] = (-0.3, 0.0, 0.85)
        q = int(np.searchsorted(r.t, max(t0, run_t)))
        r.set(q)
        img = Image.fromarray(clean(r, q, extra))
        img = panel(img, (40, 24, 800, 92))
        title(img, 4, "Sparse intent becomes continuous motion")
        img = sub(
            img,
            pick(
                t,
                [
                    (0, "“Wave”: these five poses are all Claude wrote. Each is a pelvis position and a few joint angles."),
                    (4.5, "Grey: what the robot does. The motion between the poses comes from MotionBricks, the balance from SuperMimic."),
                ],
            ),
        )
        yield img


def clean(r, i, extra, keep=()):
    """Render without tables and objects."""
    hide = [
        g
        for g in range(r.m.ngeom)
        if r.m.body_rootid[r.m.geom_bodyid[g]] != r.m.body_rootid[r.m.body("pelvis").id] and r.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
    ]
    old = r.m.geom_rgba[hide].copy()
    r.m.geom_rgba[hide, 3] = 0
    px = r.image(i, extra, follow=False)
    r.m.geom_rgba[hide] = old
    return px


def s_hand():
    r = Run(RUNS + "/place", W, H)
    segs = [s for s in r.info["segments"] if s.get("dhand") and s["dhand"].get("right")]
    a = next(j for j, s in enumerate(segs) if s["k0"] * DT > 56)
    hover, lower, lift = segs[a - 1], segs[a], segs[a + 1]
    t_grip = lift["k0"] * DT
    cube = r.m.body("red_cube").id
    start = hover["k0"] * DT - 0.4
    marks = {}

    def tcp(t):
        r.set(int(np.searchsorted(r.t, t)))
        return r.d.site_xpos[r.arms["right"]].copy()

    for name, s in (("hover", hover), ("lower", lower), ("lift", lift)):
        p = tcp(s["k0"] * DT)
        marks[name] = (s["k0"] * DT, p, p + np.array(s["dhand"]["right"]))
    plan = [
        (0.0, 3.2, start, start),
        (3.2, 6.2, start, hover["k1"] * DT + 0.4),
        (6.2, 8.2, lower["k0"] * DT - 0.05, lower["k0"] * DT - 0.05),
        (8.2, 13.5, lower["k0"] * DT, lift["k1"] * DT + 0.6),
    ]
    r.set(int(np.searchsorted(r.t, start)))
    c0 = r.d.xpos[cube].copy()
    for i in range(int(14 * FPS)):
        t = i / FPS
        st = plan[-1][3]
        for u0, u1, a0, a1 in plan:
            if u0 <= t < u1:
                st = a0 + (a1 - a0) * (t - u0) / (u1 - u0)
        cur = "hover" if t < 6.2 else ("lower" if st < t_grip - 0.9 else "lift")
        _, p, q = marks[cur]

        def extra(scene, run):
            ball(scene, p, 0.011, (0.15, 0.49, 0.88, 1))
            if t > 0.8:
                connector(scene, p, p + (q - p) * ease((t - 0.8) / 0.8), (0.96, 0.35, 0.1, 1), 0.009)

        r.cam.lookat[:] = (c0[0] - 0.06, c0[1] + 0.03, c0[2] + 0.13)
        r.cam.azimuth, r.cam.elevation, r.cam.distance = 128 + 1.2 * t, -18, 1.15
        img = Image.fromarray(r.image(int(np.searchsorted(r.t, st)), extra, follow=False))
        img = panel(img, (40, 24, 800, 92))
        title(img, 5, "Errors close faster than the agent can")
        img = panel(img, (40, 112, 510, 206))
        d = ImageDraw.Draw(img)
        d.ellipse((60, 132, 76, 148), fill=BLUE)
        text(img, (88, 128), "gripper, as measured in Claude’s state", 18)
        arrow(d, (56, 180), (82, 180), ORANGE, 5)
        v = ", ".join(f"{100 * x:+.0f}" for x in (q - p))
        text(img, (94, 168), f"displacement Claude asked for: [{v}] cm", 18)
        yield sub(
            img,
            pick(
                t,
                [
                    (0, "Claude computes “object minus gripper”. Errors made before this look cancel, because the gripper position is measured."),
                    (6.2, "It looks again, corrects, then lowers, closes and lifts in one reply. Feedback on the real gripper removes sag and sway."),
                ],
            ),
        )


def s_chart():
    names, comps = (
        (("abs_joint", "absolute joints"), ("rel_joint", "relative joints"), ("delta_eef", "hand displacement")),
        (("none", "no compensation", BLUE), ("joint", "joint feedback", ORANGE), ("task", "gripper feedback", GREEN)),
    )
    n = {}
    with open(os.path.join(ROOT, "report", "data", "pick.jsonl")) as f:
        for line in f:
            x = json.loads(line)
            n.setdefault(x["variant"], []).append(bool(x["success"] and x.get("held_at_plate")))
    for i in range(int(10 * FPS)):
        t = i / FPS
        img = canvas()
        title(img, 5, "How should the agent address the hands? 20 layouts each")
        d = ImageDraw.Draw(img)
        y0, y1 = 520, 190
        for v in (0, 10, 20):
            y = y0 + (y1 - y0) * v / 20
            d.line((110, y, 1180, y), fill=(226, 230, 236), width=2)
            text(img, (70, y - 12), str(v), 19, GREY)
        for a, (sp, lab) in enumerate(names):
            x = 180 + 350 * a
            for b, (c, _, col) in enumerate(comps):
                k = sum(n[f"{sp}_{c}"])
                g = ease((t - 0.4 - 1.2 * a - 0.25 * b) / 0.8)
                if g > 0:
                    top = y0 + (y1 - y0) * k * g / 20
                    d.rectangle((x + 92 * b, min(top, y0 - 1), x + 92 * b + 82, y0), fill=col)
                    text(img, (x + 92 * b + 41, top - 30), str(round(k * g)), 22, bold=True, center=True)
            text(img, (x + 133, y0 + 12), lab, 23, center=True)
        x = 110
        for _, lab, col in comps:
            d.rectangle((x, 122, x + 18, 140), fill=col)
            text(img, (x + 28, 118), lab, 20)
            x += 240
        yield sub(
            img,
            pick(
                t,
                [
                    (0, "A scripted policy with noisy vision placed the cube through each action space."),
                    (4.6, "Displacements work in 19 of 20 layouts. Absolute joints need feedback on the gripper to get close."),
                ],
            ),
        )


def s_strides():
    runs = [Run(RUNS + "/" + n, 630, 470) for n in ("gait_onekf", "gait_final")]
    clips = []
    for r in runs:
        x, fr = r.q[:, 0], 1 / np.median(np.diff(r.t))
        v = np.gradient(np.convolve(np.pad(x, 8, "edge"), np.ones(17) / 17, "valid")) * fr
        go = np.flatnonzero(v > 0.08)
        groups = np.split(go, np.flatnonzero(np.diff(go) > 25) + 1)
        g = max(groups, key=lambda g: x[g[-1]] - x[g[0]])
        feet = []
        for i in range(max(0, g[0] - 12), min(len(x), g[-1] + 25)):
            r.set(i)
            feet.append([r.d.xpos[r.m.body(f"{s}_ankle_roll_link").id].copy() for s in ("left", "right")])
        feet = np.array(feet)
        prints = []
        for f in (0, 1):
            sp = np.linalg.norm(np.gradient(feet[:, f, :2], axis=0), axis=1) * fr
            still, k = sp < 0.15, 0
            while k < len(still):
                j = k
                while j < len(still) and still[j]:
                    j += 1
                if j - k >= 3:
                    p = feet[k:j, f].mean(0)
                    if not prints or all(np.linalg.norm(p[:2] - q[1][:2]) > 0.04 for q in prints if q[2] == f):
                        prints.append((max(0, g[0] - 12) + k, p, f))
                k = max(j, k + 1)
        clips.append((max(0, g[0] - 12), g[-1] + 25, prints, x[g].mean(), fr))
    for i in range(int(12 * FPS)):
        t = i / FPS
        img = canvas()
        title(img, 6, "Small strides")
        for j, (r, (a, b, prints, xm, fr)) in enumerate(zip(runs, clips)):
            tt = t % ((b - a) / fr + 1.2)
            q = min(b, a + int(tt * fr))

            def extra(scene, run):
                for k, p, f in prints:
                    if k <= q:
                        ball(scene, (p[0] + 0.03, p[1], 0.004), 0.1, (0.96, 0.45, 0.19, 1) if f else (0.15, 0.49, 0.88, 1), True)

            r.cam.lookat[:] = (xm, r.q[a, 1], 0.55)
            r.cam.azimuth, r.cam.elevation, r.cam.distance = 90, -14, 2.5
            px = clean(r, q, extra)
            x = 10 + j * 630
            img.paste(Image.fromarray(px), (x, 104))
            img = panel(img, (x + 16, 118, x + 16 + (330 if j == 0 else 372), 160))
            text(img, (x + 32, 126), ("one keyframe per walk" if j == 0 else "one segment per left-right stride"), 21, bold=True)
        yield sub(
            img,
            pick(
                t,
                [
                    (0, "Asked for one keyframe a metre away, MotionBricks crosses it in one huge stride. Carried objects swing."),
                    (5.5, "We split walks into stride-long segments and correct the stance at the end. The longest stride falls from 114 to 38 cm on average."),
                ],
            ),
        )


def s_two():
    r = Run(RUNS + "/cheer", 700, 500)
    parts = [
        (
            "hands",
            88.5,
            93.5,
            '{"interface": "hands",\n "kf": [\n  {"dhand": {"right": [0.012, 0, -0.119]}},\n  {"grip": {"right": "close"}},\n  {"dhand": {"right": [0, 0, 0.18]}}]}',
            "For touching things: hand displacements, closed-loop walking, squatting.",
        ),
        (
            "body",
            110.0,
            121.0,
            '{"interface": "body",\n "next": "hands",\n "kf": [\n  {"j": {"right_shoulder_pitch": -2.5,\n         "left_shoulder_pitch": -2.6}},\n  ...]}',
            "For moving the body: free joints, so it can wave, dance or celebrate. The holding arm stays on our controller so that the can is not flung away.",
        ),
        (
            "hands",
            153.0,
            159.5,
            '{"interface": "hands",\n "done": true,\n "kf": [\n  {"dhand": {"right": [0, 0, -0.107]}},\n  {"grip": {"right": "open"}}]}',
            "Before hands take over again, the robot comes to rest and Claude gets fresh images.",
        ),
    ]
    each = 4.8
    for i in range(int(3 * each * FPS)):
        t = i / FPS
        iface, a, b, js, s = parts[min(2, int(t / each))]
        u = (t % each) / each
        img = canvas()
        title(img, 7, "One agent, two ways to address System 0.5")
        r.cam.azimuth, r.cam.elevation, r.cam.distance = 165 if b < 140 else 215, -16, 2.8
        img.paste(Image.fromarray(r.image(at(r, a + (b - a) * u))), (540, 104))
        d = ImageDraw.Draw(img)
        for j, n in enumerate(("hands", "body")):
            on = n == iface
            d.rounded_rectangle((56 + 226 * j, 118, 268 + 226 * j, 170), 12, fill=CORAL if on else (232, 235, 240))
            text(img, (162 + 226 * j, 129), n, 25, (255, 255, 255) if on else GREY, True, center=True)
        d.rounded_rectangle((56, 196, 520, 420), 12, fill=(240, 243, 247))
        from PIL import ImageFont

        try:
            mono = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 16)
        except OSError:
            mono = font(18)
        for j, ln in enumerate(js.split("\n")):
            d.text((74, 212 + 29 * j), ln, font=mono, fill=INK)
        text(img, (56, 436), "“pick up the green can, lift it high and celebrate, then put it on the pink disk”", 20, GREY, width=460)
        text(img, (58, 560), "reply shortened", 15, GREY)
        yield sub(img, s)


def s_without():
    """The same command with System 0.5 and with the keyframes interpolated straight into the tracker."""
    runs = [Run(RUNS + "/" + n, 630, 470) for n in ("without05", "with05")]
    end = runs[1].t[-1]
    speed = 3.0
    for i in range(int(13 * FPS)):
        t = i / FPS
        st = min(end - 0.05, speed * t)
        img = canvas()
        title(img, 3, "The same command, without and with it")
        for j, r in enumerate(runs):
            q = at(r, st)
            r.cam.lookat[:] = (0.62, 0.55, 0.62)
            r.cam.azimuth, r.cam.elevation, r.cam.distance = 212, -20, 3.5
            x = 10 + j * 630
            img.paste(Image.fromarray(r.image(q, follow=False)), (x, 104))
            img = panel(img, (x + 16, 118, x + 16 + (290 if j == 0 else 248), 160))
            text(img, (x + 32, 126), "without System 0.5" if j == 0 else "with System 0.5", 22, bold=True)
            img = panel(img, (x + 530, 530, x + 616, 562))
            text(img, (x + 544, 535), f"{st:.0f} s", 19, GREY)
        yield sub(
            img,
            pick(
                t,
                [
                    (0, "“put the red cube on the green disk”, scripted policy. Left: keyframes are interpolated and sent straight to the tracker."),
                    (6.5, "Left: the arm sags beside the cube and never reaches it. Over 10 layouts: 1 of 30 commands without System 0.5, 30 of 30 with it."),
                ],
            ),
        )


def s_end():
    rows = [("30/30", "commands at normal tables"), ("57/60", "at the low table, from a squat"), ("58/60", "two-handed"), ("0", "falls in 60 runs")]
    for i in range(int(7 * FPS)):
        t = i / FPS
        img = canvas()
        text(img, (W / 2, 70), "Humanoid-0.5: what it can do so far", 38, bold=True, center=True)
        for j, (a, b) in enumerate(rows):
            if t > 0.3 + 0.35 * j:
                x = 185 + 303 * j
                text(img, (x, 190), a, 62, CORAL, True, center=True)
                text(img, (x, 272), b, 20, GREY, center=True)
        if t > 1.8:
            text(img, (W / 2, 370), "Simulated, with a scripted policy, on layouts not used for tuning. Without System 0.5: 1/30.", 24, center=True)
            text(img, (W / 2, 408), "With Claude there are only single runs so far, and the robot still pauses while Claude thinks.", 24, center=True)
        if t > 2.6:
            text(img, (W / 2, 520), "github.com/Ericcsr/Humanoid-0.5", 30, BLUE, True, center=True)
        yield img


SCENES = [s_title, s_gap, s_chain, s_without, s_keyframes, s_hand, s_chart, s_strides, s_two, s_end]


def render(job):
    global RUNS
    RUNS, j, out = job
    w = writer(out, crf=20)
    for img in SCENES[j]():
        w.append_data(np.asarray(img.convert("RGB")))
    w.close()
    return out


def main():
    global RUNS
    RUNS = sys.argv[1]
    if "--still" in sys.argv:
        name, sec = sys.argv[sys.argv.index("--still") + 1].split(":")
        for k, img in enumerate(globals()["s_" + name]()):
            if k >= int(float(sec) * FPS):
                img.convert("RGB").save(sys.argv[2])
                return
    out = os.path.abspath(sys.argv[2])
    parts = [f"{out}.{j}.mp4" for j in range(len(SCENES))]
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(render, [(RUNS, j, p) for j, p in enumerate(parts)]))
    import imageio_ffmpeg

    with open(out + ".txt", "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            out + ".txt",
            "-c:v",
            "libx264",
            "-crf",
            "24",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out,
        ],
        check=True,
    )
    for p in [*parts, out + ".txt"]:
        os.remove(p)


if __name__ == "__main__":
    main()
