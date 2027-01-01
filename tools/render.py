"""Renders a run recorded by tools/record.py: python -m tools.render RUN OUT.mp4 [--speed 2] [--az 200] [--el -20] [--dist 3] [--captions]
The head camera is shown as an inset and Claude's own sentences as captions. Needs pillow and imageio-ffmpeg (requirements.txt)."""

import argparse
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
SKY = (232, 238, 247)
FONTS = ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def font(size, bold=False):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size, index=1 if bold and f.endswith(".ttc") else 0)
        except OSError:
            continue
    return ImageFont.load_default(size)


class Run:
    """Recorded states + model; image(i) is the scene at recorded frame i."""

    def __init__(self, path, w=1280, h=720):
        self.m = m = mujoco.MjModel.from_binary_path(path + ".mjb")
        f = np.load(path + ".npz")
        self.q, self.t, self.info = f["qpos"].astype(float), f["t"], json.loads(str(f["info"]))
        self.w, self.h = w, h
        m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
        m.vis.quality.shadowsize = 4096
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.45
        m.vis.headlight.specular[:] = 0.1
        m.vis.rgba.haze[:] = (*(c / 255 for c in SKY), 1)
        m.vis.map.haze = 0.9
        self._bright()
        self.d = mujoco.MjData(m)
        self.r, self.small = mujoco.Renderer(m, h, w), None
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.2, 200, -20
        self.look = None  # smoothed pelvis position the camera follows
        self.arms = {s: m.site(f"{s}_tcp").id for s in ("left", "right")}

    def _bright(self):
        """Light floor instead of the dark one of the demo; the background is filled in by sky()."""
        m = self.m
        m.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        m.light_dir[:] = (0.25, 0.2, -1)
        m.light_diffuse[:] = 0.22
        m.light_castshadow[1:] = False
        m.light_specular[:] = 0.05
        for i in range(m.ntex):
            a, n = m.tex_adr[i], m.tex_width[i] * m.tex_height[i] * m.tex_nchannel[i]
            px = m.tex_data[a : a + n].reshape(-1, m.tex_nchannel[i]).astype(float)
            if np.ptp(px, 0).max() > 0:
                g = px.mean(1)
                px[:] = np.array([214, 220, 229]) + 20 * ((g - g.min()) / np.ptp(g))[:, None]
            m.tex_data[a : a + n] = px.reshape(-1).astype(np.uint8)

    @staticmethod
    def sky(px):
        """There is no sky in the model: empty pixels are black, which no lit surface is."""
        px[px.max(2) <= 4] = SKY
        v = px.min(2)
        line = np.zeros(v.shape, bool)  # one-pixel dark seam at the horizon
        line[1:-1] = (v[1:-1] < 200) & (v[:-2] > 205) & (v[2:] > 205)
        px[line] = SKY
        return px

    def set(self, i):
        self.d.qpos[:] = self.q[min(max(i, 0), len(self.q) - 1)]
        mujoco.mj_forward(self.m, self.d)

    def image(self, i, extra=None, follow=True):
        self.set(i)
        if follow:
            p = self.q[max(0, i - 20) : i + 20, :3].mean(0)
            self.cam.lookat[:] = (p[0], p[1], 0.72)
        self.r.update_scene(self.d, self.cam)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
        if extra:
            extra(self.r.scene, self)
        return self.sky(self.r.render().copy())

    def head(self, i, w=400, h=300):
        self.set(i)
        if self.small is None:
            self.small = mujoco.Renderer(self.m, h, w)
        self.small.update_scene(self.d, camera="head")
        self.small.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
        return self.sky(self.small.render().copy())

    def said(self):
        """[(time of the reply, time the question was asked, sentence, interface)]"""
        out, iface, came = [], "hands", None
        for e in self.info.get("log", []):
            if e.get("event") == "interface":
                iface = e["to"]
            elif e.get("event") == "notes":  # logged when the reply arrives; the "claude" entry follows after a walk
                came = e["t"]
            elif e.get("event") == "claude" and e.get("kf"):
                t = e["t"] if came is None else came
                out.append((t, t - e["latency_s"], e["say"], iface))
                came = None
        return out


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for word in text.split():
        if draw.textlength(f"{cur} {word}".strip(), font=fnt) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return [*lines, cur]


def panel(img, box, radius=14, fill=(255, 255, 255, 225)):
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(lay).rounded_rectangle(box, radius, fill=fill)
    return Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")


def inset(img, pic, xy, label=None):
    x, y = xy
    h, w = pic.shape[:2]
    img = panel(img, (x - 5, y - 5, x + w + 5, y + h + 5), 10, (150, 160, 175, 255))
    img.paste(Image.fromarray(pic), (x, y))
    if label:
        d = ImageDraw.Draw(img)
        f = font(17, True)
        d.rounded_rectangle((x + 8, y + 8, x + 22 + d.textlength(label, font=f), y + 34), 8, fill=(255, 255, 255))
        d.text((x + 15, y + 11), label, font=f, fill=(40, 40, 40))
    return img


def caption(img, t, said, instruction, speed):
    """Instruction at the top, what Claude said last at the bottom."""
    W, H = img.size
    fb, fs = font(25, True), font(23)
    d = ImageDraw.Draw(img)
    top = f"“{instruction}”"
    img = panel(img, (24, 22, 56 + d.textlength(top, font=fb), 68))
    d = ImageDraw.Draw(img)
    d.text((40, 30), top, font=fb, fill=(25, 25, 25))
    now = [s for s in said if s[0] <= t]
    asking = any(a <= t < b for b, a, *_ in said)
    lines = wrap(d, now[-1][2], fs, W - 330) if now else ["…"]
    y = H - 30 - 31 * len(lines) - 14
    img = panel(img, (24, y, W - 24, H - 24))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((160, y + 10 + 31 * i), ln, font=fs, fill=(25, 25, 25))
    iface = now[-1][3] if now else None
    d.text((42, y + 10), "Claude", font=font(23, True), fill=(200, 92, 50))
    tag = "thinking" if asking else ({"body": "body interface", "hands": "hand interface"}.get(iface, ""))
    f = font(17)
    d.text((W - 44 - d.textlength(tag, font=f), y + 14), tag, font=f, fill=(110, 110, 110))
    sp = f"{speed:g}× speed"
    d.text((W - 30 - d.textlength(sp, font=f), 30), sp, font=f, fill=(70, 70, 70))
    return img


def writer(path, fps=FPS, crf=24):
    import imageio

    return imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        macro_block_size=8,
        ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("out", help=".mp4, or .png for one frame (--at)")
    ap.add_argument("--speed", type=float, default=2)
    ap.add_argument("--az", type=float, default=200)
    ap.add_argument("--el", type=float, default=-20)
    ap.add_argument("--dist", type=float, default=3.2)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--at", type=float)
    ap.add_argument("--instruction", default="")
    a = ap.parse_args()
    r = Run(a.run)
    r.cam.azimuth, r.cam.elevation, r.cam.distance = a.az, a.el, a.dist
    said = r.said()

    def frame(t):
        i = int(np.searchsorted(r.t, t))
        img = inset(Image.fromarray(r.image(i)), r.head(i, 360, 270), (r.w - 360 - 28, 74), "robot's view")
        return caption(img, t, said, a.instruction, a.speed) if a.instruction else img

    if a.at is not None:
        frame(a.at).save(a.out)
        return
    with_end = min(a.end, r.t[-1])
    w = writer(a.out)
    for t in np.arange(a.start, with_end, a.speed / FPS):
        w.append_data(np.asarray(frame(t)))
    w.close()


if __name__ == "__main__":
    main()
