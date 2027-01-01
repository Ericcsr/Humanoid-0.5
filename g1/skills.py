"""Pick-and-place by typed command, without Claude: a small command parser + a scripted policy that sends the same delta-EEF
keyframes Claude would send. It takes object positions from the simulator (no cameras), so it is instant and free.

  "put the green can on the pink disk"   "pick up the red cube"   "put it on the blue disk"   "move the red cube to table 2"
  "go to table 2"   "pick up the red cube and the yellow cube"   "put the red cube on the green disk and the yellow cube on the pink disk"   "move the blue cube to table 1"   "put the red cube on the low table"   several at once: "... then ..."
"""

import math
import re

import numpy as np

import g1.locomanip as L
import g1.robot as GL
from g1.tracker import DT, quat_to_rpy

LOW_BACK = 0.50  # low table: the squatting robot needs room for its knees
STAND_BACK, STAND_LEFT = 0.33, 0.15  # pelvis relative to the object for the right hand
LOW_LEFT = 0.025  # low table: squatting moves the body over the feet, which a walk leaves 5-9 cm to the right of the pelvis
RAISE = 0.17  # the empty hand must clear the 7 cm objects when the next walk starts
COLORS = ("red", "green", "yellow", "purple", "orange", "white", "blue", "pink")


class Cancelled(Exception):
    pass


class SkillError(Exception):
    pass


def parse(text, objects, disks):
    """-> list of steps ("pick", obj) | ("place", disk or ("table", n)) | ("goto", n), n = index in TABLES. Raises SkillError with a helpful text."""
    steps = []
    for part in re.split(r"\s*(?:,|;|\.|\band then\b|\bthen\b)\s*", text.lower().strip()):
        if not part:
            continue
        found = []  # (position, kind, name)
        for m in re.finditer(r"\b(%s)\s+(cube|block|box|can|cylinder|disk|disc|plate|circle)\b" % "|".join(COLORS), part):
            kind = {"block": "cube", "box": "cube", "cylinder": "can", "disc": "disk", "plate": "disk", "circle": "disk"}.get(m[2], m[2])
            name = f"{m[1]}_{kind}"
            if name not in objects and name not in disks:
                raise SkillError(f"there is no {m[1]} {kind}. Objects: {', '.join(objects)}. Disks: {', '.join(disks)}".replace("_", " "))
            found.append(name)
        obj, disk = [n for n in found if n in objects], [n for n in found if n in disks]
        tab = re.search(r"\b(?:table\s*(?:number\s*)?(1|2|3|one|two|three)|(first|second|third|low|lower|small|other)\s+table)\b", part)
        if tab and tab[2] == "other":
            raise SkillError("which table: table 1, table 2 or the low table?")
        table = None if not tab else {"1": 0, "one": 0, "first": 0, "2": 1, "two": 1, "second": 1}.get(tab[1] or tab[2], 2)
        if len(obj) > 2 or len(disk) > 2 or (len(obj) == 2 and len(disk) == 1) or (len(obj) == 1 and len(disk) == 2) or (len(obj) == 2 and obj[0] == obj[1]):
            raise SkillError("at most two objects (one per hand) with a disk each; join further steps with 'then'")
        if len(obj) == 2:
            if disk and disk[0] == disk[1]:
                raise SkillError("two objects do not fit on one disk")
            if table is not None:
                raise SkillError("name a disk for each object, or move them one after the other with 'then'")
            steps.append(("pick2", tuple(obj)))
            if disk:
                steps.append(("place2", dict(zip(obj, disk))))
        elif len(disk) == 2:
            if disk[0] == disk[1]:
                raise SkillError("two objects do not fit on one disk")
            steps.append(("place2", tuple(disk)))
        elif re.search(r"\b(go|walk|move|come)\s+(over\s+)?(back\s+)?to\b", part) and table is not None and not obj:
            steps.append(("goto", table))
        elif obj and not disk and table is None and re.search(r"\b(pick|grab|grasp|take|lift|get)\b", part):
            steps.append(("pick", obj[0]))
        elif obj and (disk or table is not None):
            steps += [("pick", obj[0]), ("place", disk[0] if disk else ("table", table))]
        elif not obj and (disk or table is not None) and re.search(r"\b(put|place|drop|set|bring|carry|it|down|release)\b", part):
            steps.append(("place", disk[0] if disk else ("table", table)))
        else:
            raise SkillError(
                f"I did not understand '{part}'. Try: put the red cube on the green disk / pick up the green can / go to table 2. (Free motion such as waving or dancing needs the Claude policy.)"
            )
    if not steps:
        raise SkillError("empty command")
    return steps


class Skills:
    """wait(seconds) advances (headless) or waits for (GUI) simulated time. say(text) reports to the operator."""

    def __init__(self, demo, wait, say):
        self.d, self._wait, self.say, self.my_id = demo, wait, say, None
        self.s = "right"  # working hand of the single-hand skills

    sgn = property(lambda self: -1 if self.s == "right" else 1)  # side of the working hand (left = +)

    # ---- helpers
    def wait(self, sec):
        self._wait(sec)
        self.check()

    def check(self):
        if self.my_id != self.d.instr_id:
            raise Cancelled()
        if self.d.down:
            raise SkillError("the robot fell: press Reset")

    tcp = lambda self: self.d.rob.d.site_xpos[self.d.rob.tcp[self.s]].copy()
    pos = lambda self, n: self.d.rob.d.xpos[self.d.obj_ids[n]].copy()

    def holding(self):
        """{side: object} for both hands."""
        s0, out = self.s, {}
        for self.s in ("right", "left"):
            n = self.held()
            if n:
                out[self.s] = n
        self.s = s0
        return out

    def held(self):
        """Name of the object in the working gripper, if any."""
        r = self.d.rob
        if r.grip_cmd[self.s] > 0.03 or r.grip_width(self.s) < 0.02:
            return None
        n = min(self.d.obj_ids, key=lambda o: np.linalg.norm(self.pos(o) - self.tcp()))
        return n if np.linalg.norm(self.pos(n) - self.tcp()) < 0.07 else None

    def table_of(self, p):
        return next((i for i, t in enumerate(GL.TABLES) if GL.over_table_one(t, p, 0.0)), None)

    def disk_xy(self, n):
        return np.array(next(g["xy"] for g in self.d.disks if g["name"] == n), float)

    def occupant(self, disk, besides=None):
        xy = self.disk_xy(disk)
        return next((n for n in self.d.obj_ids if n != besides and np.hypot(*(self.pos(n)[:2] - xy)) < 0.11 and self.pos(n)[2] > GL.top_z(xy) - 0.05), None)

    def send(self, kfs, settle):
        """Queue keyframes from the measured hand position and wait until they are done."""
        d = self.d
        with d.lock:
            d.arm.on_observation(d.rob.d.qpos)
        for k in kfs:
            pel, yaw = self.stance
            if not d._append({"yaw": yaw, "rp": [0, 0], "v": [0, 0], "j": {}, "frame": "world", "pos": [*pel, d._cmd_z], **k}, self.my_id):
                self.check()
                raise SkillError("motion planning was interrupted")
        self.wait((d.queued_end() - d.k) * DT + settle)
        self.settle()

    def settle(self):
        """Wait for the corrective steps after a walk."""
        t0 = self.d.k
        while self.d.walking() and self.d.k - t0 < 15 / DT:
            self.wait(0.1)

    def aim(self, xy_fn, z, dt, **k):
        """Bring the hand over a point in two looks; step closer when the point is out of the arm's comfortable range."""
        for i in range(4):
            xy = xy_fn()
            self.move_hand([*xy, z], dt, 0.8, **k)
            q, e = self.d.rob.d.qpos, np.linalg.norm(self.tcp()[:2] - xy_fn())
            f, l = GL.rot2(-quat_to_rpy(q[3:7])[2]) @ (np.asarray(xy)[:2] - q[:2])
            lo, hi = (0.40, 0.55) if self.d._cmd_z < 0.68 else (0.27, 0.41)
            if not (lo < f < hi and 0.06 < self.sgn * l < 0.26) and i < 3:  # outside the comfortable range of the lowered right hand
                self.d.restance(self.my_id)
                self.settle()
            elif i >= 1 and e < 0.015:
                break

    def move_hand(self, p, dt, settle, **k):
        self.send([{"dt": dt, "dhand": {self.s: list(np.asarray(p) - self.tcp())}, **k}], settle)

    def stance_for(self, xy, ti):
        t = GL.TABLES[ti]
        depth, left = GL.table_local(t, xy)
        back, front = (LOW_BACK, -0.29) if t.get("low") else (STAND_BACK, -0.20)
        return GL.table_world(t, min(depth - back, front), left - self.sgn * STAND_LEFT + (LOW_LEFT if t.get("low") else 0.0)), t["yaw"]

    def level(self, ti):
        """Squat in front of the low table; stand at the others."""
        low = bool(GL.TABLES[ti].get("low"))
        if low == (self.d._cmd_z < 0.68):
            return
        if low:
            for _ in range(2):  # knees and arm leave little room for a stance error here
                self.wait(0.3)
                e = GL.rot2(-self.stance[1]) @ (self.d.rob.d.qpos[:2] - self.stance[0])
                m, D = self.d.rob.m, self.d.rob.d
                fl, fr = (GL.rot2(-self.stance[1]) @ (D.xpos[m.body(f"{s}_ankle_roll_link").id][:2] - self.stance[0]) for s in ("left", "right"))
                if (
                    abs(e[0]) < 0.045 and abs(e[1]) < 0.06 and abs(fl[0] - fr[0]) < 0.14 and -0.14 < 0.5 * (fl[1] + fr[1]) < 0.0
                ):  # feet side by side, under the body
                    break
                self.d.restance(self.my_id)
                self.settle()
            self.say("squatting down")
        if not self.d._squat(L.SQUAT_Z if low else None, self.my_id):
            self.check()
            raise SkillError("the squat was interrupted")
        self.stance = (self.d._cmd_pel[0].copy(), self.d._cmd_pel[1])
        self.check()

    def go(self, pel, yaw, hands=None):
        """Walk to a stance (small steps). The hand travels close to the body, above table height."""
        d = self.d
        if d._cmd_z < 0.68:
            f = d._sq_from
            if f is not None and np.linalg.norm(np.asarray(pel) - f[0]) < 0.07:
                self.stance = (d._cmd_pel[0].copy(), d._cmd_pel[1])  # squatting at the right place already
                return
            self.level(0)  # stand up first
        q = d.rob.d.qpos
        ya = quat_to_rpy(q[3:7])[2]
        off, dy = np.linalg.norm(np.asarray(pel) - q[:2]), abs((yaw - ya + math.pi) % (2 * math.pi) - math.pi)
        if off < 0.07 and dy < 0.12:
            self.stance = (d._cmd_pel[0].copy(), d._cmd_pel[1])  # already there: keep standing
            return
        c = d._cmd_pel
        if np.linalg.norm(np.asarray(pel) - c[0]) < 0.05 and abs((yaw - c[1] + math.pi) % (2 * math.pi) - math.pi) < 0.1:
            self.stance = (np.array(c[0], float), c[1])  # told to stand here already but drifted off: corrective steps
            d.restance(self.my_id)
            self.settle()
            return
        self.stance = (np.array(d._cmd_pel[0], float), d._cmd_pel[1])
        if self.tcp()[2] < 0.85 and any(-0.45 < GL.table_local(t, q[:2])[0] < 0.3 for t in GL.TABLES):  # hand below the table top, next to it
            self.move_hand([*(q[:2] + GL.rot2(ya) @ np.array([0.28, 0.18 * self.sgn])), 0.92], 1.4, 0.2)
        self.stance = (np.asarray(pel, float), yaw)
        self.send([{"dt": 2.1, "carry": hands or True}], 0.2)
        if np.linalg.norm(self.d.rob.d.qpos[:2] - self.stance[0]) > 0.15:
            self.d.restance(self.my_id)
            self.settle()
            if np.linalg.norm(self.d.rob.d.qpos[:2] - self.stance[0]) > 0.15:
                raise SkillError("I could not get to where I need to stand")

    # ---- skills
    def goto(self, n):
        self.say(f"walking to {GL.TABLES[n]['name']}")
        self.go(GL.table_world(GL.TABLES[n], -0.34 if GL.TABLES[n].get("low") else -0.28, 0.0), GL.TABLES[n]["yaw"])

    def pick(self, n):
        have = self.holding()
        if n in have.values():
            return
        if len(have) == 2:
            raise SkillError("both hands are full: tell me where to put something first")
        self.s = "left" if "right" in have else "right"
        gz = 0.035 if n.endswith("cube") else 0.045
        for att in range(4):
            p = self.pos(n)
            ti = self.table_of(p)
            if ti is None or p[2] < GL.TABLES[ti]["height"] - 0.05:
                raise SkillError(f"the {n.replace('_', ' ')} is not on a table")
            self.say(f"picking up the {n.replace('_', ' ')} on {GL.TABLES[ti]['name']}" + (f" (attempt {att + 1})" if att else ""))
            th = GL.TABLES[ti]["height"]
            self.go(*self.stance_for(p, ti))
            self.level(ti)
            self.aim(lambda: self.pos(n)[:2], th + gz + (0.10 if ti == 2 else 0.12), 1.2, grip={self.s: "open"})
            p = self.pos(n)
            g = np.array([*p[:2], th + gz])
            self.send(
                [
                    {"dt": 1.2, "dhand": {self.s: list(g - self.tcp())}},
                    {"dt": 0.8, "grip": {self.s: "close"}},
                    {"dt": 1.4, "dhand": {self.s: [0, 0, 0.10 if ti == 2 else 0.13]}},
                ],
                0.8,
            )
            if self.held() == n:
                return
            self.move_hand([*self.tcp()[:2], th + 0.20], 0.8, 0.2, grip={self.s: "open"})
        raise SkillError(f"could not grasp the {n.replace('_', ' ')} after 4 attempts")

    def place(self, where, n=None):
        have = self.holding()
        if not have:
            raise SkillError("my hands are empty: tell me what to pick up")
        n = n or have.get(self.s) or next(iter(have.values()))
        if n not in have.values():
            raise SkillError(f"I am not holding the {n.replace('_', ' ')}")
        self.s = next(s for s, o in have.items() if o == n)
        if isinstance(where, tuple):  # a table: its free disk nearest to the middle
            ti = where[1]
            free = [g["name"] for g in self.d.disks if self.table_of(g["xy"]) == ti and not self.occupant(g["name"], n)]
            if not free:
                raise SkillError(f"all disks on {GL.TABLES[ti]['name']} are occupied")
            where = free[0]
        if self.occupant(where, n):
            raise SkillError(f"the {where.replace('_', ' ')} already has the {self.occupant(where, n).replace('_', ' ')} on it")
        xy = self.disk_xy(where)
        ti = self.table_of(xy)
        self.say(f"putting the {n.replace('_', ' ')} on the {where.replace('_', ' ')} on {GL.TABLES[ti]['name']}")
        th = GL.TABLES[ti]["height"]
        self.go(*self.stance_for(xy, ti))
        self.level(ti)
        gz, up = (0.035 if n.endswith("cube") else 0.045) + 0.012, 0.10 if ti == 2 else 0.13

        def over():
            if self.held() != n:  # never reach after an object that is falling or on the floor
                raise SkillError(f"I lost the {n.replace('_', ' ')} on the way")
            return xy - (self.pos(n) - self.tcp())[:2]

        self.aim(over, th + gz + up, 1.4)  # minus where the object sits in the hand
        if self.held() != n:
            raise SkillError(f"I lost the {n.replace('_', ' ')} on the way")
        for i in range(4):  # let go only once the object really is down on the disk
            g = np.array([*over(), th + gz])
            self.move_hand(g, 1.4 if i == 0 else 1.0, 0.3)
            off = self.pos(n)[:2] - xy
            if self.held() != n:
                raise SkillError(f"I lost the {n.replace('_', ' ')} while putting it down")
            if self.tcp()[2] < th + gz + 0.02 and np.hypot(*off) < 0.035:
                break
            if i in (1, 2):  # the arm or the body is in the way: up again, better stance, new try
                self.move_hand([*self.tcp()[:2], th + gz + up], 1.0, 0.2)
                self.d.restance(self.my_id)
                self.settle()
                self.aim(over, th + gz + up, 1.4)
        self.send([{"dt": 0.8, "grip": {self.s: "open"}}, {"dt": 1.4, "dhand": {self.s: [0, 0, 0.11 if ti == 2 else RAISE]}}], 0.6)
        if self.d.placed_on.get(n) != where:
            raise SkillError(f"the {n.replace('_', ' ')} did not end up on the {where.replace('_', ' ')}")

    # ---- both hands
    def move_both(self, tgt, dt, settle, **k):
        """tgt: {side: TCP position}"""
        tcp = lambda s: self.d.rob.d.site_xpos[self.d.rob.tcp[s]].copy()
        self.send([{"dt": dt, "dhand": {s: list(np.asarray(p) - tcp(s)) for s, p in tgt.items()}, **k}], settle)
        return max(np.linalg.norm(tcp(s) - p) for s, p in tgt.items())

    def pair(self, xy):
        """{side: xy} of two points that both hands can work on at the same time -> (stance, yaw, table index), else None."""
        ti = {self.table_of(p) for p in xy.values()}
        if len(ti) != 1 or None in ti:
            return None
        ti = ti.pop()
        t = GL.TABLES[ti]
        (dr, lr), (dl, ll) = GL.table_local(t, xy["right"]), GL.table_local(t, xy["left"])
        if not 0.17 < ll - lr < 0.46 or abs(dr - dl) > 0.06:
            return None
        back, front = (LOW_BACK, -0.29) if t.get("low") else (STAND_BACK, -0.20)
        return GL.table_world(t, min(0.5 * (dr + dl) - back, front), 0.5 * (lr + ll) + (LOW_LEFT if t.get("low") else 0.0)), t["yaw"], ti

    def in_reach(self, xy):
        q = self.d.rob.d.qpos
        lo, hi = (0.40, 0.56) if self.d._cmd_z < 0.68 else (0.26, 0.42)
        for s, p in xy.items():
            f, l = GL.rot2(-quat_to_rpy(q[3:7])[2]) @ (np.asarray(p)[:2] - q[:2])
            if not (lo < f < hi and 0.05 < l * (1 if s == "left" else -1) < 0.27):
                return False
        return True

    def hover(self, xy_fn, z, dt, **k):
        """Both hands above their points; a better stance first when a point is out of comfortable reach."""
        for i in range(4):
            e = self.move_both({s: [*p, z] for s, p in xy_fn().items()}, dt, 0.6, **k)
            if not self.in_reach(xy_fn()) and i < 2:
                self.d.restance(self.my_id)
                self.settle()
            elif i >= 1 and e < 0.015:
                break

    grasp_z = staticmethod(lambda n: 0.035 if n.endswith("cube") else 0.045)

    def pick2(self, names):
        """One object per hand: together when they stand next to each other, else one after the other."""
        have = self.holding()
        todo = [n for n in names if n not in have.values()]
        if len(have) + len(todo) > 2:
            raise SkillError("my hands are not free: tell me where to put things first")
        if len(todo) == 2:
            t = self.table_of(self.pos(todo[0]))
            if t is None or self.table_of(self.pos(todo[1])) is None:
                raise SkillError("one of these is not on a table")
            todo.sort(key=lambda n: GL.table_local(GL.TABLES[t], self.pos(n))[1])  # rightmost first
            hand = dict(zip(("right", "left"), todo))
            for att in range(2):
                st = self.pair({s: self.pos(n)[:2] for s, n in hand.items()})
                if st is None:
                    break
                ti = st[2]
                th = GL.TABLES[ti]["height"]
                self.say(
                    f"picking up the {todo[1].replace('_', ' ')} (left hand) and the {todo[0].replace('_', ' ')} (right hand) on {GL.TABLES[ti]['name']}"
                    + (" again" if att else "")
                )
                self.go(st[0], st[1], ["right", "left"])
                self.level(ti)
                up = 0.10 if ti == 2 else 0.12
                self.hover(lambda: {s: self.pos(n)[:2] for s, n in hand.items()}, th + 0.04 + up, 1.4, grip={"right": "open", "left": "open"})
                self.move_both({s: [*self.pos(n)[:2], th + self.grasp_z(n)] for s, n in hand.items()}, 1.3, 0.2)
                self.send([{"dt": 0.8, "grip": {"right": "close", "left": "close"}}, {"dt": 1.4, "dhand": {s: [0, 0, up] for s in hand}}], 0.7)
                have = self.holding()
                if len(have) == 2:
                    return
                if have:  # one missed: it is taken alone
                    break
                self.move_both({s: [*self.d.rob.d.site_xpos[self.d.rob.tcp[s]][:2], th + 0.18] for s in hand}, 0.9, 0.2, grip={"right": "open", "left": "open"})
        for n in names:
            self.pick(n)

    def place2(self, where):
        """where: {object: disk}, or two disks (assigned left to left)."""
        have = self.holding()
        if len(have) < 2:
            raise SkillError("I am not holding two objects")
        if not isinstance(where, dict):
            t = self.table_of(self.disk_xy(where[0]))
            ds = sorted(where, key=lambda k: GL.table_local(GL.TABLES[t], self.disk_xy(k))[1])
            where = {have["right"]: ds[0], have["left"]: ds[1]}
        for n, k in where.items():
            if n not in have.values():
                raise SkillError(f"I am not holding the {n.replace('_', ' ')}")
            if self.occupant(k):
                raise SkillError(f"the {k.replace('_', ' ')} already has the {self.occupant(k).replace('_', ' ')} on it")
        st = self.pair({s: self.disk_xy(where[n]) for s, n in have.items()})
        if st is not None:
            ti = st[2]
            th = GL.TABLES[ti]["height"]
            self.say(
                f"putting the {have['left'].replace('_', ' ')} on the {where[have['left']].replace('_', ' ')} and the {have['right'].replace('_', ' ')} on the {where[have['right']].replace('_', ' ')} on {GL.TABLES[ti]['name']}"
            )
            self.go(st[0], st[1])
            self.level(ti)
            tcp = lambda s: self.d.rob.d.site_xpos[self.d.rob.tcp[s]].copy()

            def aim():
                if self.holding() != have:
                    raise SkillError("I lost something on the way")
                return {s: self.disk_xy(where[n]) - (self.pos(n) - tcp(s))[:2] for s, n in have.items()}

            up = 0.10 if ti == 2 else 0.13
            self.hover(aim, th + 0.05 + up, 1.4)
            for i in range(3):
                if self.holding() != have:
                    raise SkillError("I lost something on the way")
                z = {s: th + self.grasp_z(n) + 0.012 for s, n in have.items()}
                self.move_both({s: [*p, z[s]] for s, p in aim().items()}, 1.4 if i == 0 else 1.0, 0.3)
                good = [s for s, n in have.items() if tcp(s)[2] < z[s] + 0.02 and np.linalg.norm(self.pos(n)[:2] - self.disk_xy(where[n])) < 0.035]
                if len(good) == 2:
                    break
            if len(good) == 2:
                self.send([{"dt": 0.8, "grip": {s: "open" for s in good}}, {"dt": 1.4, "dhand": {s: [0, 0, 0.11 if ti == 2 else RAISE] for s in good}}], 0.6)
                bad = [n for n in have.values() if self.d.placed_on.get(n) != where[n]]
                if bad:
                    raise SkillError(f"the {bad[0].replace('_', ' ')} did not end up on its disk")
                return
            self.move_both({s: [*tcp(s)[:2], th + 0.05 + up] for s in have}, 1.0, 0.2)
        for n in sorted(have.values(), key=lambda n: self.table_of(self.disk_xy(where[n]))):
            self.place(where[n], n)

    def run(self, text, my_id):
        """Execute a typed command. Returns True on success."""
        self.my_id, d = my_id, self.d
        try:
            steps = parse(text, list(d.obj_ids), [g["name"] for g in d.disks])
            if d._iface == "body":  # after free full-body motion: stand still, arms back to the hand controller
                if not d._enter_hands(my_id, observed=False):
                    self.check()
                    raise SkillError("I could not get back to standing: press Reset")
            for kind, arg in steps:
                getattr(self, kind)(arg)
            self.say("done")
            return True
        except Cancelled:
            return False
        except SkillError as e:
            self.say(f"error: {e}")
            return False
