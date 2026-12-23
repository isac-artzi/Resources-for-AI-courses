"""
jetank_world.py - build a world, put several robots in it, and let physics decide.

    import jetank_lab as jl
    world = jl.World(size=(240, 180))
    ada   = world.robot("Ada", 40, 90)
    cube  = world.cube(150, 60, color="red")
    world.tree(120, 120)
    ada.pick(cube)
    ada.place(200, 120)

A robot of this world knows every command of jl.connect(): forward, wait, frame, arm_to, gripper ...
It also knows some that need the simulator, because the lab "tracks" every robot from above:
go_to, pick, place, see and depth. The real JETANK has no such tracking, and no depth camera.

Units: centimeters, degrees, seconds, grams. Heading 0 points along +x, left is positive.
A teaching model: masses, friction and speeds are plausible, not measured.

© 2026 SenSym, LLC and Isac Artzi, https://sensym.ai
Developed by SenSym and Isac Artzi. Nothing was taken from proprietary sources.
"""
import heapq
import math

import numpy as np

import jetank_lab as jl
from jetank_eye import Eye
from jetank_lab import clamp, wrap

G = 981.0                               # gravity, cm/s^2
HALF_L, HALF_W, BODY_H = 10.0, 9.5, 13.0     # the robot is a 20 x 19 cm box, 13 cm high without the arm
SHOULDER_X, SHOULDER_Z = 4.0, 12.0      # where the arm is fixed
GRIP_MAX = 7.0                          # the gripper opens 7 cm
LIFT_MAX = 300.0                        # ... and lifts 300 g
STEP_MAX = 2.0                          # the tracks climb a step of 2 cm, not more
REACH = 19.0                            # distance from the middle of the robot to a thing that it grabs
TUCK = (150, -40)                       # the arm pose for driving: low enough for a tunnel

PALETTE = {"red": (205, 40, 40), "green": (40, 160, 70), "blue": (45, 95, 205), "yellow": (235, 200, 40),
           "orange": (225, 115, 30), "purple": (130, 70, 175), "white": (236, 236, 232), "black": (38, 38, 42),
           "grey": (150, 152, 156), "brown": (140, 95, 55), "pink": (230, 120, 160), "teal": (30, 145, 145)}
ROBOT_COLORS = ["orange", "teal", "purple", "green", "red", "yellow"]


def rgb(color):
    if isinstance(color, str):
        if color not in PALETTE:
            raise ValueError("I do not know the color %r. Try one of: %s" % (color, ", ".join(sorted(PALETTE))))
        return PALETTE[color]
    return tuple(int(v) for v in color)


def rot(x, y, degrees):
    a = math.radians(degrees)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


# ------------------------------------------------------------------ geometry: flat outlines
class Part(object):
    """One solid piece: a box or a cylinder standing upright, given relative to its object."""

    def __init__(self, x, y, a, b=None, yaw=0.0, z=0.0, h=10.0, color=None, ball=False, wedge=False):
        self.x, self.y, self.yaw, self.z, self.h = float(x), float(y), float(yaw), float(z), float(h)
        self.a, self.b = float(a), (None if b is None else float(b))       # half sizes, or radius and None
        self.color, self.ball, self.wedge = color, ball, wedge
        self.reach = self.a if b is None else math.hypot(self.a, self.b)

    def placed(self, x, y, yaw):
        dx, dy = rot(self.x, self.y, yaw)
        return x + dx, y + dy, yaw + self.yaw


def overlap(x1, y1, yaw1, a1, b1, x2, y2, yaw2, a2, b2):
    """Do two outlines overlap? b is None for a circle. Returns None, or (depth, nx, ny) that pushes 1 out of 2."""
    dx, dy = x1 - x2, y1 - y2
    if b1 is None and b2 is None:
        d = math.hypot(dx, dy)
        gap = a1 + a2 - d
        return None if gap <= 0 else (gap, dx / d if d else 1.0, dy / d if d else 0.0)
    if b1 is None or b2 is None:
        if b2 is None:                                          # box 1, circle 2: swap and turn the result around
            r = overlap(x2, y2, yaw2, a2, b2, x1, y1, yaw1, a1, b1)
            return None if r is None else (r[0], -r[1], -r[2])
        u, v = rot(dx, dy, -yaw2)
        cu, cv = clamp(u, -a2, a2), clamp(v, -b2, b2)
        d = math.hypot(u - cu, v - cv)
        if d >= a1:
            return None
        if d > 1e-9:
            n, depth = ((u - cu) / d, (v - cv) / d), a1 - d
        else:                                                   # the middle of the circle is inside the box
            pu, pv = a2 - abs(u), b2 - abs(v)
            n = (math.copysign(1, u), 0.0) if pu < pv else (0.0, math.copysign(1, v))
            depth = min(pu, pv) + a1
        nx, ny = rot(n[0], n[1], yaw2)
        return depth, nx, ny
    best = None
    for yaw in (yaw1, yaw2):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for ax, ay in ((c, s), (-s, c)):
            r = 0.0
            for yy, a, b in ((yaw1, a1, b1), (yaw2, a2, b2)):
                cc, ss = math.cos(math.radians(yy)), math.sin(math.radians(yy))
                r += a * abs(cc * ax + ss * ay) + b * abs(-ss * ax + cc * ay)
            d = dx * ax + dy * ay
            gap = r - abs(d)
            if gap <= 0:
                return None
            if best is None or gap < best[0]:
                k = 1.0 if d >= 0 else -1.0
                best = (gap, ax * k, ay * k)
    return best


# ------------------------------------------------------------------ things that stand in the world
class Thing(object):
    """An object of the world. Ask it for .x, .y, .z, .yaw and .name at any time."""

    def __init__(self, world, kind, x, y, parts, yaw=0.0, mass=None, color="grey", name=None, z=None, **show):
        rgb(color)                                             # complain about unknown colors right here
        self.world, self.kind, self.parts = world, kind, parts
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.mass, self.color = mass, color                    # mass None: it never moves
        self.id = len(world.things)
        self.name = name or "%s %d" % (kind, sum(t.kind == kind for t in world.things) + 1)
        self.show = show                                       # sizes for the 3D view
        self.h = max(p.z + p.h for p in parts) if parts else 0.0
        self.reach = max(math.hypot(p.x, p.y) + p.reach for p in parts) if parts else 0.0
        self.vx = self.vy = self.vz = 0.0
        self.holder = None
        self.track = []
        world.things.append(self)
        self.z = world.ground(self.x, self.y) if z is None else float(z)
        self.start = [round(self.x, 1), round(self.y, 1), round(self.z, 1), round(self.yaw, 1)]
        world._clear = None

    @property
    def movable(self):
        return self.mass is not None

    @property
    def width(self):
        p = self.parts[0]
        return 2 * (p.a if p.b is None else min(p.a, p.b))

    def spec(self):
        d = {"kind": self.kind, "name": self.name, "x": round(self.x, 2), "y": round(self.y, 2), "z": round(self.z, 2),
             "yaw": round(self.yaw, 1), "h": self.h, "color": list(rgb(self.color)), "mass": self.mass}
        d.update(self.show)
        return d

    def __repr__(self):
        return "<%s at (%.0f, %.0f)>" % (self.name, self.x, self.y)


class Zone(object):
    """A painted area on the floor. It stops nobody. It is a target for place() and free_spot()."""

    def __init__(self, x, y, w, d, color, name):
        self.x, self.y, self.w, self.d, self.color, self.name = float(x), float(y), float(w), float(d), color, name

    def contains(self, x, y=None):
        if y is None:
            x, y = x.x, x.y
        return abs(x - self.x) <= self.w / 2 and abs(y - self.y) <= self.d / 2

    def __repr__(self):
        return "<zone %s at (%.0f, %.0f)>" % (self.name, self.x, self.y)


def random_maze(rows=4, cols=5, seed=1):
    """A maze as text, ready for world.maze(). Exactly one way leads from any cell to any other cell."""
    r = np.random.RandomState(seed)
    g = [["#"] * (2 * cols + 1) for _ in range(2 * rows + 1)]
    stack, seen = [(0, 0)], {(0, 0)}
    g[1][1] = " "
    while stack:
        i, j = stack[-1]
        free = [(a, b) for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
                if 0 <= a < rows and 0 <= b < cols and (a, b) not in seen]
        if not free:
            stack.pop()
            continue
        a, b = free[r.randint(len(free))]
        g[i + a + 1][j + b + 1] = g[2 * a + 1][2 * b + 1] = " "
        seen.add((a, b))
        stack.append((a, b))
    g[2 * rows - 1][0] = g[1][2 * cols] = " "                  # the way in (bottom left) and out (top right)
    return ["".join(row) for row in g]


# ------------------------------------------------------------------ the world
class World(object):
    """A room with things and robots. All robots share one clock."""
    DT = 0.025
    rgb = staticmethod(rgb)

    def __init__(self, size=(240, 180), theme="lab", seed=1, noise=1.0, limit=900.0):
        if theme not in ("lab", "warehouse", "garden", "night"):
            raise ValueError("theme is one of: lab, warehouse, garden, night")
        self.size, self.theme = (float(size[0]), float(size[1])), theme
        self.rng = np.random.RandomState(seed)
        self.noise, self.limit, self.light = float(noise), limit, 1.0
        self.things, self.zones, self.robots, self._surfaces = [], [], [], []
        self.t, self._next = 0.0, 0.0
        self.captions, self.cameras, self.voice = [], [], []
        self._clear, self._busy = None, False
        jl._LIVE.append(self)

    # --- build
    def robot(self, name=None, x=40, y=90, heading=0, color=None):
        """Put a robot into the world and return it."""
        n = len(self.robots)
        name = name or "robot %d" % (n + 1)
        if any(r.name == name for r in self.robots):
            raise ValueError("There is already a robot with the name " + name)
        bot = WorldRobot(self, name, x, y, heading, color or ROBOT_COLORS[n % len(ROBOT_COLORS)])
        self.robots.append(bot)
        hit = bot._blocked(bot.x, bot.y, bot.h)
        if hit:
            self.robots.pop()
            raise ValueError("%s cannot start at (%g, %g): %s is in the way." % (name, x, y, _name(hit[0])))
        bot._note()
        return bot

    def cube(self, x, y, size=5, color="red", mass=60, name=None):
        """A cube that a robot can push, grab, carry and stack."""
        return Thing(self, "cube", x, y, [Part(0, 0, size / 2.0, size / 2.0, h=size)], 0, mass, color, name, w=size, d=size)

    def can(self, x, y, diameter=5, height=8, color="blue", mass=90, name=None):
        return Thing(self, "can", x, y, [Part(0, 0, diameter / 2.0, h=height)], 0, mass, color, name, r=diameter / 2.0)

    def ball(self, x, y, diameter=6, color="orange", mass=40, name=None):
        """A ball rolls when something pushes it, and it rolls down a ramp."""
        return Thing(self, "ball", x, y, [Part(0, 0, diameter / 2.0, h=diameter, ball=True)], 0, mass, color, name, r=diameter / 2.0)

    def box(self, x, y, width=20, depth=20, height=15, heading=0, color="brown", mass=None, name=None):
        """A block or crate. Without a mass it is fixed to the floor. With one, a robot can push it."""
        return Thing(self, "box", x, y, [Part(0, 0, width / 2.0, depth / 2.0, h=height)], heading, mass, color, name, w=width, d=depth)

    def wall(self, x1, y1, x2, y2, height=20, thickness=3, color="white", name=None):
        """A wall from one point to another."""
        n = math.hypot(x2 - x1, y2 - y1)
        if n < 1:
            raise ValueError("A wall needs two different points.")
        return Thing(self, "wall", (x1 + x2) / 2.0, (y1 + y2) / 2.0, [Part(0, 0, n / 2.0 + thickness / 2.0, thickness / 2.0, h=height)],
                     math.degrees(math.atan2(y2 - y1, x2 - x1)), None, color, name, w=n + thickness, d=thickness)

    def maze(self, rows, x=0, y=0, cell=40, height=16, color="white"):
        """Walls from a drawing. '#' is wall. Rows and columns take turns: corner, cell, corner, cell ...
        (x, y) is the bottom left corner. jl.random_maze(rows, cols, seed) draws one for you."""
        rows = [r for r in (rows.strip("\n").split("\n") if isinstance(rows, str) else rows)]
        n, made = len(rows), []
        full = lambda i, j: 0 <= i < n and 0 <= j < len(rows[i]) and rows[i][j] == "#"
        px, py = (lambda j: x + j * cell / 2.0), (lambda i: y + (n - 1 - i) * cell / 2.0)
        for i in range(0, n, 2):                                # walls from left to right
            j = 0
            while j < len(rows[i]):
                k = j
                while full(i, k + 1) and full(i, j):
                    k += 1
                if k > j + 1:
                    made.append(self.wall(px(j + j % 2), py(i), px(k - k % 2), py(i), height, color=color))
                j = k + 1
        for j in range(0, max(len(r) for r in rows), 2):        # walls from bottom to top
            i = 0
            while i < n:
                k = i
                while full(k + 1, j) and full(i, j):
                    k += 1
                if k > i + 1:
                    made.append(self.wall(px(j), py(k - k % 2), px(j), py(i + i % 2), height, color=color))
                i = k + 1
        return made

    def tunnel(self, x, y, length=60, heading=0, width=32, clearance=26, color="grey", name=None):
        """A tunnel with its middle at (x, y). A robot with a raised arm does not fit under a low roof."""
        w = width / 2.0 + 1.5
        parts = [Part(0, w, length / 2.0, 1.5, h=clearance), Part(0, -w, length / 2.0, 1.5, h=clearance),
                 Part(0, 0, length / 2.0, width / 2.0 + 3, z=clearance, h=2)]
        return Thing(self, "tunnel", x, y, parts, heading, None, color, name, w=length, d=width, clearance=clearance)

    def ramp(self, x, y, length=60, width=32, height=10, heading=0, color="teal", name=None):
        """A slope. (x, y) is the middle, and it rises in the direction of heading. Drive up, or roll a ball down."""
        t = Thing(self, "ramp", x, y, [Part(0, 0, length / 2.0, width / 2.0, h=height, wedge=True)], heading, None, color, name, z=0, w=length, d=width)
        self._surfaces.append(t)
        return t

    def platform(self, x, y, length=40, width=32, height=10, heading=0, color="teal", name=None):
        """A flat stage, to put at the high end of a ramp."""
        t = Thing(self, "platform", x, y, [Part(0, 0, length / 2.0, width / 2.0, h=height)], heading, None, color, name, z=0, w=length, d=width)
        self._surfaces.append(t)
        return t

    def bridge(self, x, y, heading=0, top=40, slope=50, width=32, height=10, color="teal"):
        """Ramp up, platform, ramp down. (x, y) is the middle of the platform."""
        d = (top + slope) / 2.0
        ux, uy = rot(d, 0, heading)
        return [self.ramp(x - ux, y - uy, slope, width, height, heading, color), self.platform(x, y, top, width, height, heading, color),
                self.ramp(x + ux, y + uy, slope, width, height, heading + 180, color)]

    def tree(self, x, y, height=45, name=None):
        r = max(1.8, height * 0.05)
        return Thing(self, "tree", x, y, [Part(0, 0, r, h=height * .5, color=(105, 75, 48)), Part(0, 0, height * .24, z=height * .45, h=height * .55, color=(58, 125, 62))],
                     0, None, "green", name, height=height)

    def cone(self, x, y, height=12, mass=80, name=None):
        return Thing(self, "cone", x, y, [Part(0, 0, height * .28, h=height)], 0, mass, "orange", name, r=height * .28)

    def picture(self, kind, x, y, seed=3, color=None, tone=None, name=None):
        """One of the course objects, standing upright: ball, chair, shoe, hand, circle, square, triangle."""
        o = jl.thing(kind, x, y, seed=seed, color=color, tone=tone)
        im = jl.sprite(kind, seed, color, tone)
        im = im.crop(im.getbbox())
        h = o["w"] * im.size[1] / float(im.size[0])
        t = Thing(self, "picture", x, y, [Part(0, 0, o["w"] / 2.0, z=o["base"], h=h)], 0, None, color or "grey", name or kind, w=o["w"], base=o["base"], what=kind)
        t.image, t.seed_key = im, (kind, seed, color, tone)
        return t

    def zone(self, x, y, width=40, depth=40, color="green", name=None):
        """Paint an area on the floor."""
        z = Zone(x, y, width, depth, color, name or "zone %d" % (len(self.zones) + 1))
        self.zones.append(z)
        return z

    # --- the show
    def caption(self, text):
        """Show a line of text in the 3D view, from now on. An empty text removes it."""
        self.captions.append([round(self.t, 2), str(text)])

    def narrate(self, text, show="", lines=1, wait=False, after=0.0):
        """Say something aloud in the browser simulator, with subtitles. The replay waits until the sentence is finished.

        show:  marks the first line of the program that contains this text, and the next ones (lines=3 marks three)
        wait:  let the time pass while the voice speaks, so that the robots do not start before it ends
        after: speak this many seconds from now
        """
        text = " ".join(str(text).split())
        cue = [round(self.t + after, 2), text, str(show), int(lines)]
        self.voice.append(cue)
        self.voice.sort(key=lambda c: c[0])
        if wait:
            self.wait(round(len(text) / 15.5 + .6, 1))

    def camera(self, view="orbit", target=None, **more):
        """Direct the viewer: 'orbit', 'top', 'follow', 'robot', 'studio' or 'split'. target: a robot or (x, y)."""
        target = more.pop("robot", target)
        if isinstance(target, WorldRobot):
            more["robot"] = self.robots.index(target)
        elif target is not None:
            more["x"], more["y"] = target
        more["view"] = view
        self.cameras.append([round(self.t, 2), more])

    # --- time
    def wait(self, seconds):
        """Let time pass for everybody."""
        for _ in range(max(1, int(round(seconds / self.DT)))):
            self._step()

    def together(self, *plans):
        """Several robots work at the same time:
            world.together(ada.plan.go_to(200, 50), bob.plan.pick(cube))
        A list is done in order:  world.together([ada.plan.pick(cube), ada.plan.place(200, 50)], bob.plan.wave())"""
        lanes = [iter(p) if isinstance(p, (list, tuple)) else iter([p]) for p in plans]
        now, done = [next(lane, None) for lane in lanes], [True] * len(lanes)
        while any(g is not None for g in now):
            for i, g in enumerate(now):
                while g is not None:
                    try:
                        next(g)
                        break
                    except StopIteration as stop:
                        done[i] = done[i] and stop.value is not False
                        g = now[i] = next(lanes[i], None)
            if any(g is not None for g in now):
                self._step()
        return done

    def _run(self, gen):
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value
            self._step()

    def _step(self):
        self.t += self.DT
        for r in self.robots:
            r._move()
        for o in self.things:
            if o.movable and o.holder is None and (o.vx or o.vy or o.vz):
                self._slide(o)
        if self.t >= self._next:
            for r in self.robots:
                r._note()
            self._next = self.t + 0.05
        if self.t > self.limit:
            raise RuntimeError("The simulator stopped after %d s of robot time. Does your loop ever end?" % self.limit)

    # --- physics
    def ground(self, x, y):
        """Height of the floor at one point: 0, or higher on a ramp or platform."""
        best = 0.0
        for s in self._surfaces:
            u, v = rot(x - s.x, y - s.y, -s.yaw)
            p = s.parts[0]
            if abs(u) <= p.a + 1e-6 and abs(v) <= p.b + 1e-6:
                best = max(best, p.h * (u + p.a) / (2 * p.a) if p.wedge else p.h)
        return best

    def _support(self, o, x, y, z=1e9):
        """The highest thing under an object: the floor, or the top of another object."""
        best = self.ground(x, y)
        for q in self.things:
            if q is o or q in self._surfaces or q.holder is not None or q.kind in ("tree", "picture"):
                continue
            if abs(q.x - x) > q.reach + 3 or abs(q.y - y) > q.reach + 3:
                continue
            for p in q.parts:
                px, py, yaw = p.placed(q.x, q.y, q.yaw)
                top = q.z + p.z + p.h
                if not p.ball and top <= z + 1.0 and top > best and overlap(x, y, 0, .5, None, px, py, yaw, p.a, p.b):
                    best = top
        return best

    def _slide(self, o):
        dt = self.DT
        ball = o.parts[0].ball
        x, y = o.x + o.vx * dt, o.y + o.vy * dt
        hit = self._solid(o, x, y)
        if hit:
            n = hit[1]
            vn = o.vx * n[1] + o.vy * n[2]
            if vn < 0:
                k = 1.5 if ball else 1.0
                o.vx, o.vy = o.vx - k * vn * n[1], o.vy - k * vn * n[2]
            x, y = o.x + n[1] * min(n[0], 1.0), o.y + n[2] * min(n[0], 1.0)
        o.x, o.y = x, y
        floor = self._support(o, x, y, o.z)
        o.vz -= G * dt
        o.z += o.vz * dt
        if o.z <= floor:
            o.z = floor
            o.vz = -0.45 * o.vz if ball and o.vz < -60 else 0.0
            slow = (10.0 if ball else 420.0) * dt
            if ball:                                           # a ball feels the slope under it
                sx = (self.ground(x + 1, y) - self.ground(x - 1, y)) / 2.0
                sy = (self.ground(x, y + 1) - self.ground(x, y - 1)) / 2.0
                if abs(sx) < 1 and abs(sy) < 1:
                    o.vx -= sx * G * 5 / 7.0 * dt
                    o.vy -= sy * G * 5 / 7.0 * dt
            v = math.hypot(o.vx, o.vy)
            k = max(0.0, 1 - slow / v) if v > 1e-9 else 0.0
            o.vx, o.vy = o.vx * k, o.vy * k
        o._moved = True
        self._mark(o)

    def _mark(self, o):
        row = [round(self.t, 2), round(o.x, 1), round(o.y, 1), round(o.z, 1), round(o.yaw, 1)]
        if not o.track or row[0] - o.track[-1][0] >= 0.05 or (o.vx == o.vy == o.vz == 0):
            o.track.append(row)
        if not (o.kind in ("cube", "can", "ball", "cone") and o.holder is not None):
            self._clear = None

    def _solid(self, o, x, y):
        """Would a movable object at (x, y) hit something? Returns (what, (depth, nx, ny)) or None."""
        p = o.parts[0]
        r = p.reach if p.b is None else p.a
        for edge, n in ((x - r, (1, 0)), (self.size[0] - x - r, (-1, 0)), (y - r, (0, 1)), (self.size[1] - y - r, (0, -1))):
            if edge < 0:
                return "the edge of the room", (-edge, float(n[0]), float(n[1]))
        step = self.ground(x, y) - o.z
        if step > 1.5 and self.ground(o.x, o.y) - o.z <= 1.5:
            d = math.hypot(x - o.x, y - o.y) or 1.0
            return "a step", (d, (o.x - x) / d, (o.y - y) / d)
        for q in self.things:
            if q is o or q in self._surfaces or q.holder is not None:
                continue
            if abs(q.x - x) > q.reach + p.reach or abs(q.y - y) > q.reach + p.reach:
                continue
            for s in q.parts:
                if q.z + s.z + s.h <= o.z + .5 or q.z + s.z >= o.z + o.h:
                    continue
                px, py, yaw = s.placed(q.x, q.y, q.yaw)
                hit = overlap(x, y, o.yaw, p.a, p.b, px, py, yaw, s.a, s.b)
                if hit:
                    return q, hit
        return None

    # --- maps for planning
    CELL = 4.0

    def _grid(self):
        n, m = int(self.size[0] // self.CELL), int(self.size[1] // self.CELL)
        xs, ys = (np.arange(n) + .5) * self.size[0] / n, (np.arange(m) + .5) * self.size[1] / m
        return np.meshgrid(xs, ys, indexing="ij")

    def clearance(self, robot=None, ignore=()):
        """For every cell of a grid: how many cm to the next obstacle, for this robot."""
        X, Y = self._grid()
        d = np.minimum(np.minimum(X, self.size[0] - X), np.minimum(Y, self.size[1] - Y))
        top = robot._top() if robot is not None else BODY_H

        def block(x, y, yaw, a, b):
            dx, dy = X - x, Y - y
            if b is None:
                return np.hypot(dx, dy) - a
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            u, v = np.abs(dx * c + dy * s) - a, np.abs(-dx * s + dy * c) - b
            return np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)

        for q in self.things:
            if q in ignore or q.holder is not None:
                continue
            if q in self._surfaces:                            # the sides of a ramp are steps, its low end is not
                p = q.parts[0]
                for u, v, a, b in ((0, p.b, p.a, 0), (0, -p.b, p.a, 0), (p.a, 0, 0, p.b)) + (() if p.wedge else ((-p.a, 0, 0, p.b),)):
                    ex, ey = rot(u, v, q.yaw)
                    f = 0.95 if p.wedge and a else 0.0
                    if a == 0:                                 # an end: free when another surface continues there
                        ox, oy = rot(math.copysign(p.a + 2, u), 0, q.yaw)
                        if abs(self.ground(q.x + ox, q.y + oy) - p.h) < STEP_MAX:
                            continue
                    if f:                                      # the first centimeters of a ramp are low
                        sx, sy = rot(p.a * .1, 0, q.yaw)
                        d = np.minimum(d, block(q.x + ex + sx, q.y + ey + sy, q.yaw, a * .9, b))
                    else:
                        d = np.minimum(d, block(q.x + ex, q.y + ey, q.yaw, a, b))
                continue
            for p in q.parts:
                floor = self.ground(q.x, q.y)
                if q.z + p.z >= floor + top + .5 or q.z + p.z + p.h <= floor + .8:
                    continue
                px, py, yaw = p.placed(q.x, q.y, q.yaw)
                d = np.minimum(d, block(px, py, yaw, p.a, p.b))
        for r in self.robots:
            if r is not robot and r not in ignore:
                d = np.minimum(d, block(r.x, r.y, r.h, HALF_L + 2, HALF_W))
        return d

    def _distances(self, clear, x, y, need=11.0):
        """Dijkstra from (x, y): the cost to every cell, and where each cell was reached from."""
        n, m = clear.shape
        i0, j0 = self._cell(x, y, clear.shape)
        cost, back = np.full(clear.shape, np.inf), {}
        ok = (clear > need).tolist()
        extra = (np.clip(18.0 - clear, 0, 8) * 0.35).tolist()
        cost[i0, j0] = 0.0
        c, heap = cost.tolist(), [(0.0, i0, j0)]
        near = [(a, b, math.hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        start = clear[i0, j0] <= need                          # standing close to something: allow the way out
        while heap:
            g, i, j = heapq.heappop(heap)
            if g > c[i][j]:
                continue
            for a, b, l in near:
                p, q = i + a, j + b
                if 0 <= p < n and 0 <= q < m and (ok[p][q] or (start and math.hypot(p - i0, q - j0) < 5 and clear[p, q] > min(clear[i0, j0], 9.0))):
                    if a and b and not (ok[i][q] or start) and not (ok[p][j] or start):
                        continue
                    k = g + l * (1 + extra[p][q])
                    if k < c[p][q]:
                        c[p][q] = k
                        back[p, q] = (i, j)
                        heapq.heappush(heap, (k, p, q))
        return c, back

    def _cell(self, x, y, shape):
        return (int(clamp(x / self.size[0] * shape[0], 0, shape[0] - 1)), int(clamp(y / self.size[1] * shape[1], 0, shape[1] - 1)))

    def path(self, robot, x, y, ignore=()):
        """The way from a robot to (x, y) around all obstacles, as a list of points. None when there is no way."""
        clear = self.clearance(robot, ignore)
        c, back = self._distances(clear, robot.x, robot.y)
        i, j = self._cell(x, y, clear.shape)
        if c[i][j] == float("inf"):
            near = [(math.hypot(a, b), i + a, j + b) for a in range(-2, 3) for b in range(-2, 3)
                    if 0 <= i + a < clear.shape[0] and 0 <= j + b < clear.shape[1] and c[i + a][j + b] < float("inf")]
            if not near or clear[i, j] < 9.5:
                return None
            _, i, j = min(near)
        cells = [(i, j)]
        while cells[-1] in back:
            cells.append(back[cells[-1]])
        X, Y = self._grid()
        pts = [(float(X[a, b]), float(Y[a, b])) for a, b in cells[::-1]]
        pts[0], pts[-1] = (robot.x, robot.y), (float(x), float(y))
        keep, k = [pts[0]], 0                                  # cut the corners where the straight line is free
        while k < len(pts) - 1:
            far = k + 1
            for n in range(len(pts) - 1, k + 1, -1):
                if self._line(clear, pts[k], pts[n]):
                    far = n
                    break
            keep.append(pts[far])
            k = far
        return keep

    def _line(self, clear, p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 2.0))
        for k in range(1, n):
            f = k / float(n)
            i, j = self._cell(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, clear.shape)
            if clear[i, j] < 13.5:
                return False
        return True

    def free_spot(self, near=None, inside=None, size=6, gap=4, away_from=(), distance=0, robot=None):
        """Compute a place for an object: free floor, 'gap' cm from everything, that a robot can reach.
        near:      as close as possible to this point, thing, zone or robot
        inside:    only in this zone
        away_from: things or points that must be at least 'distance' cm away"""
        point = lambda p: (p.x, p.y) if hasattr(p, "x") else (float(p[0]), float(p[1]))
        away = [point(p) for p in (away_from if isinstance(away_from, (list, tuple)) and away_from and not isinstance(away_from[0], (int, float)) else ([away_from] if away_from else []))]
        goal = point(near) if near is not None else (point(inside) if inside is not None else (self.size[0] / 2, self.size[1] / 2))
        bot = robot or (self.robots[0] if self.robots else None)
        bots = [bot] if bot else []
        clear = self.clearance(None, ignore=bots + [t for t in self.things if t.holder is not None])
        X, Y = self._grid()
        ok = clear > size / 2.0 + gap
        if inside is not None:
            ok &= (np.abs(X - inside.x) <= inside.w / 2 - size / 2.0) & (np.abs(Y - inside.y) <= inside.d / 2 - size / 2.0)
        for ax, ay in away:
            ok &= np.hypot(X - ax, Y - ay) >= distance
        order = sorted(zip(np.hypot(X - goal[0], Y - goal[1])[ok].tolist(), X[ok].tolist(), Y[ok].tolist()))
        if bot is not None:
            field = self._reachable(bot)
            for _, x, y in order[:400]:
                if bot._approach(x, y, field) is not None:
                    return round(x, 1), round(y, 1)
        elif order:
            return round(order[0][1], 1), round(order[0][2], 1)
        raise ValueError("There is no free spot that fits all your conditions.")

    def _reachable(self, bot, ignore=()):
        clear = self.clearance(bot, ignore)
        return clear, self._distances(clear, bot.x, bot.y)[0]

    # --- results
    def save_map(self, path="map.png", title=""):
        """Draw the world from above, with the path of every robot."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle
        from matplotlib.transforms import Affine2D
        fig, ax = plt.subplots(figsize=(8, 8 * self.size[1] / self.size[0] + .6))
        ax.add_patch(Rectangle((0, 0), self.size[0], self.size[1], fc="#f4f4f1", ec="#2360c8", lw=4))
        for z in self.zones:
            ax.add_patch(Rectangle((z.x - z.w / 2, z.y - z.d / 2), z.w, z.d, fc=[v / 255.0 for v in rgb(z.color)], alpha=.25))
            ax.text(z.x, z.y, z.name, ha="center", va="center", fontsize=9)
        for t in self.things:
            for p in t.parts:
                x, y, yaw = p.placed(t.x, t.y, t.yaw)
                col = [v / 255.0 * .92 for v in (p.color or rgb(t.color))]
                if p.b is None:
                    ax.add_patch(Circle((x, y), p.a, fc=col, ec="#333", lw=.6, alpha=.8))
                else:
                    ax.add_patch(Rectangle((-p.a, -p.b), 2 * p.a, 2 * p.b, fc=col, ec="#333", lw=.6, alpha=.45 if t.kind == "tunnel" and p.z else .85,
                                           transform=Affine2D().rotate_deg(yaw).translate(x, y) + ax.transData))
        for r in self.robots:
            col = [v / 255.0 for v in rgb(r.color)]
            ax.plot([q[1] for q in r.trace], [q[2] for q in r.trace], color=col, lw=2.2, label=r.name)
            ax.arrow(r.x, r.y, 9 * math.cos(math.radians(r.h)), 9 * math.sin(math.radians(r.h)), color=col, head_width=6, length_includes_head=True)
        ax.set(xlim=(-5, self.size[0] + 5), ylim=(-5, self.size[1] + 5), aspect="equal", xlabel="x (cm)", ylabel="y (cm)", title=title)
        if self.robots:
            ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path


def _name(what):
    return what if isinstance(what, str) else what.name


class _Plan(object):
    """ada.plan.go_to(...) describes the work, world.together(...) does it."""
    COMMANDS = ("go_to", "pick", "place", "drive", "turn", "arm_to", "gripper", "look", "wait", "wave", "back_off", "say", "follow")
    LOCKED = ()              # see forbid() in jetank_challenges.py

    def __init__(self, robot):
        self._robot = robot

    def __getattr__(self, name):
        if name not in self.COMMANDS:
            raise AttributeError("A plan knows these commands: " + ", ".join(self.COMMANDS))
        if name in self.LOCKED:
            raise PermissionError("The command %s() is locked in this exercise. Find another way." % name)
        return getattr(self._robot, "_do_" + name)


# ------------------------------------------------------------------ the robot of this world
class WorldRobot(Eye, jl.RobotBase):
    """A simulated JETANK that feels walls, slopes, weight and other robots."""
    mode = "sim"

    def __init__(self, world, name, x, y, heading, color):
        super(WorldRobot, self).__init__(name)
        self.world, self.rng, self.noise, self.color = world, world.rng, world.noise, color
        self.x, self.y, self.h = float(x), float(y), float(heading)
        self.z, self.pitch, self.roll, self._vz = world.ground(self.x, self.y), 0.0, 0.0, 0.0
        self._l = self._r = self._vl = self._vr = 0.0
        self.weak_left = 1.0 - jl.BODY["pull"] * self.noise
        self._volts, self._grip, self._tilt, self._pan, self._zoom = 12.3, 1.0, 0.0, 0.0, 1.0
        self._arm_from = self._arm_to = self.arm_xy = (float(TUCK[0]), float(TUCK[1]))
        self._arm_t0 = self._arm_dt = 0.0
        self.holding, self.bumps, self._touching = None, 0, None
        self.trace, self.actions, self.frames = [], [[0.0, "ready"]], []
        self.camera_noise, self.exposure = 4.0 * self.noise, 1.0
        self._quiet = 0
        self.plan = _Plan(self)

    # --- small services
    def now(self):
        return self.world.t

    def wait(self, seconds):
        self.world.wait(seconds)

    def _do_wait(self, seconds):
        for _ in range(max(1, int(round(seconds / self.world.DT)))):
            yield

    def truth(self):
        return self.x, self.y, self.h

    @property
    def position(self):
        return round(self.x, 1), round(self.y, 1)

    @property
    def heading(self):
        """Degrees: 0 points to larger x, 90 to larger y."""
        return round(jl.wrap(self.h), 1)

    def distance_to(self, other, y=None):
        """cm between the middle of the robot and a thing, zone, robot or point."""
        if y is None:
            other, y = (other.x, other.y) if hasattr(other, "x") else other
        return math.hypot(self.x - other, self.y - y)

    def battery(self):
        return round(self._volts + self.rng.normal(0, .01) * self.noise, 2)

    def _act(self, text):
        if self.actions[-1][1] != text:
            if self.actions[-1][0] == round(self.world.t, 2):
                self.actions.pop()
            self.actions.append([round(self.world.t, 2), text])

    def say(self, text):
        """Show a sentence above the robot (in the 3D view, with 'Actions' switched on)."""
        self._act("“%s”" % text)
        self._said = self.world.t

    def _do_say(self, text):
        self.say(text)
        for _ in self._do_wait(1.2):
            yield

    # --- wheels
    def motors(self, left, right):
        self._l, self._r = clamp(float(left), -1, 1), clamp(float(right), -1, 1)
        if not self._quiet:
            s, d = self._l + self._r, self._r - self._l
            self._act("stopped" if abs(s) < .02 and abs(d) < .02 else "turning %s" % ("left" if d > 0 else "right") if abs(d) > abs(s)
                      else ("driving forward" if s > 0 else "driving backward") + ("" if abs(d) < .1 else ", curving " + ("left" if d > 0 else "right")))

    def _top(self):
        """How high the robot is right now, arm included."""
        x, y = self._arm_now()
        a = jl.arm_angles(x, y)
        elbow = jl.LINK_A * math.sin(math.radians(a[0])) if a else 0
        load = self.holding.h / 2.0 if self.holding is not None else 0
        return max(BODY_H, SHOULDER_Z + max(elbow / 10.0 + 1.5, y / 10.0 + max(1.5, load)))

    def _blocked(self, x, y, h):
        """What stops the robot at this pose? Returns (what, (depth, nx, ny)) or None."""
        w = self.world
        c, s = abs(math.cos(math.radians(h))), abs(math.sin(math.radians(h)))
        ex, ey = HALF_L * c + HALF_W * s, HALF_L * s + HALF_W * c
        for gap, n in ((x - ex, (1., 0.)), (w.size[0] - x - ex, (-1., 0.)), (y - ey, (0., 1.)), (w.size[1] - y - ey, (0., -1.))):
            if gap < 0:
                return "the edge of the room", (-gap, n[0], n[1])
        top = self._top()
        for q in w.things:
            if q is self.holding or q in w._surfaces or q.holder is not None:
                continue
            if abs(q.x - x) > q.reach + 14 or abs(q.y - y) > q.reach + 14:
                continue
            for p in q.parts:
                if q.z + p.z >= self.z + top or q.z + p.z + p.h <= self.z + .8:
                    continue
                px, py, yaw = p.placed(q.x, q.y, q.yaw)
                hit = overlap(x, y, h, HALF_L, HALF_W, px, py, yaw, p.a, p.b)
                if hit:
                    return q, hit
        for r in w.robots:
            if r is not self and abs(r.x - x) < 29 and abs(r.y - y) < 29:
                hit = overlap(x, y, h, HALF_L, HALF_W, r.x, r.y, r.h, HALF_L, HALF_W)
                if hit:
                    return r, hit
        if w._surfaces:
            z = self.z
            for u, v in ((8, 6), (8, -6), (-8, 6), (-8, -6), (8, 0), (-8, 0)):
                dx, dy = rot(u, v, h)
                if w.ground(x + dx, y + dy) - z - u * math.tan(math.radians(self.pitch)) > STEP_MAX:
                    n = math.hypot(dx, dy)
                    return "a step", (0.5, -dx / n, -dy / n)
        return None

    def _wheel(self, command, gain, load):
        power = abs(command) - 0.12
        if power <= 0:
            return 0.0
        slip = 1.0 + self.rng.normal(0, 0.10) * self.noise
        return math.copysign(power * 45.0 * jl.BODY["speed"] * gain * slip * (self._volts / 12.0) * load, command)

    def _move(self):
        w, dt = self.world, self.world.DT
        load = 1.0 - 0.25 * (self.holding.mass / LIFT_MAX if self.holding is not None else 0)
        climb = math.sin(math.radians(self.pitch))
        gl, gr = self._wheel(self._l, self.weak_left, load), self._wheel(self._r, 1.0, load)
        if climb:                                              # uphill is hard work, downhill helps
            gl, gr = [g * clamp(1 - 1.6 * climb * (1 if g > 0 else -1), 0, 1.4) for g in (gl, gr)]
        k = min(1.0, dt / 0.10)                                # motors and mass need a moment
        self._vl += (gl - self._vl) * k
        self._vr += (gr - self._vr) * k
        if abs(self._vl) < .02 and abs(self._vr) < .02 and not self._l and not self._r:
            self._vl = self._vr = 0.0
        moving = self._vl or self._vr
        if moving:
            v, turn = (self._vl + self._vr) / 2.0, math.degrees((self._vr - self._vl) / jl.TRACK * jl.BODY["turn"]) * dt
            a, c = math.radians(self.h + turn / 2), math.cos(math.radians(self.pitch))
            dx, dy = v * c * math.cos(a) * dt, v * c * math.sin(a) * dt
            hit = self._try(dx, dy, turn)
            what = hit[0] if hit else None
            if what is not None and what is not self._touching and abs(v) + abs(turn) > .3:
                if not (isinstance(what, Thing) and what.movable):
                    self.bumps += 1
                self.log("BUMP" if not (isinstance(what, Thing) and what.movable) else "PUSH", what=_name(what), x=round(self.x, 1), y=round(self.y, 1))
            self._touching = what
        if w._surfaces:
            self._settle(dt)
        elif self.z:
            self.z = 0.0
        self._volts -= dt * (2e-5 + 1e-4 * (abs(self._l) + abs(self._r)) * (2 - load) * (1 + 2 * max(0, climb)))
        if self.holding is not None:
            self._carry()

    def _try(self, dx, dy, turn):
        """Move if the place is free. Push light things. Slide along walls."""
        w = self.world
        hit = self._blocked(self.x + dx, self.y + dy, self.h + turn)
        if hit is None:
            self.x, self.y, self.h = self.x + dx, self.y + dy, wrap(self.h + turn)
            return None
        what, (depth, nx, ny) = hit
        if isinstance(what, Thing) and what.movable and what.mass < 900:
            k = 1.0 / (1.0 + what.mass / 600.0)
            px, py = -nx * (depth + .02), -ny * (depth + .02)
            if w._solid(what, what.x + px, what.y + py) is None:
                what.x, what.y = what.x + px, what.y + py
                if what.parts[0].b is not None:
                    what.yaw += turn * .5
                speed = math.hypot(dx, dy) / w.DT
                what.vx, what.vy = -nx * speed * (1.25 if what.parts[0].ball else 1), -ny * speed * (1.25 if what.parts[0].ball else 1)
                what.vz = what.vz or -1e-3
                w._mark(what)
                self.x, self.y, self.h = self.x + dx * k, self.y + dy * k, wrap(self.h + turn * k)
                return hit
        into = dx * nx + dy * ny                               # take away the part that goes into the wall
        if into < 0:
            dx, dy = (dx - into * nx) * .6, (dy - into * ny) * .6
        for f in (1.0, 0.0):
            if self._blocked(self.x + dx, self.y + dy, self.h + turn * f) is None:
                self.x, self.y, self.h = self.x + dx, self.y + dy, wrap(self.h + turn * f)
                return hit
        ox, oy = nx * min(depth, .15), ny * min(depth, .15)    # a corner touches while turning: make a little room
        if self._blocked(self.x + ox, self.y + oy, self.h + turn) is None:
            self.x, self.y, self.h = self.x + ox, self.y + oy, wrap(self.h + turn)
        return hit

    def _settle(self, dt):
        """Stand on the ground, tilt with the slope, and fall when there is nothing below."""
        g = {}
        for k, (u, v) in enumerate(((7, 6), (7, -6), (-7, 6), (-7, -6))):
            dx, dy = rot(u, v, self.h)
            g[k] = self.world.ground(self.x + dx, self.y + dy)
        z, front, side = sum(g.values()) / 4.0, (g[0] + g[1] - g[2] - g[3]) / 2.0, (g[0] + g[2] - g[1] - g[3]) / 2.0
        if self.z > z + (1.2 if self._vz == 0 else 0):           # more than a slope can explain: it falls
            self._vz -= G * dt
            self.z = max(z, self.z + self._vz * dt)
        else:
            if self._vz < -60:
                self.log("FALL", x=round(self.x, 1), y=round(self.y, 1))
                self.bumps += 1
            self.z, self._vz = z, 0.0
        self.pitch += (math.degrees(math.atan2(front, 14)) - self.pitch) * .35
        self.roll += (math.degrees(math.atan2(side, 12)) - self.roll) * .35

    def _note(self):
        ax, ay = self._arm_now()
        self.trace.append([round(self.world.t, 2), round(self.x, 1), round(self.y, 1), round(self.z, 1), round(self.h, 1), round(self.pitch, 1),
                           round(self.roll, 1), round(ax), round(ay), round(self._grip, 2), round(self._tilt), round(self._pan), round(self._zoom, 1),
                           round(self._vl, 1), round(self._vr, 1), round(self._volts, 2), self.holding.id if self.holding is not None else -1])

    def _turn_by(self, error, fast=.62):
        u = clamp(abs(error) * .012 + .15, .17, fast)
        return u if error > 0 else -u

    def _face(self, target, tolerance=1.0):
        """Turn to a heading, watching the real angle."""
        self._quiet += 1
        for _ in range(int(12 / self.world.DT)):
            e = wrap(target - self.h)
            if abs(e) < tolerance:
                break
            u = self._turn_by(e)
            self.motors(-u, u)
            yield
        self.motors(0, 0)
        self._quiet -= 1
        for _ in range(4):
            yield

    def drive(self, cm):
        return self.world._run(self._do_drive(cm))

    def _do_drive(self, cm):
        """Open loop, like the real robot: time from your calibration, whatever the floor does."""
        s = self.cal["drive_speed"] * (1 if cm >= 0 else -1)
        self._act("driving %.0f cm" % cm)
        self._quiet += 1
        self.motors(s * self.cal["left_trim"], s * self.cal["right_trim"])
        for _ in self._do_wait(abs(cm) / self.cal["cm_per_s"]):
            yield
        self.motors(0, 0)
        self._quiet -= 1
        for _ in self._do_wait(.2):
            yield
        self._act("stopped")

    def turn(self, degrees):
        return self.world._run(self._do_turn(degrees))

    def _do_turn(self, degrees):
        s = self.cal["turn_speed"] * (1 if degrees >= 0 else -1)
        self._act("turning %s %.0f°" % ("left" if degrees >= 0 else "right", abs(degrees)))
        self._quiet += 1
        self.motors(-s, s)
        for _ in self._do_wait(abs(degrees) / self.cal["deg_per_s"]):
            yield
        self.motors(0, 0)
        self._quiet -= 1
        for _ in self._do_wait(.2):
            yield
        self._act("stopped")

    # --- going somewhere (simulator only)
    def go_to(self, x, y=None, heading=None):
        """Find a way around all obstacles and drive it. Returns True when the robot arrived."""
        return self.world._run(self._do_go_to(x, y, heading))

    def _do_go_to(self, x, y=None, heading=None, ignore=(), label=None):
        if y is None:
            x, y = (x.x, x.y) if hasattr(x, "x") else x
        text = label or "driving to (%.0f, %.0f)" % (x, y)
        if self._top() > 24 and self.holding is None and self.arm_xy != TUCK:
            for _ in self._do_arm_to(TUCK[0], TUCK[1], .6):
                yield
        for attempt in range(8):
            way = self.world.path(self, x, y, ignore)
            if way is None:
                others = [r for r in self.world.robots if r is not self]
                way = self.world.path(self, x, y, tuple(ignore) + tuple(others)) if attempt < 7 else None
                if way is not None:                            # only another robot is in the way: come closer, then try again
                    part = []
                    for p, q in zip(way, way[1:]):
                        n = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 5))
                        part += [(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n) for k in range(1, n + 1)]
                    free = next((k for k, p in enumerate(part) if any(math.hypot(r.x - p[0], r.y - p[1]) < 42 for r in others)), len(part))
                    self._act("making room")
                    if free > 2:
                        yield from self._track(part[2:min(free, 9):3] + [part[min(free, 9) - 1]])
                    yield from self._do_wait(.4 + .4 * self.world.robots.index(self))
                    continue
                self._act("no way to (%.0f, %.0f)" % (x, y))
                print("%s: there is no way to (%.0f, %.0f)." % (self.name, x, y))
                return False
            self._act(text)
            done = yield from self._track(way[1:])
            if done:
                if heading is not None:
                    yield from self._face(heading)
                self._act("arrived")
                return True
            yield from self._do_back_off(7 + 3 * attempt)
            yield from self._do_wait(.3 + .6 * self.world.robots.index(self))
        self._act("gave up")
        print("%s: I could not reach (%.0f, %.0f)." % (self.name, x, y))
        return False

    def _track(self, points):
        w, still, last, best = self.world, 0, len(points) - 1, 1e9
        self._quiet += 1
        try:
            for n, (x, y) in enumerate(points):
                best = 1e9
                while True:
                    d = math.hypot(x - self.x, y - self.y)
                    if d < (1.2 if n == last else 4.0):
                        break
                    e = wrap(math.degrees(math.atan2(y - self.y, x - self.x)) - self.h)
                    if d < 4 and abs(e) > 70:                  # drove past the point: close enough
                        break
                    if abs(e) > 28:
                        u = self._turn_by(e)
                        self.motors(-u, u)
                        still += 1 if abs(self._vl) + abs(self._vr) < .5 else 0
                    else:
                        s = clamp(.24 + d * .02, .3, .82)
                        k = clamp(e * .013, -.24, .24)
                        self.motors(s - k, s + k)
                        still = 0 if d < best - .02 else still + 1
                        best = min(best, d)
                    if still > 1.3 / w.DT:                     # something is in the way
                        return False
                    for r in w.robots:                         # keep a distance to robots that cross
                        if r is not self and n <= last:
                            a = wrap(math.degrees(math.atan2(r.y - self.y, r.x - self.x)) - self.h)
                            if math.hypot(r.x - self.x, r.y - self.y) < 34 and abs(a) < 40 and abs(e) <= 28:
                                self.motors(0, 0)
                                still += 1
                    yield
            return True
        finally:
            self.motors(0, 0)
            self._quiet -= 1

    def back_off(self, cm=12):
        return self.world._run(self._do_back_off(cm))

    def _do_back_off(self, cm=12):
        self._quiet += 1
        x, y = self.x, self.y
        for _ in range(int((cm / 8.0 + 1) / self.world.DT)):
            if math.hypot(self.x - x, self.y - y) >= cm:
                break
            self.motors(-.4, -.4)
            yield
        self.motors(0, 0)
        self._quiet -= 1
        yield

    def follow(self, other, seconds=10, gap=35):
        """Drive behind another robot or thing."""
        return self.world._run(self._do_follow(other, seconds, gap))

    def _do_follow(self, other, seconds=10, gap=35):
        self._act("following " + _name(other))
        self._quiet += 1
        for _ in range(int(seconds / self.world.DT)):
            d = math.hypot(other.x - self.x, other.y - self.y)
            e = wrap(math.degrees(math.atan2(other.y - self.y, other.x - self.x)) - self.h)
            s, k = clamp((d - gap) * .03, -.4, .85) if abs(e) < 60 else 0, clamp(e * .012, -.35, .35)
            self.motors(s - k, s + k)
            yield
        self.motors(0, 0)
        self._quiet -= 1
        self._act("stopped")

    # --- arm and gripper
    def _arm_now(self):
        k = 1.0 if self._arm_dt == 0 else clamp((self.world.t - self._arm_t0) / self._arm_dt, 0, 1)
        k = k * k * (3 - 2 * k)                                # start and stop gently
        return tuple(a + (b - a) * k for a, b in zip(self._arm_from, self._arm_to))

    def grip_point(self):
        """Where the fingers are: x, y, z in cm."""
        ax, ay = self._arm_now()
        a = math.radians(self.h)
        d = SHOULDER_X + ax / 10.0
        lift = math.tan(math.radians(self.pitch)) * d
        return self.x + d * math.cos(a), self.y + d * math.sin(a), self.z + SHOULDER_Z + ay / 10.0 + lift

    def arm_to(self, x, y, seconds=1.0):
        return self.world._run(self._do_arm_to(x, y, seconds))

    def _do_arm_to(self, x, y, seconds=1.0):
        if not (jl.ARM_X[0] <= x <= jl.ARM_X[1] and jl.ARM_Y[0] <= y <= jl.ARM_Y[1]) or jl.arm_angles(x, y) is None:
            raise ValueError("The arm cannot go to x=%.0f, y=%.0f mm." % (x, y))
        if not self._quiet:
            self._act("moving the arm")
        self._arm_from, self._arm_to = self._arm_now(), (float(x), float(y))
        self._arm_t0, self._arm_dt, self.arm_xy = self.world.t, max(seconds, .05), (float(x), float(y))
        for _ in self._do_wait(seconds):
            yield

    def _do_wave(self, times=2):
        self._act("waving")
        self._quiet += 1
        for _ in range(times):
            yield from self._do_arm_to(100, 130, .7)
            yield from self._do_arm_to(130, 40, .7)
        yield from self._do_arm_to(TUCK[0], TUCK[1], .6)
        self._quiet -= 1
        self._act("stopped")

    def wave(self, times=2):
        return self.world._run(self._do_wave(times))

    def gripper(self, opening):
        """0 closes, 1 opens. Closing around a small thing holds it."""
        return self.world._run(self._do_gripper(opening))

    def _do_gripper(self, opening):
        opening = clamp(float(opening), 0, 1)
        if not self._quiet:
            self._act("closing the gripper" if opening < self._grip else "opening the gripper")
        if self.holding is not None and opening * GRIP_MAX > self.holding.width + .3:
            self._drop()
        start, goal, thing = self._grip, opening, None
        if opening < self._grip and self.holding is None:
            thing = self._between_fingers()
            if thing is not None:
                goal = max(opening, thing.width / GRIP_MAX)
        elif self.holding is not None:
            goal = max(opening, self.holding.width / GRIP_MAX)
        n = max(1, int(.5 / self.world.DT))
        for i in range(n):
            self._grip = start + (goal - start) * (i + 1) / n
            yield
        if thing is not None and opening * GRIP_MAX <= thing.width + .3:
            if thing.mass > LIFT_MAX:
                print("%s: %s is too heavy for me (%d g)." % (self.name, thing.name, thing.mass))
            else:
                self.holding, thing.holder = thing, self
                thing.vx = thing.vy = thing.vz = 0.0
                gx, gy, gz = self.grip_point()
                self._hold = (thing.z - gz, wrap(thing.yaw - self.h))
                self.world._clear = None
                self.log("GRAB", what=thing.name)

    def _between_fingers(self):
        gx, gy, gz = self.grip_point()
        best = None
        for t in self.world.things:
            if t.movable and t.holder is None and t.width <= self._grip * GRIP_MAX + .1:
                d = math.hypot(t.x - gx, t.y - gy)
                if d < 2.8 and t.z - 1 <= gz <= t.z + t.h + 1.2 and (best is None or d < best[0]):
                    best = (d, t)
        return best[1] if best else None

    def _carry(self):
        t = self.holding
        gx, gy, gz = self.grip_point()
        k = min(1.0, self.world.DT / .08)
        t.x, t.y = t.x + (gx - t.x) * k if math.hypot(gx - t.x, gy - t.y) < 3 else gx, t.y + (gy - t.y) * k if math.hypot(gx - t.x, gy - t.y) < 3 else gy
        t.z = max(self.world.ground(t.x, t.y), gz + self._hold[0])
        t.yaw = self.h + self._hold[1]
        self.world._mark(t)

    def _drop(self):
        t = self.holding
        self.holding = t.holder = None
        t.vz = -1e-3                                           # from here on gravity decides
        self.world._clear = None
        self.log("RELEASE", what=t.name)

    # --- grab and move (simulator only)
    def _approach(self, x, y, field, need=10.6):
        """The best side from which to reach (x, y): (cost, heading), or None."""
        clear, cost = field
        best = None
        for a in range(0, 360, 15):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            ok = True
            for d in (REACH, REACH + 6, REACH + 13):
                px, py = x - d * c, y - d * s
                if not (HALF_L < px < self.world.size[0] - HALF_L and HALF_L < py < self.world.size[1] - HALF_L):
                    ok = False
                    break
                i, j = self.world._cell(px, py, clear.shape)
                if clear[i, j] < need + (1.5 if d > REACH + 7 else 0):
                    ok = False
                    break
            if ok and cost[i][j] < float("inf"):
                k = cost[i][j] + abs(wrap(a - self.h)) / 60.0
                if best is None or k < best[0]:
                    best = (k, float(a))
        return best

    def _reach(self, x, y, ignore, what):
        """Drive to a place in front of (x, y) and creep until the arm can reach it."""
        side = self._approach(x, y, self.world._reachable(self, ignore))
        if side is None:
            print("%s: I cannot get close enough to %s." % (self.name, what))
            self._act("cannot reach " + what)
            return False
        a = side[1]
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        ok = yield from self._do_go_to(x - (REACH + 13) * c, y - (REACH + 13) * s, a, ignore, "driving to " + what)
        if not ok:
            return False
        self._act("lining up with " + what)
        yield from self._face(math.degrees(math.atan2(y - self.y, x - self.x)), .6)
        self._quiet += 1
        for _ in range(int(9 / self.world.DT)):
            d = math.hypot(x - self.x, y - self.y)
            if d <= REACH + .15:
                break
            e = wrap(math.degrees(math.atan2(y - self.y, x - self.x)) - self.h)
            u, k = clamp((d - REACH) * .035 + .17, .19, .4), clamp(e * .012, -.08, .08)
            self.motors(u - k, u + k)
            yield
        self.motors(0, 0)
        self._quiet -= 1
        yield from self._do_wait(.25)
        return True

    def _height(self, z):
        """Arm pose that brings the fingers to height z, straight ahead."""
        return clamp((z - self.z - SHOULDER_Z) * 10, jl.ARM_Y[0], jl.ARM_Y[1])

    def pick(self, thing):
        """Drive to a thing, grab it and lift it. Returns True when the robot holds it."""
        return self.world._run(self._do_pick(thing))

    def _do_pick(self, thing):
        if self.holding is not None:
            raise RuntimeError("%s already holds %s. Place it first." % (self.name, self.holding.name))
        if not isinstance(thing, Thing) or not thing.movable:
            raise ValueError("%s cannot be picked up: it is fixed." % _name(thing))
        if thing.width > GRIP_MAX - .4:
            raise ValueError("%s is %.0f cm wide. The gripper opens only %.0f cm." % (thing.name, thing.width, GRIP_MAX))
        for attempt in range(3):
            ok = yield from self._reach(thing.x, thing.y, (thing,), thing.name)
            if not ok:
                return False
            self._act("grabbing " + thing.name)
            self._quiet += 1
            reach = clamp((math.hypot(thing.x - self.x, thing.y - self.y) - SHOULDER_X) * 10, jl.ARM_X[0], 180)
            z = thing.z + thing.h * .55
            yield from self._do_arm_to(reach, min(self._height(z) + 60, 150), .7)
            yield from self._do_gripper(1)
            yield from self._do_arm_to(reach, self._height(z), .7)
            yield from self._do_gripper(0)
            if self.holding is thing:
                yield from self._do_arm_to(115, 25 if thing.h < 9 else 45, .8)
            else:
                yield from self._do_gripper(1)
                yield from self._do_arm_to(TUCK[0], TUCK[1], .6)
                yield from self._do_back_off(10)
            self._quiet -= 1
            if thing.mass > LIFT_MAX:
                break
            if self.holding is thing:
                yield from self._do_back_off(9)
                self._act("holding " + thing.name)
                return True
        self._act("could not grab " + thing.name)
        return False

    def place(self, x, y=None):
        """Put the thing down at a point, in a zone, or on top of another thing. Returns the final place."""
        return self.world._run(self._do_place(x, y))

    def _do_place(self, x, y=None):
        thing = self.holding
        if thing is None:
            raise RuntimeError("%s holds nothing. Use pick() first." % self.name)
        what, ignore = "(%s)", ()
        if y is None:
            if hasattr(x, "x"):
                what = _name(x)
                ignore = (x,) if isinstance(x, Thing) else ()
                x, y = x.x, x.y
            else:
                x, y = x
        what = what if what != "(%s)" else "(%.0f, %.0f)" % (x, y)
        if not (0 < x < self.world.size[0] and 0 < y < self.world.size[1]):
            raise ValueError("(%g, %g) is outside the room." % (x, y))
        stack = tuple(t for t in self.world.things if t.movable and t.holder is None and math.hypot(t.x - x, t.y - y) < 4)
        ok = yield from self._reach(x, y, tuple(ignore) + stack, what)
        if not ok:
            return False
        self._act("placing %s" % thing.name)
        self._quiet += 1
        reach = clamp((math.hypot(x - self.x, y - self.y) - SHOULDER_X) * 10, jl.ARM_X[0], 180)
        floor = self.world._support(thing, x, y)
        z = floor + .4 - self._hold[0]
        yield from self._do_arm_to(reach, min(self._height(z) + 50, 165), .8)
        yield from self._do_arm_to(reach, self._height(z), .8)
        yield from self._do_gripper(1)
        yield from self._do_wait(.2)
        yield from self._do_arm_to(reach, min(self._height(z) + 60, 165), .6)
        yield from self._do_back_off(11)
        yield from self._do_arm_to(TUCK[0], TUCK[1], .5)
        self._quiet -= 1
        self._act("placed " + thing.name)
        return round(thing.x, 1), round(thing.y, 1)
