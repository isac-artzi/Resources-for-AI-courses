"""
jetank_lab.py - one robot, two bodies.

The same program drives a simulated robot on your laptop (or in the browser) and the
real Waveshare JETANK in the lab:

    import jetank_lab as jl
    bot = jl.connect()            # simulator on a laptop, real robot when it runs on the robot
    bot.forward(0.4)
    bot.wait(1.0)
    bot.stop()

Units: centimeters, degrees, seconds. Only the arm uses millimeters, like the JETANK library.
Heading 0 points along +x, and a LEFT turn is positive.
Needs numpy and pillow (matplotlib for the maps). Written for Python 3.6 and newer,
because the Jetson Nano image of the robot still uses 3.6.

The simulator is a teaching model. Its speeds, errors and pictures are plausible, not measured
from your robot. That is why you calibrate the real one.

© 2026 SenSym, LLC and Isac Artzi, https://sensym.ai
Developed by SenSym and Isac Artzi. Nothing was taken from proprietary sources.
"""
import atexit
import csv
import json
import math
import os
import time

import numpy as np

SIZE = 224               # camera pictures are SIZE x SIZE pixels, RGB
SIM_FOCAL = 160.0        # focal length of the simulated camera, in pixels
CAM_HEIGHT = 10.0        # the camera sits this many cm above the floor
CAM_FORWARD = 10.0       # ... and this many cm in front of the middle of the robot
TRACK = 16.0             # effective distance between the two tracks, cm
LINK_A, LINK_B = 90.0, 160.0                    # arm links in mm (from the JETANK library)
ARM_X, ARM_Y = (85.0, 200.0), (-120.0, 170.0)   # limits that this course uses, in mm
FEET, INCH = 30.48, 2.54

DEFAULT_CALIBRATION = {"left_trim": 1.0, "right_trim": 1.0, "cm_per_s": 12.0,
                       "deg_per_s": 90.0, "drive_speed": 0.4, "turn_speed": 0.4, "focal": SIM_FOCAL}
_STANDARD = dict(DEFAULT_CALIBRATION)


BODY = {"speed": 1.0, "turn": 1.0, "pull": 0.05}     # the body of every simulated robot. behave_like() changes it


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    """Bring any angle into -180 ... 180 degrees."""
    return (angle + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------ the robot, both bodies
class RobotBase(object):
    mode = "?"

    def __init__(self, name):
        self.name = name
        self.cal = dict(DEFAULT_CALIBRATION)
        path = "calibration_%s.json" % name
        if os.path.exists(path):
            with open(path) as f:
                self.cal.update(json.load(f))
        self.rows = []
        self.arm_xy = (100.0, 0.0)

    # --- wheels
    def forward(self, speed=0.4):
        self.motors(speed, speed)

    def backward(self, speed=0.4):
        self.motors(-speed, -speed)

    def left(self, speed=0.4):
        self.motors(-speed, speed)

    def right(self, speed=0.4):
        self.motors(speed, -speed)

    def stop(self):
        self.motors(0, 0)

    def drive(self, cm):
        """Open loop: drive a distance, using the calibration of this robot."""
        s = self.cal["drive_speed"] * (1 if cm >= 0 else -1)
        self.motors(s * self.cal["left_trim"], s * self.cal["right_trim"])
        self.wait(abs(cm) / self.cal["cm_per_s"])
        self.stop()
        self.wait(0.2)

    def turn(self, degrees):
        """Open loop: positive turns left, negative turns right."""
        s = self.cal["turn_speed"] * (1 if degrees >= 0 else -1)
        self.motors(-s, s)
        self.wait(abs(degrees) / self.cal["deg_per_s"])
        self.stop()
        self.wait(0.2)

    # --- measuring what really happened
    def mark(self):
        """Remember this place. On the real robot: put a piece of tape on the floor."""
        self._mark = self.truth() if self.mode == "sim" else None

    def measured_distance(self):
        """cm between the mark and the robot. On the real robot you type what the tape measure says."""
        if self.mode == "sim":
            x, y, _ = self.truth()
            return round(abs(math.hypot(x - self._mark[0], y - self._mark[1]) + self.rng.normal(0, .2) * self.noise), 1)
        return float(input("Measure from the tape mark to the robot. How many cm? "))

    def measured_turn(self):
        """Degrees turned since the mark, left is positive. Turn less than 180 between measurements."""
        if self.mode == "sim":
            return round(wrap(self.truth()[2] - self._mark[2]) + self.rng.normal(0, .5) * self.noise, 1)
        return float(input("How many degrees did it turn? Left is positive: "))

    # --- arm
    def arm_to(self, x, y, seconds=1.0):
        """Move the gripper to (x forward, y up) in mm. Refuses points that it cannot reach."""
        if not (ARM_X[0] <= x <= ARM_X[1] and ARM_Y[0] <= y <= ARM_Y[1]) or arm_angles(x, y) is None:
            raise ValueError("The arm cannot go to x=%.0f, y=%.0f mm." % (x, y))
        self._arm(x, y, seconds)
        self.arm_xy = (float(x), float(y))
        self.wait(seconds)

    def arm_up(self):
        self.arm_to(100, 100)

    def arm_down(self):
        self.arm_to(100, 0)

    def wave(self, times=2):
        for _ in range(times):
            self.arm_up()
            self.arm_down()

    # --- notes
    def log(self, event, **values):
        row = {"t": round(self.now(), 3), "event": event}
        row.update(values)
        self.rows.append(row)

    def save_log(self, path="robot_log.csv"):
        names = ["t", "event"]
        for r in self.rows:
            names += [k for k in r if k not in names]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, names)
            w.writeheader()
            w.writerows(self.rows)
        return path

    def save_calibration(self, **values):
        self.cal.update({k: float(v) for k, v in values.items()})
        path = "calibration_%s.json" % self.name
        with open(path, "w") as f:
            json.dump(self.cal, f, indent=1)
        return path

    def save_map(self, path="map.png", title=""):
        print("  (no map: only the simulator knows where the robot really is)")

    def truth(self):
        raise RuntimeError("Only the simulator knows the true position. Use a tape measure.")

    def close(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()             # whatever happens, the wheels stop
        return False


def arm_angles(x, y):
    """Inverse kinematics of the two links: shoulder angle and elbow bend in degrees, or None."""
    c = (x * x + y * y - LINK_A ** 2 - LINK_B ** 2) / (2 * LINK_A * LINK_B)
    if abs(c) > 1:
        return None
    elbow = -math.acos(c)
    shoulder = math.atan2(y, x) - math.atan2(LINK_B * math.sin(elbow), LINK_A + LINK_B * math.cos(elbow))
    return math.degrees(shoulder), math.degrees(elbow)


class RealRobot(RobotBase):
    """The Waveshare JETANK. Runs on the robot itself, inside JupyterLab or over SSH."""
    mode = "robot"

    def __init__(self, name="jetank", **_):
        super(RealRobot, self).__init__(name)
        from jetbot import Robot, Camera              # these exist only on the robot
        from SCSCtrl import TTLServo
        self._servo, self._base = TTLServo, Robot()
        self._camera = Camera.instance(width=SIZE, height=SIZE)
        self._t0 = time.time()
        atexit.register(self._goodbye)
        time.sleep(1.0)
        self.stop()

    def _goodbye(self):                              # the end of the program, also after an error
        self.stop()
        self._camera.stop()

    def now(self):
        return time.time() - self._t0

    def wait(self, seconds):
        time.sleep(max(0.0, seconds))

    def motors(self, left, right):
        self._base.set_motors(clamp(float(left), -1, 1), clamp(float(right), -1, 1))

    def frame(self):
        return np.array(self._camera.value)[:, :, ::-1].copy()      # the camera gives BGR

    def look(self, degrees):
        """Tilt the camera: positive looks up."""
        self._servo.servoAngleCtrl(5, int(-clamp(degrees, -25, 40)), 1, 150)
        self.wait(0.5)

    def gripper(self, opening):
        """0 is closed, 1 is as open as the maker's example allows."""
        self._servo.servoAngleCtrl(4, int(-90 + 80 * clamp(opening, 0, 1)), 1, 150)
        self.wait(0.8)

    def _arm(self, x, y, seconds):
        self._servo.xyInputSmooth(x, y, max(seconds, 0.5))

    def battery(self):
        """Volts, read from the sensor on the expansion board (I2C bus 1, address 0x41)."""
        import smbus
        raw = smbus.SMBus(1).read_word_data(0x41, 0x02)
        return ((((raw & 0xFF) << 8) | (raw >> 8)) >> 3) * 0.004

    def restart(self):
        """A new connect() in the same program: clock and notes start again, the camera stays on."""
        self._t0, self.rows = time.time(), []


# ------------------------------------------------------------------ the simulated world
COLORS = {"red": (205, 40, 40), "green": (40, 160, 70), "yellow": (235, 200, 40), "black": (30, 30, 32)}
WALL_RGB, FLOOR_RGB, TAPE_RGB = (206, 206, 210), (150, 150, 152), (35, 95, 200)
TAPE_HEIGHT = 4.0            # a strip of blue tape at the bottom of every wall, cm
SKIN = [(245, 208, 180), (224, 172, 130), (190, 130, 90), (140, 88, 58), (92, 58, 40)]


def sprite(kind, seed=0, color=None, tone=None):
    """Draw one object as an RGBA picture, 160 x 160. Another seed gives a new example."""
    from PIL import Image, ImageDraw
    r = np.random.RandomState(seed)
    im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    j = lambda a, b: float(r.uniform(a, b))
    if kind in ("circle", "square", "triangle"):
        ink, c, s = COLORS[color or "black"], 80, j(42, 54)
        d.rectangle([0, 0, 159, 159], fill=(248, 248, 246, 255))
        if kind == "circle":
            d.ellipse([c - s, c - s, c + s, c + s], fill=ink + (255,))
        else:
            n = 4 if kind == "square" else 3
            a0 = math.radians((45 if n == 4 else -90) + j(-14, 14))
            rad = s * (1.3 if n == 4 else 1.25)
            cy = c if n == 4 else c + 10
            d.polygon([(c + rad * math.cos(a0 + 2 * math.pi * k / n) * j(.96, 1.04),
                        cy + rad * math.sin(a0 + 2 * math.pi * k / n) * j(.96, 1.04)) for k in range(n)], fill=ink + (255,))
    elif kind == "ball":
        d.ellipse([4, 4, 156, 156], fill=COLORS[color or "red"] + (255,))
        d.ellipse([44, 30, 74, 58], fill=tuple(min(255, v + 45) for v in COLORS[color or "red"]) + (255,))
    elif kind == "chair":
        w = tuple(int(v * j(.85, 1.15)) for v in (150, 92, 45)) + (255,)
        b, seat, leg = j(24, 34), j(84, 98), j(11, 17)
        d.rectangle([b, 4, b + leg, 158], fill=w)
        d.rectangle([b, 4, b + j(14, 20), seat], fill=w)
        d.rectangle([b, seat, 138, seat + j(13, 19)], fill=w)
        d.rectangle([138 - leg, seat, 138, 158], fill=w)
        for y in (24, 52):
            d.rectangle([b, y, b + j(26, 36), y + 9], fill=w)
    elif kind == "shoe":
        top = tuple(int(v * j(.8, 1.3)) for v in (45, 42, 48)) + (255,)
        h = j(48, 64)
        d.polygon([(8, h), (58, h - 6), (74, 88), (128, 104), (154, 126), (154, 138), (8, 138)], fill=top)
        d.rounded_rectangle([6, 134, 156, 152], 7, fill=(150, 45, 40, 255)) if hasattr(d, "rounded_rectangle") else d.rectangle([6, 134, 156, 152], fill=(150, 45, 40, 255))
        for k in range(3):
            d.line([(66 + 13 * k, 88 + 5 * k), (80 + 13 * k, 78 + 7 * k)], fill=(150, 45, 40, 255), width=4)
    elif kind == "hand":
        skin = tuple(SKIN[r.randint(len(SKIN)) if tone is None else tone]) + (255,)
        d.ellipse([42, 74, 118, 152], fill=skin)
        for k, a in enumerate((-24, -8, 7, 22)):
            a, n = math.radians(a + j(-4, 4)), (58, 70, 68, 54)[k] * j(.92, 1.05)
            x, y = 58 + 15 * k, 92
            d.line([(x, y), (x + n * math.sin(a), y - n * math.cos(a))], fill=skin, width=14)
            d.ellipse([x + n * math.sin(a) - 7, y - n * math.cos(a) - 7, x + n * math.sin(a) + 7, y - n * math.cos(a) + 7], fill=skin)
        d.line([(50, 122), (16, 88)], fill=skin, width=17)
        d.ellipse([8, 80, 25, 97], fill=skin)
        d.rectangle([58, 140, 102, 159], fill=skin)
    else:
        raise ValueError("I cannot draw a " + repr(kind))
    return im


def picture(kind, seed=0, color=None, tone=None, light=None):
    """One camera-like picture of an object in front of the grey wall: a training example."""
    from PIL import Image
    r = np.random.RandomState(seed + 7919)
    im = Image.new("RGB", (SIZE, SIZE), WALL_RGB)
    im.paste(FLOOR_RGB, [0, 150, SIZE, SIZE])
    s = int(r.uniform(95, 150))
    sp = sprite(kind, seed, color, tone).resize((s, s))
    im.paste(sp, (int(112 - s / 2 + r.uniform(-22, 22)), int(118 - s / 2 + r.uniform(-14, 14))), sp)
    a = np.asarray(im, dtype=float) * (r.uniform(.82, 1.12) if light is None else light)
    return np.clip(a + r.normal(0, 4, a.shape), 0, 255).astype(np.uint8)


WIDTH_CM = {"ball": 7.0, "circle": 10.0, "square": 10.0, "triangle": 10.0, "chair": 12.0, "shoe": 14.0, "hand": 10.0}


def thing(kind, x=0.0, y=0.0, **more):
    """An object for the world. Fixed at (x, y), or held 'ahead' cm in front of the camera."""
    o = {"kind": kind, "x": x, "y": y, "w": WIDTH_CM[kind], "base": 0.0, "seed": 3, "color": None,
         "tone": None, "vx": 0.0, "vy": 0.0, "from": 0.0, "to": 1e9, "ahead": None}
    if kind in ("circle", "square", "triangle", "hand"):
        o["base"] = 4.0                                    # somebody holds it up
    o.update(more)
    return o


WORLDS = {
    "empty": lambda: [],
    "ball": lambda: [thing("ball", 120, 90, color="red")],
    "wall": lambda: [],
    "follow": lambda: [thing("shoe", 95, 98, vx=5.0, vy=1.5, to=1e9)],
    "chair": lambda: [thing("chair", 130, 90)],
    "traffic": lambda: [thing("ball", ahead=30, base=6, color=c, **{"from": a, "to": b})
                        for c, a, b in (("green", 1, 4), ("yellow", 5, 8), ("red", 9, 12))],
}


class SimRobot(RobotBase):
    """A simulated JETANK in a 240 x 180 cm room. Time is virtual, so programs finish at once."""
    mode = "sim"
    DT = 0.02

    def __init__(self, name="sim", world="empty", seed=1, start=(40.0, 90.0, 0.0), noise=1.0, limit=600.0, **_):
        super(SimRobot, self).__init__(name)
        self.rng = np.random.RandomState(seed)
        self.room = (240.0, 180.0)
        self.things = list(world) if isinstance(world, (list, tuple)) else WORLDS[world]()
        self.x, self.y, self.h = [float(v) for v in start]
        self.noise, self.limit = float(noise), limit
        self.weak_left = 1.0 - BODY["pull"] * self.noise           # no two motors are the same
        self._l = self._r = 0.0
        self._t, self._volts, self._grip, self._tilt = 0.0, 12.3, 1.0, 0.0
        self.bumps, self._touching = 0, False
        self.light = 1.0
        self.trace, self._next, self._sprites = [], 0.0, {}
        self._arm_from = self._arm_to = self.arm_xy
        self._arm_t0, self._arm_dt = 0.0, 0.0
        _LIVE.append(self)
        self._note()

    def now(self):
        return self._t

    def battery(self):
        return round(self._volts + self.rng.normal(0, .01) * self.noise, 2)

    def motors(self, left, right):
        self._l, self._r = clamp(float(left), -1, 1), clamp(float(right), -1, 1)

    def _speed(self, command, gain):
        """Below about 0.12 the tracks do not move at all. Above it, speed grows with the command."""
        power = abs(command) - 0.12
        if power <= 0:
            return 0.0
        slip = 1.0 + self.rng.normal(0, 0.10) * self.noise
        return math.copysign(power * 45.0 * BODY["speed"] * gain * slip * (self._volts / 12.0), command)

    def wait(self, seconds):
        for _ in range(max(1, int(round(seconds / self.DT)))):
            vl, vr = self._speed(self._l, self.weak_left), self._speed(self._r, 1.0)
            self.h = wrap(self.h + math.degrees((vr - vl) / TRACK * BODY["turn"]) * self.DT)
            v, a = (vl + vr) / 2.0, math.radians(self.h)
            nx, ny = self.x + v * math.cos(a) * self.DT, self.y + v * math.sin(a) * self.DT
            cx, cy = clamp(nx, 11, self.room[0] - 11), clamp(ny, 11, self.room[1] - 11)
            hit = abs(cx - nx) + abs(cy - ny) > 1e-9
            for o in self._visible():
                if o["base"] == 0 and o["ahead"] is None and math.hypot(o["px"] - cx, o["py"] - cy) < 9 + o["w"] / 2:
                    hit, cx, cy = True, self.x, self.y
            if hit and not self._touching:
                self.bumps += 1
                self.log("BUMP", x=round(cx, 1), y=round(cy, 1))
            self._touching = hit
            self.x, self.y = cx, cy
            self._t += self.DT
            self._volts -= self.DT * (2e-5 + 1e-4 * (abs(self._l) + abs(self._r)))
            if self._t >= self._next:
                self._note()
        if self._t > self.limit:
            raise RuntimeError("The simulator stopped after %d s of robot time. Does your loop ever end?" % self.limit)

    def _arm(self, x, y, seconds):
        self._arm_from, self._arm_to = self._arm_now(), (float(x), float(y))
        self._arm_t0, self._arm_dt = self._t, max(seconds, .01)

    def _arm_now(self):
        k = 1.0 if self._arm_dt == 0 else clamp((self._t - self._arm_t0) / self._arm_dt, 0, 1)
        return tuple(a + (b - a) * k for a, b in zip(self._arm_from, self._arm_to))

    def gripper(self, opening):
        self._grip = clamp(opening, 0, 1)
        self.wait(0.5)

    def look(self, degrees):
        self._tilt = clamp(degrees, -25, 40)
        self.wait(0.3)

    def truth(self):
        """The true pose (x, y, heading). A real robot never has this."""
        return self.x, self.y, self.h

    def _visible(self):
        out = []
        for i, o in enumerate(self.things):
            if o["from"] <= self._t <= o["to"]:
                p = dict(o, i=i)
                if o["ahead"] is not None:
                    a, d = math.radians(self.h), CAM_FORWARD + o["ahead"]
                    p["px"], p["py"] = self.x + d * math.cos(a), self.y + d * math.sin(a)
                else:
                    age = self._t - o["from"]
                    p["px"] = clamp(o["x"] + o["vx"] * age, 15, self.room[0] - 15)
                    p["py"] = clamp(o["y"] + o["vy"] * age, 15, self.room[1] - 15)
                out.append(p)
        return out

    def _note(self):
        ax, ay = self._arm_now()
        self.trace.append({"t": round(self._t, 2), "x": round(self.x, 1), "y": round(self.y, 1), "h": round(self.h, 1),
                           "ax": round(ax), "ay": round(ay), "g": self._grip, "tilt": self._tilt,
                           "o": [[p["i"], round(p["px"], 1), round(p["py"], 1)] for p in self._visible()]})
        self._next = self._t + 0.05

    def distance_ahead(self):
        """True distance from the camera to the wall straight ahead, in cm (for checking only)."""
        return float(self._wall_depth(np.array([SIZE / 2.0]))[0])

    def _camera_pose(self):
        a = math.radians(self.h)
        return self.x + CAM_FORWARD * math.cos(a), self.y + CAM_FORWARD * math.sin(a), a

    def _wall_depth(self, columns):
        cx, cy, a = self._camera_pose()
        k = -(columns - SIZE / 2.0) / SIM_FOCAL            # left of the picture is the robot's left
        dx, dy = math.cos(a) - k * math.sin(a), math.sin(a) + k * math.cos(a)
        with np.errstate(divide="ignore"):
            tx = np.where(dx > 0, (self.room[0] - cx) / dx, np.where(dx < 0, -cx / dx, 1e9))
            ty = np.where(dy > 0, (self.room[1] - cy) / dy, np.where(dy < 0, -cy / dy, 1e9))
        return np.maximum(np.minimum(tx, ty), 0.5)

    def frame(self):
        """What the camera sees now: SIZE x SIZE x 3, RGB. A picture costs 0.05 s of robot time."""
        self.wait(0.05)
        shift = SIZE / 2.0 + SIM_FOCAL * math.tan(math.radians(self._tilt))
        depth = self._wall_depth(np.arange(SIZE) + .5)
        rows = np.arange(SIZE)[:, None] + .5
        foot = shift + SIM_FOCAL * CAM_HEIGHT / depth
        tape = shift + SIM_FOCAL * (CAM_HEIGHT - TAPE_HEIGHT) / depth
        im = np.empty((SIZE, SIZE, 3))
        im[:] = WALL_RGB
        im[(rows > tape) & (rows <= foot)] = TAPE_RGB
        im[rows[:, 0][:, None] * np.ones(SIZE) > foot] = FLOOR_RGB
        cx, cy, a = self._camera_pose()
        seen = []
        for o in self._visible():
            ex, ey = o["px"] - cx, o["py"] - cy
            z, side = ex * math.cos(a) + ey * math.sin(a), -ex * math.sin(a) + ey * math.cos(a)
            if z > 3:
                seen.append((z, side, o))
        for z, side, o in sorted(seen, key=lambda s: -s[0]):
            n = max(2, int(round(o["w"] * SIM_FOCAL / z)))
            sp = self._sprite(o)
            m = max(2, int(round(n * sp.size[1] / float(sp.size[0]))))
            sp = sp.resize((n, m))
            left = int(round(SIZE / 2.0 - side * SIM_FOCAL / z - n / 2.0))
            top = int(round(shift + SIM_FOCAL * (CAM_HEIGHT - o["base"]) / z - m))
            x0, y0, x1, y1 = max(0, left), max(0, top), min(SIZE, left + n), min(SIZE, top + m)
            if x0 < x1 and y0 < y1:
                s = np.asarray(sp, dtype=float)[y0 - top:y1 - top, x0 - left:x1 - left]
                alpha = s[:, :, 3:] / 255.0
                im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - alpha) + s[:, :, :3] * alpha
        im = im * self.light + self.rng.normal(0, 4 * self.noise + 1e-9, im.shape)
        return np.clip(im, 0, 255).astype(np.uint8)

    def _sprite(self, o):
        key = (o["kind"], o["seed"], o["color"], o["tone"])
        if key not in self._sprites:
            im = sprite(*key)
            self._sprites[key] = im.crop(im.getbbox())       # so that 'w' is the width of the visible object
        return self._sprites[key]

    def save_map(self, path="map.png", title=""):
        """Draw the true path of the simulated robot, seen from above."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.4, 5.6))
        ax.add_patch(plt.Rectangle((0, 0), self.room[0], self.room[1], fill=False, ec="#2360c8", lw=4))
        xs, ys = [p["x"] for p in self.trace], [p["y"] for p in self.trace]
        ax.plot(xs, ys, color="#c2571a", lw=2.5)
        for p in self.trace[::max(1, len(self.trace) // 14)] + [self.trace[-1]]:
            a = math.radians(p["h"])
            ax.arrow(p["x"], p["y"], 8 * math.cos(a), 8 * math.sin(a), color="#1f4e5f", head_width=4, length_includes_head=True)
        ax.plot(xs[0], ys[0], "o", color="#2e7d4f", ms=10, label="start")
        ax.plot(xs[-1], ys[-1], "s", color="#c2571a", ms=10, label="end")
        for o in self._visible():
            if o["ahead"] is None:
                ax.text(o["px"], o["py"], o["kind"], ha="center", bbox=dict(boxstyle="round", fc="#fff3e8", ec="#c2571a"))
        ax.set(xlim=(-6, self.room[0] + 6), ylim=(-6, self.room[1] + 6), aspect="equal", xlabel="x (cm)", ylabel="y (cm)", title=title or "Path of the robot")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path


_LIVE = []                    # the simulated robots of this program (the browser simulator replays them)


_REAL = {}                    # the real robot of this program: a second connect() returns the same one


def on_robot():
    """True when the program runs on the real robot."""
    mode = os.environ.get("JETANK_MODE", "")
    if mode:
        return mode == "robot"
    try:
        import jetbot                                # noqa: F401   only the robot has this
        return True
    except ImportError:
        return False


def connect(mode="auto", **options):
    """Connect to a robot. mode: 'auto' (default), 'sim' or 'robot'."""
    if mode == "auto":
        mode = "robot" if on_robot() else "sim"
    if mode != "robot":
        return SimRobot(**options)
    if "robot" not in _REAL:
        _REAL["robot"] = RealRobot(**options)
    _REAL["robot"].restart()
    return _REAL["robot"]


def behave_like(calibration=None):
    """Give every simulated robot of this program the body of a real one, from its calibration (a dictionary, or
    the name of a file that save_calibration() wrote). Without an argument: the standard robot again."""
    if isinstance(calibration, str):
        with open(calibration) as f:
            calibration = json.load(f)
    DEFAULT_CALIBRATION.clear()
    DEFAULT_CALIBRATION.update(_STANDARD)
    BODY.update(speed=1.0, turn=1.0, pull=0.05)
    if not calibration:
        return
    c = dict(_STANDARD, **{k: float(v) for k, v in calibration.items() if k in _STANDARD})
    if not (1 <= c["cm_per_s"] <= 100 and 5 <= c["deg_per_s"] <= 720 and 0.5 <= c["left_trim"] <= 1.5
            and 0.15 <= c["drive_speed"] <= 1 and 0.15 <= c["turn_speed"] <= 1):
        raise ValueError("These calibration numbers do not look like a JETANK: %s" % c)
    s, k = c["drive_speed"], 45.0 * 12.2 / 12.0                     # what the standard body does with this command
    BODY["pull"] = 1 - (s - .12) / max(.01, s * c["left_trim"] / c["right_trim"] - .12)
    BODY["speed"] = c["cm_per_s"] / (k * (s - .12))
    turn = math.degrees(k * BODY["speed"] * (c["turn_speed"] - .12) * (2 - BODY["pull"]) / TRACK)
    BODY["turn"] = c["deg_per_s"] / turn
    c["focal"] = SIM_FOCAL                                          # the simulated camera keeps its own lens
    DEFAULT_CALIBRATION.update(c)


def _world():
    """The big simulator lives in its own files. Download them once when they are not here."""
    for name in ("jetank_eye", "jetank_world"):
        try:
            module = __import__(name)
        except ImportError:
            import urllib.request
            urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/" + name + ".py", name + ".py")
            module = __import__(name)
    return module


def World(**options):
    """Build your own world with walls, ramps, trees and several robots (simulator only). See jetank_world.py."""
    return _world().World(**options)


def random_maze(rows=4, cols=5, seed=1):
    """A maze as text, for world.maze()."""
    return _world().random_maze(rows, cols, seed)


# ------------------------------------------------------------------ seeing (you write these first, in class)
def to_hsv(rgb):
    """RGB picture -> hue (0-360), saturation (0-1), value (0-1)."""
    a = np.asarray(rgb, dtype=float) / 255.0
    hi, lo = a.max(-1), a.min(-1)
    d = np.where(hi - lo == 0, 1e-9, hi - lo)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.where(hi == r, ((g - b) / d) % 6, np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return np.stack([h, np.where(hi == 0, 0, (hi - lo) / np.maximum(hi, 1e-9)), hi], -1)


def color_mask(frame, name):
    h, s, v = np.moveaxis(to_hsv(frame), -1, 0)
    ok = (s > 0.5) & (v > 0.25)
    if name == "red":
        return ok & ((h < 12) | (h > 345))
    low, high = {"yellow": (40, 65), "green": (95, 165), "blue": (200, 235)}[name]
    return ok & (h >= low) & (h <= high)


def foreground(frame):
    """Everything that is neither grey wall, grey floor nor blue tape."""
    h, s, v = np.moveaxis(to_hsv(frame), -1, 0)
    return ((s > 0.17) | (v < 0.40)) & ~((h > 200) & (h < 240) & (s > 0.3))


def biggest_blob(mask, min_pixels=40):
    """The largest connected group of True pixels: dict(left, top, width, height, cx, cy, area), or None.
    It joins the horizontal runs of neighboring rows (every second row and column, to be fast)."""
    small = np.asarray(mask, dtype=bool)[::2, ::2]
    runs, parent, before = [], [], []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for y in np.nonzero(small.any(1))[0]:
        edge = np.flatnonzero(np.diff(np.concatenate(([0], small[y].astype(np.int8), [0]))))
        now = []
        for x0, x1 in zip(edge[::2], edge[1::2]):          # columns x0 ... x1 - 1 are True
            i = len(runs)
            runs.append((int(y), int(x0), int(x1)))
            parent.append(i)
            now.append(i)
            for j in before:
                if runs[j][0] == y - 1 and runs[j][1] < x1 and runs[j][2] > x0:
                    parent[root(i)] = root(j)
        before = now
    if not runs:
        return None
    groups = {}
    for i, r in enumerate(runs):
        groups.setdefault(root(i), []).append(r)
    g = np.array(max(groups.values(), key=lambda v: sum(r[2] - r[1] for r in v)))
    n = g[:, 2] - g[:, 1]
    area = int(n.sum())
    if area * 4 < min_pixels:
        return None
    left, right, top, bottom = g[:, 1].min(), g[:, 2].max(), g[:, 0].min(), g[:, 0].max() + 1
    return {"left": int(2 * left), "top": int(2 * top), "width": int(2 * (right - left)), "height": int(2 * (bottom - top)),
            "cx": float(((g[:, 1] + g[:, 2]) * n).sum() / area), "cy": float((2 * g[:, 0] * n).sum() / area + 1), "area": area * 4}


def distance_from_width(real_cm, pixels, focal=SIM_FOCAL):
    """Pinhole camera: far things look small."""
    return real_cm * focal / float(pixels)


def wall_distance(frame, focal=SIM_FOCAL):
    """Distance to the wall ahead, from the height of its blue tape in the picture. None when there is no tape."""
    strip = color_mask(frame, "blue")[:, SIZE // 2 - 12:SIZE // 2 + 12]
    tall = np.median(strip.sum(0))
    return None if tall < 2 else TAPE_HEIGHT * focal / tall


def crop16(frame):
    """Find the object, cut it out, and shrink it to a 16 x 16 mask (values 0-1). None when nothing is there."""
    from PIL import Image
    mask = foreground(frame)
    b = biggest_blob(mask, 150)
    if b is None:
        return None
    side = max(b["width"], b["height"])
    cx, cy = b["left"] + b["width"] // 2, b["top"] + b["height"] // 2
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0, x0 = cy - side // 2, cx - side // 2
    ys, xs = max(0, y0), max(0, x0)
    part = mask[ys:y0 + side, xs:x0 + side]
    canvas[ys - y0:ys - y0 + part.shape[0], xs - x0:xs - x0 + part.shape[1]] = part * 255
    return np.asarray(Image.fromarray(canvas).resize((16, 16), Image.BOX), dtype=float) / 255.0


def messy(crop, rng, share=0.4):
    """A bad day for the camera: a share of the 256 values changes places at random."""
    mixed = rng.permutation(crop.ravel()).reshape(crop.shape)
    return np.where(rng.rand(*crop.shape) < share, mixed, crop)


# ------------------------------------------------------------------ learning, in plain numpy
class Softmax(object):
    """One layer, one weight per pixel and class. Trains in a second, runs anywhere numpy runs."""

    def __init__(self, labels=None):
        self.labels, self.W, self.b = list(labels or []), None, None

    def fit(self, X, y, lr=0.5, epochs=300, decay=1e-3):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.labels = self.labels or sorted(set(y))
        Y = np.array([[1.0 if v == name else 0.0 for name in self.labels] for v in y])
        self.W, self.b, self.losses = np.zeros((X.shape[1], len(self.labels))), np.zeros(len(self.labels)), []
        for _ in range(epochs):
            P = self.proba(X)
            self.losses.append(float(-np.mean(np.log(np.sum(P * Y, 1) + 1e-12))))
            self.W -= lr * (X.T.dot(P - Y) / len(X) + decay * self.W)
            self.b -= lr * (P - Y).mean(0)
        return self

    def proba(self, X):
        X = np.asarray(X, dtype=float).reshape(-1, self.W.shape[0])
        z = X.dot(self.W) + self.b
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, x):
        """(label, probability) for one example."""
        p = self.proba(x)[0]
        return self.labels[int(p.argmax())], float(p.max())

    def save(self, path):
        np.savez(path, W=self.W, b=self.b, labels=np.array(self.labels))
        return path

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            m = cls([str(v) for v in f["labels"]])
            m.W, m.b = f["W"], f["b"]
        return m


# ------------------------------------------------------------------ the checker of the class activities
def step(number, title, produce, check, hint):
    """Run one TODO of an activity. Prints [ OK ] or a hint, and stops at the first unfinished TODO."""
    try:
        value = produce()
        good = value is not None and bool(check(value))
        detail = "" if good else ("not finished yet" if value is None else "got " + repr(value)[:90])
    except Exception as error:                        # a beginner should see a hint, not a traceback
        good, detail = False, "%s: %s" % (type(error).__name__, error)
    if good:
        print("[ OK ] TODO %d: %s" % (number, title))
        return value
    print("[ -- ] TODO %d: %s  (%s)\n       Hint: %s" % (number, title, detail, hint))
    raise SystemExit(0)
