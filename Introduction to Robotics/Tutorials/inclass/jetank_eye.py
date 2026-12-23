"""
jetank_eye.py - the camera of the robots in jetank_world.py: pan, tilt, zoom, color, depth and a perfect detector.
A small ray tracer in plain numpy, so that pictures are the same in the browser and on a laptop.
You do not import this file yourself.

© 2026 SenSym, LLC and Isac Artzi, https://sensym.ai
Developed by SenSym and Isac Artzi. Nothing was taken from proprietary sources.
"""
import math

import numpy as np

import jetank_lab as jl
from jetank_lab import clamp


def _rot(x, y, degrees):
    a = math.radians(degrees)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


class Block(object):
    """A simple solid that stands for a piece of another robot."""
    ball = wedge = False

    def __init__(self, x, y, a, b=None, h=1.0):
        self.a, self.b, self.h = a, b, h
        self.reach = a if b is None else math.hypot(a, b)


class Eye(object):
    """What a WorldRobot can do with its camera."""

    # --- camera
    def look(self, tilt=0, pan=0):
        """Move the camera: tilt up is positive (-25 to 40), pan left is positive (-90 to 90)."""
        return self.world._run(self._do_look(tilt, pan))

    def _do_look(self, tilt=0, pan=0):
        t0, p0, t1, p1 = self._tilt, self._pan, clamp(tilt, -25, 40), clamp(pan, -90, 90)
        if not self._quiet:
            self._act("looking around")
        n = max(4, int((.2 + max(abs(t1 - t0), abs(p1 - p0)) / 120.0) / self.world.DT))
        for i in range(n):
            f = (i + 1.0) / n
            self._tilt, self._pan = t0 + (t1 - t0) * f, p0 + (p1 - p0) * f
            yield

    def zoom(self, factor=1.0):
        """1 is the normal picture, 4 the strongest zoom. The focal length grows with it."""
        self._zoom = clamp(float(factor), 1, 4)

    @property
    def focal(self):
        """Focal length in pixels for a 224 pixel picture: use it in distance_from_width()."""
        return jl.SIM_FOCAL * self._zoom

    def frame(self, size=None):
        """A color picture, size x size x 3 (default 224). A picture costs 0.05 s of robot time."""
        self.world.wait(.05)
        color, _, _ = self._render(int(size or jl.SIZE))
        im = color * self.exposure * self.world.light + self.rng.normal(0, self.camera_noise + 1e-9, color.shape)
        im = np.clip(im, 0, 255).astype(np.uint8)
        self._keep(im)
        return im

    def _keep(self, im):
        if len(self.frames) < 150 and (not self.frames or self.world.t - self.frames[-1][0] > .15):
            self.frames.append([round(self.world.t, 2), im])

    def depth(self, size=None):
        """Distance in cm for every pixel (simulator only: the JETANK has no depth camera)."""
        self.world.wait(.05)
        return self._render(int(size or jl.SIZE))[1]

    def see(self, minimum=30):
        """A perfect detector (simulator only): a list of what is in the picture, the nearest first."""
        self.world.wait(.05)
        _, depth, label = self._render(jl.SIZE)
        out = []
        for k in np.unique(label):
            if k < 0:
                continue
            what = self.world.things[k] if k < 10000 else self.world.robots[k - 10000]
            ys, xs = np.nonzero(label == k)
            if len(xs) >= minimum:
                out.append({"name": what.name, "kind": getattr(what, "kind", "robot"), "left": int(xs.min()), "top": int(ys.min()), "width": int(xs.max() - xs.min() + 1),
                            "height": int(ys.max() - ys.min() + 1), "cx": float(xs.mean()), "distance": round(float(np.median(depth[label == k])), 1), "thing": what})
        return sorted(out, key=lambda o: o["distance"])

    def _render(self, n):
        """A small ray tracer: one ray for every pixel, straight to the first thing that it hits."""
        w = self.world
        a = math.radians(self.h)
        e = math.radians(self.pitch)
        cx, cy = self.x + jl.CAM_FORWARD * math.cos(a), self.y + jl.CAM_FORWARD * math.sin(a)
        cz = self.z + jl.CAM_HEIGHT + jl.CAM_FORWARD * math.sin(e)
        a, e = a + math.radians(self._pan), e * math.cos(math.radians(self._pan)) + math.radians(self._tilt)
        f = jl.SIM_FOCAL * n / jl.SIZE * self._zoom
        u, v = np.meshgrid((np.arange(n) + .5 - n / 2.0) / f, (n / 2.0 - np.arange(n) - .5) / f)
        fx, fz = math.cos(e) - v * math.sin(e), math.sin(e) + v * math.cos(e)       # forward and up, before the heading
        D = np.stack([fx * math.cos(a) + u * math.sin(a), fx * math.sin(a) - u * math.cos(a), fz], -1).reshape(-1, 3)
        norm = np.sqrt((D * D).sum(1))
        best, label = np.full(len(D), 1e9), np.full(len(D), -2)
        col = np.zeros((len(D), 3))
        col[:] = (214, 222, 228)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(D[:, 2] < -1e-6, -cz / D[:, 2], 1e9)                       # the floor, with its lines
            tx = np.where(D[:, 0] > 0, (w.size[0] - cx) / D[:, 0], np.where(D[:, 0] < 0, -cx / D[:, 0], 1e9))
            ty = np.where(D[:, 1] > 0, (w.size[1] - cy) / D[:, 1], np.where(D[:, 1] < 0, -cy / D[:, 1], 1e9))
        wall = np.maximum(np.minimum(tx, ty), .5)
        floor = t < wall
        best = np.where(floor, t, wall)
        X, Y = cx + D[:, 0] * best, cy + D[:, 1] * best
        line = floor & ((np.abs((X + 15) % 30 - 15) < .35) | (np.abs((Y + 15) % 30 - 15) < .35)) & (best < 160)
        col[floor] = jl.FLOOR_RGB
        col[line] = (128, 128, 131)
        for z in w.zones:
            m = floor & (np.abs(X - z.x) < z.w / 2) & (np.abs(Y - z.y) < z.d / 2)
            col[m] = .45 * col[m] + .55 * np.array(self.world.rgb(z.color))
        up = ~floor
        col[up] = np.array(jl.WALL_RGB) * np.where((tx < ty)[up], 1.0, .97)[:, None]
        zz = cz + D[:, 2] * best
        col[up & (zz < jl.TAPE_HEIGHT)] = jl.TAPE_RGB
        solids = []
        for q in w.things:
            if q.kind == "picture":
                solids.append((q, None, q.x, q.y, 0, q.z, q.id, None))
                continue
            for p in q.parts:
                x, y, yaw = p.placed(q.x, q.y, q.yaw)
                solids.append((q, p, x, y, yaw, q.z + p.z, q.id, p.color or self.world.rgb(q.color)))
        for r in w.robots:
            if r is not self:
                k = 10000 + w.robots.index(r)
                gx, gy, gz = r.grip_point()
                for px, py, la, lb, z0, h, c in ((0, 7.3, 10, 2.2, 0, 6, (38, 41, 45)), (0, -7.3, 10, 2.2, 0, 6, (38, 41, 45)), (-1, 0, 8.5, 5, 4, 6, (150, 160, 168)), (-3, 0, 4, 4, 10, 3, self.world.rgb(r.color)),
                                                (4, 0, 2.2, 2.2, 7, 6, self.world.rgb(r.color))):
                    dx, dy = _rot(px, py, r.h)
                    solids.append((r, Block(0, 0, la, lb, h=h), r.x + dx, r.y + dy, r.h, r.z + z0, k, c))
                solids.append((r, Block(0, 0, 1.6, h=3), gx, gy, 0, gz - 1.5, k, (150, 160, 168)))
        sun = np.array([.35, -.45, .82])
        ca, sa = math.cos(a), math.sin(a)
        for q, p, x, y, yaw, z0, k, c in solids:
            ox, oy = cx - x, cy - y
            size = p.reach if p is not None else q.show["w"] / 2.0
            ahead, side = -(ox * ca + oy * sa), abs(ox * sa - oy * ca)
            if ahead < -size or side - size * 1.5 > max(ahead + size, 0) * (n / 2.0 / f) * 1.05 + 2:
                continue                                                            # behind us, or outside the picture
            if p is None:
                self._billboard(q, D, cx, cy, cz, ca, sa, best, col, label, k)
                continue
            lo, hi = z0, z0 + p.h
            with np.errstate(divide="ignore", invalid="ignore"):
                if p.ball:
                    oz, r = cz - z0 - p.a, p.a
                    A, B, C = norm ** 2, ox * D[:, 0] + oy * D[:, 1] + oz * D[:, 2], ox * ox + oy * oy + oz * oz - r * r
                    q2 = B * B - A * C
                    t = np.where(q2 > 0, (-B - np.sqrt(np.maximum(q2, 0))) / A, 1e9)
                    m = np.nonzero((t > .3) & (t < best))[0]
                    N = (np.array([ox, oy, oz]) + D[m] * t[m, None]) / r
                elif p.b is None:
                    A, B, C = D[:, 0] ** 2 + D[:, 1] ** 2, ox * D[:, 0] + oy * D[:, 1], ox * ox + oy * oy - p.a ** 2
                    q2 = B * B - A * C
                    root = np.sqrt(np.maximum(q2, 0))
                    t0, t1 = (-B - root) / A, (-B + root) / A
                    za, zb = (lo - cz) / D[:, 2], (hi - cz) / D[:, 2]
                    c0, c1 = np.minimum(za, zb), np.maximum(za, zb)
                    t = np.maximum(t0, c0)
                    m = np.nonzero((q2 > 0) & (t <= np.minimum(t1, c1)) & (t > .3) & (t < best))[0]
                    N = np.stack([(ox + D[m, 0] * t[m]) / p.a, (oy + D[m, 1] * t[m]) / p.a, np.zeros(len(m))], -1)
                    N[c0[m] > t0[m]] = (0, 0, 1)
                else:
                    c2, s2 = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                    ou, ov, du, dv = ox * c2 + oy * s2, -ox * s2 + oy * c2, D[:, 0] * c2 + D[:, 1] * s2, -D[:, 0] * s2 + D[:, 1] * c2
                    tn, tf = np.full(len(D), -1e9), np.full(len(D), 1e9)
                    face = np.zeros(len(D), dtype=int)
                    for i, (o, d, l0, l1) in enumerate(((ou, du, -p.a, p.a), (ov, dv, -p.b, p.b), (cz, D[:, 2], lo, hi))):
                        ta, tb = (l0 - o) / d, (l1 - o) / d
                        near, far = np.minimum(ta, tb), np.maximum(ta, tb)
                        face = np.where(near > tn, i, face)
                        tn, tf = np.maximum(tn, near), np.minimum(tf, far)
                    if p.wedge:                                                     # cut the box with the slope
                        k1 = p.h / (2 * p.a)
                        num, den = lo + (ou + p.a) * k1 - cz, D[:, 2] - du * k1
                        ts = num / den
                        enter = den < 0
                        face = np.where(enter & (ts > tn), 3, face)
                        tn, tf = np.where(enter, np.maximum(tn, ts), tn), np.where(enter, tf, np.minimum(tf, ts))
                    t = tn
                    m = np.nonzero((tn <= tf) & (tn > .3) & (tn < best))[0]
                    g = face[m]
                    N = np.zeros((len(m), 3))
                    su, sv = -np.sign(du[m]), -np.sign(dv[m])
                    N[g == 0] = np.stack([su * c2, su * s2, su * 0], -1)[g == 0]
                    N[g == 1] = np.stack([-sv * s2, sv * c2, sv * 0], -1)[g == 1]
                    N[g == 2] = (0, 0, 1)
                    N[g == 3] = (-.17 * c2, -.17 * s2, .98)
            if len(m):
                best[m], label[m] = t[m], k
                col[m] = np.array(c) * np.clip(.78 + .3 * (N @ sun), .62, 1.08)[:, None]
        depth = best                                           # along the view direction, like a real depth camera
        return col.reshape(n, n, 3), depth.reshape(n, n), label.reshape(n, n)

    def _billboard(self, q, D, cx, cy, cz, ca, sa, best, col, label, k):
        z = (q.x - cx) * ca + (q.y - cy) * sa
        if z < 3:
            return
        den = D[:, 0] * ca + D[:, 1] * sa
        t = np.where(den > 1e-6, z / np.maximum(den, 1e-6), 1e9)
        px = -((cx + D[:, 0] * t - q.x) * -sa + (cy + D[:, 1] * t - q.y) * ca)       # to the right, seen from the camera
        pz = cz + D[:, 2] * t - q.z - q.show["base"]
        im = np.asarray(q.image, dtype=float)
        h, w = q.parts[0].h, q.show["w"]
        i, j = ((1 - pz / h) * im.shape[0]).astype(int), ((px / w + .5) * im.shape[1]).astype(int)
        m = np.nonzero((t < best) & (pz > 0) & (pz < h) & (np.abs(px) < w / 2.0))[0]
        s = im[np.clip(i[m], 0, im.shape[0] - 1), np.clip(j[m], 0, im.shape[1] - 1)]
        on = s[:, 3] > 120
        m = m[on]
        best[m], label[m], col[m] = t[m], k, s[on, :3]
