"""
The part of the simulator that runs inside Python, in the browser. JavaScript calls _call(name, json).

    run       run a program and return everything that the 3D view needs
    calibration   check a calibration file

© 2026 SenSym, LLC and Isac Artzi
"""
import sys, os, io, json, base64, time, traceback, math
import numpy as np
import jetank_lab as jl

def _record(cls):
    """Class activities use the small simulator. Write down what its robot does, for the 3D view."""
    def act(self, text):
        a = self.__dict__.setdefault("actions", [[0.0, "ready"]])
        if getattr(self, "_quiet", 0) == 0 and a[-1][1] != text:
            if a[-1][0] == round(self._t, 2):
                a.pop()
            a.append([round(self._t, 2), text])
    def wrap(name, text):
        old = getattr(cls, name)
        def new(self, *args, **kw):
            act(self, text(self, *args, **kw))
            self._quiet = getattr(self, "_quiet", 0) + 1
            try:
                return old(self, *args, **kw)
            finally:
                self._quiet -= 1
        setattr(cls, name, new)
    def wheels(self, l, r):
        s, d = float(l) + float(r), float(r) - float(l)
        if abs(s) < .02 and abs(d) < .02:
            return "stopped"
        if abs(d) > abs(s):
            return "turning " + ("left" if d > 0 else "right")
        return ("driving forward" if s > 0 else "driving backward") + ("" if abs(d) < .1 else ", curving " + ("left" if d > 0 else "right"))
    wrap("motors", wheels)
    wrap("drive", lambda self, cm: "driving %.0f cm" % cm)
    wrap("turn", lambda self, g: "turning %s %.0f°" % ("left" if g >= 0 else "right", abs(g)))
    wrap("arm_to", lambda self, x, y, seconds=1.0: "moving the arm")
    wrap("wave", lambda self, times=2: "waving")
    wrap("gripper", lambda self, o: "opening the gripper" if o > .5 else "closing the gripper")
    wrap("look", lambda self, g: "looking up" if g > 0 else "looking down" if g < 0 else "looking ahead")
    old = cls.frame
    def frame(self):
        im = old(self)
        f = self.__dict__.setdefault("frames", [])
        if len(f) < 150 and (not f or self._t - f[-1][0] > .15):
            f.append([round(self._t, 2), im])
        return im
    cls.frame = frame
_record(jl.SimRobot)

def _jpg(im):
    from PIL import Image
    p = Image.fromarray(im)
    if p.size[0] > 256:
        p = p.resize((256, 256))
    f = io.BytesIO(); p.save(f, "JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()

def _png(im):
    f = io.BytesIO(); im.save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()

def _small(b):
    """One robot of the small simulator -> the format of the 3D view."""
    b._note()
    T, tr = b.trace, []
    for i, p in enumerate(T):
        q = T[i + 1] if i + 1 < len(T) else p
        dt = max(q["t"] - p["t"], .001)
        a = math.radians(p["h"])
        v = ((q["x"] - p["x"]) * math.cos(a) + (q["y"] - p["y"]) * math.sin(a)) / dt if q is not p else 0
        w = math.radians(jl.wrap(q["h"] - p["h"])) / dt * jl.TRACK / 2 if q is not p else 0
        tr.append([p["t"], p["x"], p["y"], 0, p["h"], 0, 0, p["ax"], p["ay"], p["g"], p["tilt"], 0, 1, round(v - w, 1), round(v + w, 1), 12, -1])
    th = []
    for i, o in enumerate(b.things):
        im = b._sprite(o)
        seen, on = [], []
        for p in T:
            pos = next((e for e in p["o"] if e[0] == i), None)
            if pos is None:
                continue
            if on and p["t"] - on[-1][1] < .12:
                on[-1][1] = p["t"]
            else:
                on.append([p["t"], p["t"]])
            if not seen or abs(seen[-1][1] - pos[1]) + abs(seen[-1][2] - pos[2]) > .05:
                seen.append([p["t"], pos[1], pos[2], 0, 0])
        c = jl.COLORS.get(o["color"] or ("red" if o["kind"] == "ball" else "black"))
        th.append({"kind": "picture", "what": o["kind"], "name": o["kind"], "x": seen[0][1] if seen else o["x"], "y": seen[0][2] if seen else o["y"], "z": 0, "yaw": 0, "w": o["w"],
                   "h": o["w"] * im.size[1] / im.size[0], "base": o["base"], "color": list(c), "track": seen, "on": on, "img": _png(im) if o["kind"] in ("hand", "circle", "square", "triangle") else None})
    return {"size": list(b.room), "theme": "lab", "seconds": round(b.now(), 2), "zones": [], "captions": [], "cams": [], "things": th,
            "robots": [{"name": "JETANK" if b.name == "sim" else b.name, "color": [225, 115, 30], "tr": tr, "actions": b.__dict__.get("actions", [[0, "ready"]]), "frames": [[t, _jpg(f)] for t, f in b.__dict__.get("frames", [])],
                        "bumps": b.bumps, "log": _signals(b.rows)}]}

def _big(w):
    for r in w.robots:
        r._note()
    th = []
    for t in w.things:
        s = t.spec()
        if t.track:
            s["x"], s["y"], s["z"], s["yaw"] = t.start
            s["track"] = [[0] + list(t.start)] + t.track
        if t.kind == "picture":
            s["img"] = _png(t.image) if s["what"] in ("hand", "circle", "square", "triangle") else None
        th.append(s)
    return {"size": list(w.size), "theme": w.theme, "seconds": round(w.t, 2), "captions": w.captions, "voice": w.voice, "cams": w.cameras, "things": th,
            "zones": [{"x": z.x, "y": z.y, "w": z.w, "d": z.d, "color": list(w.rgb(z.color)), "name": z.name} for z in w.zones],
            "robots": [{"name": r.name, "color": list(w.rgb(r.color)), "tr": r.trace, "actions": r.actions, "frames": [[t, _jpg(f)] for t, f in r.frames], "bumps": r.bumps, "log": _signals(r.rows)} for r in w.robots]}


def _signals(rows):
    """The numbers that a program wrote with bot.log(): {"error": [[t, value], ...]}, for the charts."""
    out = {}
    for r in rows:
        for k, v in r.items():
            if k not in ("t", "event") and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v):
                out.setdefault(k, []).append([r["t"], round(float(v), 3)])
    return {k: v[:3000] for k, v in out.items() if len(v) > 2 and k not in ("x", "y")}


# ------------------------------------------------------------------ step by step: which line ran when, and what changed
def _show(v):
    """A short text for a value, or None when it is not interesting."""
    if isinstance(v, (bool, int, str)) or v is None:
        s = repr(v)
    elif isinstance(v, (float, np.floating)):
        s = "%.4g" % v
    elif isinstance(v, np.ndarray):
        s = "picture or table %s" % "x".join(map(str, v.shape)) if v.size > 8 else repr(v)
    elif hasattr(v, "position") and hasattr(v, "bumps"):
        s = "robot at (%.0f, %.0f), heading %.0f" % (v.x, v.y, v.h)
    elif isinstance(v, (type(math), type(_show), type(len), type)) or hasattr(v, "robots"):
        return None
    elif isinstance(v, (list, tuple, dict, set)):
        try:
            s = repr(v)
        except Exception:
            s = type(v).__name__
        if len(s) > 90:
            s = "%s with %d entries" % (type(v).__name__, len(v))
    elif hasattr(v, "x") and hasattr(v, "y"):
        s = "%s at (%.0f, %.0f)" % (getattr(v, "name", None) or type(v).__name__, v.x, v.y)
    else:
        s = repr(v)
    return s if len(s) < 120 else s[:117] + "..."


class _Steps(object):
    """Listens while the program runs. Only the lines of the student's file count."""
    MOST = 6000

    def __init__(self, name):
        self.name, self.rows, self.old, self.full = name, [], {}, False

    def now(self):
        w = jl._LIVE[-1] if jl._LIVE else None
        return round(w.t if hasattr(w, "robots") else w._t, 2) if w is not None else 0.0

    def __call__(self, frame, event, arg):
        if frame.f_code.co_filename != self.name:
            return None
        if event == "line" and not self.full:
            where = "" if frame.f_code.co_name == "<module>" else frame.f_code.co_name
            new = {}
            for k, v in frame.f_locals.items():
                if k.startswith("_"):
                    continue
                s = _show(v)
                key = (where + "." if where else "") + k
                if s is not None and self.old.get(key) != s:
                    self.old[key] = new[key] = s
            self.rows.append([self.now(), frame.f_lineno, new, len(jl._LIVE) - 1])
            self.full = len(self.rows) >= self.MOST
        return self


# ------------------------------------------------------------------ run a program
def _trouble(name):
    """The error in pieces, so that the page can explain it."""
    kind, e, tb = sys.exc_info()
    text = traceback.format_exc().split("\n")
    cut = next((i for i, l in enumerate(text) if name in l), 1)
    line = getattr(e, "lineno", None) if isinstance(e, SyntaxError) else None
    names = []
    for f, n in traceback.walk_tb(tb):
        if f.f_code.co_filename == name:
            line = n
            names = [k for k in list(f.f_globals) + list(f.f_locals) if not k.startswith("_")]
    obj = getattr(e, "obj", None)
    return {"type": kind.__name__, "message": str(e.msg if isinstance(e, SyntaxError) else e), "line": line, "names": names[:80],
            "attributes": [k for k in dir(obj) if not k.startswith("_")][:120] if obj is not None else [],
            "raw": "\n".join(text[:1] + text[cut:])}


def _once(src, name, steps):
    """Run it one time. Returns (error or None, the steps)."""
    jl._LIVE.clear()
    listen = _Steps(name) if steps else None
    try:
        code = compile(src, name, "exec")
        if listen:
            sys.settrace(listen)
        exec(code, {"__name__": "__main__"})
    except SystemExit:
        pass
    except BaseException:
        sys.settrace(None)
        return _trouble(name), listen
    finally:
        sys.settrace(None)
    return None, listen


def _worlds():
    out = []
    for i, b in enumerate(jl._LIVE):
        n = len(out)
        if hasattr(b, "robots"):
            if b.robots or b.things:
                out.append(_big(b))
        elif len(b.trace) >= 3:
            out.append(_small(b))
        if len(out) > n:
            out[-1]["world"] = i            # the steps know their world by this number
    return out


class _Silent(io.StringIO):
    pass


def _run(o):
    """o: source, name, and maybe steps, challenge, forbid, calibration."""
    import jetank_challenges as ch
    src, name = o["source"], o["name"]
    ch.forbid.always = tuple(o.get("forbid") or ())
    ch.forbid(*ch.forbid.always)
    jl.behave_like(o.get("calibration"))
    ch._now, ch.ROOM = None, 1
    before = {f: os.path.getmtime(f) for r, _, fs in os.walk(".") for f in [os.path.join(r, x) for x in fs]}
    error, listen = _once(src, name, o.get("steps"))
    runs, scored = _worlds(), None
    if ch._now is not None:                                    # a challenge: play the other rooms too
        scored = {"id": ch._now["c"]["id"], "rooms": []}
        for room in range(1, ch.ROOMS + 1):
            if room > 1:
                ch._now, ch.ROOM = None, room
                out, sys.stdout = sys.stdout, _Silent()
                try:
                    again, _ = _once(src, name, False)
                finally:
                    sys.stdout = out
                error = error or (again and dict(again, room=room))
            else:
                again = error
            r = ch.result() if ch._now is not None else {"room": room, "ok": False, "why": "The program did not start the challenge."}
            if again:
                r.update(ok=False, extra=False, why="The program stopped with an error (%s)." % again["type"])
            scored["rooms"].append(r)
            if room == 1:
                runs = _worlds()[-1:]
            else:
                runs += _worlds()[-1:]
            runs[-1]["label"] = "room %d" % room
            if room == 1 and error and error["type"] in ("SyntaxError", "IndentationError", "TabError"):
                break
        k = [r["ok"] for r in scored["rooms"]]
        full = len(k) == ch.ROOMS and all(k)
        scored["stars"] = (3 if all(r["extra"] for r in scored["rooms"]) else 2) if full else 1 if k[0] else 0
        ch.ROOM = 1
    files = []
    for r, _, fs in os.walk("."):
        for x in sorted(fs):
            p = os.path.join(r, x)
            if x.endswith((".png", ".csv", ".txt", ".json", ".npz")) and (p not in before or os.path.getmtime(p) != before[p]):
                files.append([p[2:], base64.b64encode(open(p, "rb").read()).decode()])
    first = max(0, len(runs) - 12)
    return {"ok": error is None, "error": error, "runs": runs[first:], "files": files[:30], "challenge": scored,
            "steps": listen.rows if listen else None, "stepsFull": bool(listen and listen.full), "firstRun": first}


def _calibration(o):
    """Is this a calibration file? Returns {"error": "..."} or {}."""
    try:
        jl.behave_like(o)
    except Exception as e:
        return {"error": str(e)}
    finally:
        jl.behave_like()
    return {}


def _call(what, o):
    return json.dumps({"run": _run, "calibration": _calibration}[what](json.loads(o)))
