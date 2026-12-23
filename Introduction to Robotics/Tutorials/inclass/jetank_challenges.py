"""
jetank_challenges.py - challenges with automatic scoring, for the robots of jetank_world.py.

    import jetank_challenges as ch
    world, ada, box = ch.start("stop_in_the_box")
    ...                                            # your program
    print(ch.result())                             # the browser simulator does this for you

Every challenge has three rooms. They look alike, but the numbers are different, so a program that only
remembers numbers solves one room. One star: room 1. Two stars: all rooms. Three stars: all rooms, and the
extra condition of the challenge.

A NEW CHALLENGE is one function with the decorator @challenge(...). See the end of DEVELOPERS.md.

© 2026 SenSym, LLC and Isac Artzi, https://sensym.ai
Developed by SenSym and Isac Artzi. Nothing was taken from proprietary sources.
"""
import math
import sys

import jetank_lab as jl

ROOMS = 3
ROOM = 1                 # the simulator plays your program once in every room
CHALLENGES = []          # filled by @challenge
_now = None              # the challenge that is running


# ------------------------------------------------------------------ which commands may a program use?
_locked = []


def forbid(*names):
    """Lock commands for the student's program, for example forbid("go_to", "path"). forbid() opens all of them.
    The commands stay available inside the library: a robot whose go_to is locked can still pick."""
    while _locked:
        cls, name, old = _locked.pop()
        if old is None:
            delattr(cls, name)
        else:
            setattr(cls, name, old)
    world = jl._world()
    known = set()
    for name in names:
        for cls in (world.WorldRobot, world.World, jl.SimRobot):
            old = getattr(cls, name, None)
            if old is None or name.startswith("_"):
                continue
            known.add(name)
            _locked.append((cls, name, cls.__dict__.get(name)))
            setattr(cls, name, _lock(name, old))
        if name in world._Plan.COMMANDS:
            known.add(name)
    world._Plan.LOCKED = tuple(names)
    return sorted(known)


def _lock(name, old):
    def locked(self, *args, **kw):
        if sys._getframe(1).f_globals.get("__name__") == "__main__":
            raise PermissionError("The command %s() is locked in this exercise. Find another way." % name)
        return old(self, *args, **kw)
    return locked


# ------------------------------------------------------------------ measuring
def travelled(robot):
    """How many cm the robot drove."""
    t = robot.trace
    return sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(t, t[1:]))


def energy(robot):
    """Joules: 2 W for the computer, plus 0.25 W for every cm/s of each track. A teaching model, not measured."""
    t = robot.trace
    return sum((b[0] - a[0]) * (2 + .25 * (abs(b[13]) + abs(b[14]))) for a, b in zip(t, t[1:]))


def measures(world):
    r = world.robots
    return {"time": round(world.t, 1), "distance": round(sum(travelled(q) for q in r), 0), "bumps": sum(q.bumps for q in r),
            "energy": round(sum(energy(q) for q in r), 0)}


# ------------------------------------------------------------------ the machine
def challenge(name, title, level, goal, third, limit, forbidden=(), hints=(), start="", topic=""):
    """third: the extra condition in words. limit: (measure, largest value) for it, one value or one per room."""
    def add(build):
        CHALLENGES.append({"id": name, "title": title, "level": level, "goal": goal, "third": third, "limit": limit, "topic": topic,
                           "forbidden": list(forbidden), "hints": list(hints), "start": start.strip("\n") + "\n", "build": build})
        return build
    return add


def catalog():
    """What the menu of the simulator shows."""
    return [{k: v for k, v in c.items() if k != "build"} for c in CHALLENGES]


def start(name, room=None):
    """Build a room of the challenge. Returns the world, the robots, and the things that you need."""
    global _now
    c = next((q for q in CHALLENGES if q["id"] == name), None)
    if c is None:
        raise ValueError("There is no challenge %r. Choose one of: %s" % (name, ", ".join(q["id"] for q in CHALLENGES)))
    room = int(room or ROOM)
    forbid(*set(c["forbidden"]) | set(getattr(forbid, "always", ())))
    parts, check = c["build"](room)
    _now = {"c": c, "room": room, "world": parts[0], "check": check}
    return parts


def result():
    """Did it work? Returns a dictionary: ok, why, extra (the condition for the third star), and the measures."""
    if _now is None:
        return None
    c, w = _now["c"], _now["world"]
    m = measures(w)
    if all(r._l == 0 and r._r == 0 for r in w.robots):        # the motors are off: let everybody roll to a stop
        w.wait(.6)
    for r in w.robots:
        r._note()
    ok, why = _now["check"]()
    m["bumps"] = measures(w)["bumps"]
    key, most = c["limit"]
    most = most[_now["room"] - 1] if isinstance(most, (list, tuple)) else most
    return dict(m, room=_now["room"], ok=bool(ok), why=why, extra=bool(ok) and m[key] <= most, limit=[key, most])


# --- small helpers for the checks
def _still(robot):
    return abs(robot._vl) + abs(robot._vr) < 1.5


def _visited(robot, zones, in_order=False):
    n, seen = 0, set()
    for p in robot.trace:
        for i, z in enumerate(zones):
            if z.contains(p[1], p[2]) and (not in_order or i == n):
                if i not in seen:
                    seen.add(i)
                    n += 1
    return len(seen)


HEAD = "import jetank_lab as jl\nimport jetank_challenges as ch\n\n"


# ------------------------------------------------------------------ 1
@challenge("stop_in_the_box", "Stop in the box", 1, topic="Topic 2: movement",
           goal="Drive forward and stop with the middle of Ada inside the green box. The box is at another place in every room.",
           third="At most 6, 8 and 11 seconds in the three rooms", limit=("time", (6, 8, 11)), forbidden=("go_to", "path"),
           hints=("ada.distance_to(box) tells you how far away the box is right now.",
                  "Use a while loop: drive as long as the distance is large, then stop.",
                  "A fast robot needs a moment to stop. Slow down for the last centimeters."),
           start=HEAD + '''world, ada, box = ch.start("stop_in_the_box")

# This works in room 1 only. Make it work everywhere.
ada.forward(0.5)
ada.wait(5.5)
ada.stop()

print("Distance to the middle of the box: %.0f cm" % ada.distance_to(box))
''')
def _box(room):
    w = jl.World(size=(300, 120), seed=room)
    ada = w.robot("Ada", 30, 60)
    box = w.zone((125, 175, 245)[room - 1], 60, 34, 60, name="box")

    def check():
        if not box.contains(ada):
            return False, "Ada stopped %.0f cm away from the middle of the box." % ada.distance_to(box)
        if not _still(ada):
            return False, "Ada is in the box, but she is still moving. Did you call ada.stop()?"
        return True, "Ada stands in the box."
    return (w, ada, box), check


# ------------------------------------------------------------------ 2
@challenge("four_corners", "Four corners", 1, topic="Topic 2: movement",
           goal="Visit all four yellow fields, in any order. The corners have other places in every room.",
           third="At most 35 seconds in every room", limit=("time", 35), forbidden=("go_to", "path"),
           hints=("Write a function drive_to(field) and call it four times.",
                  "The direction to a field: math.degrees(math.atan2(field.y - ada.y, field.x - ada.x)). Compare it with ada.heading.",
                  "jl.wrap(angle) brings every angle between -180 and 180. Without it, Ada sometimes turns the long way round.",
                  "Do not turn first and drive then. Drive all the time, and steer with a small difference between the two tracks."),
           start=HEAD + '''import math

world, ada, fields = ch.start("four_corners")        # fields is a list of four


def direction(field):
    """How many degrees must Ada turn to look at the field? Left is positive."""
    return jl.wrap(math.degrees(math.atan2(field.y - ada.y, field.x - ada.x)) - ada.heading)


for field in fields:
    print("%s: %.0f cm away, turn %.0f degrees" % (field.name, ada.distance_to(field), direction(field)))
    # Your code: drive until ada.distance_to(field) is small
ada.stop()
''')
def _corners(room):
    d = (0, 18, 34)[room - 1]
    w = jl.World(size=(260, 200), seed=room)
    ada = w.robot("Ada", 130, 100, (0, 90, 200)[room - 1])
    f = [w.zone(x, y, 30, 30, color="yellow", name=n) for x, y, n in
         ((35 + d, 35, "A"), (225, 35 + d / 2, "B"), (225 - d, 165, "C"), (35, 165 - d, "D"))]

    def check():
        n = _visited(ada, f)
        return n == 4, "Ada visited %d of 4 fields." % n
    return (w, ada, f), check


# ------------------------------------------------------------------ 3
@challenge("find_the_ball", "Find the red ball", 2, topic="Topic 3: sensors",
           goal="Somewhere in the room is a red ball. Find it with the camera, and stop in front of it: less than 35 cm from its middle, "
                "looking at it, without touching it. The blue cube is not a ball.",
           third="At most 15 seconds in every room", limit=("time", 15),
           forbidden=("go_to", "path", "see", "depth", "distance_to", "pick", "free_spot", "follow"),
           hints=("jl.biggest_blob(jl.color_mask(picture, \"red\")) finds the red spot, or returns None.",
                  "Turn slowly until the blob is in the middle of the picture. The middle is at cx = 112.",
                  "The ball is 7 cm wide. jl.distance_from_width(7, blob[\"width\"]) is its distance from the camera.",
                  "The camera sits 10 cm in front of the middle of Ada."),
           start=HEAD + '''world, ada = ch.start("find_the_ball")


def red_blob():
    """The red spot in the picture: a dictionary with cx, width ... or None."""
    return jl.biggest_blob(jl.color_mask(ada.frame(), "red"))


print("I see:", red_blob())
# Your code: turn until you see the ball, drive toward it, and stop in time
''')
def _ball(room):
    x, y, h = ((190, 140, 0), (45, 145, 20), (150, 30, 150))[room - 1]
    w = jl.World(size=(240, 180), seed=room)
    ada = w.robot("Ada", 110, 85, h)
    ball = w.ball(x, y, diameter=7, color="red")
    w.cube((60, 200, 60)[room - 1], (40, 60, 120)[room - 1], size=7, color="blue")

    def check():
        d = math.hypot(ball.x - ada.x, ball.y - ada.y)
        a = abs(jl.wrap(math.degrees(math.atan2(ball.y - ada.y, ball.x - ada.x)) - ada.h))
        if math.hypot(ball.x - x, ball.y - y) > 1:
            return False, "Ada touched the ball, and it rolled away."
        if d >= 35:
            return False, "Ada is still %.0f cm away from the ball." % d
        if a > 15:
            return False, "Ada is near the ball, but she looks %.0f degrees past it." % a
        return True, "Ada looks at the ball from %.0f cm." % d
    return (w, ada), check


# ------------------------------------------------------------------ 4
@challenge("slalom", "Slalom", 2, topic="Topic 2: movement",
           goal="Drive through all the gates from left to right, in the right order, and stop in the green field. "
                "Do not move a single cone.",
           third="At most 30 seconds in every room", limit=("time", 30), forbidden=("go_to", "path"),
           hints=("Every gate is a field with x and y. Drive to the middle of one after the other.",
                  "Your function from \"Four corners\" works here too.",
                  "Too fast in a curve means wide in a curve. Try a smaller speed when the direction is wrong."),
           start=HEAD + '''import math

world, ada, gates, goal = ch.start("slalom")         # gates is a list, from left to right

print("There are", len(gates), "gates")
# Your code
''')
def _slalom(room):
    w = jl.World(size=(340, 160), seed=room)
    ada = w.robot("Ada", 25, 80)
    s, gates, cones = (1, -1, 1)[room - 1], [], []
    n = (3, 4, 4)[room - 1]
    for k in range(n):
        x, y = 80 + k * (200.0 / (n - 1) if n > 3 else 85) * (1 if n == 3 else 1), 80 + s * (26 if k % 2 == 0 else -26)
        gates.append(w.zone(x, y, 14, 34, color="yellow", name="gate %d" % (k + 1)))
        cones += [w.cone(x, y - 24, 12), w.cone(x, y + 24, 12)]
    goal = w.zone(318, 80, 30, 40, name="goal")
    place = [(c.x, c.y) for c in cones]

    def check():
        moved = sum(math.hypot(c.x - p[0], c.y - p[1]) > 1 for c, p in zip(cones, place))
        k = _visited(ada, gates, True)
        if moved:
            return False, "%d cones moved." % moved
        if k < n:
            return False, "Ada drove through %d of %d gates in the right order." % (k, n)
        return goal.contains(ada), "All gates, and Ada %s." % ("reached the goal" if goal.contains(ada) else "is not in the green field yet")
    return (w, ada, gates, goal), check


# ------------------------------------------------------------------ 5
@challenge("out_of_the_maze", "Out of the maze, without a map", 3, topic="Topic 4: decisions",
           goal="Find the way to the green field. Ada has no map: go_to() is locked. She can turn her camera and measure distances with "
                "ada.depth(). Every room is another maze.",
           third="Not more than 2 bumps in every room", limit=("bumps", 2), forbidden=("go_to", "path", "see", "free_spot", "follow"),
           hints=("Put one hand on the wall and never take it off: this rule leads out of every maze of this kind.",
                  "One corridor is 40 cm wide, so think in steps of 40 cm: look, decide, turn, drive one step.",
                  "Right-hand rule: right if it is free, else straight on, else left, else turn around.",
                  "After every step, correct your heading to 0, 90, 180 or 270 degrees. Small errors grow."),
           start=HEAD + '''world, ada, goal = ch.start("out_of_the_maze")


def free(pan):
    """cm to the next wall. pan: 0 is straight ahead, 90 is left, -90 is right."""
    ada.look(tilt=0, pan=pan)
    return ada.depth()[112, 112]


print("ahead %.0f   left %.0f   right %.0f" % (free(0), free(90), free(-90)))
# Your code: repeat until goal.contains(ada)
''')
def _maze(room):
    rows, cols, seed = ((3, 4, 3), (4, 4, 8), (4, 5, 21))[room - 1]
    w = jl.World(size=(cols * 40 + 20, rows * 40 + 20), seed=room, limit=1500)
    w.maze(jl.random_maze(rows, cols, seed), 10, 10, 40)
    goal = w.zone(10 + cols * 40 - 20, 10 + rows * 40 - 20, 26, 26, name="exit")
    ada = w.robot("Ada", 30, 30)

    def check():
        return goal.contains(ada), "Ada found the way out." if goal.contains(ada) else "Ada is still in the maze, %.0f cm from the exit." % ada.distance_to(goal)
    return (w, ada, goal), check


# ------------------------------------------------------------------ 6
@challenge("sort_the_cubes", "Sort the cubes", 2, topic="Topic 5: color",
           goal="Bring every red cube into the red field and every blue cube into the blue field. The number of cubes changes.",
           third="At most 60, 85 and 110 seconds in the three rooms", limit=("time", (60, 85, 110)), forbidden=(),
           hints=("Every cube knows its color: cube.color is \"red\" or \"blue\".",
                  "world.free_spot(inside=field, away_from=stored, distance=12, robot=ada) finds an empty place in a field.",
                  "The nearest cube first saves time: min(cubes, key=ada.distance_to)."),
           start=HEAD + '''world, ada, cubes, fields = ch.start("sort_the_cubes")     # fields["red"] and fields["blue"]

for cube in cubes:
    print(cube.name, cube.color, "at", (cube.x, cube.y))

ada.pick(cubes[0])
ada.place(fields["red"])            # is this always the right field?
''')
def _sort(room):
    w = jl.World(size=(260, 180), seed=room, theme="warehouse")
    ada = w.robot("Ada", 40, 90)
    fields = {"red": w.zone(225, 140, 56, 56, color="red", name="red"), "blue": w.zone(225, 40, 56, 56, color="blue", name="blue")}
    places = (((100, 40, "red"), (110, 135, "blue")), ((95, 140, "blue"), (120, 90, "red"), (90, 40, "blue")),
              ((80, 140, "blue"), (130, 145, "red"), (125, 40, "blue"), (90, 45, "red")))[room - 1]
    cubes = [w.cube(x, y, color=c) for x, y, c in places]

    def check():
        n = sum(fields[c.color].contains(c) and c.holder is None for c in cubes)
        return n == len(cubes), "%d of %d cubes are in the right field." % (n, len(cubes))
    return (w, ada, cubes, fields), check


# ------------------------------------------------------------------ 7
@challenge("team_work", "Team work", 3, topic="Topic 8: the complete robot",
           goal="Ada and Bob bring all parcels to the green dock.",
           third="At most 55 seconds in every room. One robot after the other is too slow", limit=("time", 55), forbidden=(),
           hints=("ada.plan.pick(p) does nothing now, it only describes the work. world.together(...) does it.",
                  "A list of plans is done step by step: [ada.plan.pick(p), ada.plan.place(200, 50)].",
                  "Give every parcel its own place in the dock, and give each robot the parcels on its own side."),
           start=HEAD + '''world, ada, bob, parcels, dock = ch.start("team_work")

for parcel in parcels:                      # this works, but Bob is bored
    ada.pick(parcel)
    ada.place(dock)
''')
def _team(room):
    w = jl.World(size=(300, 200), seed=room, theme="warehouse")
    ada, bob = w.robot("Ada", 30, 50), w.robot("Bob", 30, 150)
    w.box(150, 100, 60, 26, 20)
    dock = w.zone(255, 100, 60, 130, name="dock")
    d = (0, 12, -10)[room - 1]
    parcels = [w.cube(95 + d, 35, color="red"), w.cube(100 - d, 165, color="yellow"), w.cube(160 + d, 40, color="blue"), w.can(165 - d, 160, color="purple")]

    def check():
        n = sum(dock.contains(p) and p.holder is None for p in parcels)
        return n == len(parcels), "%d of %d parcels are in the dock." % (n, len(parcels))
    return (w, ada, bob, parcels, dock), check


# ------------------------------------------------------------------ 8
@challenge("low_battery", "Low battery", 3, topic="Topic 7: optimizing",
           goal="Visit all flags. The order is yours, and it decides how much energy Ada needs.",
           third="At most 480 joules in every room", limit=("energy", 480), forbidden=(),
           hints=("Always the nearest flag next is a good start. Is it always the best?",
                  "world.path(ada, x, y) returns the points of the way without driving it.",
                  "Five flags have only 120 different orders. A computer can try them all: itertools.permutations(flags)."),
           start=HEAD + '''world, ada, flags = ch.start("low_battery")

for flag in flags:                          # is this a good order?
    ada.go_to(flag)
print("Energy used: %.0f joules" % ch.energy(ada))
''')
def _battery(room):
    w = jl.World(size=(320, 220), seed=room, theme="garden")
    ada = w.robot("Ada", 160, 110)
    w.tree(110, 110)
    w.tree(215, 95)
    p = (((290, 30), (30, 190), (280, 190), (40, 40), (160, 190)), ((30, 30), (290, 190), (90, 190), (290, 40), (160, 30)),
         ((30, 110), (290, 110), (80, 190), (240, 30), (250, 195), (70, 25)))[room - 1]
    flags = [w.zone(x, y, 20, 20, color="orange", name="flag %d" % (i + 1)) for i, (x, y) in enumerate(p)]

    def check():
        n = _visited(ada, flags)
        return n == len(flags), "Ada visited %d of %d flags." % (n, len(flags))
    return (w, ada, flags), check
