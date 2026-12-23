"""
Topic 4 - Week 8 Thursday
Who is in charge? Wall, chair and shoe at the same time

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w08_thu_who_is_in_charge.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

CHAIR_CM, SHOE_CM = 12.0, 14.0
# train on pictures of the two objects (you know this from last week)
names = ["chair"] * 15 + ["shoe"] * 15
model = jl.Softmax().fit([jl.crop16(jl.picture(n, k)) for k, n in enumerate(names)], names)


def sense(bot):
    """Everything the behaviors need: distance to the wall, name of the object, its distance, its position."""
    frame = bot.frame()
    blob, crop = jl.biggest_blob(jl.foreground(frame), 100), jl.crop16(frame)
    s = {"wall": jl.wall_distance(frame, bot.cal["focal"]) or 999, "name": None, "distance": 999, "error": 0}
    if blob and crop is not None:
        s["name"] = model.predict(crop)[0]
        s["distance"] = jl.distance_from_width(CHAIR_CM if s["name"] == "chair" else SHOE_CM, blob["width"], bot.cal["focal"])
        s["error"] = (blob["cx"] - 112) / 112
    return s


# A behavior returns (left, right) if it wants the tracks, or None if it does not care.
def wall_stop(s):
    # TODO 1: the wall is closer than 25 cm: return (0, 0). Otherwise return None
    return "?"       # <- your code here


def back_off(s):
    # TODO 2: the object is a "chair" AND closer than 15 cm: return (-0.3, -0.3). Otherwise None
    return "?"       # <- your code here


def follow(s):
    if s["name"] != "shoe":
        return None
    speed = jl.clamp(0.012 * (s["distance"] - 30), -0.25, 0.35)
    return speed + 0.25 * s["error"], speed - 0.25 * s["error"]


def drive_on(s):
    return 0.3, 0.3


def referee(behaviors, s):
    """behaviors is a list, the most important one first. Return (name, command) of the first one that wants the tracks."""
    # TODO 3: loop over the list, call each behavior with s, and return at the first answer that is not None
    return None      # <- your code here


def mission(world, behaviors, seconds=12, **options):
    bot, winners = jl.connect(world=world, **options), []
    while bot.now() < seconds:
        s = sense(bot)
        name, (left, right) = referee(behaviors, s)
        bot.motors(left, right)
        bot.log("tick", winner=name, seen=s["name"], object_cm=round(s["distance"], 1), wall_cm=round(s["wall"], 1))
        winners.append(name)
        bot.wait(0.1)
    bot.stop()
    return bot, winners


# TODO 4: put the four behaviors into this list, the most important one first
ORDER = []      # <- your code here

far = {"wall": 90, "name": "shoe", "distance": 40, "error": 0}
step(1, "Wall", lambda: [wall_stop(dict(far, wall=10)), wall_stop(far)], lambda r: r == [(0, 0), None], 's["wall"] < 25')
step(2, "Chair", lambda: [back_off(dict(far, name="chair", distance=9)), back_off(dict(far, distance=9))], lambda r: r == [(-0.3, -0.3), None], "Two conditions with and")
step(3, "Referee", lambda: referee([wall_stop, back_off, drive_on], dict(far, wall=10)), lambda r: r == ("wall_stop", (0, 0)), "if command is not None: return b.__name__, command")
step(4, "Order", lambda: [b.__name__ for b in ORDER], lambda r: r == ["wall_stop", "back_off", "follow", "drive_on"], "Danger first. drive_on always answers, so it must be the last one.")

print()
for world, options in (("wall", {"start": (150, 90, 0)}), ("chair", {"start": (75, 90, 0)}), ("follow", {})):
    bot, winners = mission(world, ORDER, **options)
    print("  %-7s who won: %s   bumps: %s" % (world, ", ".join("%s %d" % (n, winners.count(n)) for n in dict.fromkeys(winners)), getattr(bot, "bumps", "?")))
    if world == "chair":
        bot.save_log("w08_who_won.csv")
    bot.close()
print("  The log of the chair world is in w08_who_won.csv")
