"""
Topic 4 - Week 8 Tuesday
Follow the shoe: the farther away, the harder you push

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w08_tue_follow_the_shoe.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

SHOE_CM, KEEP = 14.0, 30.0                       # width of the shoe, and the distance that we want to keep
KP = 0.25                                        # how hard we steer


def bearing(cx, width=224):
    """-1 when the object is at the left edge of the picture, 0 in the middle, +1 at the right edge."""
    # TODO 1: (cx - half the width) / half the width
    return None      # <- your code here


def cruise(distance):
    """Speed. Far away: faster. At KEEP: zero. Too close: slowly backward."""
    # TODO 2: 0.012 * (distance - KEEP), kept between -0.25 and 0.35 with jl.clamp(value, low, high)
    return None      # <- your code here


def tracks(speed, error, kp):
    """Object on the right (error > 0): the left track must run faster. Return (left, right)."""
    # TODO 3: left = speed + kp * error,   right = speed - kp * error
    return None      # <- your code here


def follow(bot, kp, seconds=14):
    """Return the list of measured distances."""
    seen = []
    while bot.now() < seconds:
        blob = jl.biggest_blob(jl.foreground(bot.frame()), 100)
        if blob is None:
            bot.stop(); bot.wait(0.1)
            continue
        d = jl.distance_from_width(SHOE_CM, blob["width"], bot.cal["focal"])
        bot.log("tick", error=bearing(blob["cx"]), distance=d)
        # TODO 4: left, right = tracks(...) with cruise(d), bearing(blob["cx"]) and kp. Then bot.motors(left, right), and append d to seen
        pass      # <- your code here
        bot.wait(0.1)
    bot.stop()
    return seen


step(1, "Bearing", lambda: [bearing(0), bearing(112), bearing(168)], lambda r: np.allclose(r, [-1, 0, .5]), "(cx - 112) / 112")
step(2, "Speed", lambda: [cruise(30), cruise(100), cruise(5)], lambda r: np.allclose(r, [0, .35, -.25]), "jl.clamp(0.012 * (distance - KEEP), -0.25, 0.35)")
step(3, "Two tracks", lambda: tracks(.3, .5, .2), lambda r: np.allclose(r, (.4, .2)), "return speed + kp * error, speed - kp * error")
START = {"world": "follow", "start": (40.0, 90.0, -22.0)}          # the shoe is on the left side of the first picture
bot = jl.connect("sim", **START)
seen = step(4, "Follow", lambda: follow(bot, KP), lambda s: len(s) > 20 and s[-1] < 75, "Four short lines. The robot must stay closer than 75 cm.")
bot.close()
print("\n  KP = %.2f:  first distance %.0f cm, last distance %.0f cm (we wanted %.0f)" % (KP, seen[0], seen[-1], KEEP))

if jl.on_robot():                                # now for real: a dark shoe on a light floor
    with jl.connect() as real:
        follow(real, KP)
else:
    fig, ax = plt.subplots(figsize=(8, 4))
    for kp, color in ((0.05, "#c9a227"), (KP, "#1f4e5f"), (1.9, "#c2571a")):
        b = jl.connect("sim", **START); follow(b, kp, 7)
        ax.plot([r["t"] for r in b.rows], [r["error"] for r in b.rows], ".-", lw=2, color=color, label="KP = %.2f" % kp)
    ax.axhline(0, color="#999", lw=1); ax.set(xlabel="time (s)", ylabel="error (-1 left ... +1 right)", title="Too lazy, just right, too nervous", ylim=(-1.05, 1.05)); ax.legend()
    fig.tight_layout(); fig.savefig("w08_three_robots.png", dpi=120); print("  Chart saved as w08_three_robots.png")
