"""
Topic 2 - Week 4 Tuesday
Where am I? Follow the robot with pencil and paper

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w04_tue_where_am_i.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import math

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

bot = jl.connect()


def after_drive(pose, cm):
    """pose is (x, y, heading). Drive cm in the direction of the heading."""
    x, y, h = pose
    # TODO 1: x grows with cos, y grows with sin. math.cos wants radians: math.radians(h)
    return None      # <- your code here


def after_turn(pose, degrees):
    x, y, h = pose
    # TODO 2: only the heading changes. Use jl.wrap(...) to keep it between -180 and 180
    return None      # <- your code here


def follow(pose, plan):
    """plan is [("drive", 50), ("turn", 90), ...]. Return the list of ALL poses, the first one included."""
    poses = [pose]
    for what, amount in plan:
        # TODO 3: compute the next pose from poses[-1] with one of your two functions, and append it
        pass      # <- your code here
    return poses


def miss(a, b):
    # TODO 4: the distance in cm between the points of two poses (math.hypot)
    return None      # <- your code here


near = lambda a, b: np.allclose(a, b, atol=1e-6)
step(1, "Drive", lambda: after_drive((0, 0, 90), 10), lambda p: near(p, (0, 10, 90)), "x + cm * math.cos(math.radians(h)), and y with sin")
step(2, "Turn", lambda: after_turn((1, 2, 170), 20), lambda p: near(p, (1, 2, -170)), "jl.wrap(h + degrees)")
step(3, "Follow a plan", lambda: follow((0, 0, 0), [("drive", 10), ("turn", 90), ("drive", 5)]), lambda r: len(r) == 4 and near(r[-1], (10, 5, 90)), "poses.append(...) inside the loop")
step(4, "The miss", lambda: miss((0, 0, 0), (3, 4, 90)), lambda d: abs(d - 5) < 1e-9, "math.hypot(a[0] - b[0], a[1] - b[1])")

START = (40.0, 60.0, 0.0)
PLAN = [("drive", 70), ("turn", 90), ("drive", 50), ("turn", -90), ("drive", 60), ("turn", -90), ("drive", 40)]
belief = follow(START, PLAN)
print("\n  The robot believes that it ends at x = %.0f, y = %.0f" % belief[-1][:2])
if bot.mode == "sim":
    bot.x, bot.y, bot.h = START
    truth = [START]
for what, amount in PLAN:
    bot.drive(amount) if what == "drive" else bot.turn(amount)
    if bot.mode == "sim":
        truth.append(bot.truth())
bot.close()
if bot.mode == "sim":
    for k, (a, b) in enumerate(zip(belief, truth)):
        print("  after move %d: miss %4.1f cm" % (k, miss(a, b)))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot([p[0] for p in belief], [p[1] for p in belief], "o--", color="#1f4e5f", lw=2, label="what the robot believes")
    ax.plot([p["x"] for p in bot.trace if p["t"] > .05], [p["y"] for p in bot.trace if p["t"] > .05], color="#c2571a", lw=2.5, label="what really happened")
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title="Belief and truth drift apart", aspect="equal"); ax.legend()
    fig.tight_layout(); fig.savefig("w04_belief_and_truth.png", dpi=120); print("  Map saved as w04_belief_and_truth.png")
