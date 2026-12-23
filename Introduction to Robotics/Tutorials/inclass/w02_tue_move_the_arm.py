"""
Topic 1 - Week 2 Tuesday
Move the arm, and find out where it cannot go

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w02_tue_move_the_arm.py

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
A, B = jl.LINK_A, jl.LINK_B        # the two links: 90 mm and 160 mm


def can_reach(x, y):
    """The point must lie between |A - B| and A + B, measured from the shoulder."""
    # TODO 1: r = the distance from (0, 0) to (x, y). Return True if it lies inside the ring
    return None      # <- your code here


def small_steps(start, end, n):
    """n + 1 heights from start to end, evenly spaced: small_steps(0, 100, 4) = [0, 25, 50, 75, 100]"""
    # TODO 2: return the list
    return None      # <- your code here


def up_and_down(times):
    """Up in 5 small steps, down in 5 small steps, always at x = 100. Return the list of heights you visited."""
    visited = []
    for _ in range(times):
        for y in small_steps(0, 100, 5) + small_steps(100, 0, 5):
            # TODO 3: if the arm can reach (100, y): call bot.arm_to(100, y, 0.2) and append y to visited
            pass      # <- your code here
    return visited


def grab():
    # TODO 4: open the gripper (1), arm down, close the gripper (0.3), arm up. Return True
    return None      # <- your code here


step(1, "Reach test", lambda: [can_reach(*p) for p in ((100, 0), (250, 100), (30, 20))], lambda r: r == [True, False, False], "math.hypot(x, y) is the distance.")
step(2, "Small steps", lambda: small_steps(0, 100, 4), lambda r: np.allclose(r, [0, 25, 50, 75, 100]), "Step number k is start + (end - start) * k / n")
heights = step(3, "Up and down", lambda: up_and_down(2), lambda r: len(r) == 24 and max(r) == 100, "Indent your lines under the inner for loop.")
step(4, "Grab", grab, lambda r: r and bot.arm_xy == (100.0, 100.0), "bot.gripper(1) ... bot.arm_down() ... bot.gripper(0.3) ... bot.arm_up()")
bot.close()

xs, ys = np.meshgrid(np.linspace(-20, 270, 146), np.linspace(-200, 270, 236))
ok = np.vectorize(can_reach)(xs, ys)
fig, ax = plt.subplots(figsize=(6.6, 5.8))
ax.contourf(xs, ys, ok, levels=[.5, 1.5], colors=["#cfe0dc"])
ax.add_patch(plt.Rectangle((jl.ARM_X[0], jl.ARM_Y[0]), jl.ARM_X[1] - jl.ARM_X[0], jl.ARM_Y[1] - jl.ARM_Y[0], fill=False, ec="#c2571a", lw=2.5, label="limits of our library"))
for y in (0, 100):
    s, e = [math.radians(v) for v in jl.arm_angles(100, y)]
    ax.plot([0, A * math.cos(s), 100], [0, A * math.sin(s), y], "-o", lw=5, color="#1f4e5f")
ax.set(xlabel="x, forward (mm)", ylabel="y, up (mm)", title="Green: what two links can reach", aspect="equal")
ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig("w02_reach.png", dpi=120)
print("\n  Picture saved as w02_reach.png")
