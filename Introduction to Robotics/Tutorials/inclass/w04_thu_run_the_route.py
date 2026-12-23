"""
Topic 2 - Week 4 Thursday
Run the route, then measure the miss

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w04_thu_run_the_route.py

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


def feet(n):
    """How many cm are n feet? One foot is 30.48 cm."""
    # TODO 1
    return None      # <- your code here


def route():
    """1 foot forward, left 90, 1 foot forward, right 90, then wave."""
    # TODO 2: a list of pairs. The first one is ("drive", feet(1)). Right turns are negative. The last one is ("wave", 1)
    return None      # <- your code here


def run(bot, plan):
    """Run every step of the plan. Return the number of steps that were done."""
    done = 0
    for what, amount in plan:
        # TODO 3: call bot.drive(amount), bot.turn(amount) or bot.wave(amount), and count the step
        pass      # <- your code here
    bot.stop()
    return done


def bias_and_spread(ends, target):
    """ends is a list of (x, y). bias: distance from their mean to the target. spread: mean distance from their own mean."""
    ends = np.array(ends, dtype=float)
    # TODO 4: center = ends.mean(axis=0)      np.linalg.norm gives distances. Return (bias, spread)
    return None      # <- your code here


step(1, "Feet", lambda: feet(2), lambda v: abs(v - 60.96) < .01, "n * 30.48")
step(2, "The route", route, lambda r: [a for a, _ in r] == ["drive", "turn", "drive", "turn", "wave"] and r[1][1] == 90 and r[3][1] == -90, "Five pairs: drive, turn, drive, turn, wave")
bot = jl.connect()
step(3, "Run it", lambda: run(bot, route()), lambda n: n == 5 and bot.now() > 5, "if what == 'drive': bot.drive(amount) ...")
bot.save_log("w04_route.csv"); bot.close()
step(4, "Bias and spread", lambda: bias_and_spread([(9, 0), (11, 0)], (10, 5)), lambda r: np.allclose(r, (5, 1)), "np.linalg.norm(center - target)")

if bot.mode == "sim":
    target, ends = (40 + feet(1), 90 + feet(1)), []
    for seed in range(10):                         # ten robots that differ only by luck
        b = jl.connect(seed=100 + seed); run(b, route()); ends.append(b.truth()[:2])
    bias, spread = bias_and_spread(ends, target)
    print("\n  Ten runs:  bias %.1f cm   spread %.1f cm" % (bias, spread))
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(*zip(*ends), color="#c2571a", s=60, label="ten end points")
    ax.scatter(*np.mean(ends, axis=0), color="#1f4e5f", marker="x", s=120, lw=3, label="their center")
    ax.scatter(*target, color="#2e7d4f", marker="*", s=260, label="target")
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title="Bias %.1f cm, spread %.1f cm" % (bias, spread), aspect="equal"); ax.margins(.3); ax.legend()
    fig.tight_layout(); fig.savefig("w04_ten_runs.png", dpi=120); print("  Chart saved as w04_ten_runs.png")
