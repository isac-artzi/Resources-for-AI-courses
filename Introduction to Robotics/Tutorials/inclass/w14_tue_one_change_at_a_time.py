"""
Topic 7 - Week 14 Tuesday
One change at a time: better, or just lucky?

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w14_tue_one_change_at_a_time.py

Simulator or robot? This file works with pictures and numbers, so no real robot moves.
It runs in the same way in the browser, on your laptop and on the robot.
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

TARGET = 60.0                                                # drive 60 cm


def success(end_cm, tolerance=1.0):
    """True if the robot stopped not more than tolerance cm away from TARGET."""
    # TODO 1
    return None      # <- your code here


def one_try(version, seed):
    """Drive with the settings of a version, and return the distance in cm. The floor is slippery today."""
    bot = jl.connect("sim", seed=seed, noise=2.0)            # "robot" in place of "sim" uses the real one, and asks you to measure
    bot.cal.update({"cm_per_s": 12.45, "left_trim": 1.0})
    bot.cal.update(version)
    bot.mark(); bot.drive(TARGET)
    return bot.measured_distance()


def success_rate(version, tries):
    # TODO 2: call one_try(version, seed) for seed = 0, 1, ... tries - 1. Return the share of successes
    return None      # <- your code here


def interval(rate, n, z=1.96):
    """The Wilson interval: where the true rate probably is (95%). Return (low, high)."""
    # TODO 3: middle = (rate + z*z / (2*n)) / (1 + z*z / n)
    #         half   = z * math.sqrt(rate * (1 - rate) / n + z*z / (4*n*n)) / (1 + z*z / n)      low = middle - half, but never below 0
    return None      # <- your code here


def clearly_better(a, b):
    """a and b are intervals. True only if a lies completely above b."""
    # TODO 4
    return None      # <- your code here


step(1, "Success", lambda: [success(60.6), success(57)], lambda r: r == [True, False], "abs(end_cm - TARGET) <= tolerance")
step(2, "Rate", lambda: success_rate({"left_trim": 1.06}, 5), lambda r: 0 <= r <= 1, "sum(success(...) for s in range(tries)) / tries")
step(3, "Interval", lambda: interval(1.0, 5), lambda r: np.allclose(r, (.5655, 1.0), atol=.001), "5 of 5 gives 57% to 100%")
step(4, "Clearly better", lambda: [clearly_better((.7, .9), (.2, .5)), clearly_better((.4, .9), (.2, .5))], lambda r: r == [True, False], "Compare the low end of a with the high end of b.")

versions = {"A: no trim": {"left_trim": 1.0}, "B: trim 1.10": {"left_trim": 1.10}, "C: trim, new speed": {"left_trim": 1.10, "cm_per_s": 13.05}}
print()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, n in zip(axes, (5, 40)):
    found = {}
    for k, (name, v) in enumerate(versions.items()):
        r = success_rate(v, n); found[name] = interval(r, n)
        print("  %2d tries   %-20s %3.0f%%   between %3.0f%% and %3.0f%%" % (n, name, 100 * r, 100 * found[name][0], 100 * found[name][1]))
        ax.plot([k, k], [100 * v for v in found[name]], color="#1f4e5f", lw=7, solid_capstyle="round", alpha=.45); ax.plot(k, 100 * r, "o", color="#c2571a", ms=11)
    order = list(found); print("             C clearly better than A? %s\n" % clearly_better(found[order[2]], found[order[0]]))
    ax.set(title="%d tries" % n, xticks=range(3), xticklabels=[k[0] for k in versions], ylim=(-4, 104)); ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("success (%)"); fig.tight_layout(); fig.savefig("w14_versions.png", dpi=120); print("  Chart saved as w14_versions.png")
