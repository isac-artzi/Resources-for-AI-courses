"""
Topic 3 - Week 6 Tuesday
Noisy numbers: do not believe one measurement

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w06_tue_noisy_numbers.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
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

rng = np.random.RandomState(4)
truth = np.where(np.arange(120) < 80, 40.0, 14.0)                 # an object arrives at reading 80
readings = truth + rng.normal(0, 1.2, 120)
ghosts = [12, 25, 41, 42, 66]
readings[ghosts] = [9, 6, 11, 8, 5]                               # reflections: numbers that are simply wrong
LIMIT = 15.24                                                     # 6 inches


def moving_average(values, n=5):
    """For every reading: the mean of the last n readings (fewer at the beginning)."""
    # TODO 1: a list. For position i use values[max(0, i - n + 1) : i + 1]
    return None      # <- your code here


def moving_median(values, n=5):
    # TODO 2: the same, with np.median
    return None      # <- your code here


def false_alarms(values):
    """How many of the first 80 values are below LIMIT? Nothing was there, so each one is a mistake."""
    # TODO 3
    return None      # <- your code here


def first_real_alarm(values, in_a_row=3):
    """Position at which in_a_row readings in sequence are below LIMIT. None if it never happens."""
    count = 0
    for i, v in enumerate(values):
        # TODO 4: count up when v is below LIMIT, otherwise back to 0. Return i when count reaches in_a_row
        pass      # <- your code here
    return None


step(1, "Moving average", lambda: moving_average([2, 4, 6, 8], 2), lambda r: np.allclose(r, [2, 3, 5, 7]), "np.mean(values[max(0, i - n + 1):i + 1]) for every i")
step(2, "Moving median", lambda: moving_median([5, 5, 99, 5, 5], 3), lambda r: np.allclose(r, [5, 5, 5, 5, 5]), "Only one word changes.")
step(3, "False alarms", lambda: false_alarms([10] * 3 + [50] * 100), lambda n: n == 3, "Look only at values[:80].")
step(4, "Three in a row", lambda: first_real_alarm([9, 50, 9, 9, 50, 9, 9, 9]), lambda i: i == 7, "Set count back to 0 when v is not below LIMIT.")

print("\n  %-18s %-13s %s" % ("method", "false alarms", "sees the object after"))
rows = [("raw", readings), ("moving average", moving_average(readings)), ("moving median", moving_median(readings))]
for name, v in rows:
    print("  %-18s %-13d %d readings" % (name, false_alarms(v), next(i for i in range(80, 120) if v[i] < LIMIT) - 79))
print("  %-18s %-13d %d readings" % ("three in a row", int(first_real_alarm(readings) < 80), first_real_alarm(readings) - 79))
fig, ax = plt.subplots(figsize=(8, 4.2))
for (name, v), c, w in zip(rows, ("#c9bfae", "#c2571a", "#1f4e5f"), (1.5, 2, 2.8)):
    ax.plot(v, color=c, lw=w, label=name)
ax.axhline(LIMIT, color="#2e7d4f", ls="--"); ax.text(1, LIMIT + .7, "6 inches", color="#2e7d4f")
ax.set(xlabel="reading", ylabel="distance (cm)", title="Ghosts at 12, 25, 41, 42 and 66. The real object comes at 80"); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig("w06_filters.png", dpi=120); print("  Chart saved as w06_filters.png")
