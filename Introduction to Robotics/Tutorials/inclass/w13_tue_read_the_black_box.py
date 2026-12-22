"""
Topic 7 - Week 13 Tuesday
Read the black box

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w13_tue_read_the_black_box.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import csv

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

def broken_robot(path="w13_log.csv"):
    """A robot drives toward a chair and should stop at 20 cm. Somebody hid three faults in it."""
    r, d, t = np.random.RandomState(6), 120.0, 0.0
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "distance", "speed", "action"])
        for k in range(140):
            t += .1 if k not in (47, 48) else .9
            seen = d + r.normal(0, .5)
            if k in (20, 81):
                seen = 999.0
            go = seen > 20 if not 95 <= k < 101 else True
            speed = .35 if go else 0.0
            w.writerow([round(t, 2), round(seen, 1), speed, "drive" if go else "stop"])
            d = max(9.0, d - (1.05 if go else 0))
    return path


def load(path):
    """Read the CSV file. Return a list of dictionaries, with float numbers in t, distance and speed."""
    # TODO 1: csv.DictReader gives text. Make float(...) from the three number columns, keep action as it is
    return None      # <- your code here


def blind_moments(rows, limit=0.3):
    """Times t at which more than limit seconds passed since the row before."""
    # TODO 2: compare neighbors with zip(rows, rows[1:])
    return None      # <- your code here


def broken_rule(rows, stop_at=20):
    """Times at which the robot was closer than stop_at and still said "drive"."""
    # TODO 3
    return None      # <- your code here


def impossible(rows, jump=30):
    """Times at which the distance jumps by more than jump cm since the row before AND jumps back in the next row."""
    # TODO 4: look at three neighbors: zip(rows, rows[1:], rows[2:])
    return None      # <- your code here


path = broken_robot()
rows = step(1, "Load", lambda: load(path), lambda r: len(r) == 140 and isinstance(r[0]["distance"], float) and r[0]["action"] == "drive", 'float(r["t"]) for the number columns')
blind = step(2, "Blind moments", lambda: blind_moments(rows), lambda v: len(v) == 2, 'b["t"] - a["t"] > limit')
rule = step(3, "Broken rule", lambda: broken_rule(rows), lambda v: len(v) == 5, 'r["distance"] < stop_at and r["action"] == "drive"')
ghosts = step(4, "Impossible numbers", lambda: impossible(rows), lambda v: len(v) == 2, "abs(...) > jump on both sides")

print("\n  Fault 1: no picture for a long time, at t = %s s" % ", ".join("%.1f" % t for t in blind))
print("  Fault 2: it drove although it was too close, from t = %.1f to %.1f s" % (rule[0], rule[-1]))
print("  Fault 3: a distance that cannot be true, at t = %s s" % ", ".join("%.1f" % t for t in ghosts))
fig, ax = plt.subplots(figsize=(8.6, 4))
ax.plot([r["t"] for r in rows], [min(r["distance"], 140) for r in rows], ".-", color="#1f4e5f", label="distance (999 is drawn at 140)")
ax.axhline(20, color="#2e7d4f", ls="--", label="it must stop here")
for t in blind: ax.axvspan(t - .9, t, color="#e0b020", alpha=.4)
ax.axvspan(rule[0], rule[-1], color="#cc3333", alpha=.35)
ax.set(xlabel="time (s)", ylabel="cm", title="Yellow: blind.  Red: it broke its own rule."); ax.legend()
fig.tight_layout(); fig.savefig("w13_timeline.png", dpi=120); print("  Saved w13_log.csv and w13_timeline.png")
