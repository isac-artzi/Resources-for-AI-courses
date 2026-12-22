"""
Topic 4 - Week 7 Tuesday
Rules or examples? Two ways to know a chair

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w07_tue_rules_or_examples.py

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

def describe(frame):
    """Two numbers for the object in the picture: how wide compared to its height, and how full its box is."""
    b = jl.biggest_blob(jl.foreground(frame), 150)           # a dictionary: left, top, width, height, cx, cy, area
    # TODO 1: return (width / height, area / (width * height))
    return None      # <- your code here


def rule(features):
    """Your own rule. Look at the numbers that are printed below, then choose a limit for the first feature."""
    # TODO 2: return "shoe" or "chair"
    return None      # <- your code here


def nearest(features, examples, labels):
    """Find the example with the smallest distance to features, and return ITS label."""
    # TODO 3: distances = np.linalg.norm(np.array(examples) - features, axis=1), then np.argmin
    return None      # <- your code here


def accuracy(predictions, truth):
    # TODO 4: the share of predictions that are equal to the truth, from 0 to 1
    return None      # <- your code here


step(1, "Two numbers", lambda: describe(jl.picture("shoe", 1)), lambda f: 1.2 < f[0] < 2.2 and .4 < f[1] < 1, 'b["width"] / b["height"] is the first number.')
labels = ["chair"] * 8 + ["shoe"] * 8
examples = [describe(jl.picture(name, seed)) for seed, name in enumerate(labels)]
print("\n  The examples (width / height, fullness):")
for name in ("chair", "shoe"):
    print("  %-6s" % name, "  ".join("(%.2f, %.2f)" % e for e, l in list(zip(examples, labels)) if l == name))
print()
step(2, "Your rule", lambda: [rule(e) for e in examples], lambda r: r == labels, "Chairs are narrow, shoes are wide. Choose a limit between the two groups.")
step(3, "Nearest neighbor", lambda: nearest((1, 1), [(0, 0), (1, .9)], ["a", "b"]), lambda r: r == "b", "np.argmin gives the position of the smallest distance.")
step(4, "Accuracy", lambda: accuracy(["a", "b", "b", "a"], ["a", "b", "a", "a"]), lambda v: abs(v - .75) < 1e-9, "Count the matches, divide by len(truth).")

new_truth = ["chair", "shoe"] * 20
new = [describe(jl.picture(name, 900 + k)) for k, name in enumerate(new_truth)]
print("\n  40 new pictures:   your rule %.0f%%    nearest neighbor %.0f%%" % (100 * accuracy([rule(f) for f in new], new_truth), 100 * accuracy([nearest(f, examples, labels) for f in new], new_truth)))
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for name, c in (("chair", "#1f4e5f"), ("shoe", "#c2571a")):
    ax.scatter(*zip(*[f for f, t in zip(new, new_truth) if t == name]), color=c, alpha=.35, label="new " + name)
    ax.scatter(*zip(*[f for f, t in zip(examples, labels) if t == name]), color=c, s=90, edgecolor="k", label="example " + name)
ax.set(xlabel="width / height", ylabel="how full the box is", title="Two numbers are enough to tell them apart"); ax.legend()
fig.tight_layout(); fig.savefig("w07_two_numbers.png", dpi=120); print("  Chart saved as w07_two_numbers.png")
