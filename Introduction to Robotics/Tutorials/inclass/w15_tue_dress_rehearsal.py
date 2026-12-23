"""
Topic 8 - Week 15 Tuesday
The dress rehearsal: go or no go

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w15_tue_dress_rehearsal.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import os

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

NAMES = ["hand", "chair", "shoe", "circle", "square", "triangle"]
PAIRS = [("hand", "triangle"), ("chair", "square"), ("shoe", "circle"), ("circle", "chair"), ("square", "hand")]
labels = NAMES * 16
rng = np.random.RandomState(5)
model = jl.Softmax().fit([jl.messy(jl.crop16(jl.picture(n, k)), rng, 0.4 * (k % 2)) for k, n in enumerate(labels)], labels)


def show(name, seed):
    """One picture on stage, on a bad day for the camera. Returns what the model says."""
    crop = jl.messy(jl.crop16(jl.picture(name, seed)), rng, 0.5)
    return model.predict(crop)[0]


def pair_score(a, b, trials=10):
    """Show a and b in turns, trials pictures in total. Return the number of right answers."""
    good = 0
    for k in range(trials):
        truth = a if k % 2 == 0 else b
        # TODO 1: add 1 to good when show(truth, 2000 + k) gives the right name
        pass      # <- your code here
    return good


def weakest(scores):
    """scores is {("hand", "triangle"): 9, ...}. Return the pair with the lowest score."""
    # TODO 2
    return None      # <- your code here


def go(checks):
    """checks is {"battery above 11.5 V": True, ...}. Return (True or False, list of everything that failed)."""
    # TODO 3
    return None      # <- your code here


def plan_b(failed):
    """One sentence for the audience and one action for you, for every item that failed."""
    ideas = {"battery above 11.5 V": "Use the simulator, and charge the robot meanwhile.",
             "every pair at least 8 of 10": "Show the strong pairs live, and explain the weak pair with its numbers.",
             # TODO 4: write your own plan B for this one
             "backup video is ready": None}      # <- your code here
    if None in ideas.values():
        return None
    return [ideas.get(name, "Stop and think.") for name in failed]


step(1, "Pairs", lambda: pair_score("circle", "triangle", 20), lambda n: n >= 5, "good += show(...) == truth")
step(2, "Weakest", lambda: weakest({("a", "b"): 9, ("c", "d"): 6}), lambda p: p == ("c", "d"), "min(scores, key=scores.get)")
step(3, "Checklist", lambda: [go({"a": True}), go({"a": True, "b": False})], lambda r: [tuple(v) for v in r] == [(True, []), (False, ["b"])], "failed = [name for name, ok in checks.items() if not ok]")
step(4, "Plan B", lambda: plan_b(["backup video is ready"]), lambda p: isinstance(p[0], str) and len(p[0]) > 15, "A real sentence, please. More than 15 letters.")

scores = {p: pair_score(*p) for p in PAIRS}
print()
for (a, b), s in scores.items():
    print("  %-8s against %-9s %2d of 10  %s" % (a, b, s, "#" * s))
bot = jl.connect()
checks = {"battery above 11.5 V": bot.battery() > 11.5, "every pair at least 8 of 10": min(scores.values()) >= 8, "backup video is ready": os.path.exists("backup.mp4")}
ok, failed = go(checks)
lines = ["%s  %s" % ("yes" if v else "NO ", k) for k, v in checks.items()] + ["", "DECISION: " + ("GO" if ok else "NOT YET"), "Weakest pair: %s against %s" % weakest(scores)] + ["Plan B: " + p for p in plan_b(failed)]
print("\n  " + "\n  ".join(lines)); open("w15_go_or_no_go.txt", "w").write("\n".join(lines))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(["%s / %s" % p for p in scores], list(scores.values()), color=["#c2571a" if p == weakest(scores) else "#1f4e5f" for p in scores])
ax.axvline(8, color="#2e7d4f", ls="--"); ax.set(xlabel="right answers of 10", xlim=(0, 10), title="Orange: practice this pair")
fig.tight_layout(); fig.savefig("w15_pairs.png", dpi=120); bot.close(); print("\n  Saved w15_pairs.png and w15_go_or_no_go.txt")
