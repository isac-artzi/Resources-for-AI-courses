"""
Topic 7 - Week 14 Thursday
Hand, chair, shoe: three things, one robot

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w14_thu_hand_chair_shoe.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import csv

import numpy as np
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

NAMES = ["hand", "chair", "shoe"]


def train(pictures_per_class=15):
    """Train on hand, chair and shoe. Return the model."""
    labels = NAMES * pictures_per_class
    # TODO 1: X = a list with jl.crop16(jl.picture(name, seed)) for every label (seed = its position).  Return jl.Softmax().fit(X, labels)
    return None      # <- your code here


def react(bot, name, distance=0):
    """chair: backward 15 cm.    hand: wave once, then forward 5 cm.
    shoe: slowly forward until 12 cm in front of it, then tap it: bot.arm_to(150, -60), then bot.arm_up().    Return the name."""
    # TODO 2
    return None      # <- your code here


def recognize(model, frame, sure=0.6):
    """Return (name, probability). The name is "unknown" when nothing is there or p is below sure."""
    crop = jl.crop16(frame)
    # TODO 3
    return None      # <- your code here


def score(rows):
    """rows is the trial table: [{"truth": "hand", "said": "shoe"}, ...]. Return the share that is right."""
    # TODO 4
    return None      # <- your code here


model = step(1, "Train", train, lambda m: sorted(m.labels) == sorted(NAMES) and m.W is not None, "jl.Softmax().fit(X, labels)")
b = [jl.connect("sim") for _ in range(3)]
step(2, "React", lambda: [react(b[0], "chair"), react(b[1], "hand"), react(b[2], "shoe", 30)] and [q.truth()[0] - 40 for q in b], lambda d: d[0] < -8 and 2 < d[1] < 9 and d[2] > 12 and b[2].arm_xy == (100.0, 100.0), "bot.drive(-15) goes backward. Do not forget return name.")
step(3, "Not sure", lambda: [recognize(model, jl.picture("shoe", 99))[0], recognize(model, jl.connect("sim").frame())[0], recognize(model, jl.picture("shoe", 99), 1.1)[0]], lambda r: r == ["shoe", "unknown", "unknown"], "Two reasons for unknown: no crop, or p < sure.")
step(4, "Score", lambda: score([{"truth": "hand", "said": "hand"}, {"truth": "chair", "said": "shoe"}]), lambda s: s == .5, "Compare the two columns.")
model.save("object_model.npz")

print("\n  trial   it was   it said    sure   moved")
trials = []
for k in range(12):
    truth = NAMES[np.random.RandomState(k).randint(3)]
    bot = jl.connect(world=[jl.thing(truth, ahead=30, seed=400 + k, to=.5)], seed=k)
    frame = bot.frame(); said, p = recognize(model, frame)
    blob = jl.biggest_blob(jl.foreground(frame), 100)
    distance = jl.distance_from_width(jl.WIDTH_CM[truth], blob["width"]) if blob else 0
    bot.wait(.6); bot.mark(); react(bot, said, distance)
    trials.append({"trial": k + 1, "truth": truth, "said": said, "sure": round(p, 2), "moved_cm": bot.measured_distance() if bot.mode == "sim" else ""})
    print("  %3d     %-8s %-9s %4.0f%%   %5.1f cm" % (k + 1, truth, said, 100 * p, trials[-1]["moved_cm"] or 0)); bot.close()
print("  Score: %.0f%%" % (100 * score(trials)))
with open("w14_trials.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(trials[0])); w.writeheader(); w.writerows(trials)
print("  Saved w14_trials.csv and object_model.npz")
