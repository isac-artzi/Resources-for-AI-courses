"""
Topic 5 - Week 10 Tuesday
Are you sure? A robot that asks for a second look

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w10_tue_are_you_sure.py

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

rng = np.random.RandomState(8)
truth = ["none"] * 10 + ["green"] * 30 + ["yellow"] * 30 + ["red"] * 30
# how many pixels of each color the camera counted. Reflections and shadows disturb every picture.
counts = []
for t in truth:
    c = {n: int(abs(rng.normal(25, 25))) for n in ("red", "yellow", "green")}
    if t != "none":
        c[t] += int(abs(rng.normal(330, 170)))
    if rng.rand() < .12:
        c[["red", "yellow", "green"][rng.randint(3)]] += 420
    counts.append(c)


def answer_and_confidence(c):
    """The color with the most pixels, and its share of all counted pixels (0 to 1)."""
    # TODO 1: return (name, share)
    return None      # <- your code here


def vote(answers, needed=3):
    """answers holds the last five answers. The winner needs at least `needed` votes, otherwise "none"."""
    # TODO 2: count each answer. winner = the one with the most votes
    # TODO 3: return the winner only if it has enough votes
    return None      # <- your code here


def switches(decisions):
    """How often does the decision change from one picture to the next?"""
    # TODO 4
    return None      # <- your code here


step(1, "How sure", lambda: answer_and_confidence({"red": 80, "yellow": 10, "green": 10}), lambda r: r[0] == "red" and abs(r[1] - .8) < 1e-9, "c[best] / sum(c.values())")
step(2, "Vote", lambda: vote(["red", "green", "red", "red", "none"]), lambda r: r == "red", "max(set(answers), key=answers.count)")
step(3, "Not enough votes", lambda: vote(["red", "green", "red", "yellow", "none"]), lambda r: r == "none", "Compare answers.count(winner) with needed.")
step(4, "Switches", lambda: switches(["a", "a", "b", "a"]), lambda n: n == 2, "zip(decisions, decisions[1:]) gives pairs of neighbors.")

raw = []
for c in counts:
    name, share = answer_and_confidence(c)
    raw.append(name if share > .55 and c[name] > 120 else "none")
calm = [vote(raw[max(0, i - 4):i + 1]) for i in range(len(raw))]
right = lambda d: 100 * np.mean([a == b for a, b in zip(d, truth)])
print("\n              right    switches (the truth has %d)" % switches(truth))
print("  raw         %3.0f%%     %d\n  with votes  %3.0f%%     %d" % (right(raw), switches(raw), right(calm), switches(calm)))
paint = {"none": "#d8d8d8", "green": "#2e9e52", "yellow": "#e0b020", "red": "#cc3333"}
fig, ax = plt.subplots(figsize=(8.4, 2.9))
for row, d in enumerate((calm, raw, truth)):
    ax.bar(range(len(d)), .8, bottom=row, width=1, color=[paint[v] for v in d])
ax.set(yticks=[.4, 1.4, 2.4], yticklabels=["with votes", "raw", "truth"], xlabel="picture number", title="The vote is calmer, and a little late")
fig.tight_layout(); fig.savefig("w10_votes.png", dpi=120); print("  Chart saved as w10_votes.png")
