"""
Topic 8 - Week 15 Thursday
Should it? Find out who your robot fails

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w15_thu_who_does_it_fail.py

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

# A soap dispenser robot must react to a hand. Version 1 looks at brightness, and it learned from light hands only.
TONES = [0, 1, 2, 3, 4]                                      # five skin tones in the simulator, from light to dark


def brightness_of_object(picture):
    """Mean brightness in the middle of the picture, compared to the dark floor below."""
    return float(picture[105:135, 95:130].mean() - picture[205:220].mean())


light_hands = [brightness_of_object(jl.picture("hand", s, tone=0)) for s in range(10)]
LIMIT = min(light_hands) - 45                                # "a hand is at least this bright"
version_1 = lambda picture: brightness_of_object(picture) > LIMIT


def rates(detector, n=20):
    """For every tone: the share of n hands that the detector sees. Return {0: 1.0, 1: 0.9, ...}"""
    # TODO 1: for each tone, count detector(jl.picture("hand", 300 + s, tone=tone)) for s in range(n), and divide by n
    return None      # <- your code here


def gap(r):
    """The difference between the best group and the worst group."""
    # TODO 2
    return None      # <- your code here


def train_version_2():
    """Shape in place of brightness, and hands of ALL tones in the training data. Return a detector."""
    X, y = [], []
    for s in range(30):
        # TODO 3: add jl.crop16(jl.picture("hand", s, tone=TONES[s % 5])) to X and "hand" to y,
        #         then the same for a "ball" with label "other"
        break      # <- your code here
    if not X:
        return None
    model = jl.Softmax().fit(X, y)
    return lambda picture: jl.crop16(picture) is not None and model.predict(jl.crop16(picture))[0] == "hand"


def may_we_launch(r, worst_allowed, gap_allowed):
    """Your release rule: the WORST group must be good enough, AND the gap must be small."""
    # TODO 4
    return None      # <- your code here


r1 = step(1, "Rate for each group", lambda: rates(version_1), lambda r: len(r) == 5 and r[0] == 1.0, "A dictionary with one entry for every tone.")
step(2, "Gap", lambda: gap({0: 1.0, 1: .4}), lambda g: abs(g - .6) < 1e-9, "max(...) - min(...)")
version_2 = step(3, "Version 2", train_version_2, lambda d: d(jl.picture("hand", 77, tone=4)), "X += [hand, ball] and y += [...]. Remove the break.")
r2 = rates(version_2)
step(4, "Release rule", lambda: [may_we_launch({0: 1, 1: .97}, .95, .05), may_we_launch({0: 1, 1: .5}, .95, .05)], lambda r: r == [True, False], "Two conditions with and")

print("\n  tone (light to dark)    ", "   ".join("%4d" % t for t in TONES), "    average    gap")
for name, r in (("version 1, brightness", r1), ("version 2, shape", r2)):
    print("  %-24s" % name, "   ".join("%3.0f%%" % (100 * v) for v in r.values()), "    %3.0f%%      %3.0f%%    launch: %s" % (100 * np.mean(list(r.values())), 100 * gap(r), "yes" if may_we_launch(r, .95, .05) else "NO"))
print("\n  These are drawn hands in a simulator. They show the mechanism, not the size of the problem in real products.")
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for k, (r, c, n) in enumerate(((r1, "#c2571a", "version 1: brightness, light hands only"), (r2, "#1f4e5f", "version 2: shape, all hands"))):
    ax.bar([t + .4 * k - .2 for t in TONES], [100 * v for v in r.values()], width=.38, color=c, label=n)
ax.set(xticks=TONES, xlabel="skin tone in the simulator, light to dark", ylabel="hands that were seen (%)", title="Who does it fail?", ylim=(0, 125)); ax.legend(loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig("w15_gap.png", dpi=120); print("  Chart saved as w15_gap.png")
