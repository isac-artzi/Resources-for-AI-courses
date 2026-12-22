"""
Topic 6 - Week 15 Thursday
When the score starts to lie

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w15_thu_when_the_score_lies.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, near, answers, chart, BLUE, AMBER, RED, GREEN

# Juno thinks of n answers and gives the one with the highest SCORE from the reward model.
# Hidden truth: score = quality + padding.   Visitors enjoy the quality, and padding annoys them.
true_value = lambda quality, padding: quality - 0.5 * padding
measured = lambda quality, padding: quality + padding
TRIES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def best_of(n, rng):
    # TODO 1: get n answers:  q, pad = answers(n, rng).   Find the one with the highest measured score (np.argmax).
    #         Return two numbers for that answer: its measured score, and its true value.
    return None      # <- your code here


def correlation(x, y):
    # TODO 2: np.corrcoef(x, y)[0, 1]
    return None      # <- your code here


def peak(true_curve):
    # TODO 3: the position where the TRUE value is highest. From here on the score lies.
    return None      # <- your code here


def committee(n, rng, judges=4):
    # TODO 4: a repair: several judges, each fooled by a DIFFERENT kind of padding. Trust the most critical one.
    #         scores (below) has one row per judge. Take the minimum over the judges (axis=0), then choose the argmax.
    #         Return (that minimum score, the true value) of the chosen answer.
    q, _ = answers(n, rng); pads = np.array([answers(n, rng)[1] for _ in range(judges)])
    scores = q + pads; truth = true_value(q, pads.mean(0))
    return None      # <- your code here


rng = np.random.default_rng(0)
step(1, "Best of n", lambda: np.mean([best_of(64, rng) for _ in range(300)], 0), lambda r: r[0] > 3 > r[1], "Compute k once, then use it twice.")
step(2, "Correlation", lambda: correlation([1, 2, 3], [3, 2, 1]), lambda r: near(r, -1), "The same line as in Week 13.")
step(3, "Where the score starts to lie", lambda: peak([0, 1, 3, 2]), lambda r: r == 2, "np.argmax")
step(4, "Committee", lambda: np.mean([committee(64, rng) for _ in range(300)], 0), lambda r: r[1] > np.mean([best_of(64, rng)[1] for _ in range(300)]), "scores.min(axis=0)")

runs = np.array([np.mean([best_of(n, rng) for _ in range(1500)], 0) for n in TRIES]); team = np.array([np.mean([committee(n, rng) for _ in range(1500)], 0) for n in TRIES])
k = peak(runs[:, 1])
print("\n  answers tried   score    true value   true value with a committee")
for n, r, t in zip(TRIES, runs, team):
    print(f"  {n:>6}          {r[0]:5.2f}      {r[1]:5.2f}        {t[1]:5.2f}" + ("     <- best true value (one judge)" if n == TRIES[k] else ""))
print(f"\n  correlation of score and truth:   up to {TRIES[k]} answers {correlation(runs[:k + 1, 0], runs[:k + 1, 1]):+.2f}    after that {correlation(runs[k:, 0], runs[k:, 1]):+.2f}")
print(f"  Repair 'stop early': use {TRIES[k]} answers. You can only know this if real people rated some answers.")
fig, ax, save = chart("w15_score_lies.png")
ax.semilogx(TRIES, runs[:, 0], "o-", color=RED, lw=2.5, base=2, label="score (what we measure)"); ax.semilogx(TRIES, runs[:, 1], "o-", color=BLUE, lw=2.5, base=2, label="true value (what we want)")
ax.semilogx(TRIES, team[:, 1], "o--", color=GREEN, lw=2, base=2, label="true value with a committee"); ax.axvline(TRIES[k], color=AMBER, ls="--")
ax.set(xlabel="how hard we optimize (answers tried)", ylabel="points", title="Goodhart's law in one picture"); save()
# TODO 5 (discuss): name a number at school or at work that stopped meaning what it was meant to measure.
