"""
Topic 4 - Week 8 Thursday
A fair race: A2C against PPO

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib "gymnasium[classic-control]"
Run:           python w08_thu_fair_race.py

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
from juno_kit import step, near, race, chart, BLUE, AMBER

SEEDS, STEPS = range(5), 30000


def clock(lengths):
    # TODO 1: a fair race needs the same clock. Episodes are not fair: a good agent plays LONGER episodes.
    #         Return, for each episode, the total number of steps used so far: np.cumsum(lengths)
    return None      # <- your code here


def on_grid(steps, scores, grid):
    # TODO 2: every run has different episode ends. Read each run at the same moments:
    #         np.interp(grid, steps, scores)
    return None      # <- your code here


def band(curves):
    # TODO 3: curves has one row per seed. Return (mean, half) per moment. half = 2.776 * std (ddof=1) / sqrt(number of seeds)
    #         2.776 is Student's t for 5 seeds.
    curves = np.asarray(curves)
    return None      # <- your code here


def steps_to(grid, mean, level):
    # TODO 4: sample efficiency: the first moment on the grid where the mean reaches the level, or -1.
    return None      # <- your code here


def verdict(m1, h1, m2, h2):
    # TODO 5: return "first", "second" or "not sure". Be strict: if the two intervals overlap, you are not sure.
    return None      # <- your code here


step(1, "The clock", lambda: clock([10, 20, 5]), lambda r: near(r, [10, 30, 35]), "One word of numpy.")
step(2, "Same moments", lambda: on_grid(np.array([0, 10]), np.array([0., 100]), np.array([5])), lambda r: near(r, [50]), "First the grid, then the run.")
step(3, "Band", lambda: band(np.array([[1.], [2], [3], [4], [5]])), lambda r: near(r[0], 3) and near(r[1], 2.776 * 2.5 ** .5 / 5 ** .5), "ddof=1, over the rows.")
step(4, "Steps to a level", lambda: (steps_to(np.array([0, 10, 20]), np.array([1, 5, 9]), 5), steps_to(np.array([0]), np.array([0]), 5)), lambda r: tuple(r) == (10, -1), "np.flatnonzero again, as in Week 2.")
step(5, "Verdict", lambda: (verdict(5, 1, 2, 1), verdict(5, 2, 4, 2), verdict(1, 1, 9, 1)), lambda r: tuple(r) == ("first", "not sure", "second"), "Compare the low end of one with the high end of the other.")

print("\n   ... really training 5 A2C agents and 5 PPO agents on CartPole (about 20 seconds)")
grid, res = np.linspace(1500, STEPS, 60), {}
for kind in ("A2C", "PPO"):
    rows = []
    for s in SEEDS:
        L, G = race(kind, s, STEPS); k = min(10, len(G)); rows.append(on_grid(clock(L)[k - 1:], np.convolve(G, np.ones(k) / k, "valid"), grid))
    res[kind] = band(rows)
print("\n  agent   score at the end (95% interval)   steps to reach 100")
for kind, (m, h) in res.items():
    print(f"  {kind}     {m[-1]:5.0f} +/- {h[-1]:<5.0f}                     {steps_to(grid, m, 100)}")
early = int(np.argmin(abs(grid - 9000)))
print(f"\n  Verdict after  9000 steps: {verdict(res['A2C'][0][early], res['A2C'][1][early], res['PPO'][0][early], res['PPO'][1][early])}   (first = A2C, second = PPO)")
print(f"  Verdict after {STEPS} steps: {verdict(res['A2C'][0][-1], res['A2C'][1][-1], res['PPO'][0][-1], res['PPO'][1][-1])}")
fig, ax, save = chart("w08_race.png")
for (kind, (m, h)), c in zip(res.items(), (AMBER, BLUE)):
    ax.plot(grid, m, color=c, lw=2.5, label=kind); ax.fill_between(grid, m - h, m + h, color=c, alpha=.18)
ax.set(xlabel="steps in the world", ylabel="steps upright", title="Same clock, five seeds, 95% bands"); save()
# TODO 6 (discuss): PPO used every batch 10 times, A2C once. Same clock in the world, but who used more computer time?
