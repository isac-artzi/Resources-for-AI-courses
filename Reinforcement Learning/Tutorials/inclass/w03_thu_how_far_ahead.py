"""
Topic 2 - Week 3 Thursday
How far ahead should Juno look?

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w03_thu_how_far_ahead.py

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
from juno_kit import step, near, Gallery, chart, BLUE, AMBER

# A straight hallway with 12 spots, numbered 0 to 11. Juno stands at spot 3.
# Spot 0 has a small battery (+3). Spot 11 has the big charger (+10). Which way should Juno go?
SMALL, BIG, START, LAST = 3.0, 10.0, 3, 11
g = Gallery()


def value_of_goal(reward, steps, gamma):
    # TODO 1: a reward that arrives at the end of `steps` moves is worth  reward * gamma ** (steps - 1)  today.
    return None      # <- your code here


def direction(gamma):
    # TODO 2: compare the two goals from START. Return "left" or "right".
    #         The small battery is START moves away. The charger is LAST - START moves away.
    return None      # <- your code here


def tipping_point():
    # TODO 3: at which gamma does Juno change its mind? Set the two values equal and solve for gamma by hand first.
    #         You should get  gamma = (SMALL / BIG) ** (1 / extra steps)   What are the extra steps?
    return None      # <- your code here


def sweeps_needed(gamma, tolerance=1e-4):
    # TODO 4: count the sweeps of value iteration in the 5x5 gallery until the biggest change is below tolerance.
    #         One sweep:  new = (g.R + gamma * g.P @ V).max(axis=1)
    V, count = np.zeros(25), 0
    return None      # <- your code here


def promise(gamma, tolerance=1e-4, first_change=10.0):
    # TODO 5: theory promises that every sweep shrinks the change by at least the factor gamma.
    #         So we need at most  1 + log(tolerance / first_change) / log(gamma)  sweeps. Return that number.
    return None      # <- your code here


step(1, "A reward in the future", lambda: value_of_goal(10, 3, .5), lambda r: near(r, 2.5), "Three moves means the reward waits two moves.")
step(2, "Left or right?", lambda: (direction(.5), direction(.99)), lambda r: tuple(r) == ("left", "right"), "Compare the two values with an if.")
step(3, "The tipping point", tipping_point, lambda r: near(r, .3 ** .2), "8 moves against 3 moves: 5 extra steps.")
step(4, "Count the sweeps", lambda: sweeps_needed(.9), lambda r: 5 < r < 200, "Stop when np.abs(new - V).max() is small, then return the count.")
step(5, "The promise", lambda: promise(.5), lambda r: near(r, 1 + np.log(1e-5) / np.log(.5)), "np.log is the natural logarithm. The base does not matter here.")

print(f"\n  Juno changes its mind at gamma = {tipping_point():.3f}\n\n  gamma   goes to   sweeps needed   sweeps promised (at most)")
gammas = [.5, .7, .8, .9, .95, .99]
for gm in gammas:
    print(f"  {gm:<5}   {direction(gm):<7}   {sweeps_needed(gm):>6}          {promise(gm):>8.0f}")
fig, ax, save = chart("w03_patience.png"); x = np.linspace(.3, .999, 200)
ax.plot(x, [value_of_goal(SMALL, START, v) for v in x], color=AMBER, lw=2.5, label="small battery, 3 moves away")
ax.plot(x, [value_of_goal(BIG, LAST - START, v) for v in x], color=BLUE, lw=2.5, label="big charger, 8 moves away")
ax.axvline(tipping_point(), color="#8a90a0", ls="--"); ax.set(xlabel="gamma (patience)", ylabel="value today", title="Patience decides the destination"); save()
# TODO 6 (experiment): the promise is an upper bound. In the gallery Juno needs far fewer sweeps for gamma = 0.99. Why?
