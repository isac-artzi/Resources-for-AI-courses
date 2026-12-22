"""
Topic 1 - Week 1 Thursday
Which exhibit should Juno recommend?

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w01_thu_which_exhibit.py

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
from juno_kit import step, near, chart, BLUE, AMBER, RED, GREEN

# Five exhibits. If Juno recommends exhibit i, a visitor likes it with probability LIKES[i].
# Juno does NOT know these numbers. It only sees "liked" (1) or "did not like" (0).
LIKES = np.array([0.30, 0.45, 0.50, 0.65, 0.40])


def update(estimate, count, reward):
    # TODO 1: the running average. count already includes the new visitor.
    #         new estimate = old estimate + (reward - old estimate) / count
    return None      # <- your code here


def choose(estimates, eps, rng):
    # TODO 2: epsilon-greedy. With probability eps pick any exhibit: int(rng.integers(len(estimates)))
    #         Otherwise pick the best so far:                          int(np.argmax(estimates))
    #         "With probability eps" in code:                          rng.random() < eps
    return None      # <- your code here


def regret(chosen):
    # TODO 3: for each visitor, how much did we lose by not recommending the best exhibit?
    #         LIKES.max() - LIKES[chosen]  gives one loss per visitor. Return the running total: np.cumsum(...)
    return None      # <- your code here


def one_day(eps, rng, visitors=600):
    est, count, chosen = np.zeros(5), np.zeros(5), np.zeros(visitors, int)
    for v in range(visitors):
        a = choose(est, eps, rng) if eps is not None else curious(est, count, v + 1)
        r = float(rng.random() < LIKES[a])
        count[a] += 1; est[a] = update(est[a], count[a], r); chosen[v] = a
    return regret(chosen)


def curious(est, count, t):
    # TODO 4: be curious on purpose (this rule is called UCB). Add a bonus to exhibits we tried rarely:
    #         score = est + np.sqrt(2 * np.log(t) / count)      then return int(np.argmax(score))
    #         An exhibit that was never tried goes first (already done in the next two lines).
    if (count == 0).any():
        return int(np.argmin(count))
    return None      # <- your code here


rng = np.random.default_rng(0)
step(1, "Running average", lambda: update(0.5, 4, 1.0), lambda r: near(r, 0.625), "The miss, divided by the count, added to the old value.")
step(2, "Epsilon-greedy", lambda: None if choose(np.zeros(5), 0, rng) is None else np.mean([choose(np.array([0, 1, 0, 0, 0.]), .5, rng) == 1 for _ in range(4000)]),
     lambda r: abs(r - .6) < .04, "With eps = 0.5 and 5 exhibits, the best one is picked 60% of the time. Why not 50%?")
step(3, "Regret", lambda: regret(np.array([3, 0, 3])), lambda r: near(r, [0, .35, .35]), "np.cumsum turns losses into a running total.")
step(4, "Curiosity bonus", lambda: curious(np.array([.6, .5, 0, 0, 0]), np.array([100, 5, 50, 50, 50]), 255), lambda r: r == 1,
     "Exhibit 1 looks slightly worse, but we have hardly tried it.")

fig, ax, save = chart("w01_which_exhibit.png")
print("\n  strategy                    likes lost after 600 visitors (average of 100 days)")
for name, eps, color in (("never explore (eps 0)", 0, RED), ("always random (eps 1)", 1, "#b9bfcc"), ("eps 0.1", .1, AMBER), ("curiosity bonus (UCB)", None, BLUE)):
    curve = np.mean([one_day(eps, np.random.default_rng(d)) for d in range(100)], 0)
    print(f"  {name:<26} {curve[-1]:6.1f}"); ax.plot(curve, color=color, lw=2.5, label=name)
ax.set(xlabel="visitors so far", ylabel="likes lost (regret)", title="The price of learning"); save()
# TODO 5 (experiment): try eps 0.02 and eps 0.3. Which part of the curve gets better, the start or the end?
