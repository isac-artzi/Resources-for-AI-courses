"""
Topic 1 - Week 2 Thursday
An honest scoreboard, and a policy you can ship

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib gymnasium
Run:           python w02_thu_honest_scoreboard.py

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
from juno_kit import step, near, q_train, chart, BLUE, AMBER

SEEDS = [0, 1, 2]


def moving_average(x, k):
    # TODO 1: average every window of k neighbors.  np.convolve(x, np.ones(k) / k, "valid")
    return None      # <- your code here


def mean_and_error(runs):
    # TODO 2: runs has one row per seed. Return two curves:
    #         the mean over the seeds (axis=0), and the standard error = runs.std(axis=0, ddof=1) / sqrt(number of rows)
    return None      # <- your code here


def episodes_to_reach(curve, level):
    # TODO 3: the first position where the curve is at least `level`. If it never gets there, return -1.
    #         Pattern:  hits = np.flatnonzero(curve >= level)
    return None      # <- your code here


def save_policy(Q, path="juno_q.npz"):
    # TODO 4: save the table with np.savez(path, q=Q), load it again with np.load(path)["q"], and return the loaded table.
    #         This file IS the product. In the assignment you register it with its size and checksum.
    return None      # <- your code here


def act(state, Q):
    # TODO 5: a polite service. If state is not in range(16): raise ValueError("state must be 0 to 15")
    #         Otherwise return {"action": best action as int, "value": its value as float}
    return None      # <- your code here


def refuses(Q):
    try:
        act(99, Q)
    except ValueError:
        return True
    return False


step(1, "Moving average", lambda: moving_average(np.array([0., 3, 6, 9]), 2), lambda r: near(r, [1.5, 4.5, 7.5]), 'Do not forget "valid".')
step(2, "Mean and error band", lambda: mean_and_error(np.array([[1., 2], [3, 2], [5, 2]])), lambda r: near(r[0], [3, 2]) and near(r[1], [2 / 3 ** .5, 0]), "axis=0 means: down the rows, over the seeds.")
step(3, "Episodes to reach a level", lambda: (episodes_to_reach(np.array([0, .2, .5]), .2), episodes_to_reach(np.array([0.]), 1)), lambda r: tuple(r) == (1, -1), "What does your code do when the list of hits is empty?")
print("   ... training two settings with three seeds each (about 20 seconds)")
logs, tables = {}, {}
for alpha in (0.1, 0.9):
    out = [q_train(s, alpha) for s in SEEDS]
    tables[alpha] = out[0][0]; logs[alpha] = np.array([moving_average(o[1], 300) for o in out])
Q = step(4, "Save and reload the policy", lambda: save_policy(tables[0.1]), lambda r: near(r, tables[0.1]), "Return what you loaded, not what you saved.")
step(5, "The act service", lambda: (act(14, Q), refuses(Q)), lambda r: r[1] and set(r[0]) == {"action", "value"} and isinstance(r[0]["action"], int), "A bad request must raise ValueError, not crash later.")

fig, ax, save = chart("w02_scoreboard.png")
print("\n  learning rate   final arrivals (3 seeds)   episodes to reach 40%")
for alpha, color in ((0.1, BLUE), (0.9, AMBER)):
    m, se = mean_and_error(logs[alpha]); x = np.arange(len(m))
    print(f"  {alpha:<13}   {m[-1]:.2f} +/- {2 * se[-1]:.2f}              {episodes_to_reach(m, .4)}")
    ax.plot(x, m, color=color, lw=2, label=f"learning rate {alpha}"); ax.fill_between(x, m - 2 * se, m + 2 * se, color=color, alpha=.2)
ax.set(xlabel="episode", ylabel="share of arrivals", title="Three seeds each: which claim would you defend?"); save()
