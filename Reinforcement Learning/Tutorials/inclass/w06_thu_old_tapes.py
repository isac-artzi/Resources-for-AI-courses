"""
Topic 3 - Week 6 Thursday
Old tapes, new robot: importance sampling

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w06_thu_old_tapes.py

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

# Last month Juno greeted visitors with the OLD policy, and we kept the log. Can the log tell us how good a NEW policy
# would be, before any visitor meets it?
SMILES = np.array([0.35, 0.10, 0.75, 0.45])
OLD = np.array([0.40, 0.30, 0.10, 0.20])
rng = np.random.default_rng(5)


def tapes(n, rng):
    a = rng.choice(4, size=n, p=OLD)
    return a, (rng.random(n) < SMILES[a]).astype(float)


def weights(actions, new):
    # TODO 1: how much more often would the NEW policy have done this?   new[actions] / OLD[actions]
    return None      # <- your code here


def ordinary(w, rewards):
    # TODO 2: ordinary importance sampling: the plain average of weight times reward.
    return None      # <- your code here


def weighted(w, rewards):
    # TODO 3: weighted importance sampling: divide by the sum of the weights instead of by n.
    return None      # <- your code here


def effective(w):
    # TODO 4: how many tapes are we REALLY using?   (sum of w) squared  /  sum of (w squared)
    return None      # <- your code here


def clipped(w, limit=2.0):
    # TODO 5: forbid extreme weights: np.minimum(w, limit). This idea returns in Week 8 as PPO.
    return None      # <- your code here


new = np.array([.1, .1, .6, .2])
step(1, "Importance weights", lambda: weights(np.array([0, 2]), new), lambda r: near(r, [.25, 6]), "Index both policies with the actions.")
step(2, "Ordinary estimate", lambda: ordinary(np.array([.25, 6]), np.array([1, 1])), lambda r: near(r, 3.125), "np.mean(...)   A smile rate of 3.1? Impossible, and unbiased. Discuss!")
step(3, "Weighted estimate", lambda: weighted(np.array([.25, 6]), np.array([1, 1])), lambda r: near(r, 1), "The weights now add up to 1.")
step(4, "Effective number of tapes", lambda: (effective(np.ones(10)), effective(np.array([1., 0, 0]))), lambda r: near(r, (10, 1)), "Square of the sum, over the sum of the squares.")
step(5, "Clip", lambda: clipped(np.array([.25, 6])), lambda r: near(r, [.25, 2]), "np.minimum compares element by element.")

print("\n  new policy says 'joke'   true rate   ordinary (spread)   weighted (spread)   clipped (spread)   tapes used of 200")
shares, table = [.1, .3, .5, .7, .9, .99], []
for share in shares:
    p = OLD.copy(); p[2] = 0; p = p / p.sum() * (1 - share); p[2] = share; truth = p @ SMILES; est = []
    for _ in range(500):
        a, r = tapes(200, rng); w = weights(a, p); est.append((ordinary(w, r), weighted(w, r), weighted(clipped(w), r), effective(w)))
    est = np.array(est); m, s = est.mean(0), est.std(0); table.append((truth, m, s))
    print(f"  {share:>6.0%}                   {truth:.2f}        {m[0]:.2f} ({s[0]:.2f})         {m[1]:.2f} ({s[1]:.2f})         {m[2]:.2f} ({s[2]:.2f})        {m[3]:.0f}")
fig, ax, save = chart("w06_old_tapes.png")
for i, (name, c) in enumerate((("ordinary", RED), ("weighted", BLUE), ("clipped", GREEN))):
    y, e = np.array([t[1][i] for t in table]), np.array([t[2][i] for t in table])
    ax.plot(shares, y, color=c, lw=2, label=name); ax.fill_between(shares, y - e, y + e, color=c, alpha=.15)
ax.plot(shares, [t[0] for t in table], "k--", label="truth"); ax.set(xlabel="how often the new policy tells a joke", ylabel="estimated smile rate", title="The further from the old policy, the less the tapes know"); save()
# TODO 6 (discuss): one weight is up to 9.9. A balancing episode multiplies one weight per step, 200 times. What happens?
