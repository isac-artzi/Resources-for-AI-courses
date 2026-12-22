"""
Topic 4 - Week 9 Tuesday
Stay curious: soft values

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w09_tue_stay_curious.py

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
from juno_kit import step, near, Gallery, chart, BLUE

g, GAMMA = Gallery(), 0.95
# From now on Juno's goal is:  reward  +  ALPHA * entropy.   Entropy = how open Juno keeps its options.


def soft_max(q, alpha):
    # TODO 1: the soft maximum:  alpha * log( sum of exp(q / alpha) )
    #         To avoid huge numbers, pull the largest out:   m = q.max()    m + alpha * np.log(np.exp((q - m) / alpha).sum())
    return None      # <- your code here


def soft_policy(q, alpha):
    # TODO 2: the best policy for the new goal is a softmax of q / alpha. Return the probabilities.
    #         Pattern:  e = np.exp((q - q.max()) / alpha)     e / e.sum()
    return None      # <- your code here


def entropy(p):
    # TODO 3: - sum of p * log(p).   Use np.log(p + 1e-12), because log(0) is not a number.
    return None      # <- your code here


def soft_plan(alpha):
    V = np.zeros(25)
    for _ in range(400):
        Q = g.R + GAMMA * g.P @ V                          # 25 x 4, as in Week 3
        # TODO 4: the soft Bellman backup. In Week 3 we wrote V = Q.max(axis=1). Now use soft_max for every room.
        #         Then keep the two end rooms at 0:  V[g.end] = 0
        return None      # <- your code here
    return V, np.array([soft_policy(q, alpha) for q in g.R + GAMMA * g.P @ V])


q = np.array([1., 2, 0, 2])
step(1, "Soft maximum", lambda: (soft_max(q, 1.), soft_max(q, .001)), lambda r: near(r[0], np.log(np.exp(q).sum())) and near(r[1], 2, .01), "It is always a little larger than the real maximum.")
step(2, "Soft policy", lambda: soft_policy(q, 1.), lambda r: near(r, np.exp(q) / np.exp(q).sum()), "Divide by alpha INSIDE np.exp.")
step(3, "Entropy", lambda: (entropy(np.ones(4) / 4), entropy(np.array([1., 0, 0, 0]))), lambda r: near(r, (np.log(4), 0), 1e-4), "Uniform is the most open: log 4. Certain is 0.")
step(4, "Soft planning", lambda: soft_plan(.01), lambda r: near(r[0], g.solve(), .1), "With a tiny alpha you must get Week 3's plan back.")

print("\n  alpha   entropy (max 1.39)   true value of the start room   chance to end in the fountain")
alphas, policies = [.01, .3, .6, 1, 3], []
for al in alphas:
    V, pi = soft_plan(al); policies.append(pi)
    reach = np.linalg.inv(np.eye(25) - np.where(g.end[:, None], 0, np.einsum("sa,sat->st", pi, g.P)))[g.start]
    print(f"  {al:<5}   {np.mean([entropy(p) for p in pi[~g.end]]):.2f}                 {g.value_of(pi)[g.start]:>7.2f}                        {reach[g.fountain]:.0%}")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
for ax, k in zip(axes, (0, 2, 4)):
    pi = policies[k]; ax.imshow(np.array([entropy(p) for p in pi]).reshape(5, 5) * ~g.end.reshape(5, 5), cmap="Blues", vmin=0, vmax=1.9)
    for s in range(25):
        if g.end[s]:
            ax.text(s % 5, s // 5, "charge" if s == g.charger else "pool", ha="center", va="center", fontsize=8); continue
        for a_, (dy, dx) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
            ax.arrow(s % 5, s // 5, .38 * dx * pi[s, a_], .38 * dy * pi[s, a_], head_width=.12 * (pi[s, a_] > .05), color=BLUE)
    ax.set(xticks=[], yticks=[], title=f"alpha = {alphas[k]}")
fig.tight_layout(); fig.savefig("w09_curious.png", dpi=130); print("\nChart saved as w09_curious.png")
# TODO 5 (experiment): close the best door. Set g.R[21, 3] = -5 and compare the policies for alpha 0.01 and 1. Who had a plan B?
