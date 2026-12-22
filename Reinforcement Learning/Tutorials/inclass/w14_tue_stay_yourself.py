"""
Topic 6 - Week 14 Tuesday
Improve, but stay yourself: the KL leash

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w14_tue_stay_yourself.py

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
from juno_kit import step, near, chart, BLUE, AMBER, GREEN, RED

# Juno can continue a sentence with five words. It speaks like this today (its "reference"), and visitors gave rewards.
WORDS = ["hello", "welcome", "look", "wow", "AWESOME!!!"]
REF = np.array([0.40, 0.30, 0.15, 0.10, 0.05])
REWARD = np.array([0., 1, 2, 3, 4])


def best_policy(ref, r, beta):
    # TODO 1: the best compromise between "please the visitors" and "stay yourself" is known exactly:
    #         weight = ref * exp(r / beta)        then divide by the sum
    #         (subtract r.max() inside exp to avoid huge numbers. It cancels when you divide.)
    return None      # <- your code here


def kl(p, ref):
    # TODO 2: how far did Juno move from itself?   sum of p * log(p / ref).    Use np.log((p + 1e-300) / ref)
    return None      # <- your code here


def goal(p, ref, r, beta):
    # TODO 3: what we maximize:   average reward  -  beta * distance      (p @ r is the average reward)
    return None      # <- your code here


def curious_policy(q, alpha):
    # TODO 4: look back at Week 9. The soft policy was softmax(q / alpha). Write it with best_policy and ONE special reference.
    #         Which reference has no opinion at all?
    return None      # <- your code here


step(1, "The best compromise", lambda: best_policy(REF, REWARD, 1.0), lambda r: near(r, REF * np.exp(REWARD) / (REF * np.exp(REWARD)).sum()), "Multiply, then normalize.")
step(2, "Distance", lambda: (kl(REF, REF), kl(np.array([1., 0]), np.array([.5, .5]))), lambda r: near(r, (0, np.log(2)), 1e-6), "Staying the same costs 0.")
step(3, "The goal", lambda: goal(best_policy(REF, REWARD, 1.0), REF, REWARD, 1.0), lambda r: near(r, np.log(REF @ np.exp(REWARD))), "Reward minus beta times kl.")
step(4, "An old friend", lambda: curious_policy(np.array([1., 2, 0, 2]), .5), lambda r: near(r, np.exp(np.array([2., 4, 0, 4])) / np.exp(np.array([2., 4, 0, 4])).sum()), "np.ones(n) / n is a policy without opinions.")

rng = np.random.default_rng(0); best = goal(best_policy(REF, REWARD, 1.0), REF, REWARD, 1.0)
tries = max(goal(p, REF, REWARD, 1.0) for p in rng.dirichlet(np.ones(5), 20000))
print(f"\n  Is the formula really the best? The formula reaches {best:.4f}. The best of 20,000 random policies reaches {tries:.4f}.")
betas = [10, 1, .5, .1]
print("\n  beta     average reward   distance (KL)   " + "  ".join(f"{w:>10}" for w in WORDS)); print(f"  today         {REF @ REWARD:.2f}            0.00       " + "  ".join(f"{v:>10.0%}" for v in REF))
for b in betas:
    p = best_policy(REF, REWARD, b); print(f"  {b:<5}         {p @ REWARD:.2f}            {kl(p, REF):.2f}       " + "  ".join(f"{v:>10.0%}" for v in p))
fig, ax, save = chart("w14_leash.png"); x = np.arange(5)
for i, (p, n, c) in enumerate([(REF, "today", "#c9cfdd")] + [(best_policy(REF, REWARD, b), f"beta {b}", c) for b, c in zip(betas, (GREEN, BLUE, AMBER, RED))]):
    ax.bar(x + (i - 2) * .16, p, .16, color=c, label=n)
ax.set(xticks=x, xticklabels=WORDS, ylabel="probability", title="A long leash or a short one"); save()
# TODO 5 (discuss): with beta 0.1 Juno says only one word. It has the highest reward. Would you visit this museum again?
