"""
Topic 4 - Week 8 Tuesday
Small, safe steps: the PPO clip

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w08_tue_small_safe_steps.py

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
from juno_kit import step, near, chart, BLUE, RED, AMBER

EPS = 0.2                               # PPO's promise: do not reward changes beyond 20%


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def ratio(new_logp, old_logp):
    # TODO 1: how much more likely is the action now?  new probability / old probability, computed from logs:
    #         np.exp(new_logp - old_logp)
    return None      # <- your code here


def clipped_objective(r, adv):
    # TODO 2: the famous line of PPO. Take the SMALLER of two numbers:
    #         r * adv     and     np.clip(r, 1 - EPS, 1 + EPS) * adv         (np.minimum)
    return None      # <- your code here


def still_pushing(r, adv):
    # TODO 3: for which samples does the objective still want to move? Return True / False for each.
    #         Good action (adv > 0): only while r < 1 + EPS.      Bad action (adv < 0): only while r > 1 - EPS.
    #         Pattern:  np.where(adv > 0, condition for good, condition for bad)
    return None      # <- your code here


def kl(p, q):
    # TODO 4: how far did the policy move?   sum of p * log(p / q)
    return None      # <- your code here


step(1, "Ratio", lambda: ratio(np.log(.6), np.log(.3)), lambda r: near(r, 2), "Subtract the logs, then np.exp.")
step(2, "Clipped objective", lambda: clipped_objective(np.array([1.5, 1.5, .5, .5]), np.array([1, -1, 1, -1])), lambda r: near(r, [1.2, -1.5, .5, -.8]), "np.minimum, not min.")
step(3, "Who still pushes?", lambda: still_pushing(np.array([1.5, 1.1, .5, .9]), np.array([1, 1, -1, -1])), lambda r: list(r) == [False, True, False, True], "np.where chooses element by element.")
step(4, "Distance", lambda: kl(np.array([.5, .5]), np.array([.9, .1])), lambda r: near(r, .5 * np.log(.5 / .9) + .5 * np.log(5)), "p is the old policy, q the new one.")

# One small, unlucky batch: 30 greetings. By chance the bow got more smiles than it deserves.
SMILES, rng = np.array([.35, .10, .75, .45]), np.random.default_rng(12)
theta0 = np.array([.6, .2, .2, .3]); old = softmax(theta0)
a = rng.choice(4, size=30, p=old); smile = (rng.random(30) < SMILES[a]).astype(float); adv = smile - smile.mean()


def squeeze(clip, rounds=60, rate=1.0):
    """Use the SAME batch again and again, as PPO does."""
    theta, dist, true = theta0.copy(), [], []
    for _ in range(rounds):
        p = softmax(theta); r = ratio(np.log(p[a]), np.log(old[a]))
        use = still_pushing(r, adv) if clip else np.ones(30, bool)
        theta += rate * ((np.eye(4)[a] - p) * (adv * r * use)[:, None]).mean(0)
        dist.append(kl(old, softmax(theta))); true.append(softmax(theta) @ SMILES)
    return np.array(dist), np.array(true), softmax(theta)


names = ["wave", "beep", "joke", "bow"]
print("\n  in this batch:", ", ".join(f"{n} {smile[a == i].mean() if (a == i).any() else 0:.0%} of {(a == i).sum()}" for i, n in enumerate(names)))
print("  the truth    :", ", ".join(f"{n} {SMILES[i]:.0%}" for i, n in enumerate(names)))
fig, ax, save = chart("w08_safe_steps.png")
print("\n  after 60 rounds on one batch     distance (KL)   policy (wave, beep, joke, bow)")
for clip, c, n in ((False, RED, "no limit"), (True, BLUE, "clipped (PPO)")):
    d, t, p = squeeze(clip); print(f"  {n:<30}   {d[-1]:.3f}          {p.round(2)}"); ax.plot(d, color=c, lw=2.5, label=n)
ax.set(xlabel="rounds on the same 30 visitors", ylabel="distance from the old policy (KL)", title="How far do you trust 30 visitors?"); save()
# TODO 5 (experiment): set EPS to 0.05 and to 0.8. What would you use for a robot that carries hot coffee?
