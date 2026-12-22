"""
Topic 3 - Week 6 Tuesday
Quieter advice: the baseline

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib "gymnasium[classic-control]"
Run:           python w06_tue_quieter_advice.py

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
from juno_kit import step, near, cartpole, pole_episode, pole_probs, chart, BLUE, AMBER, GREEN

GAMMA = 0.99
theta = np.array([[0., 0], [0, 0], [-1.5, 1.5], [-.5, .5]])         # a beginner's policy: it knows a little


def features(O):
    """What the baseline looks at: the observation, its squares, and a constant."""
    return np.c_[np.ones(len(O)), O, O ** 2]


def fit_baseline(episodes):
    # TODO 1: learn to predict the return from what Juno sees. Least squares, as in your first machine learning course:
    #         X = all features stacked, y = all returns stacked      w = np.linalg.lstsq(X, y, rcond=None)[0]
    X = np.concatenate([features(O) for O, A, G in episodes])
    y = np.concatenate([G for O, A, G in episodes])
    return None      # <- your code here


def advantage(O, G, w):
    # TODO 2: how much better than expected?   return G - features(O) @ w
    return None      # <- your code here


def gradient(O, A, weight):
    # TODO 3: the policy gradient of one episode in one line of matrix algebra (it replaces last week's loop):
    #         O.T @ ((np.eye(2)[A] - pole_probs(theta, O)) * weight[:, None])        The shape is 4 x 2.
    return None      # <- your code here


def noise(gradients):
    # TODO 4: gradients has one 4 x 2 matrix per episode. How much do they disagree?
    #         Take the variance over the episodes (axis=0), then add up all 8 numbers.
    return None      # <- your code here


def collect(n, seed):
    env, rng, out = cartpole(), np.random.default_rng(seed), []
    for _ in range(n):
        O, A, R = pole_episode(env, theta, rng); G = np.zeros(len(R)); run = 0.0
        for t in range(len(R) - 1, -1, -1):
            run = R[t] + GAMMA * run; G[t] = run
        out.append((O, A, G))
    return out


practice, fresh = collect(300, 1), collect(600, 2)
O, A, G = fresh[0]
w = step(1, "Fit the baseline", lambda: fit_baseline(practice), lambda r: np.shape(r) == (9,) and np.std(np.concatenate([g - features(o) @ r for o, a, g in practice])) < np.std(np.concatenate([g for o, a, g in practice])), "One line. lstsq returns several things; [0] is the weights.")
step(2, "Advantage", lambda: advantage(O, G, w), lambda r: near(r, G - features(O) @ w), "Return minus prediction.")
step(3, "Gradient of an episode", lambda: gradient(O, A, G), lambda r: near(r, sum(G[t] * np.outer(O[t], np.eye(2)[A[t]] - pole_probs(theta, O[t])) for t in range(len(A)))), "Copy the pattern and read it from the inside out.")
step(4, "Measure the noise", lambda: noise([np.zeros((4, 2)), np.ones((4, 2)) * 2]), lambda r: near(r, 8), "np.var(np.array(gradients), axis=0).sum()")

average = np.concatenate([g for o, a, g in practice]).mean()
kinds = {"raw returns": lambda o, g: g, "minus the average": lambda o, g: g - average, "minus the learned baseline": lambda o, g: advantage(o, g, w)}
grads = {k: [gradient(o, a, f(o, g)) for o, a, g in fresh] for k, f in kinds.items()}
base = noise(grads["raw returns"])
print("\n  weight used                   gradient (turning speed, push right)   noise")
for k, gr in grads.items():
    print(f"  {k:<28}  {np.mean(gr, 0)[3, 1]:>8.2f}                              {noise(gr) / base:6.0%}")
print("\n  On average the advice is the same (small gaps are chance). Only the shouting is different.")
fig, ax, save = chart("w06_noise.png")
for (k, gr), c in zip(grads.items(), (GREEN, AMBER, BLUE)):
    ax.hist(np.array(gr)[:, 3, 1], bins=45, range=(-100, 200), color=c, histtype="step", lw=2.5, label=k)
ax.set(xlabel="gradient suggested by one episode", ylabel="episodes", title="A baseline makes the advice quieter"); save()
# TODO 5 (experiment): use 100 as a constant baseline. Is the average gradient still right? What happened to the noise?
