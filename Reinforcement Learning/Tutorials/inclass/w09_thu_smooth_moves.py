"""
Topic 4 - Week 9 Thursday
Smooth moves: the brain of a SAC actor

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w09_thu_smooth_moves.py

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

LIMIT = 2.0                             # Juno's motor accepts any number between -2 and 2 (as in Pendulum-v1)


def squash(u):
    # TODO 1: a network can output any number u. Bring it into the motor's range:  LIMIT * tanh(u)
    return None      # <- your code here


def log_prob(u, mean, log_std):
    # TODO 2: the log density of the squashed action. Two parts:
    #         normal part:  -0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)      with std = np.exp(log_std)
    #         squash part:  subtract  np.log(LIMIT * (1 - np.tanh(u) ** 2) + 1e-9)     (squeezing the space makes it denser)
    return None      # <- your code here


def act(obs, W, b):
    # TODO 3: the service. Pendulum sends 3 numbers. If len(obs) != 3:  raise ValueError(f"expected 3 numbers, got {len(obs)}")
    #         Otherwise: mean = W @ obs + b, and return squash(mean) as a float. When we SERVE, we do not roll dice.
    return None      # <- your code here


def tune(log_alpha, logp, target, rate=0.02):
    # TODO 4: automatic curiosity. Entropy is about -logp. If it is below the target, alpha must grow. If above, shrink.
    #         Return  log_alpha + rate * (target - entropy)      with entropy = -np.mean(logp)
    return None      # <- your code here


def message(obs):
    try:
        return act(obs, np.array([1., 0, 0]), 0.0)
    except ValueError as e:
        return str(e)


step(1, "Squash", lambda: squash(np.array([0., 100, -100])), lambda r: near(r, [0, 2, -2]), "np.tanh")
grid = np.linspace(-6, 6, 200001)
step(2, "Log density", lambda: log_prob(grid, .3, -.5), lambda lp: abs(np.sum(np.exp(lp[:-1]) * np.diff(LIMIT * np.tanh(grid))) - 1) < 1e-3, "If you forget the squash part, the probabilities do not add up to 1.")
step(3, "A polite service", lambda: (message([.5, 0, 0]), message([1, 2])), lambda r: near(r[0], 2 * np.tanh(.5)) and r[1] == "expected 3 numbers, got 2", "In FastAPI this ValueError becomes a clear 422 answer.")
step(4, "Automatic alpha", lambda: (tune(0., np.array([-1.]), 2.), tune(0., np.array([-3.]), 2.)), lambda r: r[0] > 0 > r[1], "entropy = -np.mean(logp)")

# How hard should Juno push to swing the bell? There is a small bump near -1 and the real peak near +1.
reward = lambda x: 0.6 * np.exp(-((x + 1.0) / .35) ** 2) + 1.5 * np.exp(-((x - 1.0) / .5) ** 2)
slope = lambda x, h=1e-4: (reward(x + h) - reward(x - h)) / (2 * h)


def train(alpha, seed, rounds=1500, auto=False, target=0.2):
    rng, m, ls, la = np.random.default_rng(seed), -.55, -1.6, np.log(alpha)         # it starts on the wrong side
    for _ in range(rounds):
        e = rng.normal(size=64); u = m + np.exp(ls) * e; t = np.tanh(u); al = np.exp(la)
        dR = slope(LIMIT * t) * LIMIT * (1 - t ** 2); m += .02 * np.mean(dR - al * 2 * t); ls += .02 * np.mean((dR - al * 2 * t) * np.exp(ls) * e + al)
        ls = np.clip(ls, -4, 1); lp = log_prob(u, m, ls)
        if auto:
            la = tune(la, lp, target)
    return reward(LIMIT * np.tanh(m)), reward(LIMIT * t).mean(), np.exp(la), m


print("\n  setting           found the real peak   reward when serving   reward while training   final alpha")
rows = []
for name, al, auto in (("alpha 0.01", .01, False), ("alpha 0.5", .5, False), ("automatic", .5, True)):
    out = np.array([train(al, s, auto=auto) for s in range(20)]); rows.append((name, out))
    print(f"  {name:<16}  {np.mean(out[:, 3] > 0):>6.0%}                {out[:, 0].mean():.2f}                  {out[:, 1].mean():.2f}                    {out[:, 2].mean():.2f}")
x = np.linspace(-2, 2, 300); fig, ax, save = chart("w09_smooth.png"); ax.plot(x, reward(x), color="#8a90a0", lw=2.5, label="reward for each push")
for (name, out), c, dy in zip(rows, (RED, AMBER, GREEN), (.0, .06, .12)):
    a = LIMIT * np.tanh(out[:, 3]); ax.scatter(a, reward(a) + dy, color=c, s=40, alpha=.6, label=name, zorder=3)
ax.set(xlabel="push", ylabel="reward", title="Where 20 agents ended up"); save()
# TODO 5 (discuss): which setting would you ship? Which would you use for the first hour of training?
