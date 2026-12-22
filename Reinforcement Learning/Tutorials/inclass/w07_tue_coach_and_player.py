"""
Topic 4 - Week 7 Tuesday
Coach and player: actor meets critic

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w07_tue_coach_and_player.py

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

g, GAMMA = Gallery(), 0.95
# The PLAYER (actor) has a table theta[room, action] of scores.   The COACH (critic) has a table V[room] of expectations.


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def surprise(V, s, r, s2, done):
    # TODO 1: the coach's surprise, called the TD error.
    #         What happened:  r + GAMMA * V[s2]   (only r if done)        What the coach expected:  V[s]
    #         Return happened - expected.
    return None      # <- your code here


def coach_learns(V, s, delta, rate=0.1):
    # TODO 2: the coach corrects its expectation:  V[s] += rate * delta       Return V[s].
    return None      # <- your code here


def player_learns(theta, s, a, delta, rate=0.05):
    # TODO 3: the player makes the action more likely if the coach was positively surprised, less likely if negatively.
    #         theta[s] += rate * delta * ((1 at a, 0 elsewhere) - softmax(theta[s]))        Return theta[s].
    return None      # <- your code here


def train(seed, visits=1500):
    rng, theta, V, log = np.random.default_rng(seed), np.zeros((25, 4)), np.zeros(25), []
    for _ in range(visits):
        s, done, total, steps = g.start, False, 0.0, 0
        while not done and steps < 100:
            a = int(rng.choice(4, p=softmax(theta[s]))); s2, r, done = g.step(s, a, rng)
            # TODO 4: three lines: compute delta, let the coach learn, let the player learn. Juno learns at EVERY step.
            return None      # <- your code here
            s, total, steps = s2, total + r, steps + 1
        log.append(total)
    return theta, V, np.array(log)


def without_coach(seed, visits=1500, rate=0.01):
    """REINFORCE from Week 5: wait until the visit is over, then learn from the total."""
    rng, theta, log = np.random.default_rng(seed), np.zeros((25, 4)), []
    for _ in range(visits):
        visit = g.walk(np.array([softmax(t) for t in theta]), rng); G = 0.0
        for s, a, r in reversed(visit):
            G = r + GAMMA * G; theta[s] += rate * G * (np.eye(4)[a] - softmax(theta[s]))
        log.append(sum(r for _, _, r in visit))
    return np.array(log)


V0 = np.arange(25.)
step(1, "Surprise", lambda: (surprise(V0, 3, -1, 8, False), surprise(V0, 3, 9, 4, True)), lambda r: near(r, (-1 + .95 * 8 - 3, 6)), "After the last step there is no V[s2].")
step(2, "The coach learns", lambda: coach_learns(np.zeros(25), 3, 2.0), lambda r: near(r, .2), "Two lines.")
step(3, "The player learns", lambda: player_learns(np.zeros((25, 4)), 0, 1, 2.0), lambda r: near(r, [-.025, .075, -.025, -.025]), "np.eye(4)[a] - softmax(theta[s])")
theta, V, log = step(4, "Learn at every step", lambda: train(0), lambda r: r[2][-200:].mean() > -6, "surprise first, before V changes.")

smooth = lambda x: np.convolve(x, np.ones(50) / 50, "valid")
A = np.array([train(s)[2] for s in range(3)]); B = np.array([without_coach(s) for s in range(3)])
g.show(theta.argmax(1), "The player's favorite move in every room:")
print("\n  average reward per visit (3 seeds)     first 300 visits    last 300 visits")
print(f"  with a coach (actor-critic)            {A[:, :300].mean():>8.1f}           {A[:, -300:].mean():>8.1f}")
print(f"  without a coach (REINFORCE)            {B[:, :300].mean():>8.1f}           {B[:, -300:].mean():>8.1f}")
fig, ax, save = chart("w07_coach.png")
for d, c, n in ((A, BLUE, "with a coach"), (B, AMBER, "without a coach")):
    for row in d:
        ax.plot(smooth(row), color=c, lw=1.2, alpha=.7, label=n if row is d[0] else None)
ax.set(xlabel="visits", ylabel="reward per visit", title="A coach speaks after every step"); save()
# TODO 5 (experiment): give the coach a rate of 0.0 (it never learns). What is left of the method?
