"""
Topic 2 - Week 4 Thursday
How many visits are enough?

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w04_thu_how_many_visits.py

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
tour, rooms = g.soft_greedy(), [s for s in range(25) if not g.end[s]]
exact = g.value_of(tour)


def one_hot(s, n=25):
    # TODO 1: preprocessing. Room 7 is not "more" than room 3, so a learner must not read it as a size.
    #         Return n zeros with a single 1 at position s.
    return None      # <- your code here


def interval(errors):
    # TODO 2: ten seeds give ten errors. Return (mean, half width of the 95% confidence interval).
    #         half width = 2.262 * standard deviation (ddof=1) / square root of 10.    2.262 is Student's t for 10 values.
    errors = np.asarray(errors)
    return None      # <- your code here


def enough(budgets, means, halves, goal):
    # TODO 3: return the first budget where even the pessimistic end (mean + half) is below goal. None fits? Return -1.
    return None      # <- your code here


def control(visits=20000, seed=0):
    """Monte Carlo control with exploring starts: start anywhere, with any action, then follow the current policy."""
    rng, Q, N = np.random.default_rng(seed), np.zeros((25, 4)), np.zeros((25, 4))
    policy = rng.integers(0, 4, 25)
    for _ in range(visits):
        visit = g.walk(np.eye(4)[policy], rng, s=int(rng.choice(rooms)), a=int(rng.integers(4)), limit=40)
        G = 0.0
        for s, a, r in reversed(visit):
            G = r + GAMMA * G
            # TODO 4: three lines. Count the visit, move Q toward G by the running average, improve the policy:
            #         N[s, a] += 1
            #         Q[s, a] += (G - Q[s, a]) / N[s, a]
            #         policy[s] = the action with the highest Q in this room
            return None      # <- your code here
    return policy


def learn(budget, seed):
    """Monte Carlo evaluation written as a linear model on one-hot rooms."""
    rng, w, n = np.random.default_rng(seed), np.zeros(25), np.zeros(25)
    for _ in range(budget):
        G = 0.0
        for s, a, r in reversed(g.walk(tour, rng, s=int(rng.choice(rooms)))):
            G = r + GAMMA * G; x = one_hot(s); n += x; w += x * (G - w @ x) / n[s]
    return np.sqrt(np.mean((w - exact) ** 2))


step(1, "One-hot rooms", lambda: one_hot(2, 4), lambda r: near(r, [0, 0, 1, 0]), "np.zeros(n), then set one position.")
step(2, "95% interval", lambda: interval(np.arange(10.)), lambda r: near(r, (4.5, 2.262 * np.arange(10).std(ddof=1) / 10 ** .5)), "Do not forget ddof=1.")
step(3, "First budget that is enough", lambda: (enough([10, 100], [3, 1], [1, .2], 2), enough([10], [3], [1], 2)), lambda r: tuple(r) == (100, -1), "Return inside the loop, and -1 after it.")
print("   ... control needs 20,000 visits (about 10 seconds)")
pi = step(4, "Improve while learning", control, lambda p: g.value_of(np.eye(4)[p])[g.start] > -4, "Three lines, in the order of the comment.")

budgets, means, halves = [10, 30, 100, 300, 1000], [], []
print("\n  visits   mean error   95% interval (10 seeds)")
for b in budgets:
    m, h = interval([learn(b, seed) for seed in range(10)]); means.append(m); halves.append(h)
    print(f"  {b:>6}   {m:6.2f}       {m - h:.2f} to {m + h:.2f}")
print(f"\n  To be 95% sure that the error is below 1 point, budget {enough(budgets, means, halves, 1.0)} visits.")
g.show(pi, "Juno's own policy, learned without a map:")
print(f"\n  value from the start room: Juno {g.value_of(np.eye(4)[pi])[20]:.2f}, planner {g.solve()[20]:.2f}")
fig, ax, save = chart("w04_enough.png")
ax.errorbar(budgets, means, halves, color=BLUE, lw=2.5, capsize=5, label="mean error with 95% interval"); ax.axhline(1, color=AMBER, ls="--", label="what the client accepts")
ax.set(xscale="log", xlabel="visits", ylabel="typical error", title="How much experience is enough?"); save()
