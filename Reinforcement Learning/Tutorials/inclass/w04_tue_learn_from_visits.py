"""
Topic 2 - Week 4 Tuesday
Lose the map: learn from visits

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w04_tue_learn_from_visits.py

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
tour = g.soft_greedy()                  # Juno's usual tour: mostly sensible, sometimes it wanders
exact = g.value_of(tour)                # the answer key. Only the planner knows it, because the planner has the map.


def returns(rewards):
    # TODO 1: how much did Juno collect from each moment on? Work BACKWARD:
    #         G = reward + GAMMA * G        Return a list with one G per step, in the original order.
    G, out = 0.0, []
    for r in reversed(rewards):
        return None      # <- your code here
    return out[::-1]


def first_visits(visit):
    # TODO 2: visit is a list of (state, action, reward). Return a dictionary {state: G},
    #         using only the FIRST time each state appears.     Pattern:  if s not in seen: seen[s] = G
    seen = {}
    Gs = returns([r for s, a, r in visit])
    return None      # <- your code here


def estimate(n_visits, seed=0):
    # TODO 3: average the returns. For each state in first_visits(visit): add G to total[s] and 1 to count[s].
    rng, total, count = np.random.default_rng(seed), np.zeros(25), np.zeros(25)
    for _ in range(n_visits):
        start = int(rng.choice([s for s in range(25) if not g.end[s]]))
        visit = g.walk(tour, rng, s=start)
        return None      # <- your code here
    return total / np.maximum(count, 1)


def rmse(V):
    # TODO 4: how far is V from `exact`, typically? Miss, square, mean, square root.
    return None      # <- your code here


step(1, "Returns, backward", lambda: returns([-1, -1, 9]), lambda r: near(r, [-1 + .95 * (-1 + .95 * 9), -1 + .95 * 9, 9]), "Two lines in the loop: update G, then out.append(G). The last line turns the list around.")
step(2, "First visits only", lambda: first_visits([(3, 0, -1), (8, 0, -1), (3, 3, 9)]), lambda r: set(r) == {3, 8} and near(r[3], -1 + .95 * (-1 + .95 * 9)), "State 3 appears twice. Keep the first G.")
step(3, "Average over many visits", lambda: estimate(300), lambda V: abs(V[3] - exact[3]) < 2.5 and V.any(), "Loop over first_visits(visit).items()")
step(4, "Compare with the planner", lambda: rmse(exact + 2), lambda r: near(r, 2), "np.sqrt(np.mean(... ** 2))")

budgets = [10, 30, 100, 300, 1000, 3000]
errors = [rmse(estimate(n)) for n in budgets]
g.show(exact, "The planner (has the map):"); g.show(estimate(3000), "Juno after 3000 visits (never saw the map):")
print("\n  visits   typical error")
for n, e in zip(budgets, errors):
    print(f"  {n:>6}   {e:.2f}")
fig, ax, save = chart("w04_visits.png")
ax.loglog(budgets, errors, "o-", color=BLUE, lw=2.5, label="Juno's error"); ax.loglog(budgets, errors[0] * np.sqrt(budgets[0] / np.array(budgets)), "--", color=AMBER, label="1 / square root of visits")
ax.set(xlabel="visits", ylabel="typical error", title="Experience replaces the map, slowly"); save()
# TODO 5 (experiment): look at the chart. How many times more visits do you need to halve the error?
