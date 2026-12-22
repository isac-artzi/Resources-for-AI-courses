"""
Topic 4 - Week 7 Thursday
How long should the coach wait?

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w07_thu_how_long_to_wait.py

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
from juno_kit import step, near, Gallery, chart, BLUE, AMBER, GREEN

g, GAMMA = Gallery(), 0.95
tour = g.soft_greedy(); exact = g.value_of(tour)
coach = exact + np.where(g.end, 0, 2.0)                    # a coach that is too optimistic: 2 points too high in every room


def n_step(rewards, rooms, n):
    # TODO 1: wait n steps, then ask the coach. rewards = [r0, r1, ...], rooms = [s0, s1, ..., last room].
    #         Add up  GAMMA ** k * rewards[k]  for k = 0 .. n-1 (stop earlier if the visit is over),
    #         then add GAMMA ** n * coach[rooms[n]], but only if the visit was still going on (n < len(rewards)).
    return None      # <- your code here


def surprises(rewards, rooms):
    # TODO 2: Tuesday's TD error for every step, as an array:  rewards[t] + GAMMA * V(next room) - V(room)
    #         coach is already 0 in the two rooms that end a visit, so no special case is needed.
    return None      # <- your code here


def gae(deltas, lam):
    # TODO 3: mix all waiting times (this is GAE, used by every modern actor-critic). Work backward:
    #         A = deltas[t] + GAMMA * lam * A        Return an array with one A per step.
    A, out = 0.0, np.zeros(len(deltas))
    for t in reversed(range(len(deltas))):
        return None      # <- your code here
    return out


def bias_and_spread(estimates, truth):
    # TODO 4: return two numbers:  the distance of the average from the truth, abs(mean - truth),  and the standard deviation.
    return None      # <- your code here


step(1, "Wait n steps", lambda: (n_step([-1, -1, 9], [2, 3, 3, 4], 1), n_step([-1, -1, 9], [2, 3, 3, 4], 5)),
     lambda r: near(r, (-1 + .95 * coach[3], -1 - .95 + .9025 * 9)), "min(n, len(rewards)) protects you at the end of the visit.")
step(2, "All surprises", lambda: surprises([-1, 9], [2, 3, 4]), lambda r: near(r, [-1 + .95 * coach[3] - coach[2], 9 - coach[3]]), "One line, a list inside np.array([...]).")
step(3, "Mix them", lambda: gae(np.array([1., 1, 1]), .5), lambda r: near(r, [1 + .475 * 1.475, 1.475, 1]), "Update A, then store it in out[t].")
step(4, "Bias and spread", lambda: bias_and_spread([1, 3], 5), lambda r: near(r, (3, 1)), "np.mean and np.std")

rng, visits = np.random.default_rng(0), []
while len(visits) < 4000:
    s, rooms, rewards, done = 21, [21], [], False                                     # always judge the same moment: room 21
    while not done and len(rewards) < 100:
        s, r, done = g.step(s, int(rng.choice(4, p=tour[s])), rng); rooms.append(s); rewards.append(r)
    if done:
        visits.append((rewards, rooms))
waits, table = [1, 2, 3, 5, 8, 12, 20, 100], []
print("\n  wait n steps   bias   spread   typical error with 16 visits")
for n in waits:
    b, sd = bias_and_spread([n_step(r, m, n) for r, m in visits], exact[21]); e = np.hypot(b, sd / 4); table.append((b, sd, e))
    print(f"  {n:>6}         {b:5.2f}   {sd:5.2f}    {e:5.2f}")
b, sd = bias_and_spread([gae(surprises(r, m), .8)[0] + coach[21] for r, m in visits], exact[21])
print(f"  GAE 0.8        {b:5.2f}   {sd:5.2f}    {np.hypot(b, sd / 4):5.2f}\n\n  Best waiting time in this experiment: {waits[int(np.argmin([t[2] for t in table]))]} steps")
fig, ax, save = chart("w07_wait.png")
for i, (n, c) in enumerate((("bias (trusting a wrong coach)", AMBER), ("spread (trusting luck)", GREEN), ("typical error with 16 visits", BLUE))):
    ax.plot(waits, [t[i] for t in table], "o-", color=c, lw=2.5, label=n)
ax.set(xscale="log", xlabel="steps to wait before asking the coach", ylabel="points", title="Ask too early or too late: both cost you"); save()
# TODO 5 (experiment): make the coach perfect (add 0.0 instead of 2.0). Which waiting time is best now, and why?
