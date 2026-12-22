"""
Topic 6 - Week 15 Tuesday
Two robots, one charger

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w15_tue_two_robots.py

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

# The museum buys a second robot, Rio. Both need the same charger. Each morning each robot chooses: 0 = SHARE or 1 = GRAB.
# PAY[mine][theirs] = what I get.
PAY = np.array([[3., 0.],               # I share:  both share 3, the other grabs 0
                [5., 1.]])              # I grab :  the other shares 5, both grab 1


def rewards(a, b):
    # TODO 1: return two numbers: what Juno gets (it played a) and what Rio gets (it played b).
    #         For Rio, "mine" is b and "theirs" is a.
    return None      # <- your code here


def learn(Q, action, reward, rate=0.05):
    # TODO 2: there is only one state, so Q is just two numbers:   Q[action] += rate * (reward - Q[action])      Return Q.
    return None      # <- your code here


def choose(Q, heat, rng):
    """Softmax choice: mostly the better action, sometimes the other one."""
    p = 1 / (1 + np.exp((Q[0] - Q[1]) / heat)); return int(rng.random() < p), p


def best_reply(p_other_grabs):
    # TODO 3: the other robot grabs with this probability. Which action gives ME more on average? Return 0 or 1.
    #         Average for action a:   (1 - p) * PAY[a, 0] + p * PAY[a, 1]
    return None      # <- your code here


def mornings(rounds, seed, rio_learns=True, heat=0.4):
    rng, J, R, log = np.random.default_rng(seed), np.array([3., 3.]), np.array([3., 3.]), []
    for _ in range(rounds):
        (a, pj), (b, pr) = choose(J, heat, rng), choose(R, heat, rng)
        if not rio_learns:
            b, pr = int(rng.random() < .1), .1                       # frozen Rio: friendly, shares 90% of the time
        # TODO 4: three lines: get both rewards, let Juno learn, and let Rio learn only if rio_learns.
        return None      # <- your code here
        log.append((pj, pr, rj + rr))
    return np.array(log)


step(1, "Two rewards", lambda: rewards(0, 1), lambda r: tuple(r) == (0, 5), "PAY[row, column]")
step(2, "Learn", lambda: learn(np.array([0., 2.]), 1, 4.0), lambda r: near(r, [0, 2.1]), "Two lines.")
step(3, "Best reply", lambda: [best_reply(p) for p in (0, .5, 1)], lambda r: r == [1, 1, 1], "Grabbing is better against EVERY partner. That is the trap.")
both = step(4, "Two learners", lambda: mornings(3000, 0), lambda r: r.shape == (3000, 3) and r[-500:, 0].mean() > .6, "rewards(a, b) returns two numbers.")
frozen = mornings(3000, 0, rio_learns=False)
print("\n                         Juno grabs   Rio grabs   total for the museum (best: 6)")
for n, d in (("Rio is frozen", frozen), ("both learn, first 100", both[:100]), ("both learn, last 500", both[-500:])):
    print(f"  {n:<22}  {d[-500:, 0].mean():>5.0%}        {d[-500:, 1].mean():>5.0%}       {d[-500:, 2].mean():.1f}")


def hide_and_seek(rounds=6000, seed=1, heat=.25, rate=.02):
    """Matching pennies. Rio hides left or right, Juno seeks. What one wins, the other loses."""
    rng, J, R, path = np.random.default_rng(seed), np.array([.4, 0.]), np.zeros(2), []
    for _ in range(rounds):
        (a, pj), (b, pr) = choose(J, heat, rng), choose(R, heat, rng); r = 1.0 if a == b else -1.0
        for k in (0, 1):                                            # each robot also imagines the action it did not take
            learn(J, k, 1.0 if k == b else -1.0, rate); learn(R, k, -1.0 if k == a else 1.0, rate)
        path.append((pj, pr))
    return np.array(path)


import matplotlib.pyplot as plt
path = hide_and_seek(); fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4)); k = np.ones(50) / 50
for d, c, n in ((frozen, GREEN, "Rio frozen"), (both, BLUE, "both learn")):
    ax.plot(np.convolve(d[:, 2], k, "valid"), color=c, lw=2, label=n)
ax.set(xlabel="mornings", ylabel="total reward", ylim=(0, 7), title="Sharing the charger"); ax.legend(frameon=False)
bx.plot(path[:, 0], path[:, 1], color=AMBER, lw=.8); bx.plot(.5, .5, "o", color=BLUE, ms=9); bx.text(.52, .52, "equilibrium")
bx.set(xlabel="Juno looks right", ylabel="Rio hides right", xlim=(0, 1), ylim=(0, 1), title="Hide and seek: they chase each other"); fig.tight_layout(); fig.savefig("w15_two_robots.png", dpi=130)
print("\nChart saved as w15_two_robots.png")
# TODO 5 (experiment): change ONE number in PAY so that both robots learn to share. You are now designing the rules, not the robot.
