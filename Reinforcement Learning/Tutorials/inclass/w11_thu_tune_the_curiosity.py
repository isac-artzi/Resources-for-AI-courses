"""
Topic 5 - Week 11 Thursday
Tune the curiosity: choosing C and the budget

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w11_thu_tune_the_curiosity.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import time
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, near, chart, TicTacToe as T, tree_agent, perfect_moves, BLUE, AMBER, GREEN

# tree_agent(sims=100, C=1.4) from the kit is Tuesday's search. It returns a function: agent(T, board, player, rng) -> move


def test_positions(n, rng):
    # A fair exam: positions where a mistake is possible.
    out = []
    while len(out) < n:
        b, p = T.empty, 1
        for _ in range(int(rng.integers(1, 5))):
            b = T.play(b, int(rng.choice(T.moves(b))), p); p = -p
        # TODO 1: keep the position only if the game is not over AND not every move is perfect:
        #         if not T.over(b) and len(perfect_moves(b, p)) < len(T.moves(b)): add (b, p) to out
        return None      # <- your code here
    return out


def accuracy(agent, positions, rng):
    # TODO 2: in which share of the positions does the agent play a perfect move?
    #         right = agent(T, b, p, rng) in perfect_moves(b, p)       Return the average (np.mean of a list).
    return None      # <- your code here


def margin(share, n):
    # TODO 3: half width of the 95% interval for a share:   1.96 * sqrt( share * (1 - share) / n )
    return None      # <- your code here


def cheapest(budgets, scores, goal):
    # TODO 4: the smallest budget whose score reaches the goal, or -1. (You wrote this in Week 4, with a different name.)
    return None      # <- your code here


rng = np.random.default_rng(0)
exam = step(1, "A fair exam", lambda: test_positions(150, rng), lambda r: len(r) == 150 and all(len(perfect_moves(*x)) < len(T.moves(x[0])) for x in r), "out.append((b, p))")
step(2, "Accuracy", lambda: accuracy(lambda G, b, p, r: perfect_moves(b, p)[0], exam, rng), lambda r: near(r, 1), "A list of True / False has a mean.")
step(3, "Margin", lambda: margin(.5, 100), lambda r: near(r, .098), "np.sqrt")
step(4, "Cheapest budget", lambda: (cheapest([1, 2, 3], [.1, .8, .9], .8), cheapest([1], [0], 1)), lambda r: tuple(r) == (2, -1), "Return inside the loop.")

Cs, budgets = [0, .3, .7, 1.4, 3, 10], [15, 60, 240]
print("\n  share of perfect moves (150 positions, +/- up to 8%)\n  C        " + "".join(f"{b:>5} games" for b in budgets))
table = np.zeros((len(Cs), len(budgets)))
for i, C in enumerate(Cs):
    table[i] = [accuracy(tree_agent(b, C), exam, np.random.default_rng(1)) for b in budgets]
    print(f"  {C:<7}  " + "".join(f"{v:>10.0%} " for v in table[i]))
more, scores, times = [8, 15, 30, 60, 120, 240, 480], [], []
for b in more:
    t = time.time(); scores.append(accuracy(tree_agent(b, 1.4), exam, np.random.default_rng(2))); times.append((time.time() - t) / 150 * 1000)
print(f"\n  Cheapest budget for 90% perfect moves (C = 1.4): {cheapest(more, scores, .9)} games, about {times[more.index(cheapest(more, scores, .9))] if .9 <= max(scores) else 0:.0f} ms per move")
fig, ax, save = chart("w11_tune.png")
for j, c in enumerate((AMBER, GREEN, BLUE)):
    ax.errorbar(range(len(Cs)), table[:, j], margin(table[:, j], 150), color=c, lw=2, marker="o", capsize=4, label=f"{budgets[j]} games")
ax.set(xticks=range(len(Cs)), xticklabels=Cs, xlabel="C (curiosity)", ylabel="share of perfect moves", ylim=(0, 1.05), title="How curious should the search be?"); save()
# TODO 5 (discuss): look at the margins. Which values of C can you really tell apart with 150 positions?
