"""
Topic 2 - Week 3 Wednesday
The yes/no machine: one neuron, one straight line, and the question it cannot answer

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib
Run:           python w03_wed_the_yes_no_machine.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

# Two yes/no facts about a customer:  x1 = has the app,  x2 = came this week.   Four possible customers:
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
# Who gets a coupon? A rule is four answers, one per customer, in the order above.
RULES = {"AND (both)": [0, 0, 0, 1], "OR (at least one)": [0, 1, 1, 1], "NAND (not both)": [1, 1, 1, 0], "XOR (exactly one)": [0, 1, 1, 0]}


def decide(X, w, b):
    """The perceptron: add up the evidence, then say yes or no."""
    # TODO 1: score = X @ w + b   (one matrix multiplication scores all four customers)
    #         Return 1 where the score is above 0, otherwise 0:   (score > 0).astype(int)
    return None      # <- your code here


def by_hand():
    # TODO 2: choose w1, w2 and b so that the machine computes AND. No training: think.
    #         With w = [1, 1], what must b be, so that only 1 + 1 gets above zero?
    return None      # <- your code here


def learn(X, y, rounds=50, lr=0.1):
    """Rosenblatt's rule from 1958: change the weights only when you are wrong."""
    w, b = np.zeros(2), 0.0
    for _ in range(rounds):
        for xi, yi in zip(X, y):
            miss = yi - decide(xi[None, :], w, b)[0]        # +1, 0 or -1
            # TODO 3: w moves by lr * miss * xi,  and b moves by lr * miss
            w = None      # <- your code here
            b = None      # <- your code here
            if w is None:
                return None
    return w, b


def count_solvable():
    """There are exactly 16 rules for four customers. How many can one line handle?"""
    solved = 0
    for k in range(16):
        y = np.array([(k >> i) & 1 for i in range(4)])
        # TODO 4: learn(X, y), then add 1 to solved if ALL four answers are right.   Hint: (a == y).all()
        w, b = None, None      # <- your code here
        if w is None: return None      # <- your code here
    return solved


step(1, "Decide", lambda: decide(X, np.array([1, 0]), -.5), lambda r: list(r) == [0, 0, 1, 1], "(X @ w + b > 0).astype(int)")
step(2, "AND by hand", by_hand, lambda r: list(decide(X, *r)) == [0, 0, 0, 1], "One yes must not be enough. Two must be.")
step(3, "Learn from mistakes", lambda: learn(X, np.array([0, 1, 1, 1])), lambda r: list(decide(X, *r)) == [0, 1, 1, 1], "It should learn OR.")
n = step(4, "All 16 rules", count_solvable, lambda v: v == 14, "Two of the sixteen are impossible for one line.")

fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
g = np.linspace(-.5, 1.5, 200); G = np.array([[a, c] for c in g for a in g])
print()
for ax, (name, y) in zip(axes, RULES.items()):
    y = np.array(y); w, b = learn(X, y); ok = (decide(X, w, b) == y).sum()
    print(f"  {name:<20} w = {np.round(w, 1)}, b = {b:+.1f}   {ok} of 4 right")
    ax.contourf(g, g, decide(G, w, b).reshape(200, 200), levels=[-.5, .5, 1.5], colors=["#f4f1ea", "#cfe0dc"])
    ax.scatter(*X.T, c=np.where(y == 1, "#c2571a", "#ffffff"), edgecolors="#1f4e5f", s=130, linewidths=2, zorder=3)
    ax.set(title=f"{name}\n{ok} of 4", xlabel="has the app", xticks=[0, 1], yticks=[0, 1]); ax.title.set_fontsize(10)
axes[0].set_ylabel("came this week"); fig.tight_layout(); fig.savefig("w03_one_line.png", dpi=130)
print(f"\n  One line can handle {n} of the 16 rules.   Chart saved as w03_one_line.png")
print("\nTODO 5 (write 2 or 3 sentences): look at the XOR picture. Why can no straight line ever do it? Which other rule is the 16th?")
