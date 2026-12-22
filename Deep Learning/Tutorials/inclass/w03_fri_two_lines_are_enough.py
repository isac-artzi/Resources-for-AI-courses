"""
Topic 2 - Week 3 Friday
Two lines are enough: a hidden layer solves XOR

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy
Run:           python w03_fri_two_lines_are_enough.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)      # 4 customers, 2 facts:  shape (4, 2)
xor = np.array([[0], [1], [1], [0]])                             # coupon for exactly one: shape (4, 1)


def relu(z):
    """The simplest useful bend: negative becomes 0, positive stays."""
    # TODO 1: one call to np.maximum
    return None      # <- your code here


def layer(H, W, b):
    # TODO 2: every layer of every network in this course starts with this line:   H @ W + b
    return None      # <- your code here


def shapes(sizes, batch):
    """The shape of every W, b and output for layer sizes such as [2, 3, 1]."""
    rows = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        # TODO 3: append a tuple of three shapes:  W is (n_in, n_out),  b is (n_out,),  the output is (batch, n_out)
        pass
    return rows or None


# Two neurons, two lines. h1 counts how many facts are true. h2 wakes up only when BOTH are true.
W1 = np.array([[1., 1.], [1., 1.]]); b1 = np.array([0., -1.])


def output_weights():
    # TODO 4: the output is  h1 * v1 + h2 * v2.  Choose v1 and v2 so that the answers are 0, 1, 1, 0.
    #         Write h1 and h2 for the four customers on paper first.
    return None      # <- your code here


step(1, "Bend", lambda: relu(np.array([-2., 0., 3.])), lambda r: list(r) == [0, 0, 3], "np.maximum(0, z)")
step(2, "One layer", lambda: layer(X, W1, b1), lambda r: r.shape == (4, 2) and r[3, 1] == 1, "H @ W + b")
step(3, "Shapes", lambda: shapes([2, 3, 1], 4), lambda r: r == [((2, 3), (3,), (4, 3)), ((3, 1), (1,), (4, 1))], "One row per layer.")
V = step(4, "Two lines, one answer", output_weights, lambda v: np.array_equal(relu(layer(X, W1, b1)) @ v, xor), "Reward one fact, punish having both twice as much.")

H = relu(layer(X, W1, b1))
print("\n  customer   hidden (h1, h2)   answer   wanted")
for xi, h, o, t in zip(X, H, H @ V, xor):
    print(f"  {xi.astype(int)}      {h}          {o[0]:.0f}        {t[0]}")
print("\n  Without the bend (no relu), the same weights give:", ((X @ W1 + b1) @ V).ravel(), " <- a straight line again")
sizes = [14, 64, 32, 1]
total = sum(np.prod(w) + b[0] for w, b, _ in shapes(sizes, 256))
print(f"\n  An Income-Insight sized network {sizes}, 256 people at a time:")
for w, b, o in shapes(sizes, 256):
    print(f"    W {str(w):<10} b {str(b):<7} output {o}")
print(f"    {total:,} numbers to learn")
print("\nTODO 5 (write 2 or 3 sentences): what did the hidden layer do to the four points, so that one line became enough? What would go wrong without the bend?")
