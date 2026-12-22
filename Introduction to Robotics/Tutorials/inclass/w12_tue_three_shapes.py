"""
Topic 6 - Week 12 Tuesday
Three shapes, and an honest report card

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w12_tue_three_shapes.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

NAMES = ["circle", "square", "triangle"]


def one_hot(labels):
    """["circle", "triangle"] becomes [[1, 0, 0], [0, 0, 1]]"""
    # TODO 1: a list in a list, then np.array(...)
    return None      # <- your code here


def softmax(z):
    """z has one row per picture and one column per shape. Every row must add up to 1."""
    e = np.exp(z - z.max(axis=1, keepdims=True))        # subtracting the maximum only prevents huge numbers
    # TODO 2: divide each row by its sum. Use e.sum(axis=1, keepdims=True)
    return None      # <- your code here


def train(X, Y, lr=0.5, steps=300):
    """The loop that you know from last week. Only softmax is new."""
    W, b = np.zeros((X.shape[1], 3)), np.zeros(3)
    for _ in range(steps):
        miss = softmax(X.dot(W) + b) - Y
        W -= lr * (X.T.dot(miss) / len(X) + 1e-3 * W)
        b -= lr * miss.mean(axis=0)
    return W, b


def confusion(truth, said):
    """Row = what it was, column = what the model said."""
    # TODO 3: a 3 x 3 table of zeros, then + 1 for every pair (you did this in Week 7)
    return None      # <- your code here


def hardest_pair(M):
    """The largest number that is not on the diagonal. Return (was, said, how often)."""
    # TODO 4: copy M, write 0 on the diagonal (np.fill_diagonal), find the position with np.unravel_index(off.argmax(), off.shape)
    return None      # <- your code here


rng = np.random.RandomState(3)
look = lambda name, seed, dirt: jl.messy(jl.crop16(jl.picture(name, seed)), rng, dirt).ravel()
step(1, "One-hot", lambda: one_hot(["circle", "triangle"]), lambda r: r.tolist() == [[1, 0, 0], [0, 0, 1]], "1.0 if l == n else 0.0")
step(2, "Softmax", lambda: softmax(np.array([[0., 0., 0.], [100., 0., 0.]])), lambda p: np.allclose(p, [[1/3, 1/3, 1/3], [1, 0, 0]]), "e / e.sum(axis=1, keepdims=True)")
step(3, "Confusion", lambda: confusion(["circle", "square"], ["square", "square"]), lambda M: M.tolist() == [[0, 1, 0], [0, 1, 0], [0, 0, 0]], "M[NAMES.index(t), NAMES.index(s)] += 1")
step(4, "Hardest pair", lambda: hardest_pair(np.array([[9, 1, 0], [3, 7, 0], [0, 0, 9]])), lambda r: tuple(r) == ("square", "circle", 3), "Set the diagonal to 0 first.")

labels = NAMES * 12                    # every second training picture gets wrong pixels on purpose: that makes the model tougher
W, b = train(np.array([look(n, k, 0.4 * (k % 2)) for k, n in enumerate(labels)]), one_hot(labels))
truth = NAMES * 30
for title, dirt in (("clean pictures", 0), ("a bad day", .58)):
    P = softmax(np.array([look(n, 800 + k, dirt) for k, n in enumerate(truth)]).dot(W) + b)
    M = confusion(truth, [NAMES[i] for i in P.argmax(axis=1)])
    was, said, n = hardest_pair(M)
    print("\n  %-20s %3.0f%% right, average confidence %.0f%%" % (title, 100 * np.trace(M) / M.sum(), 100 * P.max(axis=1).mean()))
    print("  recall:", "  ".join("%s %.0f%%" % (a, 100 * r) for a, r in zip(NAMES, np.diag(M) / M.sum(axis=1))), "  hardest: %s taken for %s, %d times" % (was, said, n) if n else "  no mistakes")
np.savez("shape_model.npz", W=W, b=b, labels=np.array(NAMES))
fig, ax = plt.subplots(figsize=(5, 4.3)); ax.imshow(M, cmap="Oranges")
for i in range(3):
    for j in range(3):
        ax.text(j, i, M[i, j], ha="center", va="center", fontsize=17)
ax.set(xticks=range(3), yticks=range(3), xticklabels=NAMES, yticklabels=NAMES, xlabel="the model said", ylabel="it was", title="On a bad day")
fig.tight_layout(); fig.savefig("w12_report_card.png", dpi=120); print("\n  Saved w12_report_card.png, and your model as shape_model.npz")
