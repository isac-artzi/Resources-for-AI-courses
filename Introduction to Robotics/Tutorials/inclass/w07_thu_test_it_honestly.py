"""
Topic 4 - Week 7 Thursday
Test it honestly: training, testing, and who gets confused with whom

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w07_thu_test_it_honestly.py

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

NAMES = ["hand", "chair", "shoe"]
rng = np.random.RandomState(0)
y = [NAMES[k % 3] for k in range(90)]
# real pictures are never clean, so we disturb every mask a little
X = [jl.messy(jl.crop16(jl.picture(name, seed)), rng, 0.6).ravel() for seed, name in enumerate(y)]


def split(X, y, share=0.7, seed=1):
    """Shuffle, then cut. Return X_train, y_train, X_test, y_test."""
    order = np.random.RandomState(seed).permutation(len(X))
    cut = int(round(len(X) * share))
    # TODO 1: order[:cut] are the positions for training, order[cut:] are the positions for the test
    return None      # <- your code here


def nearest(x, examples, labels):
    return labels[int(np.argmin(np.linalg.norm(np.array(examples) - x, axis=1)))]


def score(X_some, y_some):
    """Accuracy of the nearest neighbor method, which knows only the training pictures."""
    # TODO 2: predict every x in X_some with nearest(x, X_train, y_train), and return the share that is right
    return None      # <- your code here


def confusion(truth, predicted):
    """A 3 x 3 table. Row = what it was, column = what the robot said."""
    M = np.zeros((3, 3), dtype=int)
    for t, p in zip(truth, predicted):
        # TODO 3: add 1 in the row of t and the column of p. NAMES.index(t) gives the row
        pass      # <- your code here
    return M


def recall(M):
    """For each row: the share that lies on the diagonal. 'Of all real hands, how many did it find?'"""
    # TODO 4: np.diag(M) divided by the row sums
    return None      # <- your code here


parts = step(1, "Split", lambda: split(X, y), lambda r: len(r) == 4 and len(r[0]) == 63 and len(r[3]) == 27, "[X[i] for i in order[:cut]] ... and so on, four lists")
X_train, y_train, X_test, y_test = parts
step(2, "Score", lambda: score(X_train, y_train), lambda s: s == 1.0, "Known pictures must give exactly 1.0: every picture is its own nearest neighbor.")
step(3, "Confusion", lambda: confusion(["hand", "hand", "shoe"], ["hand", "chair", "shoe"]), lambda M: M.tolist() == [[1, 1, 0], [0, 0, 0], [0, 0, 1]], "M[row, column] += 1")
step(4, "Recall", lambda: recall(np.array([[1, 1, 0], [0, 4, 0], [0, 1, 3]])), lambda r: np.allclose(r, [.5, 1, .75]), "np.diag(M) / M.sum(axis=1)")

print("\n  Known pictures: %.0f%%    hidden pictures: %.0f%%" % (100 * score(X_train, y_train), 100 * score(X_test, y_test)))
M = confusion(y_test, [nearest(x, X_train, y_train) for x in X_test])
for name, r in zip(NAMES, recall(M)):
    print("  recall of %-6s %.0f%%" % (name, 100 * r))
fig, ax = plt.subplots(figsize=(5, 4.4))
ax.imshow(M, cmap="Oranges")
for i in range(3):
    for j in range(3):
        ax.text(j, i, M[i, j], ha="center", va="center", fontsize=18)
ax.set(xticks=range(3), yticks=range(3), xticklabels=NAMES, yticklabels=NAMES, xlabel="the robot said", ylabel="it was", title="Hidden pictures only")
fig.tight_layout(); fig.savefig("w07_confusion.png", dpi=120); print("  Table saved as w07_confusion.png")
