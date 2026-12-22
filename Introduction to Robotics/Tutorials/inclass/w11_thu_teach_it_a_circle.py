"""
Topic 6 - Week 11 Thursday
Teach it a circle: training is rolling downhill

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w11_thu_teach_it_a_circle.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import csv
import os

import numpy as np
from PIL import Image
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

def load():
    """The dataset from Tuesday. If the folder is missing, the same pictures are drawn again."""
    if os.path.exists("shapes/labels.csv"):
        rows = [r for r in csv.DictReader(open("shapes/labels.csv")) if r["label"] in ("circle", "square")]
        return [np.asarray(Image.open(r["file"]).convert("RGB")) for r in rows], [r["label"] for r in rows]
    names = ["circle"] * 10 + ["square"] * 10
    return [jl.picture(n, k % 10) for k, n in enumerate(names)], names


pictures, names = load()
X = np.array([jl.crop16(p).ravel() for p in pictures])         # one row per picture, 256 numbers from 0 to 1
y = np.array([1.0 if n == "square" else 0.0 for n in names])    # square = 1, circle = 0


def sigmoid(z):
    # TODO 1: 1 / (1 + e to the power of -z). Use np.exp
    return None      # <- your code here


def loss(p, y):
    """Cross-entropy: small when p is close to y, very large when the model is sure and wrong."""
    # TODO 2: the mean of  -( y * log(p) + (1 - y) * log(1 - p) )
    return None      # <- your code here


def gradient(X, p, y):
    """For every weight: which way is up? Return (slopes for the 256 weights, slope for b)."""
    # TODO 3: miss = p - y       X.T.dot(miss) / len(y)   and   miss.mean()
    return None      # <- your code here


def train(X, y, lr=0.03, steps=300):
    w, b, history = np.zeros(X.shape[1]), 0.0, []
    for _ in range(steps):
        p = sigmoid(X.dot(w) + b)
        history.append(loss(p, y))
        # TODO 4: get the slopes with gradient(X, p, y), and take a small step AGAINST them:  w = w - lr * slope_w
        break      # <- your code here
    return w, b, history


step(1, "Sigmoid", lambda: [sigmoid(0), sigmoid(100)], lambda r: np.allclose(r, [.5, 1]), "1 / (1 + np.exp(-z))")
step(2, "Loss", lambda: loss(np.array([.5, .5]), np.array([1, 0])), lambda v: abs(v - .6931) < .001, "np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))")
step(3, "Gradient", lambda: gradient(np.array([[1., 2.], [3., 4.]]), np.array([1., 0.]), np.array([0., 0.])), lambda g: np.allclose(g[0], [.5, 1]) and g[1] == .5, "miss = p - y")
w, b, history = step(4, "Train", lambda: train(X, y), lambda r: len(r[2]) == 300 and r[2][-1] < .4, "Remove the break when your three lines are there.")

print("\n  loss: %.3f at the start, %.3f after 100 steps, %.3f after 300 steps" % (history[0], history[100], history[-1]))
good, new = 0, [("circle", 0.0), ("square", 1.0)] * 15
for k, (n, t) in enumerate(new):
    good += (sigmoid(jl.crop16(jl.picture(n, 700 + k)).ravel().dot(w) + b) > .5) == (t == 1)
print("  30 new pictures: %d right" % good)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.8))
ax[0].plot(history, color="#c2571a", lw=2.5); ax[0].set(xlabel="step", ylabel="loss", title="Rolling downhill")
m = abs(w).max(); ax[1].imshow(w.reshape(16, 16), cmap="PuOr", vmin=-m, vmax=m); ax[1].set(title="The weights: orange-brown says circle,\npurple says square", xticks=[], yticks=[])
fig.tight_layout(); fig.savefig("w11_weights.png", dpi=120); print("  Chart saved as w11_weights.png")
