"""
Topic 2 - Week 4 Wednesday
The network that learns: backpropagation in matrix form

Work in pairs, 30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib
Run:           python w04_wed_the_network_that_learns.py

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

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float); y = np.array([[0], [1], [1], [0]], dtype=float)
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def start(scale=1.0, hidden=4, seed=1):
    """Random starting weights. scale says how large they are."""
    r = np.random.default_rng(seed)
    return [scale * r.normal(size=(2, hidden)), np.zeros(hidden), scale * r.normal(size=(hidden, 1)), np.zeros(1)]


def forward(P):
    W1, b1, W2, b2 = P
    # TODO 1: H = np.tanh(X @ W1 + b1)   then   p = sigmoid(H @ W2 + b2).   Return (H, p).
    H = None      # <- your code here
    return None      # <- your code here


def loss(P):
    """Binary cross-entropy: a confident wrong answer costs a lot. A coin flip costs 0.693."""
    p = np.clip(forward(P)[1], 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def backward(P):
    """Blame flows backward, one layer at a time. Each gradient has the shape of its weight."""
    W1, b1, W2, b2 = P; H, p = forward(P); n = len(X)
    # TODO 2: at the output, sigmoid and cross-entropy simplify to   D2 = (p - y) / n     shape (4, 1)
    D2 = None      # <- your code here
    if D2 is None:
        return None
    # TODO 3: pass the blame through W2 and through the bend:   D1 = (D2 @ W2.T) * (1 - H ** 2)     shape (4, 4)
    D1 = None      # <- your code here
    if D1 is None:
        return None
    # TODO 4: blame for a weight = what came in, transposed, times the blame:   X.T @ D1   and   H.T @ D2
    #         Return [gradient of W1, D1.sum(0), gradient of W2, D2.sum(0)]
    return None      # <- your code here


def nudge_check(P, h=1e-5):
    """Week 1 again: measure every slope by nudging, and compare. Returns the largest disagreement."""
    worst, G = 0, backward(P)
    for A, g in zip(P, G):
        for i in np.ndindex(A.shape):
            keep = A[i]; A[i] = keep + h; up = loss(P); A[i] = keep - h; down = loss(P); A[i] = keep
            worst = max(worst, abs((up - down) / (2 * h) - g[i]))
    return worst


def train(lr=1.0, steps=2000, **kw):
    P, hist = start(**kw), []
    for _ in range(steps):
        P = [A - lr * g for A, g in zip(P, backward(P))]; hist.append(loss(P))
    return P, hist


step(1, "Forward", lambda: forward(start()), lambda r: r[0].shape == (4, 4) and r[1].shape == (4, 1), "tanh for the hidden layer, sigmoid at the end")
P0 = start()
step(2, "Blame at the output", lambda: backward(P0) if backward(P0) is not None else None, None, "D2 first; then TODO 3 and 4. This check passes when all three are done.")
step(3, "Blame through the layer", lambda: [g.shape for g in backward(P0)], lambda s: s == [A.shape for A in P0], "Each gradient must have the shape of its weight.")
step(4, "Prove it", lambda: nudge_check(P0) + 1e-15, lambda e: e < 1e-7, "The nudge test disagrees. Look at the transposes and at 1 - H ** 2.")

P, h = train()
print("\n  after training, the network answers:", forward(P)[1].ravel().round(2), "  wanted: 0 1 1 0")
fig, ax = plt.subplots(figsize=(7.4, 4)); print("\n  experiment                      loss after 2,000 steps")
for name, kw, c in [("normal start, lr 1.0", {}, "#1f4e5f"), ("all weights zero", {"scale": 0.0}, "#a01c1c"),
                    ("timid: lr 0.01", {"lr": .01}, "#8aa5ad"), ("huge weights (x 20)", {"scale": 20.0}, "#c2571a")]:
    hist = train(**kw)[1]; ax.plot(hist, color=c, lw=2.2, label=name); print(f"  {name:<30}  {hist[-1]:.4f}")
ax.axhline(np.log(2), color="#999", ls=":", lw=1); ax.text(1990, .71, "0.693 = a coin flip", ha="right", fontsize=9)
ax.set(xlabel="step", ylabel="loss", title="Same network, four different starts", ylim=(0, 1.5)); ax.legend(); fig.tight_layout()
fig.savefig("w04_four_starts.png", dpi=130); print("\n  Chart saved as w04_four_starts.png")
print("\nTODO 5 (write 2 or 3 sentences): why does the all-zero start never leave 0.693? (What is different between two hidden neurons that start equal?)")
