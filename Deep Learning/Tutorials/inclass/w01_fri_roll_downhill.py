"""
Topic 1 - Week 1 Friday
Roll downhill: gradient descent and the size of a step

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib
Run:           python w01_fri_roll_downhill.py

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
from saguaro_data import step, daily_sales

d = daily_sales().iloc[:120:4]
x = ((d["temp_f"] - d["temp_f"].mean()) / 10).to_numpy()
y = (d["sales"] / 100).to_numpy()


def loss(w, b):
    return np.mean((b + w * x - y) ** 2)


def slopes(w, b):
    """Wednesday's work: how the loss reacts to w and to b."""
    miss = b + w * x - y
    return np.mean(2 * miss * x), np.mean(2 * miss)


def one_step(w, b, lr):
    # TODO 1: get gw, gb from slopes(w, b). Move each number AGAINST its slope: new = old - lr * slope.
    #         Return (new_w, new_b).
    gw, gb = slopes(w, b)
    return None      # <- your code here


def train(lr, steps):
    """Return the final w, the final b, and the list of losses, one per step."""
    w, b, history = 0.0, 0.0, []
    for _ in range(steps):
        # TODO 2: take one step, then append loss(w, b) to history. Two lines.
        pass      # <- your code here
    return (w, b, history) if history else None


def formula():
    """Least squares from AIT-104: the exact answer, in one jump."""
    # TODO 3: w = sum((x - xm) * (y - ym)) / sum((x - xm) ** 2)   and   b = ym - w * xm.   Return (w, b).
    xm, ym = x.mean(), y.mean()
    w = None      # <- your code here
    return None      # <- your code here


def verdict(history):
    # TODO 4: compare the last loss with the first one. Return "diverges" if it grew, otherwise "converges".
    return None      # <- your code here


step(1, "One step", lambda: one_step(0.0, 0.0, 0.1), lambda r: loss(*r) < loss(0, 0), "Subtract lr * slope. A plus sign walks uphill.")
w, b, h = step(2, "Many steps", lambda: train(0.1, 200), lambda r: len(r[2]) == 200 and r[2][-1] < r[2][0] and abs(r[2][-1] - r[2][-2]) < 1e-6, "Update w and b, then record the loss.")
fw, fb = step(3, "The formula", formula, lambda r: loss(*r) <= loss(w, b) + 1e-9, "Same two lines as AIT-104, Week 6 Tuesday.")
step(4, "The verdict", lambda: verdict([1.0, 5.0]) and verdict([5.0, 1.0]) and (verdict([1.0, 5.0]), verdict([5.0, 1.0])),
     lambda r: r == ("diverges", "converges"), "history[-1] is the last loss, history[0] the first.")

print(f"\n  walking downhill: w = {w:.4f}, b = {b:.4f}\n  the formula     : w = {fw:.4f}, b = {fb:.4f}\n")
RATES = [0.005, 0.1, 0.6, 1.05]                     # change these after your first run
fig, ax = plt.subplots(figsize=(7.4, 4))
for lr, c in zip(RATES, ["#8aa5ad", "#1f4e5f", "#c2571a", "#a01c1c"]):
    hist = train(lr, 40)[2]
    print(f"  learning rate {lr:<6}: loss after 40 steps {hist[-1]:>12.3f}   {verdict(hist)}")
    ax.plot(range(1, 41), hist, color=c, lw=2.2, label=f"lr = {lr}")
ax.set(xlabel="step", ylabel="loss (log scale)", yscale="log", title="Same hill, four step sizes"); ax.legend(); fig.tight_layout()
fig.savefig("w01_learning_rates.png", dpi=130); print("\n  Chart saved as w01_learning_rates.png")
print("\nTODO 5 (write 2 or 3 sentences): which rate would you ship, and what would you tell a client who asks why training 'exploded'?")
