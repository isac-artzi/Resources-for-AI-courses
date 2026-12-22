"""
Topic 1 - Week 1 Wednesday
Feel the slope: what a derivative tells a machine

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib
Run:           python w01_wed_feel_the_slope.py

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

# The line you know from AIT-104 Topic 3:  sales = b + w * x
# x is the temperature, centered and scaled so that the numbers stay small. y is in hundreds of dollars.
d = daily_sales().iloc[:120:4]
x = ((d["temp_f"] - d["temp_f"].mean()) / 10).to_numpy()
y = (d["sales"] / 100).to_numpy()


def loss(w, b):
    """How wrong is this line? The mean of the squared misses (MSE)."""
    # TODO 1: return the mean of (prediction - y) squared, where prediction = b + w * x
    return None      # <- your code here


def nudge(f, w, h=1e-4):
    """The slope of f at w, measured: step a little right, a little left, and compare."""
    # TODO 2: return (f(w + h) - f(w - h)) / (2 * h)
    return None      # <- your code here


def slope_w(w, b):
    """The slope of the loss with respect to w, from the chain rule. No nudging."""
    # TODO 3: outside times inside, then the mean:   mean( 2 * (prediction - y) * x )
    return None      # <- your code here


def slope_b(w, b):
    # TODO 4: the same idea for b. What is the derivative of (b + w * x) with respect to b?
    return None      # <- your code here


W, B = 0.0, 5.0                                   # a flat line at $500: our first bad guess
step(1, "The loss", lambda: loss(W, B), lambda v: np.isclose(v, np.mean((B - y) ** 2)), "np.mean((b + w * x - y) ** 2)")
step(2, "Measure a slope", lambda: nudge(lambda v: v ** 2, 3.0), lambda s: abs(s - 6) < 1e-3, "For v squared at v = 3 the slope is 6.")
measured = nudge(lambda v: loss(v, B), W)
step(3, "Slope for w", lambda: slope_w(W, B), lambda s: abs(s - measured) < 1e-4, f"It must agree with the measured slope, {measured:.4f}.")
measured_b = nudge(lambda v: loss(W, v), B)
step(4, "Slope for b", lambda: slope_b(W, B), lambda s: abs(s - measured_b) < 1e-4, f"It must agree with the measured slope, {measured_b:.4f}.")

print(f"""
  At w = {W}, b = {B}:  loss {loss(W, B):.3f},  slope for w {slope_w(W, B):+.3f},  slope for b {slope_b(W, B):+.3f}
  A negative slope means: increase this number and the loss goes down.""")

ws = np.linspace(-2, 3, 200)
fig, ax = plt.subplots(figsize=(7.4, 4))
ax.plot(ws, [loss(v, B) for v in ws], color="#1f4e5f", lw=2.5)
for v in (-1.5, 0.0, 1.0):
    s = slope_w(v, B); t = np.array([v - .45, v + .45])
    ax.plot(t, loss(v, B) + s * (t - v), color="#c2571a", lw=2.5); ax.scatter([v], [loss(v, B)], color="#c2571a", zorder=3)
    ax.annotate(f"slope {s:+.1f}", (v, loss(v, B)), xytext=(8, 10), textcoords="offset points")
ax.set(xlabel="w (hundreds of dollars per 10 degrees)", ylabel="loss (MSE)", title="The slope tells you which way is down")
fig.tight_layout(); fig.savefig("w01_slopes.png", dpi=130); print("  Chart saved as w01_slopes.png")
print("\nTODO 5 (write 2 or 3 sentences): standing at w = 0, should w go up or down? How do you know, without looking at the chart?")
