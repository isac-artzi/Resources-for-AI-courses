"""
Topic 3 - Week 6 Tuesday
Fit a line by hand, then let the computer beat you

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w06_tue_line_by_hand.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, daily_sales

d = daily_sales().iloc[:120:4]              # 30 ordinary days
x = d["temp_f"].to_numpy(); y = d["sales"].to_numpy()

# TODO 1: look at the numbers printed below and GUESS a line:  sales = b0 + b1 * temperature
#         b1 is "extra dollars per extra degree". b0 is where the line would start at 0 degrees.
b0, b1 = None, None      # <- your code here


def predict(b0, b1, x):
    # TODO 2: return the height of the line for every x.
    return None      # <- your code here


def rmse(actual, predicted):
    # TODO 3: the typical size of a miss. Work from the inside out:
    #         miss = actual - predicted, square it, take the mean, take the square root (np.sqrt).
    return None      # <- your code here


def best_line(x, y):
    # TODO 4: least squares in two lines. xm and ym are the averages.
    #         slope     = sum((x - xm) * (y - ym)) / sum((x - xm) ** 2)
    #         intercept = ym - slope * xm
    xm, ym = x.mean(), y.mean()
    return None      # <- your code here


print("temperature:", x[:8], "...\nsales      :", y[:8].round(), "...\n")
step(1, "Guess a line", lambda: None if b0 is None else (b0, b1), hint="Any guess is fine. You will improve it.")
step(2, "Predict", lambda: predict(1, 2, np.array([10])), lambda r: r[0] == 21, "b0 + b1 * x")
step(3, "RMSE", lambda: rmse(np.array([3., 5.]), np.array([0., 1.])), lambda r: abs(r - 3.5355) < .001, "square, mean, square root")
g0, g1 = step(4, "Least squares", lambda: best_line(x, y), lambda r: abs(r[1] - LinearRegression().fit(x[:, None], y).coef_[0]) < 1e-6,
              "Return (intercept, slope) in that order.")

mine, best = rmse(y, predict(b0, b1, x)), rmse(y, predict(g0, g1, x))
sk = LinearRegression().fit(x.reshape(-1, 1), y)
print(f"\n  your line    : sales = {b0:.0f} + {b1:.2f} * temp    typical miss ${mine:.0f}")
print(f"  least squares: sales = {g0:.0f} + {g1:.2f} * temp    typical miss ${best:.0f}")
print(f"  scikit-learn : sales = {sk.intercept_:.0f} + {sk.coef_[0]:.2f} * temp    <- same line, three lines of code")

fig, ax = plt.subplots(figsize=(7, 4)); s = np.sort(x)
ax.vlines(x, y, predict(g0, g1, x), color="#e8b98f", lw=2, label="misses"); ax.scatter(x, y, color="#1f4e5f", zorder=3)
ax.plot(s, predict(b0, b1, s), "--", color="#888", label=f"your line (${mine:.0f})")
ax.plot(s, predict(g0, g1, s), color="#c2571a", lw=2.5, label=f"least squares (${best:.0f})")
ax.set(xlabel="temperature (F)", ylabel="daily sales ($)", title="Whose line misses less?"); ax.legend(); fig.tight_layout()
fig.savefig("w06_my_line.png", dpi=130); print("\nChart saved as w06_my_line.png. Change your guess and try to close the gap!")
