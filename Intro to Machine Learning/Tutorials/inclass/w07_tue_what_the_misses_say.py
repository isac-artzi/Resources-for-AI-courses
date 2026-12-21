"""
Topic 3 - Week 7 Tuesday
What the misses say: features and residuals

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w07_tue_what_the_misses_say.py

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

d = daily_sales()


def add_memory(d):
    d = d.copy()
    # TODO 1: give the model a memory. .shift(1) moves a column down one row = "yesterday".
    #         yesterday = d["sales"].shift(1)
    #         last_week = average of the previous 7 days = d["sales"].shift(1).rolling(7).mean()
    #         Add both columns, then return d.dropna() (the first days have no past).
    return None      # <- your code here


def fit_and_miss(d, features):
    """Train on the first 80%, return the model and the residuals (actual - predicted) on the last 20%."""
    cut = int(len(d) * 0.8); train, test = d.iloc[:cut], d.iloc[cut:]
    model = LinearRegression().fit(train[features], train["sales"])
    # TODO 2: residuals = actual test sales - predicted test sales. Return (model, residuals).
    return None      # <- your code here


def rmse(res):
    return float(np.sqrt((res ** 2).mean()))


d = step(1, "Add yesterday and last week", lambda: add_memory(d), lambda x: len(x) == 723 and "last_week" in x, "shift, then rolling")
simple = ["temp_f", "weekend", "promo", "staff_shirts"]
full = simple + ["yesterday", "last_week"]
m0, r0 = step(2, "Residuals", lambda: fit_and_miss(d, simple), lambda r: len(r[1]) == 145 and r[1].mean() > 0, "actual minus predicted")
m1, r1 = fit_and_miss(d, full)

print("\nWhat one extra unit of each feature is worth, all else equal:")
for f, c in zip(full, m1.coef_):
    print(f"   {f:<13} {c:8.2f} dollars")

# TODO 3: one feature is nonsense. Remove it from this list and see if the typical miss gets worse.
smaller = None      # <- your code here
step(3, "Drop a weak feature", lambda: smaller, lambda s: "staff_shirts" not in s and len(s) == 5, "Does the color of a staff shirt sell coffee?")
_, r2 = fit_and_miss(d, smaller)
print(f"\n   no memory ${rmse(r0):.0f}   with memory ${rmse(r1):.0f}   without the weak feature ${rmse(r2):.0f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, r, t in [(ax[0], r0, "No memory"), (ax[1], r2, "With yesterday + last week")]:
    a.scatter(range(len(r)), r, s=14, color="#1f4e5f"); a.axhline(0, color="#c2571a", lw=2)
    a.set(title=f"{t}: average miss ${r.mean():.0f}", xlabel="test day")
ax[0].set_ylabel("residual ($): above 0 = we guessed too low"); fig.tight_layout()
fig.savefig("w07_residuals.png", dpi=130); print("Chart saved as w07_residuals.png")
print("\nTODO 4 (write 2 sentences): good residuals look like static around zero. What is the left picture telling you?")
