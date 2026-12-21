"""
Topic 3 - Week 7 Thursday
An honest forecast: say how wrong you might be

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w07_thu_honest_forecast.py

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
d["yesterday"] = d["sales"].shift(1); d["last_week"] = d["sales"].shift(1).rolling(7).mean()
d = d.dropna(); F = ["temp_f", "weekend", "promo", "yesterday", "last_week"]
# Three parts this time: learn the line, measure the misses, then test the promise.
train, measure, future = d.iloc[:560], d.iloc[560:640], d.iloc[640:]
model = LinearRegression().fit(train[F], train["sales"])


def spread():
    # TODO 1: residuals on `measure` (actual - predicted), then their standard deviation with .std()
    return None      # <- your code here


def forecast(rows, sd):
    # TODO 2: return three things: low, prediction, high   where low/high = prediction -/+ 2 * sd
    return None      # <- your code here


def kept_promise(low, high):
    # TODO 3: on what share of `future` days did the real sales land inside the range?
    #         a = future["sales"]   ->   ((a >= low) & (a <= high)).mean()
    return None      # <- your code here


def beat_the_lazy_guess():
    """A model earns its place only if it beats 'tomorrow will be like today'."""
    # TODO 4: return (rmse of the model on future, rmse of simply using the "yesterday" column)
    return None      # <- your code here


sd = step(1, "Measure the spread", spread, lambda s: 20 < s < 120, "actual - predicted, then .std()")
low, p, high = step(2, "Build the range", lambda: forecast(future, sd), lambda r: np.allclose(r[2] - r[0], 4 * sd), "Return low, prediction, high.")
kept = step(3, "Check the promise", lambda: kept_promise(low, high), lambda k: 0 < k <= 1, "Count the days inside.")
mine, lazy = step(4, "Beat the lazy guess", beat_the_lazy_guess, lambda r: r[1] > 0, "Two RMSE values.")

print(f"""
  Next-day forecast for {future['date'].iloc[-1]:%B %d}:  between ${low[-1]:,.0f} and ${high[-1]:,.0f}
  We promised about 95% of days inside the range. We delivered {kept:.0%}.
  Typical miss: model ${mine:.0f}, lazy guess ${lazy:.0f}""")

fig, ax = plt.subplots(figsize=(9, 3.8)); t = future["date"]
ax.fill_between(t, low, high, color="#f2d5bd", label="honest range"); ax.plot(t, p, color="#c2571a", lw=1.5, label="prediction")
ax.scatter(t, future["sales"], s=12, color="#1f4e5f", label="what happened", zorder=3)
ax.set(title=f"Range kept its promise on {kept:.0%} of days", ylabel="daily sales ($)"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("w07_honest_forecast.png", dpi=130); print("  Chart saved as w07_honest_forecast.png")
print("\nTODO 5 (write 3 sentences for the owner, no math words): what do you expect, how sure are you, what could prove you wrong?")
