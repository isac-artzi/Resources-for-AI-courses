"""
Topic 2 - Week 4 Thursday
What would you do? Cleaning is a series of decisions

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w04_thu_what_would_you_do.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messy_sales

raw = messy_sales()
# Each fix is one small function with a clear name. On Thursday of Week 5 we chain them.


def drop_copies(df):
    # TODO 1: remove exact duplicate rows with .drop_duplicates()
    return None      # <- your code here


def fix_city(df):
    df = df.copy()
    # TODO 2: make every spelling agree: .str.strip() removes spaces, .str.title() gives "Tempe".
    return None      # <- your code here


def fix_price(df):
    df = df.copy()
    # TODO 3: prices above 7.50 were typed in cents. Divide ONLY those by 100.
    #         Pattern:  df.loc[condition, "unit_price"] = new values
    return None      # <- your code here


def fill_wait(df, method):
    df = df.copy()
    # TODO 4: fill empty wait_minutes with the column's mean or median, depending on `method`.
    #         Pattern:  df["col"] = df["col"].fillna(value)
    return None      # <- your code here


d = step(1, "Drop copies", lambda: drop_copies(raw), lambda x: len(x) == 400, ".drop_duplicates()")
d = step(2, "Fix the city names", lambda: fix_city(d), lambda x: x["city"].nunique() == 4, "strip, then title")
d = step(3, "Repair prices", lambda: fix_price(d), lambda x: x["unit_price"].max() == 7.5, "Use the same condition on both sides.")
a = step(4, "Fill the gaps", lambda: fill_wait(d, "mean"), lambda x: x["wait_minutes"].isna().sum() == 0, "fillna")
b = fill_wait(d, "median")

w = d["wait_minutes"]
print(f"""
What is a typical wait at the counter?
   mean   = {w.mean():.1f} minutes   (pulled up by {int((w > 60).sum())} very long waits)
   median = {w.median():.1f} minutes   (the middle customer)
Average price before cleaning ${raw['unit_price'].mean():.2f}, after ${d['unit_price'].mean():.2f}""")

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(w.dropna().clip(upper=30), bins=30, color="#8fb7a5")
ax.axvline(w.mean(), color="#c2571a", lw=3, label=f"mean {w.mean():.1f}")
ax.axvline(w.median(), color="#1f4e5f", lw=3, label=f"median {w.median():.1f}")
ax.set(title="Waiting time (30 = 30 minutes or more)", xlabel="minutes", ylabel="customers"); ax.legend()
fig.tight_layout(); fig.savefig("w04_wait_times.png", dpi=130)
print("Chart saved as w04_wait_times.png")
print("\nTODO 5 (write 2-3 sentences): which fill did you choose and why? Who is harmed if we")
print("        fill in 'typical' waits and the empty cells were really customers who gave up and left?")
