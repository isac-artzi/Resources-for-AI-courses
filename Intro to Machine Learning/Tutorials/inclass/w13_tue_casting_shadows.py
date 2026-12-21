"""
Topic 6 - Week 13 Tuesday
Casting shadows: PCA turns six columns into two

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w13_tue_casting_shadows.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

d = loyalty(); F = ["visits_per_month", "avg_spend", "morning_share", "items_per_order", "days_since_visit", "months_member"]


def standardize():
    # TODO 1: put all six columns on the same ruler with StandardScaler().fit_transform(d[F])
    return None      # <- your code here


def explained(X):
    # TODO 2: fit PCA() on X and return .explained_variance_ratio_ (the share of the spread each component keeps)
    return None      # <- your code here


def how_many(ratio, goal=.80):
    # TODO 3: how many components do we need to keep at least `goal` of the spread?
    #         running = np.cumsum(ratio)     answer = first position where running >= goal, plus 1
    #         (np.argmax(running >= goal) finds that first position)
    return None      # <- your code here


def shadow(X):
    # TODO 4: return the 2-column version of the members: PCA(2).fit_transform(X)
    return None      # <- your code here


X = step(1, "Standardize", standardize, lambda a: a.shape == (1200, 6) and abs(a.std() - 1) < .01, "Fit and transform in one call.")
r = step(2, "Explained variance", lambda: explained(X), lambda a: abs(a.sum() - 1) < 1e-9, "One number per component; they add to 1.")
n = step(3, "How many to keep", lambda: how_many(r), lambda v: np.cumsum(r)[v - 1] >= .8, "cumsum, then argmax, then + 1")
for i, (a, b) in enumerate(zip(r, np.cumsum(r)), 1):
    print(f"        component {i}: {a:5.1%} {'#' * int(a * 60):<34} running total {b:5.1%}{'   <- enough' if i == n else ''}")
Z = step(4, "Cast the shadow", lambda: shadow(X), lambda a: a.shape == (1200, 2), "PCA(2)")

print("\nWhat is component 1 made of? (big numbers matter, the sign is a direction)")
print(pd.Series(PCA(2).fit(X).components_[0], index=F).round(2).sort_values().to_string())
g = KMeans(3, n_init=10, random_state=0).fit_predict(X[:, :4])
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for j, c in enumerate(["#1f4e5f", "#c2571a", "#7aa35a"]):
    ax.scatter(*Z[g == j].T, s=10, color=c, label=f"group {j} (from last Thursday)")
ax.set(title=f"1200 members, 6 columns, 1 picture ({r[:2].sum():.0%} of the spread kept)", xlabel="component 1", ylabel="component 2")
ax.legend(); fig.tight_layout(); fig.savefig("w13_shadow.png", dpi=130)
print("\nChart saved as w13_shadow.png")
print(f"TODO 5 (write 2 sentences): the picture hides {1 - r[:2].sum():.0%} of the spread. Which columns probably got lost? What should you never claim from it?")
