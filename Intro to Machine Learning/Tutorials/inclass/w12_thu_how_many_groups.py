"""
Topic 6 - Week 12 Thursday
How many groups? Elbow, silhouette, and honesty

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w12_thu_how_many_groups.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

d = loyalty(); F = ["visits_per_month", "avg_spend", "morning_share", "items_per_order"]
X = StandardScaler().fit_transform(d[F]); KS = range(2, 9)


def elbow():
    # TODO 1: fit KMeans(k, n_init=10, random_state=0) for every k in KS and collect .inertia_ in a list.
    return None      # <- your code here


def silhouettes():
    # TODO 2: same loop, but collect silhouette_score(X, labels).   labels = KMeans(...).fit_predict(X)
    #         Near 1: tight, separate groups.  Near 0: groups overlap.
    return None      # <- your code here


E = step(1, "Inertia for each k", elbow, lambda r: len(r) == 7 and r[0] > r[-1], "It always goes down. That is why it cannot choose alone.")
S = step(2, "Silhouette for each k", silhouettes, lambda r: len(r) == 7 and max(r) < 1, "Higher is better.")
print("\n     k   inertia   silhouette")
for k, e, s in zip(KS, E, S):
    print(f"     {k}   {e:7.0f}      {s:.2f}")

# TODO 3: pick k. Use both columns.
k = None      # <- your code here
step(3, "Choose k", lambda: k, lambda v: S[v - 2] >= max(S) - .02, "Where does the drop slow down? Where does the silhouette peak?")


def profile(k):
    # TODO 4: add a "group" column to d with the labels, then return d.groupby("group")[F].mean()
    return None      # <- your code here


table = step(4, "Describe the groups", lambda: profile(k), lambda t: t.shape == (k, 4), "groupby + mean, like Week 3")
print("\n" + table.round(2).to_string())
d[["member_id", "group"]].to_csv("w12_groups.csv", index=False)

fake = np.random.default_rng(0).uniform(size=X.shape)                       # pure noise, no groups at all
print(f"\n   Reality check: silhouette on our members {max(S):.2f}, on pure noise {silhouette_score(fake, KMeans(3, n_init=10, random_state=0).fit_predict(fake)):.2f}")
print("   K-means ALWAYS returns k groups, even when there are none.")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6)); ax[0].plot(KS, E, "o-", color="#1f4e5f"); ax[1].plot(KS, S, "o-", color="#c2571a")
ax[0].set(title="Elbow: where does it stop paying off?", xlabel="k", ylabel="inertia"); ax[1].set(title="Silhouette: how separate?", xlabel="k")
fig.tight_layout(); fig.savefig("w12_choose_k.png", dpi=130)
print("\nSaved w12_choose_k.png and w12_groups.csv")
print("TODO 5: give each group a name that describes BEHAVIOR (not people). Which names would embarrass you if a member read them?")
