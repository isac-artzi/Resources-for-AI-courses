"""
Topic 6 - Week 12 Tuesday
K-means in slow motion: assign, move, repeat

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w12_tue_kmeans_slow_motion.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

# Nobody told us what kinds of members Saguaro has. There is no answer column today.
d = loyalty(300); raw = d[["visits_per_month", "avg_spend"]].to_numpy()
X = (raw - raw.mean(axis=0)) / raw.std(axis=0)            # same ruler for both (Week 10!)


def assign(X, centers):
    # TODO 1: for every member, the number of the closest center.
    #         gaps = np.linalg.norm(X[:, None] - centers, axis=2)   gives a table: members x centers
    #         return gaps.argmin(axis=1)
    return None      # <- your code here


def move(X, group, k):
    # TODO 2: each center moves to the average of its members:
    #         np.array([X[group == j].mean(axis=0) for j in range(k)])
    return None      # <- your code here


def inertia(X, centers, group):
    # TODO 3: total squared distance from each member to their own center:  ((X - centers[group]) ** 2).sum()
    return None      # <- your code here


toy = np.array([[0., 0.], [0., 2.], [9., 9.]]); c = np.array([[0., 1.], [8., 8.]])
step(1, "Assign", lambda: assign(toy, c), lambda g: list(g) == [0, 0, 1], "argmin over the centers")
step(2, "Move", lambda: move(toy, np.array([0, 0, 1]), 2), lambda m: m.tolist() == [[0, 1], [9, 9]], "One mean per group.")
step(3, "Inertia", lambda: inertia(toy, c, np.array([0, 0, 1])), lambda v: v == 4, "Square, then sum everything.")


def kmeans(X, k, seed, draw=False):
    centers = X[np.random.default_rng(seed).choice(len(X), k, replace=False)]       # start at k random members
    frames = []
    for turn in range(50):
        group = assign(X, centers); frames.append((centers, group))
        new = move(X, group, k)
        # TODO 4: stop the loop (break) when the centers no longer move:  np.allclose(new, centers)
        pass      # <- your code here
        centers = new
    if draw:
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
        for a, i in zip(ax, [0, 1, 2, len(frames) - 1]):
            cc, g = frames[min(i, len(frames) - 1)]
            a.scatter(*X.T, c=np.array(["#1f4e5f", "#c2571a", "#7aa35a"])[g], s=12); a.scatter(*cc.T, marker="X", s=190, c="k")
            a.set(title=f"turn {i + 1}", xlabel="visits (scaled)")
        ax[0].set_ylabel("spend (scaled)"); fig.tight_layout(); fig.savefig("w12_slow_motion.png", dpi=130)
    return centers, group, turn + 1


centers, group, turns = kmeans(X, 3, seed=5, draw=True)
step(4, "Know when to stop", lambda: turns, lambda t: t < 50, "Compare new with centers before you replace them.")
print(f"\n   Finished in {turns} turns. Yours: {inertia(X, centers, group):.1f}   scikit-learn: {KMeans(3, n_init=10, random_state=0).fit(X).inertia_:.1f}")
print("\n   group   members   visits/month   spend/visit")
for j in range(3):
    m = raw[group == j]; print(f"     {j}      {len(m):>4}        {m[:, 0].mean():5.1f}         ${m[:, 1].mean():5.2f}")
print("\n   Different random starts:", [round(inertia(X, *kmeans(X, 3, s)[:2]), 1) for s in range(6)])
print("\nChart saved as w12_slow_motion.png")
print("TODO 5 (write 2 sentences): describe each group in plain words. Which part is data, and which part is your story?")
