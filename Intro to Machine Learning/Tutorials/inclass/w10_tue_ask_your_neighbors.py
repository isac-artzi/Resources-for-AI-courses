"""
Topic 5 - Week 10 Tuesday
Ask your neighbors: kNN from scratch

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w10_tue_ask_your_neighbors.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

# Will this loyalty member stop coming? Look at the members most like her and take a vote.
d = loyalty()
F = ["days_since_visit", "visits_per_month", "est_income"]
X, y = d[F].to_numpy(float), d["left"].to_numpy()          # left = 1 means the member stopped coming
Xtr, ytr, Xte, yte = X[:900], y[:900], X[900:], y[900:]
maria = np.array([38, 16, 52000.0])                        # used to come 16 times a month, absent for 38 days


def distances(person, crowd):
    # TODO 1: straight-line distance from one person to everyone in the crowd (Pythagoras):
    #         np.sqrt(((crowd - person) ** 2).sum(axis=1))
    return None      # <- your code here


def nearest(person, crowd, k):
    # TODO 2: row numbers of the k closest people:  np.argsort(distances(...))[:k]
    return None      # <- your code here


def vote(person, crowd, answers, k):
    # TODO 3: return 1 if more than half of the k neighbors left, otherwise 0.
    #         answers[nearest(...)].mean() is the share that left.
    return None      # <- your code here


def show(title, person, crowd):
    ids = nearest(person, crowd, 5)
    print(f"\n   {title}\n   absent  visits  income   left?")
    for i in ids:
        print(f"   {Xtr[i, 0]:5.0f}  {Xtr[i, 1]:6.1f}  {Xtr[i, 2]:7.0f}   {'LEFT' if ytr[i] else 'stayed'}")
    print("   vote:", "will leave" if vote(person, crowd, ytr, 5) else "will stay")


step(1, "Distance", lambda: distances(np.array([0., 0.]), np.array([[3., 4.], [0., 1.]])), lambda r: list(r) == [5, 1], "The 3-4-5 triangle.")
step(2, "Nearest", lambda: nearest(np.array([0.]), np.array([[9.], [1.], [2.]]), 2), lambda r: list(r) == [1, 2], "argsort, then slice")
step(3, "Vote", lambda: vote(maria, Xtr, ytr, 5), lambda r: r in (0, 1), "mean() > .5")
show("Maria's 5 nearest neighbors, RAW numbers (look at the absent column!)", maria, Xtr)


def scale(train, other):
    # TODO 4: put every feature on the same ruler. Use the TRAINING mean and standard deviation for both:
    #         m, s = train.mean(axis=0), train.std(axis=0)   ->   return (train - m) / s , (other - m) / s
    return None      # <- your code here


Str, Smaria = step(4, "Scale", lambda: scale(Xtr, maria), lambda r: np.allclose(r[0].std(axis=0), 1), "Subtract the mean, divide by the std.")
show("Maria's 5 nearest neighbors, SCALED", Smaria, Str)

_, Ste = scale(Xtr, Xte)
found = lambda A, B, k: (np.array([vote(p, A, ytr, k) for p in B])[yte == 1]).mean()
print("\n   Of the members who really left, how many did we spot?")
for k in [1, 5, 15]:
    print(f"      k={k:<3} raw {found(Xtr, Xte, k):4.0%}    scaled {found(Str, Ste, k):4.0%}")
sk = KNeighborsClassifier(5).fit(Str, ytr).predict(Ste)
print("   Same predictions as scikit-learn:", bool((sk == [vote(p, Str, ytr, 5) for p in Ste]).mean() > .99))
print("\nTODO 5 (write 2 sentences): why did income decide everything in the raw version?")
