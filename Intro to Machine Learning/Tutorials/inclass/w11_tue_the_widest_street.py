"""
Topic 5 - Week 11 Tuesday
The widest street: support vector machines

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w11_tue_the_widest_street.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

# Part A: ten members, two features. Separate "stayed" (-1) from "left" (+1) with the widest possible street.
P = np.array([[1, 5], [2, 6], [1.5, 7], [3, 7], [2.5, 5], [5, 2], [6, 3], [7, 1.5], [6.5, 4], [5.5, 1]], float)
s = np.array([-1] * 5 + [1] * 5)


def side(points, w, b):
    # TODO 1: which side of the line is each point on?  score = points @ w + b  (positive = one side, negative = other)
    return None      # <- your code here


def street_width(w):
    # TODO 2: the width of the street is 2 / (length of w), and length is np.sqrt((w ** 2).sum())
    return None      # <- your code here


step(1, "Which side?", lambda: side(P, np.array([1., -1.]), 0.), lambda r: (np.sign(r) == s).all(), "@ multiplies and adds")
step(2, "Street width", lambda: street_width(np.array([3., 4.])), lambda r: abs(r - .4) < 1e-9, "2 / 5")
svm = SVC(kernel="linear", C=1000).fit(P, s)
w, b = svm.coef_[0], svm.intercept_[0]
print(f"        Widest street found: width {street_width(w):.2f}. Held in place by {len(svm.support_)} of 10 points (the support vectors).")

fig, ax = plt.subplots(figsize=(5, 4.6)); xs = np.linspace(0, 8, 50); line = lambda k: (k - b - w[0] * xs) / w[1]
ax.fill_between(xs, line(-1), line(1), color="#f2e3c9", label="the street"); ax.plot(xs, line(0), color="#c2571a", lw=2.5)
ax.scatter(*P[s < 0].T, s=70, color="#1f4e5f", label="stayed"); ax.scatter(*P[s > 0].T, s=70, color="#c2571a", marker="s", label="left")
ax.scatter(*svm.support_vectors_.T, s=230, facecolors="none", edgecolors="k", linewidths=1.8, label="support vectors")
ax.set(xlim=(0, 8), ylim=(0, 8), title="Only the circled points matter"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("w11_street.png", dpi=130)


def move_a_far_point():
    """Drag one far-away point even farther. Does the street move?"""
    Q = P.copy()
    # TODO 3: change row 2 of Q (the point [1.5, 7]) to [0.5, 7.8], retrain SVC(kernel="linear", C=1000) on Q and s,
    #         and return the new street width.
    return None      # <- your code here


new = step(3, "Move a far point", move_a_far_point, lambda r: r > 0, "Fit again, then use .coef_[0]")
print(f"        Street width before {street_width(w):.2f}, after {new:.2f}.")

# Part B: real members, and a border that is allowed to curve.
d = loyalty(); F = ["days_since_visit", "visits_per_month", "avg_spend", "months_member"]
tr, te = d.iloc[:900], d.iloc[900:]


def svm_pipeline(kernel):
    # TODO 4: return make_pipeline( scaler , SVC with this kernel ). Why does an SVM need StandardScaler()?
    return None      # <- your code here


step(4, "SVM pipeline", lambda: svm_pipeline("linear"), lambda m: len(m) == 2, "StandardScaler() first")
print(f"\n   Always say 'stays'     test accuracy {1 - te['left'].mean():.1%}")
for k in ["linear", "rbf"]:
    print(f"   {k:<7} border         test accuracy {svm_pipeline(k).fit(tr[F], tr['left']).score(te[F], te['left']):.1%}")
print("\nChart saved as w11_street.png")
print("TODO 5 (write 2 sentences): why does the SVM ignore most of the data, and when is that a strength?")
