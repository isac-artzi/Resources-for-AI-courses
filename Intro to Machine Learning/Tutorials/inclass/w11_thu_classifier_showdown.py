"""
Topic 5 - Week 11 Thursday
Classifier showdown: compare fairly, then recommend

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w11_thu_classifier_showdown.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV          # lets an SVM report probabilities
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

d = loyalty(); F = ["days_since_visit", "visits_per_month", "avg_spend", "items_per_order", "morning_share", "months_member"]


def split():
    # TODO 1: train_test_split(d[F], d["left"], ...) with test_size=.25, random_state=42, stratify=d["left"]
    return None      # <- your code here


def contestants():
    # TODO 2: a dictionary with three models. Scale for the two that measure distance:
    #         "kNN":  make_pipeline(StandardScaler(), KNeighborsClassifier(15))
    #         "SVM":  make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(), ensemble=False))
    #         "Tree": DecisionTreeClassifier(max_depth=5, random_state=0)
    return None      # <- your code here


def report(model):
    """Every contestant sits the same exam."""
    p, prob = model.predict(Xte), model.predict_proba(Xte)[:, 1]
    # TODO 3: return a dictionary: accuracy, precision, recall, f1 (from yte and p) and auc (from yte and prob)
    return None      # <- your code here


Xtr, Xte, ytr, yte = step(1, "One split for everyone", split, lambda r: len(r[1]) == 300, "Same split = fair fight.")
models = step(2, "Three contestants", contestants, lambda m: len(m) == 3, "Two pipelines and a tree.")
for m in models.values():
    m.fit(Xtr, ytr)
table = step(3, "Score them", lambda: None if report(models["Tree"]) is None else pd.DataFrame({n: report(m) for n, m in models.items()}).T,
             lambda t: t.shape == (3, 5), "auc needs probabilities, the others need predictions.")
print("\n" + table.round(2).to_string())
print(f"\n   Baseline: always say 'stays' = {1 - yte.mean():.0%} accuracy and 0% recall")

fig, ax = plt.subplots(figsize=(5.2, 4.8))
for n, m in models.items():
    RocCurveDisplay.from_estimator(m, Xte, yte, ax=ax, name=n)
ax.plot([0, 1], [0, 1], "--", color="#999"); ax.set_title("Three contestants, one exam"); fig.tight_layout(); fig.savefig("w11_showdown.png", dpi=130)

# Winning back a member costs a $3 coupon. Losing one costs about $90 a year.
COUPON, LOST = 3, 90


def yearly_cost(model):
    p = model.predict(Xte)
    # TODO 4: cost = COUPON * (members we flagged) + LOST * (members who left and we did NOT flag)
    #         flagged = p.sum()          missed = ((p == 0) & (yte == 1)).sum()
    return None      # <- your code here


step(4, "Count the money", lambda: yearly_cost(models["Tree"]), lambda c: c > 0, "Two kinds of cost.")
for n, m in models.items():
    print(f"   {n:<5} mistakes and coupons cost ${yearly_cost(m):,}")
print("\nChart saved as w11_showdown.png")
print("TODO 5 (your recommendation, 3 sentences): which model do you ship, who is the runner-up, what would change your mind?")
