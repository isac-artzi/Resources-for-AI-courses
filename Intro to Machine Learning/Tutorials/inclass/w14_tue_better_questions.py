"""
Topic 7 - Week 14 Tuesday
Better questions, better columns: feature engineering

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w14_tue_better_questions.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

d = loyalty(); y = d["left"]
BASE = ["visits_per_month", "avg_spend", "days_since_visit", "months_member", "est_income"]


def judge(X):
    """The same model and the same 5 exams for every set of columns. Only the columns change."""
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    s = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, y, cv=folds, scoring="roc_auc")
    return s.mean(), s.std()


def add_ratio(X):
    X = X.copy()
    # TODO 1: 20 quiet days is alarming for a daily visitor and normal for a monthly one. Build a RATIO:
    #         missed_visits = days_since_visit * visits_per_month / 30
    return None      # <- your code here


def add_log(X):
    X = X.copy()
    # TODO 2: income has a long tail. Replace est_income with np.log1p(est_income), which pulls the tail in.
    return None      # <- your code here


def add_bins(X):
    X = X.copy()
    # TODO 3: cut avg_spend into 4 equal-size groups:  pd.qcut(X["avg_spend"], 4, labels=False)
    #         Save it as spend_level.
    return None      # <- your code here


def add_city(X):
    # TODO 4: a model cannot multiply "Tempe". Turn home_city into 0/1 columns and attach them:
    #         X.join(pd.get_dummies(d["home_city"], dtype=int))
    return None      # <- your code here


X = d[BASE]
step(1, "Ratio", lambda: add_ratio(X), lambda t: abs(t["missed_visits"].iloc[0] - X.iloc[0, 2] * X.iloc[0, 0] / 30) < 1e-9, "Multiply, then divide by 30.")
step(2, "Log", lambda: add_log(X), lambda t: t["est_income"].max() < 20, "np.log1p")
step(3, "Bins", lambda: add_bins(X), lambda t: set(t["spend_level"]) == {0, 1, 2, 3}, "pd.qcut with labels=False")
step(4, "One-hot", lambda: add_city(X), lambda t: t.shape[1] == 9, "get_dummies makes one column per city")

print("\n   columns                      AUC (5 exams)    change")
b, _ = judge(X)
for name, table in [("baseline", X), ("+ missed_visits ratio", add_ratio(X)), ("+ log income", add_log(X)),
                    ("+ spend bins", add_bins(X)), ("+ city 0/1", add_city(X)), ("all four", add_city(add_bins(add_log(add_ratio(X)))))]:
    m, s = judge(table)
    print(f"   {name:<26} {m:.3f} +/- {s:.3f}    {m - b:+.3f}")
print("\nTODO 5 (write 2-3 sentences): one idea did almost all the work. Where did that idea come from: the algorithm or the coffee shop?")
print("        A change smaller than the +/- is probably noise. Which features would you leave out of v2?")
