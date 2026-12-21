"""
Topic 5 - Week 10 Thursday
Twenty questions: how a decision tree thinks

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w10_thu_twenty_questions.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

d = loyalty(); F = ["days_since_visit", "visits_per_month", "avg_spend", "months_member"]
train, test = d.iloc[:900], d.iloc[900:]


def gini(labels):
    # TODO 1: how mixed is a group? p = share of 1s = labels.mean()   ->   1 - p**2 - (1 - p)**2
    #         0 means pure (everyone the same). 0.5 means a perfect mix.
    return None      # <- your code here


def split_quality(df, column, cut):
    """Ask 'is column <= cut?' and measure how mixed the two groups still are."""
    yes, no = df[df[column] <= cut]["left"], df[df[column] > cut]["left"]
    if len(yes) == 0 or len(no) == 0:
        return 1.0
    # TODO 2: weighted average of the two ginis:
    #         (len(yes) * gini(yes) + len(no) * gini(no)) / len(df)
    return None      # <- your code here


def best_question(df):
    # TODO 3: try every column in F and every cut value in df[column].unique().
    #         Return the (quality, column, cut) with the SMALLEST quality.
    #         Hint: build a list of tuples and use min( ).
    return None      # <- your code here


step(1, "Gini", lambda: gini(np.array([1, 1, 0, 0])), lambda g: g == .5, "A 50/50 group scores 0.5")
print(f"        All {len(train)} members together: gini = {gini(train['left']):.3f}")
step(2, "Judge one question", lambda: split_quality(train, "days_since_visit", 10), lambda q: 0 < q < .4, "Bigger group, bigger weight.")
q, col, cut = step(3, "Find the best first question", lambda: best_question(train), lambda r: r[1] in F, "min() compares the first item of each tuple.")
print(f"        Best first question: is {col} <= {cut}?   (gini drops to {q:.3f})")

tree2 = DecisionTreeClassifier(max_depth=2, random_state=0).fit(train[F], train["left"])
print("\nscikit-learn, two questions deep. Does it start with the same question as yours?\n")
print(export_text(tree2, feature_names=F))

print("   depth   train accuracy   test accuracy")
results = {}
for depth in [1, 2, 3, 5, 8, 20]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(train[F], train["left"])
    results[depth] = t.score(test[F], test["left"])
    print(f"    {depth:>3}       {t.score(train[F], train['left']):6.1%}          {results[depth]:6.1%}")

# TODO 4: which depth would you ship? Look at the TEST column, not the train column.
my_depth = None      # <- your code here
step(4, "Choose a depth", lambda: my_depth, lambda k: k in results and results[k] >= max(results.values()) - .02, "Close to the best test score, and as simple as possible.")
print("\nTODO 5 (write 2 sentences): at depth 20 the tree is perfect on the training members. Why is that bad news?")
