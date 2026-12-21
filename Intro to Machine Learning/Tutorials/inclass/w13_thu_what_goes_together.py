"""
Topic 6 - Week 13 Thursday
What goes together? Association rules by counting

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w13_thu_what_goes_together.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
from itertools import permutations
import pandas as pd
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, baskets

b = baskets()          # 600 receipts, True = that product is on the receipt
print(b.head(3).to_string(), "\n")


def support(*items):
    # TODO 1: share of receipts that contain ALL of these items:  b[list(items)].all(axis=1).mean()
    return None      # <- your code here


def confidence(a, c):
    # TODO 2: of the receipts with a, what share also has c?   support(a, c) / support(a)
    return None      # <- your code here


def lift(a, c):
    # TODO 3: how much more often than usual?   confidence(a, c) / support(c)
    #         1 = no connection, 2 = twice as often as usual
    return None      # <- your code here


def all_rules(min_support=.05, min_confidence=.3):
    # TODO 4: for every pair (a, c) in permutations(b.columns, 2), keep the pair if support and confidence are
    #         high enough. Collect tuples (a, c, support, confidence, lift) in a list and return it.
    return None      # <- your code here


step(1, "Support", lambda: support("Latte", "Muffin"), lambda v: .1 < v < .2, "all(axis=1) means every item is True")
step(2, "Confidence", lambda: confidence("Latte", "Muffin"), lambda v: .4 < v < .6, "Divide by the support of the IF part.")
step(3, "Lift", lambda: lift("Latte", "Muffin"), lambda v: 1.3 < v < 2.5, "Divide by how common the THEN part already is.")
rules = step(4, "Find every rule", all_rules, lambda r: len(r) > 5, "One loop, one if.")
t = pd.DataFrame(rules, columns=["if", "then", "support", "confidence", "lift"]).round(2)
print("\nSorted by CONFIDENCE:\n" + t.sort_values("confidence", ascending=False).head(4).to_string(index=False))
print("\nSorted by LIFT:\n" + t.sort_values("lift", ascending=False).head(4).to_string(index=False))
t.to_csv("w13_rules.csv", index=False)
print("""
Rules saved as w13_rules.csv. (For the assignment, mlxtend's apriori and association_rules do this for you.)
TODO 5: one of these lists says 'napkins are popular'. Which list is useful to the owner, and why?
TODO 6: does the latte CAUSE the muffin? Design a one-week experiment that would tell you.""")
