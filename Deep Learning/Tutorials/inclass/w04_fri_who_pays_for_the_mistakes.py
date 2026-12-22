"""
Topic 2 - Week 4 Friday
Who pays for the mistakes? A fairness audit in one SQL query

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib torch
Run:           python w04_fri_who_pays_for_the_mistakes.py

The people, the groups and the numbers are invented. The pattern is real.   Created by Isac Artzi
"""
import sqlite3
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

# Saguaro wants to pre-approve members for a store credit card. Group A and group B repay equally well,
# but group B had fewer years to build a record. The network never sees the group.
r = np.random.default_rng(11); n = 6000
group = np.where(r.random(n) < .5, "A", "B"); skill = r.normal(0, 1, n)
years = np.clip(r.normal(np.where(group == "A", 9, 5), 2.5), 0, None)
features = np.c_[skill + r.normal(0, .8, n), years, r.normal(0, 1, n)]
repays = (skill + .12 * (years - np.where(group == "A", 9, 5)) + r.normal(0, .7, n) > 0).astype(int)
approved_before = (skill + .28 * (years - 7) + r.normal(0, .5, n) > 0).astype(int)     # yesterday's human decisions
Z = torch.tensor((features - features.mean(0)) / features.std(0), dtype=torch.float32)
t = torch.tensor(approved_before, dtype=torch.float32)[:, None]; cut = 4000


def build():
    """The Income-Insight network, in miniature."""
    torch.manual_seed(0)
    # TODO 1: torch.nn.Sequential( Linear(3, 16), ReLU(), Linear(16, 8), ReLU(), Linear(8, 1) )   all from torch.nn
    return None      # <- your code here


def fit(net):
    opt = torch.optim.Adam(net.parameters(), lr=.01); bce = torch.nn.BCEWithLogitsLoss()
    for _ in range(200):
        # TODO 2: the four lines you will write in every topic from now on:
        #         L = bce(net(Z[:cut]), t[:cut])  |  opt.zero_grad()  |  L.backward()  |  opt.step()
        L = None      # <- your code here
        if L is None:
            return None
    return L.item()


# TODO 3: the audit. For each group: the share of people who DO repay but were refused (a "false no"),
#         and the share of people who do NOT repay but were approved (a "false yes").
#         Fill in the second AVG. It is the mirror image of the first one.
AUDIT = """
SELECT grp,
       COUNT(*)                                        AS people,
       AVG(CASE WHEN repays = 1 THEN 1 - said_yes END) AS false_no,
       NULL                                            AS false_yes   -- <- your code here
FROM predictions GROUP BY grp ORDER BY grp
"""


def audit(prob, cutoff=.5):
    con = sqlite3.connect(":memory:")
    pd.DataFrame({"grp": group[cut:], "repays": repays[cut:], "said_yes": (prob > cutoff).astype(int)}).to_sql("predictions", con, index=False)
    return pd.read_sql(AUDIT, con)


def gap(table):
    # TODO 4: how much more often is a good customer of group B refused than one of group A?   (B minus A, false_no)
    return None      # <- your code here


net = step(1, "The network", build, lambda m: sum(p.numel() for p in m.parameters()) == 209, "209 numbers in total. Commas between the parts.")
step(2, "Train", lambda: fit(net), lambda v: v < .5, "zero_grad, backward, step: in that order")
prob = torch.sigmoid(net(Z[cut:])).detach().numpy().ravel()
T = step(3, "The audit", lambda: None if audit(prob).false_yes.isna().all() else audit(prob), lambda a: a.false_yes.between(0, 1).all() and a.false_yes[0] > a.false_yes[1], "AVG(CASE WHEN repays = 0 THEN said_yes END) AS false_yes")
g = step(4, "The gap", lambda: gap(T), lambda v: v > .1, "Row 0 is group A, row 1 is group B.")

old = ((prob > .5) == (approved_before[cut:] == 1)).mean()
print(f"\n  The network copies yesterday's decisions with {old:.0%} accuracy. Looks great. Now the audit:\n")
print(T.round(3).to_string(index=False))
print(f"\n  A good customer of group B is refused {100 * g:.0f} percentage points more often, and the network never saw the group.")
fig, ax = plt.subplots(figsize=(6.6, 3.8)); k = np.arange(2)
ax.bar(k - .19, T.false_no, .36, color="#c2571a", label="would repay, was refused"); ax.bar(k + .19, T.false_yes, .36, color="#1f4e5f", label="would not repay, was approved")
ax.set(xticks=k, xticklabels=["group A", "group B"], ylabel="share of that group", title="Same model, different mistakes", ylim=(0, .75)); ax.legend(); fig.tight_layout()
fig.savefig("w04_audit.png", dpi=130); print("  Chart saved as w04_audit.png")
print("\nTODO 5 (write 3 sentences to the owner): what did you find, where does it come from, and what do you recommend before launch?")
