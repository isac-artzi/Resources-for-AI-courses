"""
Topic 4 - Week 9 Thursday
Move the line: thresholds, ROC, and explaining a decision

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w09_thu_move_the_line.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messages

inbox = messages()
Xtr, Xte, ytr, yte = train_test_split(inbox["text"], inbox["label"], test_size=.25, random_state=42, stratify=inbox["label"])
model = make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(Xtr, ytr)
real = (yte == "spam").to_numpy()


def spam_scores():
    # TODO 1: model.predict_proba(Xte) has two columns: ham, spam. Return the spam column:  [:, 1]
    return None      # <- your code here


def at_threshold(scores, t):
    # TODO 2: blocked = scores >= t. Return (recall, false_alarm_rate):
    #         recall           = share of real spam that is blocked   -> blocked[real].mean()
    #         false_alarm_rate = share of real mail that is blocked   -> blocked[~real].mean()
    return None      # <- your code here


scores = step(1, "Spam scores", spam_scores, lambda s: len(s) == 225 and 0 <= s.min() and s.max() <= 1, "All rows, second column.")
step(2, "One threshold", lambda: at_threshold(scores, 0.0), lambda r: r == (1.0, 1.0), "Threshold 0 blocks everything.")
print("\n   threshold   spam caught   real mail blocked")
for t in [.1, .2, .3, .4, .5, .6, .7]:
    r, f = at_threshold(scores, t); print(f"      {t:.1f}         {r:4.0%}            {f:4.0%}")

# TODO 3: the owner says "never block more than 2 in 100 real messages, but catch all the spam you can".
#         Pick your threshold from the table (you may try values in between).
my_threshold = None      # <- your code here
step(3, "Choose a threshold", lambda: my_threshold, lambda t: at_threshold(scores, t)[1] <= .02 and at_threshold(scores, t)[0] >= .5,
     "Find the lowest threshold whose last column is 2% or less.")

fpr, tpr, _ = roc_curve(real, scores); auc = roc_auc_score(real, scores)
r, f = at_threshold(scores, my_threshold)
fig, ax = plt.subplots(figsize=(5, 4.6)); ax.plot(fpr, tpr, color="#1f4e5f", lw=2.5, label=f"Mailguard, AUC {auc:.2f}")
ax.plot([0, 1], [0, 1], "--", color="#999", label="coin flip, AUC 0.50"); ax.scatter([f], [r], s=90, color="#c2571a", zorder=4, label=f"our choice {my_threshold}")
ax.set(xlabel="real mail blocked", ylabel="spam caught", title="Every threshold at once"); ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig("w09_roc.png", dpi=130)
print(f"\n   AUC {auc:.2f}: pick one spam and one real message at random; the spam gets the higher score {auc:.0%} of the time.")


def explain(text, k=5):
    """Which words pushed this message toward spam?"""
    vec, nb = model[0], model[1]
    push = dict(zip(vec.get_feature_names_out(), nb.feature_log_prob_[1] - nb.feature_log_prob_[0]))
    # TODO 4: return the k words of this text with the largest push:
    #         sorted(set(text.split()) & set(push), key=push.get, reverse=True)[:k]
    return None      # <- your code here


msg = "urgent claim your free prize card before friday lunch meeting"
words = step(4, "Explain a decision", lambda: explain(msg), lambda w: len(w) == 5 and "prize" in w[:4], "Sort by push, biggest first.")
print(f"   '{msg}'\n   {model.predict_proba([msg])[0, 1]:.0%} spam because of: {', '.join(words)}")
print("\nChart saved as w09_roc.png")
