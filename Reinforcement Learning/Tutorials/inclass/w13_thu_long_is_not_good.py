"""
Topic 6 - Week 13 Thursday
Long is not the same as good

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w13_thu_long_is_not_good.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, near, preferences, FEATURES, chart, BLUE, AMBER, RED

# New visitors, in a hurry. They do not read everything, and a LONG answer looks smart to them.
chosen, rejected = preferences(n=3000, seed=2, love_of_length=1.2)
honest_chosen, honest_rejected = preferences(n=3000, seed=3)        # careful readers, who judge only what matters
LENGTH = FEATURES.index("length")


def fit(A, B, rounds=400):
    w = np.zeros(A.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-(A - B) @ w)); w += 0.5 * ((1 - p)[:, None] * (A - B)).mean(0)
    return w


def correlation(scores, lengths):
    # TODO 1: how strongly do score and length move together?   np.corrcoef(scores, lengths)[0, 1]
    return None      # <- your code here


def padding_test(w, X, extra=2.0):
    # TODO 2: the real experiment. Copy the answers, add `extra` to the length ONLY, and return the average change of the score.
    #         Nothing useful was added, so an honest judge should answer 0.
    #         longer = X.copy()      longer[:, LENGTH] += extra
    return None      # <- your code here


def similar_length(A, B, limit=0.3):
    # TODO 3: repair 1. Keep only pairs whose lengths are close:  np.abs(A[:, LENGTH] - B[:, LENGTH]) < limit
    #         Return the two filtered tables.
    return None      # <- your code here


def hide_length(X):
    # TODO 4: repair 2. The judge must not see the length: return a copy where the length column is 0.
    return None      # <- your code here


t = np.arange(8.).reshape(2, 4)
step(1, "Correlation", lambda: correlation([1, 2, 3], [2, 4, 6]), lambda r: near(r, 1), "corrcoef returns a 2 x 2 table. Take [0, 1].")
step(2, "Padding test", lambda: (padding_test(np.array([1., 0, 0, .5]), t), t[0, 3]), lambda r: near(r, (1, 3)), "Use .copy(), or you change the original answers.")
step(3, "Similar length", lambda: similar_length(np.array([[0., 0, 0, 1], [0, 0, 0, 5]]), np.zeros((2, 4)), 2), lambda r: len(r[0]) == 1 and len(r[1]) == 1, "A[keep], B[keep]")
step(4, "Hide the length", lambda: hide_length(t), lambda r: near(r[:, LENGTH], 0) and near(r[:, :3], t[:, :3]) and t[0, 3] == 3, "Copy first.")

A2, B2 = similar_length(chosen, rejected)
models = {"trained on hurried visitors": fit(chosen, rejected), "repair 1: similar lengths": fit(A2, B2), "repair 2: length hidden": fit(hide_length(chosen), hide_length(rejected))}
everything = np.vstack([honest_chosen, honest_rejected])
print(f"\n  model                          correlation   score gained    agrees with\n  {'':<29}  with length   by padding      careful readers")
rows = []
for name, w in models.items():
    r = (correlation(everything @ w, everything[:, LENGTH]), padding_test(w, everything), np.mean((honest_chosen - honest_rejected) @ w > 0)); rows.append(r)
    print(f"  {name:<29}  {r[0]:>6.2f}        {r[1]:>+6.2f}          {r[2]:.1%}")
print(f"\n  Repair 1 used {len(A2)} of {len(chosen)} pairs. Repair 2 used all of them.\n  Notice: after the repairs the correlation is not zero. Longer answers really are a little more correct.")
fig, ax, save = chart("w13_length.png"); w = models["trained on hurried visitors"]; v = models["repair 2: length hidden"]
s = everything[:400]; ax.scatter(s[:, LENGTH], s @ w, s=12, color=RED, alpha=.5, label="hurried visitors"); ax.scatter(s[:, LENGTH], s @ v, s=12, color=BLUE, alpha=.5, label="length hidden")
ax.set(xlabel="length of the answer", ylabel="score", title="A judge that falls for long answers"); save()
# TODO 5 (discuss): correlation says "move together", the padding test says "causes". Which one belongs in your assignment's report?
