"""
Topic 4 - Week 8 Wednesday
Spend your attention: who does "it" refer to?

Work in pairs, 30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib torch
Run:           python w08_wed_spend_your_attention.py
Created by Isac Artzi
"""
import numpy as np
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

# "The animal did not cross the street because it was too tired."   What is "it"?
# Every word carries a KEY (what I offer) and a VALUE (what I hand over). "it" sends a QUERY (what I need).
# Four made-up meanings per word:      living  place  action  feeling
WORDS = ["The", "animal", "cross", "street", "because", "tired"]
K = np.array([[0.1, 0.1, 0.0, 0.0], [2.0, 0.2, 0.3, 0.8], [0.2, 0.4, 2.0, 0.0],
              [0.0, 2.0, 0.6, 0.0], [0.0, 0.0, 0.1, 0.1], [0.9, 0.0, 0.1, 2.0]])
V = K + 0.1
q = np.array([2.0, 0.3, 0.0, 1.2])           # "it was too tired": I need something living that can have a feeling


def scores(q, K):
    # TODO 1: how well does the need match each offer? One dot product per word:   K @ q
    return None      # <- your code here


def budget(s):
    """Softmax: turn any scores into shares of 100%."""
    # TODO 2: e = np.exp(s - s.max())   then   e / e.sum()      (subtracting the max keeps the numbers small)
    e = None      # <- your code here
    return None      # <- your code here


def attend(q, K, V):
    """The whole idea: score, scale, spend, blend."""
    d = K.shape[1]
    # TODO 3: a = budget(scores(q, K) / np.sqrt(d))   then the blend is   a @ V.    Return (a, blend).
    a = None      # <- your code here
    return None      # <- your code here


def attention(Q, K, V, mask=None):
    """All queries at once. This is the formula of the 2017 paper: softmax(Q K^T / sqrt(d)) V"""
    # TODO 4: S = Q @ K.T / np.sqrt(d).  Where mask is True, set S to -np.inf.  Softmax each ROW, then multiply by V.
    #         Return (A, A @ V).      Hint for the rows:   np.exp(S - S.max(1, keepdims=True))   and   E.sum(1, keepdims=True)
    S = None      # <- your code here
    return None      # <- your code here


step(1, "Scores", lambda: scores(q, K), lambda s: s.shape == (6,) and abs(s[1] - 5.02) < 1e-9, "K @ q")
step(2, "Budget", lambda: budget(np.array([0., 0., np.log(2)])), lambda a: np.allclose(a, [.25, .25, .5]), "The shares must add up to 1.")
a, blend = step(3, "Attend", lambda: attend(q, K, V), lambda r: abs(r[0].sum() - 1) < 1e-9 and WORDS[int(r[0].argmax())] == "animal", "Scale by the square root of d before the softmax.")
r = np.random.default_rng(0); T = r.normal(size=(5, 8)); past = np.triu(np.ones((5, 5), bool), 1)
want = torch.nn.functional.scaled_dot_product_attention(*[torch.tensor(T)] * 3, is_causal=True).numpy()
A, _ = step(4, "All words at once", lambda: attention(T, T, T, past), lambda r: np.allclose(r[1], want), "It must match PyTorch, with the future masked.")

print("\n  'it' spends its attention like this:")
for w, share in sorted(zip(WORDS, a), key=lambda t: -t[1]):
    print(f"    {w:<8} {share:6.1%}  " + "#" * int(round(share * 40)))
print("  blend (living, place, action, feeling):", blend.round(2))
big = r.normal(size=(2000, 512)); top = lambda s: np.mean([budget(row).max() for row in s])
S = np.einsum("nd,nkd->nk", big[:200], r.normal(size=(200, 10, 512)))
print(f"\n  10 random words, 512 meanings each. Biggest share without scaling {top(S):.0%}, with / sqrt(512) {top(S / 512 ** .5):.0%}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); ax[0].barh(WORDS[::-1], a[::-1], color="#c2571a"); ax[0].set_title('Where "it" looks')
ax[1].imshow(A, cmap="Blues", vmin=0, vmax=1); ax[1].set(title="Causal mask: nobody reads the future", xlabel="looks at word", ylabel="word")
fig.tight_layout(); fig.savefig("w08_attention.png", dpi=130); print("  Chart saved as w08_attention.png")
print('\nTODO 5 (change q, then write 2 or 3 sentences): make "it" mean the street ("because it was too wide"). Which numbers did you change, and what does that say about queries?')
