"""
Topic 6 - Week 13 Tuesday
Which answer is better? Train a reward model

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w13_tue_which_answer.py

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
from juno_kit import step, near, preferences, FEATURES, chart, BLUE, AMBER

# Visitors saw two answers from Juno and chose one. Each answer is described by four numbers: correct, clear, friendly, length.
chosen, rejected = preferences(n=1500, seed=0)
new_chosen, new_rejected = preferences(n=1000, seed=1)              # kept apart for the exam


def score(w, X):
    return X @ w                        # the reward model: one weight per feature


def chance(w, A, B):
    # TODO 1: the Bradley-Terry model. The probability that A is preferred to B:   1 / (1 + exp(-(score of A - score of B)))
    return None      # <- your code here


def loss(w, A, B):
    # TODO 2: A was really chosen. Good models give it a high chance. Loss = average of -log(chance)
    return None      # <- your code here


def gradient(w, A, B):
    # TODO 3: the gradient of the loss:   - average over the pairs of (1 - chance) * (A - B)
    #         Pattern:  -((1 - chance(w, A, B))[:, None] * (A - B)).mean(axis=0)
    #         Surprise again: a pair that was no surprise (chance near 1) teaches nothing.
    return None      # <- your code here


def accuracy(w, A, B):
    # TODO 4: in which share of the pairs does the model prefer what the visitor preferred?   np.mean(score of A > score of B)
    return None      # <- your code here


w0 = np.array([.3, -.2, .1, .5]); few = (chosen[:50], rejected[:50])
step(1, "Chance to be chosen", lambda: chance(np.array([1., 0, 0, 0]), np.array([[2., 0, 0, 0]]), np.zeros((1, 4))), lambda r: near(r, [1 / (1 + np.exp(-2))]), "It is the sigmoid of a DIFFERENCE.")
step(2, "Loss", lambda: loss(np.zeros(4), *few), lambda r: near(r, np.log(2)), "A model that knows nothing says 50%. Its loss is log 2 = 0.693.")
step(3, "Gradient", lambda: gradient(w0, *few), lambda r: near(r, [(np.mean(np.log(1 + np.exp(-(few[0] - few[1]) @ (w0 + e)))) - np.mean(np.log(1 + np.exp(-(few[0] - few[1]) @ (w0 - e))))) / 2e-5 for e in np.eye(4) * 1e-5], 1e-5), "Do not forget the minus sign and [:, None].")
step(4, "Accuracy", lambda: accuracy(np.array([1., 0, 0, 0]), np.array([[1., 0, 0, 0], [0, 0, 0, 0]]), np.array([[0., 0, 0, 0], [1, 0, 0, 0]])), lambda r: near(r, .5), "Compare the two scores with >")

w, losses = np.zeros(4), []
for _ in range(400):
    w = w - 0.5 * gradient(w, chosen, rejected); losses.append(loss(w, chosen, rejected))
print("\n  what the visitors seem to like\n" + "\n".join(f"  {n:<9} {v:+.2f}  " + "#" * int(abs(v) * 15) for n, v in zip(FEATURES, w)))
print(f"\n  loss {losses[0]:.3f} -> {losses[-1]:.3f}    accuracy on new pairs: {accuracy(w, new_chosen, new_rejected):.0%}  (guessing: 50%)")
print(f"  Add 100 to every score. New loss: {np.mean(np.log(1 + np.exp(-((score(w, chosen) + 100) - (score(w, rejected) + 100))))):.3f}. Nothing changed. Why?")
np.savez("juno_reward_model.npz", w=w)
d = score(w, new_chosen) - score(w, new_rejected); fig, ax, save = chart("w13_reward_model.png")
ax.hist(d[d > 0], bins=np.arange(-8, 10, .5), color=BLUE, label="model agrees with the visitor"); ax.hist(d[d <= 0], bins=np.arange(-8, 10, .5), color=AMBER, label="model disagrees")
ax.set(xlabel="score of the chosen answer minus score of the other", ylabel="pairs", title="The reward margin on new pairs"); save()
# TODO 5 (discuss): 1500 pairs, one weight vector. Whose taste did we learn? Who was not in the museum that day?
