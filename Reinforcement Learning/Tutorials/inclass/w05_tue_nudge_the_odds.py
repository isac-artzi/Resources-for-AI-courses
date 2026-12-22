"""
Topic 3 - Week 5 Tuesday
Nudge the odds: the policy gradient by hand

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w05_tue_nudge_the_odds.py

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
from juno_kit import step, near, chart, BLUE, AMBER, GREEN, RED

GREETINGS = ["wave", "beep", "joke", "bow"]
SMILES = np.array([0.35, 0.10, 0.75, 0.45])          # chance that a visitor smiles. Juno does not know this.


def softmax(theta):
    # TODO 1: turn four scores into four probabilities.   e = np.exp(theta - theta.max())   then  e / e.sum()
    return None      # <- your code here


def direction(theta, a):
    # TODO 2: which way should the scores move to make action a MORE likely?
    #         The gradient of log(probability of a) is:  (1 at position a, 0 elsewhere) - all probabilities
    return None      # <- your code here


def reinforce_step(theta, a, reward, rate=0.1):
    # TODO 3: the policy gradient. Move in that direction, scaled by the reward and the learning rate. Return the new theta.
    return None      # <- your code here


def label_step(theta, label, rate=0.1):
    # TODO 4: supervised learning. A teacher tells Juno the right answer, and maximum likelihood says:
    #         move in the direction that makes `label` more likely. Return the new theta.
    #         Write it, then compare it with TODO 3. What is the only difference?
    return None      # <- your code here


def slope_check(theta, a, h=1e-5):
    """Measure the gradient by moving each score a tiny bit. No formula needed."""
    f = lambda t: np.log(softmax(t)[a])
    return np.array([(f(theta + h * e) - f(theta - h * e)) / (2 * h) for e in np.eye(len(theta))])


t0 = np.array([0.5, 0., 1., -1.])
step(1, "Softmax", lambda: softmax(np.array([0., np.log(3.)])), lambda r: near(r, [.25, .75]), "The result must add up to 1.")
step(2, "Make it more likely", lambda: direction(t0, 2), lambda r: near(r, slope_check(t0, 2), 1e-5), "np.eye(len(theta))[a] is the 1-and-zeros vector.")
step(3, "Policy gradient step", lambda: reinforce_step(t0, 2, 1.0), lambda r: near(r, t0 + .1 * slope_check(t0, 2), 1e-5) and near(reinforce_step(t0, 2, 0), t0), "No smile (reward 0) means no change.")
step(4, "Maximum likelihood step", lambda: label_step(t0, 2), lambda r: near(r, reinforce_step(t0, 2, 1.0)), "It is TODO 3 with a reward that is always 1.")

rng, theta, history, smiles = np.random.default_rng(3), np.zeros(4), [], 0
for visitor in range(3000):
    a = int(rng.choice(4, p=softmax(theta))); r = float(rng.random() < SMILES[a]); smiles += r
    theta = reinforce_step(theta, a, r); history.append(softmax(theta))
history = np.array(history)
print("\n  greeting   true smile rate   Juno uses it")
for i, name in enumerate(GREETINGS):
    print(f"  {name:<9}  {SMILES[i]:.0%}               {history[-1, i]:.0%}")
print(f"\n  {smiles / 3000:.0%} of the visitors smiled. Nobody ever told Juno the right greeting.")
fig, ax, save = chart("w05_nudge.png")
for i, c in enumerate((BLUE, RED, GREEN, AMBER)):
    ax.plot(history[:, i], color=c, lw=2.5, label=GREETINGS[i])
ax.set(xlabel="visitors", ylabel="probability", ylim=(0, 1), title="Smiles push the odds"); save()
# TODO 5 (experiment): change default_rng(3) to other seeds. Does Juno always end with the joke? What does that tell you?
