"""
Topic 6 - Week 14 Thursday
Skip the judge: DPO in a few lines

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w14_thu_skip_the_judge.py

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
from juno_kit import step, near, chart, BLUE, AMBER, RED, GREEN

# Tuesday: reward model first, then the best policy. Today: straight from the pairs to the policy. That is DPO.
WORDS = ["hello", "welcome", "look", "wow", "AWESOME!!!"]
REF = np.log(np.array([0.40, 0.30, 0.15, 0.10, 0.05]))              # log probabilities of the frozen reference
TASTE = np.array([0.0, 1.0, 2.0, 1.5, -1.0])                        # hidden from Juno: what visitors really like
rng = np.random.default_rng(0)
i, j = rng.integers(5, size=(2, 4000)); keep = i != j; i, j = i[keep], j[keep]
first = rng.random(len(i)) < 1 / (1 + np.exp(-(TASTE[i] - TASTE[j])))
win, lose = np.where(first, i, j), np.where(first, j, i)            # each pair: the word the visitor chose, and the other one


def logp(theta):
    # TODO 1: log probabilities from scores:   z = theta - theta.max()       z - np.log(np.exp(z).sum())
    return None      # <- your code here


def margin(theta, win, lose, beta):
    # TODO 2: the policy IS the judge. Its hidden score for a word is  beta * (logp(theta)[word] - REF[word])
    #         Return score of win minus score of lose.
    return None      # <- your code here


def dpo_loss(theta, win, lose, beta):
    # TODO 3: put the margin into last week's loss:   average of  log(1 + exp(-margin))        (np.log1p(np.exp(-m)))
    return None      # <- your code here


def dpo_gradient(theta, win, lose, beta):
    # TODO 4: for each pair: push the winner up and the loser down, by  beta * (1 - sigmoid(margin)).
    #         push = beta / (1 + np.exp(margin(...)))      then   -((E[win] - E[lose]) * push[:, None]).mean(0)      with E = np.eye(5)
    E = np.eye(5)
    return None      # <- your code here


t0 = np.array([.3, -.1, .5, 0, .2]); W, L = win[:200], lose[:200]
step(1, "Log probabilities", lambda: logp(np.log(np.array([1., 3]))), lambda r: near(r, np.log([.25, .75])), "np.exp of the result must add up to 1.")
step(2, "The policy is the judge", lambda: (margin(REF, W, L, .5).max(), margin(REF + np.eye(5)[2], np.array([2]), np.array([0]), .5)[0]), lambda r: near(r, (0, .5)), "At the start policy = reference, so all margins are 0.")
step(3, "DPO loss", lambda: dpo_loss(REF, W, L, .5), lambda r: near(r, np.log(2)), "Log 2 again. No opinion yet.")
step(4, "DPO gradient", lambda: dpo_gradient(t0, W, L, .5), lambda r: near(r, [(dpo_loss(t0 + e, W, L, .5) - dpo_loss(t0 - e, W, L, .5)) / 2e-5 for e in np.eye(5) * 1e-5], 1e-5), "Winner up, loser down, minus sign in front.")

ref = np.exp(REF); rows = []
print("\n  beta    loss    agrees with visitors   distance (KL)   " + "  ".join(f"{w:>10}" for w in WORDS)); print(f"  today   0.693   {'':<20}   0.00            " + "  ".join(f"{v:>10.0%}" for v in ref))
for beta in (5, 1, .5, .2):
    theta = REF.copy()
    for _ in range(3000):
        theta -= (2 / beta ** 2 if beta < 1 else 2 / beta) * dpo_gradient(theta, win, lose, beta)
    p = np.exp(logp(theta)); best = ref * np.exp(TASTE / beta); best /= best.sum(); rows.append((beta, p, best))
    print(f"  {beta:<5}   {dpo_loss(theta, win, lose, beta):.3f}   {np.mean(margin(theta, win, lose, beta) > 0):>10.0%}             {np.sum(p * np.log(p / ref)):.2f}            " + "  ".join(f"{v:>10.0%}" for v in p))
print(f"\n  Tuesday's formula with the TRUE taste and beta 1:   " + "  ".join(f"{v:.0%}" for v in rows[1][2]) + "\n  DPO found nearly the same policy, and never saw a reward.")
fig, ax, save = chart("w14_dpo.png"); x = np.arange(5)
ax.bar(x - .27, ref, .26, color="#c9cfdd", label="today"); ax.bar(x, rows[1][1], .26, color=BLUE, label="DPO, beta 1"); ax.bar(x + .27, rows[1][2], .26, color=AMBER, label="best possible, beta 1")
ax.set(xticks=x, xticklabels=WORDS, ylabel="probability", title="From pairs to a policy, without a judge"); save()
# TODO 5 (discuss): Juno only learned from words that were already in the pairs. What can go wrong when it says something new?
