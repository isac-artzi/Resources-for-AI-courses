"""
Topic 3 - Week 5 Thursday
Keep it upright: REINFORCE on CartPole

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib "gymnasium[classic-control]"
Run:           python w05_thu_keep_it_upright.py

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
from juno_kit import step, near, cartpole, chart, BLUE, AMBER

GAMMA, RATE = 0.99, 0.1
env = cartpole()                        # 4 numbers in (position, speed, angle, turning speed), 2 actions out (push left, right)


def probs(theta, obs):
    # TODO 1: theta has 4 rows (numbers seen) and 2 columns (actions). Scores = obs @ theta. Return the softmax of the scores.
    return None      # <- your code here


def returns(rewards):
    # TODO 2: discounted return of every step, backward as in Week 4. Return a numpy array.
    return None      # <- your code here


def direction(theta, obs, a):
    # TODO 3: the gradient of log probability of action a. Same idea as Tuesday, now for every input:
    #         np.outer(obs, (1 at a, 0 elsewhere) - probs)      The result has the shape of theta, 4 x 2.
    return None      # <- your code here


def episode(theta, rng):
    obs, _ = env.reset(seed=int(rng.integers(1 << 30))); O, A, R, done = [], [], [], False
    while not done:
        a = int(rng.random() < probs(theta, obs)[1]); O.append(obs); A.append(a)
        obs, r, term, trunc, _ = env.step(a); R.append(r); done = term or trunc
    return O, A, R


def train(seed, episodes=500):
    rng, theta, lengths = np.random.default_rng(seed), np.zeros((4, 2)), []
    for ep in range(episodes):
        O, A, R = episode(theta, rng)
        G = returns(R); weight = (G - G.mean()) / (G.std() + 1e-8)         # centered: good moments positive, bad ones negative
        # TODO 4: add up  weight[t] * direction(theta, O[t], A[t])  over all steps t, then
        #         theta = theta + RATE * that sum / np.sqrt(len(A))
        return None      # <- your code here
        lengths.append(len(A))
    return theta, np.array(lengths)


t = np.zeros((4, 2)); t[2] = [-5, 5]; o = np.array([0, 0, .1, 0])
step(1, "A policy with inputs", lambda: probs(t, o), lambda r: near(r[1], 1 / (1 + np.exp(-1))), "The pole leans right (angle 0.1), so pushing right should be likely.")
step(2, "Returns", lambda: returns([1, 1, 1]), lambda r: near(r, [1 + .99 + .9801, 1.99, 1]), "The first step collects the most.")
step(3, "Gradient", lambda: direction(np.zeros((4, 2)), np.array([1., 2, 3, 4]), 0), lambda r: near(r, np.outer([1, 2, 3, 4], [.5, -.5])), "np.outer(obs, ...), in this order.")
print("   ... balancing takes practice (15 to 60 seconds: a good pole stays up long)")
theta, lengths = step(4, "Train", lambda: train(0), lambda r: r[1][-50:].mean() > 60, "One gradient per episode. Add, do not subtract: we climb.")

print("\n  episodes     average time upright (500 = perfect)")
for i in range(0, 500, 100):
    print(f"  {i + 1:>3} to {i + 100:<4}  {lengths[i:i + 100].mean():6.0f}  " + "#" * int(lengths[i:i + 100].mean() / 10))
print("\n  The whole brain of the balancing robot:\n", theta.round(2))
np.savez("juno_balance.npz", w=theta)
fig, ax, save = chart("w05_upright.png")
ax.plot(lengths, color="#c9cfdd", lw=1, label="every episode"); ax.plot(np.convolve(lengths, np.ones(25) / 25, "valid"), color=BLUE, lw=2.5, label="average of 25")
ax.set(xlabel="episode", ylabel="steps upright", title="Learning to balance, and forgetting, and learning again"); save()
# TODO 5 (experiment): run train(1) and train(2). Draw the three curves in your head. Is this method reliable?
