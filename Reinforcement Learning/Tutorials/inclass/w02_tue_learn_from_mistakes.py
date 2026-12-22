"""
Topic 1 - Week 2 Tuesday
Learn from your own mistakes: Q-learning

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib gymnasium
Run:           python w02_tue_learn_from_mistakes.py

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
from juno_kit import step, near, wet_floor, chart, BLUE, AMBER

GAMMA, ALPHA, EPISODES = 0.99, 0.1, 8000


def target(reward, next_state, terminated, Q):
    # TODO 1: what is this step worth, seen from one step later?
    #         If the trip ended (terminated): just the reward.
    #         Otherwise: reward + GAMMA * the best value in the next state, Q[next_state].max()
    return None      # <- your code here


def learn(Q, state, action, goal):
    # TODO 2: move Q[state, action] a small step (ALPHA) toward goal. Then return the new number.
    #         surprise = goal - Q[state, action]
    return None      # <- your code here


def curiosity(episode):
    # TODO 3: epsilon starts at 1.0 and falls in a straight line to 0.05 at 60% of the EPISODES, then stays there.
    #         Pattern:  max(0.05, 1 - episode / (0.6 * EPISODES))
    return None      # <- your code here


def train(seed=0):
    env, rng, Q = wet_floor(), np.random.default_rng(seed), np.zeros((16, 4))
    arrived = np.zeros(EPISODES)
    for ep in range(EPISODES):
        state, _ = env.reset(seed=seed * 100000 + ep); done = False
        while not done:
            explore = rng.random() < curiosity(ep)
            action = int(rng.integers(4)) if explore else int(np.argmax(Q[state] + 1e-9 * rng.random(4)))
            next_state, reward, terminated, truncated, _ = env.step(action)
            # TODO 4: two lines. Compute the target, then learn from it.
            return None      # <- your code here
            state, done = next_state, terminated or truncated; arrived[ep] += reward
    return Q, arrived


def test(policy, n=2000):
    env, wins = wet_floor(), 0
    for ep in range(n):
        s, _ = env.reset(seed=900000 + ep); done = False
        while not done:
            s, r, term, trunc, _ = env.step(int(policy[s])); done = term or trunc; wins += r
    return wins / n


Q0 = np.zeros((16, 4)); Q0[5] = [0, .5, 1, 0]
step(1, "The target", lambda: (target(0, 5, False, Q0), target(1, 5, True, Q0)), lambda r: near(r, (.99, 1)), "Terminated means there is no future to add.")
step(2, "Learn from surprise", lambda: learn(np.zeros((16, 4)), 0, 0, 1.0), lambda r: near(r, .1), "Old value + ALPHA * surprise.")
step(3, "Curiosity fades", lambda: [curiosity(e) for e in (0, 2400, 8000)], lambda r: near(r, (1, .5, .05)), "Use max(...) so it never goes below 0.05.")
Q, arrived = step(4, "Train (about 10 seconds)", train, lambda r: r[0].max() > .3, "The target uses next_state, the learning uses state.")

policy = Q.argmax(1)
print("\nWhat Juno learned (H = puddle, G = exhibit):")
for r in range(4):
    print("   " + " ".join("H" if s in (5, 7, 11, 12) else "G" if s == 15 else "←↓→↑"[policy[s]] for s in range(4 * r, 4 * r + 4)))
print(f"\n  before training, random:   about 1.4%\n  after training, greedy : {test(policy):.1%}   (best possible: about 74%)")
fig, ax, save = chart("w02_learning_curve.png")
ax.plot(np.convolve(arrived, np.ones(300) / 300, "valid"), color=BLUE, lw=2.5, label="arrivals while learning (average of 300)")
ax.plot([curiosity(e) for e in range(EPISODES)], color=AMBER, lw=1.5, ls="--", label="curiosity (epsilon)")
ax.set(xlabel="episode", ylabel="share", title="Juno learns from its own mistakes"); save()
# TODO 5 (experiment): set ALPHA to 0.9 and train again. Keep the chart: your assignment asks for a setting that fails.
