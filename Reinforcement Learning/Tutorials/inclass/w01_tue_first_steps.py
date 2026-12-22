"""
Topic 1 - Week 1 Tuesday
First steps on a wet floor

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib gymnasium
Run:           python w01_tue_first_steps.py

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
from juno_kit import step, wet_floor, chart, BLUE, AMBER

env = wet_floor()                       # a 4x4 lobby: Juno starts at 0, the exhibit is at 15, the puddles end the trip


def look(env):
    # TODO 1: how many states and how many actions are there? Return the two numbers as a pair.
    #         Pattern:  env.observation_space.n   and   env.action_space.n
    return None      # <- your code here


def random_policy(state):
    # TODO 2: a policy is a rule from state to action. This one ignores the state completely.
    #         Pattern:  int(env.action_space.sample())
    return None      # <- your code here


def play(policy, seed):
    """One trip through the lobby. Returns the total reward (1 if Juno arrives, 0 if not)."""
    state, info = env.reset(seed=seed)
    total = 0.0
    while True:
        # TODO 3: the agent-environment loop. Four lines:
        #         ask the policy for an action,
        #         state, reward, terminated, truncated, info = env.step(action)
        #         add the reward to total,
        #         if terminated or truncated: return total
        return None      # <- your code here


def score(policy, episodes=1000):
    results = np.array([play(policy, seed) for seed in range(episodes)])
    # TODO 4: return two numbers: the average result, and its standard error.
    #         standard error = results.std() / square root of the number of episodes
    return None      # <- your code here


env.action_space.seed(0)
step(1, "Look at the world", lambda: look(env), lambda r: r == (16, 4), "Two numbers: 16 squares, 4 directions.")
step(2, "A random policy", lambda: random_policy(0), lambda a: a in range(4), "An action is a number from 0 to 3.")
step(3, "The loop", lambda: play(random_policy, 0), lambda r: r in (0.0, 1.0), "Return only when the trip is over.")
rand, rand_se = step(4, "Score with an error bar", lambda: score(random_policy),
                     lambda r: 0 < r[0] < .06 and r[1] < .01, "np.sqrt(episodes) in the denominator.")

LEFT, DOWN, RIGHT, UP = range(4)


def my_policy(state):
    # TODO 5 (experiment): write your own rule. The map, by state number (H = puddle, G = exhibit):
    #         0  1  2  3
    #         4  H  6  H
    #         8  9 10  H
    #         H 13 14  G
    #         The floor is slippery: Juno goes where you want only 1 time in 3, otherwise sideways.
    #         That is why the best rule sometimes points AWAY from the exhibit.
    return RIGHT if state in (0, 1, 2, 9, 13, 14) else DOWN


mine, mine_se = score(my_policy)
print(f"\n  random policy : arrives {rand:.1%} of the time (+/- {2 * rand_se:.1%})")
print(f"  your policy   : arrives {mine:.1%} of the time (+/- {2 * mine_se:.1%})")
print("  best possible : about 74%. Nobody told Juno the rules. Next week it finds them alone.")
fig, ax, save = chart("w01_first_steps.png")
ax.bar(["random", "your rule", "best possible"], [rand, mine, .74], yerr=[2 * rand_se, 2 * mine_se, 0], color=[AMBER, BLUE, "#c9cfdd"], capsize=6)
ax.set(ylabel="share of trips that arrive", ylim=(0, 1), title="How well does Juno cross the wet floor?"); save()
