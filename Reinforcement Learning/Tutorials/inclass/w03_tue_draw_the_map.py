"""
Topic 2 - Week 3 Tuesday
Draw the map, then plan without moving

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w03_tue_draw_the_map.py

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
from juno_kit import step, near, Gallery, chart, BLUE

g = Gallery()                           # 25 rooms. Charger = +10, fountain = -10, every move costs 1.
GAMMA = 0.95


def row_of(s, a):
    # TODO 1: the transition model. Return a list of 25 probabilities: where does Juno end up from room s with action a?
    #         80% it goes where you asked, 10% to each side. g.move(s, b) gives the room reached by direction b.
    #         Actions: 0 up, 1 down, 2 left, 3 right. The sides of up and down are left and right, and the other way round.
    p = np.zeros(25)
    side1, side2 = (2, 3) if a < 2 else (0, 1)
    return None      # <- your code here


def worth(s, a, V):
    # TODO 2: how good is action a in room s?  reward now + GAMMA * average value of where we land.
    #         g.R[s, a] is the reward. g.P[s, a] is the row you just built. The average is  g.P[s, a] @ V
    return None      # <- your code here


def sweep(V):
    # TODO 3: one sweep of the Bellman equation. For every room, the new value is the BEST of the four actions.
    #         Return a NEW array of 25 values. Do not change V while you are still reading it.
    return None      # <- your code here


def plan():
    V, residuals = np.zeros(25), []
    while True:
        new = sweep(V)
        # TODO 4: the biggest change in this sweep is the "Bellman residual": np.abs(new - V).max()
        #         Append it to residuals. Then V = new. Stop and return V, residuals when it is below 1e-6.
        return None      # <- your code here


def policy_from(V):
    # TODO 5: for every room, which action is best? Return an array of 25 whole numbers (np.argmax over the four worths).
    return None      # <- your code here


step(1, "Where will Juno land?", lambda: row_of(20, 0), lambda r: near(r, g.P[20, 0]), "Three lines with +=. At a wall Juno stays, so two moves can land in the same room.")
step(2, "Worth of an action", lambda: worth(20, 3, np.arange(25.)), lambda r: near(r, g.R[20, 3] + .95 * g.P[20, 3] @ np.arange(25)), "@ multiplies and adds up in one step.")
step(3, "One sweep", lambda: sweep(np.zeros(25)), lambda r: near(r, g.R.max(1)), "max over a in range(4), for each s in range(25)")
V, res = step(4, "Repeat until nothing changes", plan, lambda r: near(r[0], g.solve(), 1e-3), "Compute the residual BEFORE you overwrite V.")
pi = step(5, "Read the plan", lambda: policy_from(V), lambda r: (r == g.greedy(g.solve())).mean() > .9, "np.argmax, not max.")

g.show(V, "How good is each room?"); g.show(pi, "What should Juno do there?")
print(f"\n  {len(res)} sweeps. The value of the start room is {V[g.start]:.2f}. Juno has not moved a single wheel yet: this is planning.")
fig, ax, save = chart("w03_the_map.png")
im = ax.imshow(V.reshape(5, 5), cmap="YlGnBu")
for s in range(25):
    label = "charger" if s == g.charger else "fountain" if s == g.fountain else f"{'↑↓←→'[pi[s]]} {V[s]:.1f}"
    ax.text(s % 5, s // 5, label, ha="center", va="center", fontsize=9, color="white" if V[s] > 5 else "black")
ax.set(xticks=[], yticks=[], title="Value of every room, and the best move"); fig.colorbar(im); save()
