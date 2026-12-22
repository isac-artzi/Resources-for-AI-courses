"""
Topic 5 - Week 12 Thursday
Tournament day: revise an agent and prove it

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w12_thu_tournament_day.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import sqlite3
import time
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, near, chart, ConnectFour as C, random_agent, tree_agent, BLUE, AMBER, GREEN

db = sqlite3.connect(":memory:")        # in the assignment this table lives in Supabase. Same SQL.
db.execute("CREATE TABLE games (agent TEXT, opponent TEXT, result REAL, moves INTEGER, ms REAL)")


def play_game(first, second, rng):
    # TODO 1: one complete game. first plays 1, second plays -1. Return (winner, number of moves).
    #         while not C.over(b): the agent whose turn it is chooses, m = agent(C, b, p, rng), then play it, then p = -p
    b, p, n = C.empty, 1, 0
    return None      # <- your code here


def match(name1, agent1, name2, agent2, games, seed=0):
    """Play a match and log every game. The agents take turns going first."""
    rng = np.random.default_rng(seed)
    for i in range(games):
        t = time.time(); swap = i % 2 == 1
        w, n = play_game(agent2 if swap else agent1, agent1 if swap else agent2, rng)
        # TODO 2: result for agent1: 1 = won, 0.5 = draw, 0 = lost. Careful: when swap is True, agent1 is player -1.
        result = None      # <- your code here
        db.execute("INSERT INTO games VALUES (?, ?, ?, ?, ?)", (name1, name2, result, n, 1000 * (time.time() - t)))


def standings():
    # TODO 3: every number in your report must be a query. Fill in the SQL:
    #         for each agent and opponent: the average result, and the number of games. Use GROUP BY agent, opponent.
    return None      # <- your code here


def interval(share, n):
    # TODO 4: Wilson's 95% interval, which behaves well near 0% and 100%. Return (low, high).
    #         z = 1.96     center = (share + z*z / (2*n)) / (1 + z*z / n)
    #         half = z * sqrt(share * (1 - share) / n + z*z / (4*n*n)) / (1 + z*z / n)
    return None      # <- your code here


def test_match():
    lefty = lambda G, b, p, r: G.moves(b)[0]; right = lambda G, b, p, r: G.moves(b)[-1]
    match("L", lefty, "R", right, 2); rows = db.execute("SELECT result FROM games").fetchall(); db.execute("DELETE FROM games")
    return None if any(r[0] is None for r in rows) else [r[0] for r in rows]


step(1, "One game", lambda: play_game(lambda G, b, p, r: G.moves(b)[0], lambda G, b, p, r: G.moves(b)[-1], None), lambda r: tuple(r) == (1, 7), "first if p == 1 else second")
step(2, "Log the result", test_match, lambda r: r == [1.0, 0.0], "Whoever goes first wins this silly match. So agent1 wins game 1 and loses game 2.")
match("L", random_agent, "R", random_agent, 4)
step(3, "Standings", standings, lambda r: len(r) == 1 and r[0][3] == 4, "SELECT agent, opponent, AVG(result), COUNT(*) FROM games GROUP BY ...")
db.execute("DELETE FROM games")
step(4, "Honest interval", lambda: interval(1.0, 10), lambda r: near(r, (.7225, 1.0), 1e-3), "10 wins out of 10 does NOT prove 100%.")

# TODO 5: this is your revision. Change ONE thing (sims or C) and predict the result before you run it.
ORIGINAL, REVISED = tree_agent(sims=30, C=1.4), tree_agent(sims=30, C=0.5)
print("\n   ... playing 180 games (about 30 seconds)")
match("original", ORIGINAL, "random", random_agent, 40); match("revised", REVISED, "random", random_agent, 40); match("revised", REVISED, "original", ORIGINAL, 100)
print("\n  agent      opponent   result   95% interval      games")
rows = standings()
for a, o, r, n in rows:
    lo, hi = interval(r, n); print(f"  {a:<9}  {o:<9}  {r:.0%}     {lo:.0%} to {hi:.0%}     {n}")
r, n = [(x[2], x[3]) for x in rows if x[1] == "original"][0]; lo, hi = interval(r, n)
print("\n  " + ("The revision is better." if lo > .5 else "The revision is worse." if hi < .5 else "Not proven. The interval contains 50%. Play more games, or make a bolder change."))
fig, ax, save = chart("w12_tournament.png"); y = range(len(rows))
ax.errorbar([x[2] for x in rows], y, xerr=np.array([[x[2] - interval(x[2], x[3])[0], max(0, interval(x[2], x[3])[1] - x[2])] for x in rows]).T, fmt="o", color=BLUE, capsize=5)
ax.axvline(.5, color=AMBER, ls="--"); ax.set(yticks=list(y), yticklabels=[f"{x[0]} vs {x[1]}" for x in rows], xlim=(0, 1.05), ylim=(-.6, len(rows) - .4), xlabel="average result", title="Is the revised agent better?"); save()
