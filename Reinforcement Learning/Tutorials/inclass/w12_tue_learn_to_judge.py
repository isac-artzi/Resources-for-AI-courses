"""
Topic 5 - Week 12 Tuesday
Learn to judge a position

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w12_tue_learn_to_judge.py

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
from juno_kit import step, near, chart, TicTacToe as T, LINES, random_agent, perfect_moves, BLUE, AMBER, GREEN

# A thousand random games per move is slow. A master looks at the board and FEELS who is ahead. Juno can learn that feeling.


def features(board, player):
    # TODO 1: four numbers that describe the board for `player`. For the 8 LINES (three cells each), count:
    #         lines with 2 of mine and 0 of theirs, 1 of mine and 0 of theirs, 2 of theirs and 0 of mine, 1 of theirs and 0 of mine.
    #         `mine` and `theirs` below hold the counts of every line.  Pattern:  np.sum((mine == 2) & (theirs == 0))
    cells = np.array([[board[i] * player for i in line] for line in LINES])
    mine, theirs = (cells == 1).sum(1), (cells == -1).sum(1)
    return None      # <- your code here


def judge(w, x):
    # TODO 2: a number between -1 (I will lose) and 1 (I will win):   np.tanh(x @ w)
    return None      # <- your code here


def gradient(w, X, z):
    # TODO 3: X = many boards, z = how each game ended (-1, 0, 1). Loss = average of (judge - z) squared. Its gradient:
    #         v = judge(w, X)        2 * X.T @ ((v - z) * (1 - v ** 2)) / len(z)
    return None      # <- your code here


def feeling_agent(w):
    # TODO 4: try every move, and choose the one that leaves the OPPONENT in the worst position according to the judge.
    #         After my move the opponent plays next, so ask:  judge(w, features(next board, -player))     smaller is better for me.
    #         A move that wins at once is worth -2.
    def agent(game, board, player, rng):
        def worth(m):
            nxt = T.play(board, m, player)
            if T.winner(nxt) == player:
                return -2
            return None      # <- your code here
        return min(T.moves(board), key=worth)
    return agent


def self_play(agent, games, rng, chance=0.3):
    X, z = [], []
    for _ in range(games):
        b, p, seen = T.empty, 1, []
        while not T.over(b):
            m = random_agent(T, b, p, rng) if rng.random() < chance else agent(T, b, p, rng)
            b = T.play(b, m, p); p = -p; seen.append((b, p))
        for b_, p_ in seen[:-1]:
            X.append(features(b_, p_)); z.append(T.winner(b) * p_)
    return np.array(X), np.array(z, float)


def score(agent, rng, games=300):
    res = []
    for i in range(games):
        b, p, me = T.empty, 1, 1 if i % 2 else -1
        while not T.over(b):
            b = T.play(b, agent(T, b, p, rng) if p == me else random_agent(T, b, p, rng), p); p = -p
        res.append(T.winner(b) * me)
    return np.mean(np.array(res) == 1), np.mean(np.array(res) == -1)


rng = np.random.default_rng(0); b0 = (1, 1, 0, 0, -1, 0, 0, 0, 0)
step(1, "What to look at", lambda: features(b0, 1), lambda r: near(r, [1, 1, 0, 2]), "Four np.sum lines inside np.array([...]). & needs parentheses around each part.")
step(2, "The judge", lambda: judge(np.array([1., 0]), np.array([[0., 5], [10, 0]])), lambda r: near(r, [0, 1], 1e-3), "One line.")
X0, z0, w0 = rng.normal(size=(20, 4)), rng.choice([-1., 0, 1], 20), np.array([.1, .2, -.1, 0.])
step(3, "Learn from results", lambda: gradient(w0, X0, z0), lambda r: near(r, [(np.mean((np.tanh(X0 @ (w0 + e)) - z0) ** 2) - np.mean((np.tanh(X0 @ (w0 - e)) - z0) ** 2)) / 2e-5 for e in np.eye(4) * 1e-5], 1e-4), "Copy the formula carefully. The last part is the slope of tanh.")
step(4, "Play by feeling", lambda: feeling_agent(np.array([1., .1, -1, -.1]))(T, (1, 0, 0, 0, 1, 0, -1, 0, 0), -1, rng), lambda m: m == 8, "The opponent's view: features(nxt, -player)")

w, log = np.zeros(4), []
print("\n  round   wins   losses   what the judge learned (my 2s, my 1s, their 2s, their 1s)")
for rnd in range(5):
    win, lose = score(feeling_agent(w) if rnd else random_agent, np.random.default_rng(9)); log.append((win, lose))
    print(f"  {rnd:<5}   {win:.0%}    {lose:>4.0%}     {w.round(2)}")
    X, z = self_play(feeling_agent(w) if rnd else random_agent, 300, rng)
    for _ in range(400):
        w = w - 0.2 * gradient(w, X, z)
fig, ax, save = chart("w12_judge.png")
ax.plot([l[0] for l in log], "o-", color=BLUE, lw=2.5, label="wins against a random player"); ax.plot([l[1] for l in log], "o-", color=AMBER, lw=2.5, label="losses")
ax.set(xticks=range(5), xlabel="rounds of self-play", ylabel="share of 300 games", ylim=(0, 1), title="Juno teaches itself to judge"); save()
# TODO 5 (discuss): AlphaZero does the same with a deep network and millions of games. Which part of today's file would grow?
