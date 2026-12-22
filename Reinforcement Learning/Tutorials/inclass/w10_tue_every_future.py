"""
Topic 5 - Week 10 Tuesday
Every possible future: minimax

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w10_tue_every_future.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import time
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, chart, TicTacToe as T, BLUE, AMBER

# Players are 1 (X) and -1 (O). A board is a tuple of nine numbers.
# Tools:  T.moves(board)   T.play(board, move, player)   T.winner(board)   T.over(board)   T.show(board)
looked = {"n": 0}                       # how many positions did we look at?


def final_score(board, player):
    # TODO 1: the game is over. What is it worth for `player`?   1 = won, -1 = lost, 0 = draw.
    #         T.winner(board) is 1, -1 or 0. Multiply it by player.
    return None      # <- your code here


def value(board, player):
    # TODO 2: the best result `player` (who moves now) can force. Three lines:
    #         if T.over(board): return final_score(board, player)
    #         what is good for the opponent is bad for me, so each move is worth  -value(T.play(board, m, player), -player)
    #         return the max over all moves m
    looked["n"] += 1
    return None      # <- your code here


def best_move(board, player):
    # TODO 3: return the move with the highest worth.    Pattern:  max(T.moves(board), key=lambda m: ...)
    return None      # <- your code here


def pruned(board, player, alpha=-2, beta=2):
    # TODO 4: the same value, but skip what cannot matter (alpha-beta pruning).
    #         alpha = what I already have for sure.   beta = what the opponent already has for sure.
    #         For each move:  v = -pruned(next board, -player, -beta, -alpha)     alpha = max(alpha, v)
    #         If alpha >= beta: stop looking (break), the opponent will never allow this position.      Return alpha.
    looked["n"] += 1
    if T.over(board):
        return final_score(board, player)
    for m in T.moves(board):
        return None      # <- your code here
    return alpha


X_WINS = (1, 1, 0, -1, -1, 0, 0, 0, 0)            # X to move wins at 2
MUST_BLOCK = (1, 0, 0, 0, 1, 0, -1, 0, 0)         # O to move must block at 8
step(1, "Final score", lambda: (final_score((1, 1, 1, -1, -1, 0, 0, 0, 0), 1), final_score((1, 1, 1, -1, -1, 0, 0, 0, 0), -1)), lambda r: tuple(r) == (1, -1), "One multiplication.")
step(2, "Every future", lambda: (value(X_WINS, 1), value((1, -1, 1, -1, 0, 0, 0, 0, 0), 1)), lambda r: tuple(r) == (1, 1), "The minus sign appears twice: in front of value, and in front of player.")
step(3, "Best move", lambda: (best_move(X_WINS, 1), best_move(MUST_BLOCK, -1)), lambda r: tuple(r) == (2, 8), "O must stop the diagonal 0-4-8.")
step(4, "Prune", lambda: (pruned(X_WINS, 1), pruned(MUST_BLOCK, -1)), lambda r: tuple(r) == (1, 0), "Swap AND negate the two limits.")

print("\n  position after           looked at (all)   looked at (pruned)   same answer?")
boards, counts = [((1, -1, 1, -1, 0, 0, 0, 0, 0), "4 moves"), ((1, 0, 0, 0, -1, 0, 0, 0, 0), "2 moves"), ((1,) + (0,) * 8, "1 move"), (T.empty, "0 moves")], []
for b, name in boards:
    p = 1 if sum(b) == 0 else -1
    looked["n"] = 0; t = time.time(); v = value(b, p); n1, t1 = looked["n"], time.time() - t
    looked["n"] = 0; w = pruned(b, p); n2 = looked["n"]; counts.append((name, n1, n2))
    print(f"  {name:<20}   {n1:>12,}      {n2:>12,}           {v == w}")
print(f"\n  The last search took {t1:.1f} seconds. The value of the empty board is {v}: with perfect play nobody wins.")
print("  Connect Four has about 4,500,000,000,000 positions. This method will not finish before the end of the semester.")
fig, ax, save = chart("w10_futures.png"); x = np.arange(4)
ax.bar(x - .2, [c[1] for c in counts], .4, color=AMBER, label="every future"); ax.bar(x + .2, [c[2] for c in counts], .4, color=BLUE, label="with pruning")
ax.set(yscale="log", xticks=x, xticklabels=[c[0] for c in counts], xlabel="already played", ylabel="positions looked at (log scale)", title="Same answer, less work"); save()
# TODO 5 (experiment): play against it. Call best_move in a small loop with input(). Can you ever win?
