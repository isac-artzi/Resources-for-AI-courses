"""
Topic 5 - Week 10 Thursday
Good guesses first: heuristic search in Connect Four

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w10_thu_good_guesses_first.py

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
from juno_kit import step, chart, ConnectFour as C, CENTER, BLUE, AMBER, GREEN

# Connect Four. C.moves(b), C.play(b, column, player), C.winner(b), C.over(b), C.show(b) work as on Tuesday.
# C.lines_of(b, player, k)  = how many groups of four cells hold exactly k of this player's discs and none of the opponent's.
# C.count(b, player, CENTER) = how many discs this player has in the middle column.
looked = {"n": 0}


def guess(b, player):
    # TODO 1: we cannot look to the end, so we need a good guess of who is ahead. Build a score for `player`:
    #         5 * (my groups with 3) + 1 * (my groups with 2) + 2 * (my discs in the CENTER)   minus the same for the opponent.
    def side(p):
        return None      # <- your code here
    me, other = side(player), side(-player)
    return None if me is None else me - other


def left_to_right(b, player):
    return C.moves(b)


def center_first(b, player):
    # TODO 2: return the same moves in a better order: columns close to the middle (3) first.
    #         Pattern:  sorted(C.moves(b), key=lambda c: abs(c - 3))
    return None      # <- your code here


def search(b, player, depth, order, alpha=-1e9, beta=1e9):
    # TODO 3: Tuesday's pruned search with two changes: it stops at depth 0 and uses the guess, and it asks `order` for the moves.
    #         A win is worth 1000 + depth (so a faster win is better).
    looked["n"] += 1
    w = C.winner(b)
    if w:
        return w * player * (1000 + depth)
    if not C.moves(b):
        return 0
    if depth == 0:
        return guess(b, player)
    for m in order(b, player):
        return None      # <- your code here
    return alpha


def best_move(b, player, depth, order=center_first):
    # TODO 4: the column with the best search value. Each column m is worth  -search(next board, -player, depth - 1, order)
    return None      # <- your code here


def build(columns):
    b, p = C.empty, 1
    for c in columns:
        b = C.play(b, c, p); p = -p
    return b


three = build([3, 0, 3, 0, 3])                   # X has three in the middle column, O to move
step(1, "A good guess", lambda: (guess(three, 1), guess(three, -1)), lambda r: r[0] > 5 and r[0] == -r[1], "Three terms, added up.")
step(2, "Better order", lambda: center_first(C.empty, 1), lambda r: r[0] == 3 and set(r[-2:]) == {0, 6}, "sorted(..., key=...)")
step(3, "Search with a limit", lambda: search(three, 1, 1, left_to_right), lambda r: r >= 1000, "Same three ideas as Tuesday: v, alpha, break.")
step(4, "Best move", lambda: (best_move(three, 1, 2), best_move(three, -1, 2)), lambda r: tuple(r) == (3, 3), "X wins in the middle. O must block there.")

middle = build([3, 3, 2, 4, 4, 2, 3])
print(); C.show(middle)
print("\n  depth   left to right   center first   saved")
depths, a, c = [1, 2, 3, 4, 5, 6], [], []
for d in depths:
    out = []
    for order in (left_to_right, center_first):
        looked["n"] = 0; search(middle, -1, d, order); out.append(looked["n"])
    a.append(out[0]); c.append(out[1]); print(f"  {d:<5}   {out[0]:>10,}      {out[1]:>10,}      {1 - out[1] / out[0]:.0%}")
print(f"\n  O should play column {best_move(middle, -1, 5)}. (depth 5)")
fig, ax, save = chart("w10_order.png")
ax.semilogy(depths, [7.0 ** d for d in depths], "--", color="#8a90a0", label="everything (7 to the power of depth)")
ax.semilogy(depths, a, "o-", color=AMBER, lw=2.5, label="pruning, left to right"); ax.semilogy(depths, c, "o-", color=BLUE, lw=2.5, label="pruning, center first")
ax.set(xlabel="moves ahead", ylabel="positions looked at (log scale)", title="Good guesses first, less work later"); save()
# TODO 5 (experiment): write worst_first (edges first). How much does a bad order cost at depth 6?
