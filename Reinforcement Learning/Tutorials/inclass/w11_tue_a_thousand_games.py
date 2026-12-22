"""
Topic 5 - Week 11 Tuesday
Imagine a thousand games: Monte Carlo tree search

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy matplotlib
Run:           python w11_tue_a_thousand_games.py

The Painted Mesa Science Museum is fictional; all data is synthetic.   Created by Isac Artzi
"""
import math
import numpy as np
# --- course kit: uses juno_kit.py from this folder, or downloads it once ---
try:
    import juno_kit
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Reinforcement%20Learning/Tutorials/inclass/juno_kit.py", "juno_kit.py")
    import juno_kit
from juno_kit import step, near, chart, TicTacToe as T, perfect_moves, BLUE, AMBER

rng = np.random.default_rng(0)


class Node:
    """One position in the tree. wins are counted for the player who just moved INTO this position."""
    def __init__(self, board, to_move, parent=None):
        self.board, self.to_move, self.parent = board, to_move, parent
        self.children, self.wins, self.visits = {}, 0.0, 0


def uct(wins, visits, parent_visits, C=1.4):
    # TODO 1: how attractive is this child?   wins / visits  +  C * sqrt( log(parent_visits) / visits )
    #         The first part says "it went well". The second part says "we hardly know it". Use math.sqrt and math.log.
    return None      # <- your code here


def select(node):
    # TODO 2: SELECTION. While the game is not over and every move already has a child, go down to the most attractive child.
    #         best = max(node.children.values(), key=lambda c: uct(c.wins, c.visits, node.visits))
    while not T.over(node.board) and len(node.children) == len(T.moves(node.board)):
        return None      # <- your code here
    return node


def expand(node):
    """EXPANSION: add one new move to the tree (done for you)."""
    if T.over(node.board):
        return node
    m = int(rng.choice([m for m in T.moves(node.board) if m not in node.children]))
    node.children[m] = Node(T.play(node.board, m, node.to_move), -node.to_move, node)
    return node.children[m]


def rollout(board, player):
    # TODO 3: SIMULATION. Play random moves until the game is over, then return T.winner(board).
    #         while not T.over(board): pick a random move, play it, switch the player
    return None      # <- your code here


def backup(node, winner):
    # TODO 4: BACKPROPAGATION. Walk up to the root. At every node: visits + 1, and wins + 1 if the winner is the player
    #         who moved INTO this node (that is -node.to_move), + 0.5 for a draw (winner == 0).    Return the root.
    while True:
        return None      # <- your code here
        if node.parent is None:
            return node
        node = node.parent


def think(board, player, games=1000):
    root = Node(board, player)
    for _ in range(games):
        leaf = expand(select(root))
        backup(leaf, rollout(leaf.board, leaf.to_move))
    return root


def small_tree():
    root = Node(T.empty, 1); child = Node(T.play(T.empty, 4, 1), -1, root); done = backup(child, 1); backup(child, 0); return done and (child.wins, child.visits, root.wins, root.visits)


full = Node((1, 1, 0, -1, -1, 1, 1, -1, 0), -1); full.visits = 20
for m, w in ((2, 2.), (8, 9.)):
    full.children[m] = Node(T.play(full.board, m, -1), 1, full); full.children[m].wins, full.children[m].visits = w, 10
step(1, "How attractive?", lambda: uct(5, 10, 100, 1), lambda r: near(r, .5 + math.sqrt(math.log(100) / 10)), "Two parts, added.")
step(2, "Selection", lambda: select(full), lambda r: r.board[8] == -1 or r.board[2] == -1, "node = max(...)  Assign it, so that the loop goes down.")
step(3, "Simulation", lambda: [rollout(T.empty, 1) for _ in range(500)], lambda r: .45 < np.mean(np.array(r) == 1) < .72, "Player X moves first, so random X wins about 58% of the time.")
step(4, "Backpropagation", small_tree, lambda r: near(r, (1.5, 2, .5, 2)), "The winner is -node.to_move, because node.to_move plays next.")

board, player = (1, 0, 0, 0, 1, 0, -1, 0, 0), -1
print("\n  Juno plays O. What should it do?"); T.show(board)
root = think(board, player)
print("\n  move   imagined games   share won")
for m, c in sorted(root.children.items(), key=lambda t: -t[1].visits):
    print(f"  {m}      {c.visits:>5}            {c.wins / c.visits:.0%}")
print(f"\n  Juno chooses {max(root.children, key=lambda m: root.children[m].visits)}. The perfect answer is {perfect_moves(board, player)}.")
fig, ax, save = chart("w11_thousand_games.png"); ms = sorted(root.children)
ax.bar([str(m) for m in ms], [root.children[m].visits for m in ms], color=[BLUE if m in perfect_moves(board, player) else AMBER for m in ms])
ax.set(xlabel="move", ylabel="imagined games", title="Thinking is spending games where it matters"); save()
# TODO 5 (experiment): how many games does Juno need to find the block? Try think(board, player, 10), 30, 100.
