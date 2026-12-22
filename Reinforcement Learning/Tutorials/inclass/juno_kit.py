"""
Juno's kit - used by every in-class activity in the course.
Juno is the robot of the Painted Mesa Science Museum. The museum is FICTIONAL and all data here is
synthetic, generated from fixed random seeds, so everyone in the room gets the same numbers.

You do not need to edit this file. Keep it in the same folder as your activity.
Created by Isac Artzi
"""
import math
import sys
import numpy as np

BLUE, AMBER, GREEN, RED, GREY = "#2b3a67", "#d9822b", "#2f8f6b", "#b3403a", "#8a90a0"


# ---------------------------------------------------------------- progress checker
def step(n, name, fn, check=None, hint=""):
    """Run one TODO. Stop politely at the first one that is not finished yet."""
    def stop(tag, text):
        print(f"[{tag}] TODO {n} - {name}{text}")
        if hint:
            print(f"        Hint: {hint}")
        sys.exit(0)
    try:
        result = fn()
        if result is None or isinstance(result, (tuple, list)) and any(x is None for x in result):
            stop(" TODO ", ": not done yet. Fill it in, save, run again.")
        good = check is None or bool(check(result))
    except Exception as err:                       # show the error, but keep it short
        if "NoneType" in str(err):
            stop(" TODO ", ": not done yet. Fill it in, save, run again.")
        stop("ERROR", f"\n        {type(err).__name__}: {err}")
    if not good:
        stop("CHECK", f": it runs, but the result is not what we expect.\n        You got: {str(result)[:300]}")
    print(f"[ OK ] TODO {n} - {name}")
    return result


def near(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


def chart(name):
    """Open a chart window-free. Returns (fig, ax, save)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.spines[["top", "right"]].set_visible(False)

    def save():
        ax.legend(frameon=False) if ax.get_legend_handles_labels()[0] else None
        fig.tight_layout(); fig.savefig(name, dpi=130); print(f"\nChart saved as {name}")
    return fig, ax, save


# ---------------------------------------------------------------- Weeks 1-2: the wet floor
def wet_floor(size=4):
    """The freshly mopped lobby. This is Gymnasium's FrozenLake: the wheels slip."""
    import gymnasium as gym
    return gym.make("FrozenLake-v1", map_name=f"{size}x{size}", is_slippery=True)


def q_train(seed, alpha=0.1, episodes=6000, gamma=0.99):
    """Tabular Q-learning on the wet floor. Returns (Q table, reward of every episode)."""
    env = wet_floor(); rng = np.random.default_rng(seed); Q = np.zeros((16, 4)); log = np.zeros(episodes)
    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes)); s, _ = env.reset(seed=int(seed * 100000 + ep)); done = False
        while not done:
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s] + 1e-9 * rng.random(4)))
            s2, r, term, trunc, _ = env.step(a)
            Q[s, a] += alpha * (r + gamma * (0 if term else Q[s2].max()) - Q[s, a])
            s, done = s2, term or trunc; log[ep] += r
    return Q, log


# ---------------------------------------------------------------- Weeks 3-4, 7, 9: the gallery map
ARROWS, MOVES = "↑↓←→", [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Gallery:
    """A 5x5 gallery. Juno starts bottom left; the charger (+10) is top right; the fountain (-10) is a trap.
    Every move costs 1. The floor sends Juno sideways 10% of the time to each side."""
    n, S, A, start, charger, fountain, slip = 5, 25, 4, 20, 4, 12, 0.1

    def __init__(self):
        self.end = np.zeros(self.S, bool); self.end[[self.charger, self.fountain]] = True
        self.P, self.R = np.zeros((25, 4, 25)), np.full((25, 4), -1.0)
        for s in range(25):
            for a in range(4):
                if self.end[s]:
                    self.P[s, a, s] = 1; self.R[s, a] = 0; continue
                side = (2, 3) if a < 2 else (0, 1)
                for b, p in ((a, 1 - 2 * self.slip), (side[0], self.slip), (side[1], self.slip)):
                    self.P[s, a, self.move(s, b)] += p
                self.R[s, a] += 10 * self.P[s, a, self.charger] - 10 * self.P[s, a, self.fountain]

    def move(self, s, a):
        r, c = divmod(s, 5); dr, dc = MOVES[a]
        return s if not (0 <= r + dr < 5 and 0 <= c + dc < 5) else (r + dr) * 5 + c + dc

    def step(self, s, a, rng):
        s2 = int(rng.choice(25, p=self.P[s, a]))
        return s2, -1.0 + (10 if s2 == self.charger else -10 if s2 == self.fountain else 0), bool(self.end[s2])

    def solve(self, gamma=0.95):
        V = np.zeros(25)
        for _ in range(3000):
            V = (self.R + gamma * self.P @ V).max(1)
        return V

    def greedy(self, V, gamma=0.95):
        return np.argmax(np.round(self.R + gamma * self.P @ V, 9), 1)

    def soft_greedy(self, eps=0.3, gamma=0.95):
        """The best policy, but with some random wandering. Rows are probabilities."""
        pi = np.full((25, 4), eps / 4); pi[np.arange(25), self.greedy(self.solve(gamma), gamma)] += 1 - eps
        return pi

    def value_of(self, pi, gamma=0.95):
        """The exact value of a policy, from linear algebra."""
        P = np.einsum("sa,sat->st", pi, self.P); r = (pi * self.R).sum(1); r[self.end] = 0
        P[self.end] = 0
        return np.linalg.solve(np.eye(25) - gamma * P, r)

    def walk(self, pi, rng, s=None, a=None, limit=100):
        """One visit: a list of (state, action, reward)."""
        s = self.start if s is None else s; out = []
        for _ in range(limit):
            if a is None:
                a = int(rng.choice(4, p=pi[s]))
            s2, r, done = self.step(s, a, rng); out.append((s, a, r)); s, a = s2, None
            if done:
                break
        return out

    def show(self, values, title=""):
        """Print numbers or arrows on the map."""
        if title:
            print(f"\n{title}")
        for r in range(5):
            row = ""
            for c in range(5):
                s = r * 5 + c; v = values[s]
                cell = "CHARGE" if s == self.charger else "POOL" if s == self.fountain else (
                    ARROWS[int(v)] if np.issubdtype(np.asarray(values).dtype, np.integer) else f"{v:.1f}")
                row += f"{cell:>8}"
            print(row)


# ---------------------------------------------------------------- Weeks 5-8: the balancing act
def cartpole():
    import gymnasium as gym
    return gym.make("CartPole-v1")


def pole_probs(theta, obs):
    z = obs @ theta; z = z - z.max(-1, keepdims=True); e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def pole_episode(env, theta, rng):
    """Play one balancing episode with a linear softmax policy. Returns observations, actions, rewards."""
    o, _ = env.reset(seed=int(rng.integers(1 << 30))); O, A, R, done = [], [], [], False
    while not done:
        p = pole_probs(theta, o); a = int(rng.random() < p[1]); O.append(o); A.append(a)
        o, r, term, trunc, _ = env.step(a); R.append(r); done = term or trunc
    return np.array(O), np.array(A), np.array(R)


def race(kind, seed, steps=30000, batch=1000):
    """Really train a small agent on CartPole. kind is 'A2C' or 'PPO'. Returns (episode lengths, episode returns)."""
    env, rng = cartpole(), np.random.default_rng(seed); th = np.zeros((4, 2)); m = v = 0; k = 0
    F = lambda O: np.c_[np.ones(len(O)), O, O ** 2, O[:, 2:3] * O[:, 3:4]]
    w = np.zeros(10); L, G, used = [], [], 0
    while used < steps:
        O, A, Adv, Ret, n = [], [], [], [], 0
        while n < batch:
            o, a, r = pole_episode(env, th, rng); val = F(o) @ w; nxt = np.r_[val[1:], 0 if len(r) < 500 else val[-1]]
            d = r + 0.99 * nxt - val; g = np.zeros(len(r)); run = 0.0
            for t in range(len(r) - 1, -1, -1):
                run = d[t] + 0.99 * 0.95 * run; g[t] = run
            O.append(o); A.append(a); Adv.append(g); Ret.append(g + val); n += len(r); L.append(len(r)); G.append(r.sum())
        used += n; O, A, Adv, Ret = map(np.concatenate, (O, A, Adv, Ret)); X = F(O)
        w = np.linalg.solve(X.T @ X + 1e-2 * np.eye(10), X.T @ Ret); Adv = (Adv - Adv.mean()) / (Adv.std() + 1e-8)
        old = pole_probs(th, O)[np.arange(len(A)), A]
        for _ in range(1 if kind == "A2C" else 10):
            p = pole_probs(th, O); ratio = p[np.arange(len(A)), A] / old
            live = np.where(Adv > 0, ratio < 1.2, ratio > 0.8) if kind == "PPO" else 1.0
            g = O.T @ ((np.eye(2)[A] - p) * (Adv * ratio * live)[:, None]) / len(A)
            k += 1; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2
            th = th + 0.03 * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return np.array(L), np.array(G)


# ---------------------------------------------------------------- Weeks 10-12: games. Players are 1 and -1.
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """A board is a tuple of nine numbers: 1, -1, or 0 for empty."""
    empty = (0,) * 9

    @staticmethod
    def moves(b):
        return [i for i in range(9) if b[i] == 0]

    @staticmethod
    def play(b, m, player):
        return b[:m] + (player,) + b[m + 1:]

    @staticmethod
    def winner(b):
        """1 or -1 if somebody has a line, 0 otherwise."""
        for i, j, k in LINES:
            if b[i] and b[i] == b[j] == b[k]:
                return b[i]
        return 0

    @classmethod
    def over(cls, b):
        return cls.winner(b) != 0 or 0 not in b

    @staticmethod
    def show(b):
        for r in range(3):
            print("   " + " ".join(".XO"[b[3 * r + c]] for c in range(3)))


class ConnectFour:
    """6 rows, 7 columns. A board is a pair of integers (one bit per disc), which makes it fast."""
    empty = (0, 0)

    @staticmethod
    def moves(b):
        full = b[0] | b[1]
        return [c for c in range(7) if not full >> (c * 7 + 5) & 1]

    @staticmethod
    def play(b, c, player):
        full = b[0] | b[1]; bit = (full + (1 << c * 7)) & (0x7F << c * 7) & ~full
        return (b[0] | bit, b[1]) if player == 1 else (b[0], b[1] | bit)

    @staticmethod
    def _four(x):
        for d in (1, 6, 7, 8):
            y = x & x >> d
            if y & y >> 2 * d:
                return True
        return False

    @classmethod
    def winner(cls, b):
        return 1 if cls._four(b[0]) else -1 if cls._four(b[1]) else 0

    @classmethod
    def over(cls, b):
        return cls.winner(b) != 0 or not cls.moves(b)

    @staticmethod
    def count(b, player, cells):
        x = b[0] if player == 1 else b[1]
        return bin(x & cells).count("1")

    @classmethod
    def lines_of(cls, b, player, k):
        """How many groups of four cells hold exactly k discs of this player and none of the opponent."""
        me, you = (b[0], b[1]) if player == 1 else (b[1], b[0])
        return sum(1 for w in _FOURS if not you & w and bin(me & w).count("1") == k)

    @staticmethod
    def show(b):
        for r in range(5, -1, -1):
            print("   " + " ".join("X" if b[0] >> (c * 7 + r) & 1 else "O" if b[1] >> (c * 7 + r) & 1 else "." for c in range(7)))
        print("   0 1 2 3 4 5 6")


def _fours():
    out = []
    for c in range(7):
        for r in range(6):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if c + 3 * dc < 7 and 0 <= r + 3 * dr < 6:
                    out.append(sum(1 << ((c + i * dc) * 7 + r + i * dr) for i in range(4)))
    return out


_FOURS = _fours()
CENTER = 0x7F << 21


def perfect_moves(b, player, _memo={}):
    """All moves that are truly best in tic-tac-toe. Used to grade other agents."""
    def val(b, p):
        if (b, p) not in _memo:
            w = TicTacToe.winner(b)
            _memo[b, p] = w * p if w else 0 if 0 not in b else max(-val(TicTacToe.play(b, m, p), -p) for m in TicTacToe.moves(b))
        return _memo[b, p]
    score = {m: -val(TicTacToe.play(b, m, player), -player) for m in TicTacToe.moves(b)}
    return [m for m in score if score[m] == max(score.values())]


def random_agent(game, b, player, rng):
    return int(rng.choice(game.moves(b)))


def tree_agent(sims=100, C=1.4):
    """Monte Carlo tree search as an agent you can enter into experiments and tournaments."""
    def agent(game, b, player, rng):
        root = [b, player, None, {}, 0.0, 0]                      # board, to move, parent, children, wins, visits
        for _ in range(sims):
            n = root
            while not game.over(n[0]) and len(n[3]) == len(game.moves(n[0])):
                L = math.log(n[5]); n = max(n[3].values(), key=lambda c: c[4] / c[5] + C * math.sqrt(L / c[5]))
            if not game.over(n[0]):
                m = int(rng.choice([m for m in game.moves(n[0]) if m not in n[3]]))
                n[3][m] = n = [game.play(n[0], m, n[1]), -n[1], n, {}, 0.0, 0]
            x, p = n[0], n[1]
            while not game.over(x):
                ms = game.moves(x); x = game.play(x, ms[int(rng.random() * len(ms))], p); p = -p
            w = game.winner(x)
            while n is not None:
                n[5] += 1; n[4] += 0.5 if w == 0 else float(w == -n[1]); n = n[2]
        return max(root[3], key=lambda m: root[3][m][5])
    return agent


# ---------------------------------------------------------------- Weeks 13-15: what visitors prefer
FEATURES = ["correct", "clear", "friendly", "length"]


def preferences(n=1500, seed=0, love_of_length=0.0):
    """Pairs of answers by Juno, and which one a visitor preferred. Each answer has four numbers.
    Returns (chosen, rejected), two tables of shape (n, 4). Longer answers are a little more correct."""
    r = np.random.default_rng(seed); X = r.normal(size=(2, n, 4)); X[..., 3] = 0.6 * X[..., 0] + 0.8 * X[..., 3]
    d = (X[0] - X[1]) @ np.array([1.6, 1.0, 0.5, love_of_length]); first = r.random(n) < 1 / (1 + np.exp(-d))
    return np.where(first[:, None], X[0], X[1]), np.where(first[:, None], X[1], X[0])


PAD = 0.2


def answers(n, rng):
    """n candidate answers. Returns (true quality for the visitor, padding). Padding is sometimes extreme."""
    return rng.normal(size=n), PAD * (np.exp(rng.normal(size=n)) - 1)
