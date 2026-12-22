"""
Topic 7 - Week 15 Wednesday
The name factory: a forger and a critic, in 60 lines

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.
The forger invents names, letter by letter. The critic compares them with real names. Both improve.

Install once:  pip install pandas numpy
Run:           python w15_wed_the_name_factory.py
Created by Isac Artzi
"""
import numpy as np
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

REAL = """amelia aria aurora bella camila carmen clara daniela elena eliana emilia gabriela helena isabela julia
juliana karina laura leila lila lorena lucia luna marina mariana melina miranda natalia nora olivia paloma petra
ramona rosa sabrina selena serena silvia sofia talia tamara valeria vera victoria viviana yara zara adela alina""".split()
AB = "^abcdefghijklmnopqrstuvwxyz$"; N = len(AB); IX = {c: i for i, c in enumerate(AB)}      # ^ starts a name, $ ends it


def pairs(names):
    """How often does each letter follow each letter? A table of 28 x 28 counts."""
    C = np.zeros((N, N))
    for name in names:
        s = "^" + name + "$"
        # TODO 1: for every neighbor pair in s, add 1 to C[IX[first], IX[second]].    Hint: zip(s, s[1:])
        pass
    return C if C.any() else None


def forge(G, rng, longest=12):
    """The generator: start at ^, and roll the dice for the next letter until $."""
    i, out = 0, ""
    while len(out) < longest:
        # TODO 2: pick the next letter:   i = rng.choice(N, p=G[i] / G[i].sum())
        #         If it is $ (number N - 1), stop with break. Otherwise add AB[i] to out.
        i = None      # <- your code here
        if i is None:
            return None
        break      # <- your code here
    return out


def critic(name, real, fake):
    """The discriminator: how much more does this name look like the real pile than like the fake pile?"""
    s = "^" + name + "$"
    # TODO 3: the mean over the neighbor pairs of   log(real[p, n]) - log(fake[p, n]).   Above 0 means "looks real".
    return None      # <- your code here


def shares(C, crumbs=.05):
    """Counts to probabilities, with a few crumbs for everybody so that no log is minus infinity."""
    C = C + crumbs
    return C / C.sum(1, keepdims=True)


def play(rounds=12, n=300, keep=.25, mix=.6, seed=0, verbose=True):
    rng = np.random.default_rng(seed); real = shares(pairs(REAL)); G = np.ones((N, N)); G[:, 0] = 0; rows = []
    for k in range(1, rounds + 1):
        fakes = [f for f in (forge(G, rng) for _ in range(n)) if f] or ["a"]
        fake = shares(pairs(fakes))                                          # the critic studies today's fakes
        marks = np.array([critic(f, real, fake) if len(f) > 2 else -9 for f in fakes])      # too short: an obvious fake
        best = [fakes[i] for i in np.argsort(-marks)[:int(keep * len(fakes))]]
        # TODO 4: the forger learns from its best fakes:   G = (1 - mix) * G + mix * N * shares(pairs(best), .005)
        #         then forbid the start sign again:        G[:, 0] = 0
        gap = np.mean([critic(r, real, fake) for r in REAL]) - np.mean([critic(f, real, fake) for f in fakes])
        rows.append((gap, len(set(fakes)) / len(fakes), fakes[:6]))
        if verbose:
            print(f"  round {k}: critic's advantage {gap:5.2f}   unique {rows[-1][1]:4.0%}   {', '.join(fakes[:6])}")
    return rows


step(1, "Count the pairs", lambda: pairs(["ana"]), lambda c: c.sum() == 4 and c[IX["a"], IX["n"]] == 1, "^a, an, na, a$ : four pairs")
step(2, "Forge a name", lambda: forge(pairs(["ana", "ana"]), np.random.default_rng(1)), lambda s: set(s) <= set("an"), "rng.choice returns a number; AB[number] is the letter.")
R, F = shares(pairs(REAL)), shares(np.ones((N, N)))
step(3, "The critic", lambda: critic("marina", R, F), lambda v: v > 1 and critic("xqzk", R, F) < 0, "log(real) minus log(fake), then the mean")
step(4, "Learn from the best", lambda: (lambda g: True if g[-1][0] < .75 * g[0][0] else None)(play(verbose=False)), None, "Update G inside play().")

print("\n  The duel. When the critic's advantage falls, the forger is getting better:\n"); play()
print("\n  A greedy forger (it copies only its 3 best fakes each round):\n"); play(keep=.01, mix=.9)
print("\nTODO 5 (write 2 or 3 sentences): compare the 'unique' column of the two duels. What goes wrong for the greedy forger, and what is this failure called?")
