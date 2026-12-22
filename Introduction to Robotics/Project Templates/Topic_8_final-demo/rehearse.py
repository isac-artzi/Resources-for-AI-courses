"""The rehearsal: every pair, every skin tone, then GO or NOT YET."""
import jetank_lab as jl
import main

C = main.CONFIG


def right(model, name, seed, tone=None):
    crop = jl.crop16(jl.picture(name, seed, tone=tone))
    return crop is not None and model.predict(crop)[0] == name


def pair_scores(model, n=20):
    return {(a, b): sum(right(model, a if k % 2 == 0 else b, 3000 + k) for k in range(n)) for a, b in C["pairs"]}


def tone_rates(model, n=20):
    """Share of recognized hands for every skin tone of the simulator."""
    return {t: sum(right(model, "hand", 4000 + k, t) for k in range(n)) / float(n) for t in range(len(jl.SKIN))}


def decide(pairs, tones):
    """Returns (go, list of reasons against it)."""
    reasons = ["%s against %s: only %d of 20" % (a, b, s) for (a, b), s in pairs.items() if s < C["minimum_right_of_20"]]
    gap = max(tones.values()) - min(tones.values())
    if gap > C["maximum_gap"]:
        reasons.append("hands: the gap between skin tones is %.0f%%" % (100 * gap))
    return not reasons, reasons


if __name__ == "__main__":
    model = main.load_model()
    pairs, tones = pair_scores(model), tone_rates(model)
    go, reasons = decide(pairs, tones)
    lines = ["%-8s against %-9s %2d of 20" % (a, b, s) for (a, b), s in pairs.items()]
    lines += ["hands, tone %d (0 is light): %3.0f%%" % (t, 100 * r) for t, r in tones.items()]
    lines += ["DECISION: " + ("GO" if go else "NOT YET")] + ["  because " + r for r in reasons]
    lines += ["Weakest pair, practice it: %s against %s" % min(pairs, key=pairs.get)]
    print("  " + "\n  ".join(lines))
    with open("rehearsal.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
