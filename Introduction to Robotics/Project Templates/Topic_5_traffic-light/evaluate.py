"""How good is the color recognition in bright and in dark rooms?"""
import csv

import jetank_lab as jl
import main


def accuracy(light, n=20):
    """Share of right answers on n pictures of every color, in this light."""
    good = sum(main.look(jl.picture("ball", 100 + k, color=c, light=light))[0] == c for c in main.COLORS for k in range(n))
    return good / float(n * len(main.COLORS))


if __name__ == "__main__":
    rows = [(light, accuracy(light)) for light in (1.2, 1.0, 0.8, 0.6, 0.45, 0.3, 0.2)]
    for light, a in rows:
        print("  light %.2f   %3.0f%%  %s" % (light, 100 * a, "#" * int(20 * a)))
    with open("light_test.csv", "w", newline="") as f:
        csv.writer(f).writerows([("light", "accuracy")] + rows)
