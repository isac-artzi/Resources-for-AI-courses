"""Many trials instead of one lucky run: success rate with a 95% Wilson interval."""
import argparse
import csv
import math

import jetank_lab as jl
import main


def interval(rate, n, z=1.96):
    middle = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)


def run(trials):
    model, rows = main.load_model(), []
    for k in range(trials):
        shown = ("hand", "chair", "shoe")[k % 3]
        bot = jl.connect("sim", world=[jl.thing(shown, ahead=25 + k % 20, seed=1000 + k, to=0.5)], start=(80.0, 90.0, 0.0), seed=k)
        said, distance = main.perform(bot, model)
        rows.append({"trial": k + 1, "shown": shown, "said": said, "distance_cm": round(distance, 1), "ok": said == shown})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--bug", default="none", choices=sorted(main.BUGS))
    args = p.parse_args()
    main.BUG = args.bug
    rows = run(args.trials)
    rate = sum(r["ok"] for r in rows) / float(len(rows))
    low, high = interval(rate, len(rows))
    print("  %d trials: %.0f%% right, the true rate is probably between %.0f%% and %.0f%%" % (len(rows), 100 * rate, 100 * low, 100 * high))
    with open("trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
