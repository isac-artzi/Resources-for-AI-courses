"""Check the labels, train, test on hidden pictures, save the model and an honest report."""
import csv
import os

import numpy as np
from PIL import Image

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    with open(os.path.join(HERE, "labels.csv")) as f:
        rows = list(csv.DictReader(f))
    X, y = [], []
    for r in rows:
        crop = jl.crop16(np.asarray(Image.open(os.path.join(HERE, r["file"])).convert("RGB").resize((jl.SIZE, jl.SIZE))))
        if crop is None:
            print("  no object found in", r["file"])
        else:
            X.append(crop)
            y.append(r["label"])
    return X, y


def leave_one_out(X, y, names):
    """With few pictures: hide ONE picture, train on the others, test the hidden one. Repeat for every picture."""
    table = np.zeros((len(names), len(names)), dtype=int)
    for i in range(len(X)):
        model = jl.Softmax(names).fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:], epochs=150)
        table[names.index(y[i]), names.index(model.predict(X[i])[0])] += 1
    return table


def main():
    X, y = load()
    names = sorted(set(y))
    counts = {n: y.count(n) for n in names}
    table = leave_one_out(X, y, names)
    accuracy = np.trace(table) / float(table.sum())
    lines = ["pictures: %s" % counts, "balanced: %s" % ("yes" if len(set(counts.values())) == 1 else "NO"),
             "accuracy on hidden pictures (leave one out): %.0f%%" % (100 * accuracy), "", "it was \\ it said  " + "  ".join("%9s" % n for n in names)]
    lines += ["%-16s  " % n + "  ".join("%9d" % v for v in row) for n, row in zip(names, table)]
    print("  " + "\n  ".join(lines))
    with open(os.path.join(HERE, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    jl.Softmax(names).fit(X, y).save(os.path.join(HERE, "model.npz"))
    return accuracy


if __name__ == "__main__":
    main()
