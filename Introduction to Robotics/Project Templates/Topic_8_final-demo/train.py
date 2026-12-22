"""One model for six things. Hands of all skin tones are in the training data on purpose."""
import os

import numpy as np

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["hand", "chair", "shoe", "circle", "square", "triangle"]


def examples(first, n):
    out = []
    for name in NAMES:
        for s in range(first, first + n):
            tone = s % len(jl.SKIN) if name == "hand" else None
            out.append((jl.crop16(jl.picture(name, s, tone=tone)), name))
    return out


def main(n=30):
    train, test = examples(0, n), examples(600, 30)
    model = jl.Softmax(NAMES).fit([x for x, _ in train], [y for _, y in train])
    accuracy = float(np.mean([model.predict(x)[0] == y for x, y in test]))
    print("  %d training pictures, %.0f%% right on %d hidden pictures" % (len(train), 100 * accuracy, len(test)))
    model.save(os.path.join(HERE, "model.npz"))
    return accuracy


if __name__ == "__main__":
    main()
