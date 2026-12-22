"""Train the model for hand, chair and shoe. Prints the result on hidden pictures."""
import os

import numpy as np

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["hand", "chair", "shoe"]


def main(n=25):
    data = lambda first, k: [(jl.crop16(jl.picture(name, s)), name) for name in NAMES for s in range(first, first + k)]
    train, test = data(0, n), data(500, 40)
    model = jl.Softmax(NAMES).fit([x for x, _ in train], [y for _, y in train])
    accuracy = float(np.mean([model.predict(x)[0] == y for x, y in test]))
    print("  %d training pictures, %.0f%% right on %d hidden pictures" % (len(train), 100 * accuracy, len(test)))
    model.save(os.path.join(HERE, "model.npz"))
    return accuracy


if __name__ == "__main__":
    main()
