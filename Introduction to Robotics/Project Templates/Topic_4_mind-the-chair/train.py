"""Train the object model, test it on pictures that it has never seen, and save it.

    python train.py                       drawn pictures (works at once)
    python train.py --folder my_photos    your own: my_photos/chair/*.png and my_photos/shoe/*.png
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["chair", "shoe"]


def drawn(first, n):
    return [(jl.crop16(jl.picture(name, seed)), name) for name in NAMES for seed in range(first, first + n)]


def photos(folder):
    out = []
    for name in NAMES:
        for path in sorted(glob.glob(os.path.join(folder, name, "*.*"))):
            crop = jl.crop16(np.asarray(Image.open(path).convert("RGB").resize((jl.SIZE, jl.SIZE))))
            if crop is None:
                print("  no object found in", path)
            else:
                out.append((crop, name))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", default="")
    args = p.parse_args(argv)
    if args.folder:
        data = photos(args.folder)
        order = np.random.RandomState(0).permutation(len(data))
        cut = int(0.7 * len(data))
        train, test = [data[i] for i in order[:cut]], [data[i] for i in order[cut:]]
    else:
        train, test = drawn(0, 25), drawn(500, 40)
    model = jl.Softmax(NAMES).fit([x for x, _ in train], [y for _, y in train])
    right = [model.predict(x)[0] == y for x, y in test]
    print("  trained on %d pictures, %.0f%% right on %d hidden pictures" % (len(train), 100 * np.mean(right), len(test)))
    model.save(os.path.join(HERE, "model.npz"))
    return float(np.mean(right))


if __name__ == "__main__":
    main()
