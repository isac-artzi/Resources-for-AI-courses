"""Collect labeled pictures: drawn ones on a laptop, camera pictures on the robot."""
import argparse
import csv
import json
import os

from PIL import Image

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.json")) as f:
    CONFIG = json.load(f)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="draw", choices=["draw", "robot"])
    args = p.parse_args(argv)
    bot = jl.connect("robot") if args.mode == "robot" else None
    os.makedirs(os.path.join(HERE, "dataset"), exist_ok=True)
    rows = []
    for name in CONFIG["classes"]:
        for k in range(CONFIG["pictures_per_class"]):
            if bot:
                input("Hold up %s number %d, then press Enter " % (name, k + 1))
            picture = bot.frame() if bot else jl.picture(name, seed=k)
            path = "dataset/%s_%02d.png" % (name, k)
            Image.fromarray(picture).save(os.path.join(HERE, path))
            rows.append((path, name))
    with open(os.path.join(HERE, "labels.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("file", "label")] + rows)
    if bot:
        bot.close()
    print("  %d pictures in dataset/, labels in labels.csv" % len(rows))
    return rows


if __name__ == "__main__":
    main()
