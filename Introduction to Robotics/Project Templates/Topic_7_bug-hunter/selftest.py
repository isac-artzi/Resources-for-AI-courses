"""Test every stage alone, with a known answer. The first failure is the stage to repair."""
import argparse

import numpy as np

import jetank_lab as jl
import main

KNOWN = {name: jl.picture(name, 321) for name in ("hand", "chair", "shoe")}


def stages(model):
    crop = {n: main.stage_detect(p)[0] for n, p in KNOWN.items()}
    return [("camera", "a red picture stays red", lambda: main.stage_camera(np.array([[[200, 10, 20]]]))[0, 0].tolist() == [200, 10, 20]),
            ("detect", "one object in every known picture", lambda: all(c is not None for c in crop.values())),
            ("name", "the three known names", lambda: all(main.stage_name(model, c)[0] == n for n, c in crop.items())),
            ("distance", "14 cm wide, 70 pixels, focal 160: 32 cm", lambda: abs(main.stage_distance("shoe", {"width": 70}, 160.0) - 32) < 0.1)]


def run(model):
    """Print every result. Returns the name of the first broken stage, or None."""
    first, lines = None, []
    for name, promise, test in stages(model):
        ok = bool(test())
        lines.append("%s  %-9s %s" % ("PASS" if ok else "FAIL", name, promise))
        if not ok and first is None:
            first = name
    lines.append("first broken stage: %s" % (first or "none"))
    print("  " + "\n  ".join(lines))
    with open("selftest_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    return first


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bug", default="none", choices=sorted(main.BUGS))
    main.BUG = p.parse_args().bug
    run(main.load_model())
