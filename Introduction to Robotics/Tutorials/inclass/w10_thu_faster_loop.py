"""
Topic 5 - Week 10 Thursday
Faster: how many times per second does your robot think?

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w10_thu_faster_loop.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

def median_ms(function, repeat=15):
    """Run function several times and return the median duration in milliseconds."""
    times = []
    for _ in range(repeat):
        # TODO 1: start = time.perf_counter()     function()     append the difference * 1000
        times.append(None)      # <- your code here
    return None if None in times else float(np.median(times))


def shrink(frame, skip):
    """Keep only every skip-th row and every skip-th column."""
    # TODO 2: slicing with a step: frame[::skip, ::skip]
    return None      # <- your code here


def blind_cm(speed_cm_s, milliseconds):
    """How far does the robot drive while it thinks?"""
    # TODO 3
    return None      # <- your code here


def choose(table, minimum=95):
    """table is a list of (skip, milliseconds, percent right). Return the FASTEST skip with at least minimum percent."""
    # TODO 4
    return None      # <- your code here


def recognize(frame, skip):
    small = shrink(frame, skip)
    counts = {n: jl.color_mask(small, n).mean() for n in ("red", "yellow", "green")}
    best = max(counts, key=counts.get)
    return best if counts[best] > .0003 else "none"


step(1, "Stopwatch", lambda: median_ms(lambda: time.sleep(.004), 5), lambda v: 3.5 < v < 30, "perf_counter gives seconds. Multiply by 1000.")
step(2, "Fewer pixels", lambda: shrink(np.zeros((224, 224, 3)), 4), lambda s: s.shape == (56, 56, 3), "frame[::skip, ::skip]")
step(3, "Blind", lambda: blind_cm(20, 500), lambda v: v == 10, "speed * seconds")
step(4, "Choose", lambda: choose([(1, 20, 100), (2, 6, 97), (4, 2, 80)]), lambda s: s == 2, "First throw away the rows below minimum, then take the smallest time.")

# test pictures: balls from near to very far away
tests = []
for k in range(60):
    name = ("red", "yellow", "green")[k % 3]
    tests.append((name, jl.connect(world=[jl.thing("ball", 42 + 2.6 * k, 84 + 1.7 * (k % 8), base=6.5, color=name)], start=(12, 90, 0), seed=k).frame()))
table = []
print("\n  skip   time      right   blind cm at 20 cm/s")
for skip in (1, 2, 4, 8, 16, 32):
    ms = median_ms(lambda: recognize(tests[0][1], skip))
    ok = 100 * np.mean([recognize(f, skip) == n for n, f in tests])
    table.append((skip, ms, ok)); print("  %3d  %6.2f ms   %4.0f%%   %.2f" % (skip, ms, ok, blind_cm(20, ms)))
best = choose(table); print("  Your choice: every pixel number %d" % best)
fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.plot([r[1] for r in table], [r[2] for r in table], "o-", color="#c2571a", lw=2)
for s, m, o in table:
    ax.annotate("skip %d" % s, (m, o), xytext=(6, -12), textcoords="offset points")
ax.axhline(95, color="#1f4e5f", ls="--"); ax.set(xscale="log", xlabel="time per picture (ms)", ylabel="right answers (%)", title="Speed or sight?")
fig.tight_layout(); fig.savefig("w10_speed_or_sight.png", dpi=120); print("  Chart saved as w10_speed_or_sight.png")
