"""
Topic 2 - Week 3 Thursday
A quarter turn, and a robot that pulls to one side

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w03_thu_quarter_turn.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import math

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

bot = jl.connect(limit=900)


def turn_rate(left, right, track):
    """Speeds of the two tracks in cm/s, distance between them in cm. Return degrees per second, left is positive."""
    # TODO 1: (right - left) / track is in radians per second. Convert it with math.degrees
    return None      # <- your code here


def degrees_per_second(seconds=0.8, repeat=5):
    """Turn left several times, and return the average number of degrees per second."""
    rates = []
    for _ in range(repeat):
        bot.mark()
        bot.left(0.4); bot.wait(seconds); bot.stop(); bot.wait(0.2)
        # TODO 2: append bot.measured_turn() / seconds to rates
        pass      # <- your code here
    return float(np.mean(rates)) if rates else None


def drift(trim, seconds=2.5):
    """Drive with a stronger left track. Return how many degrees the robot turned although it should not."""
    bot.mark()
    # TODO 3: bot.motors(0.4 * trim, 0.4), wait, stop.  Then return bot.measured_turn()
    return None      # <- your code here


def best_trim(drifts):
    """drifts is {1.00: 21.3, 1.02: 12.0, ...}. Return the trim whose drift is closest to zero."""
    # TODO 4: min(drifts, key=...) with abs
    return None      # <- your code here


step(1, "Two tracks", lambda: turn_rate(-10, 10, 20), lambda w: abs(w - 57.2958) < .01, "math.degrees((right - left) / track)")
rate = step(2, "Degrees per second", degrees_per_second, lambda v: 20 < v < 400, "rates.append(bot.measured_turn() / seconds)")
bot.save_calibration(deg_per_s=rate, turn_speed=0.4)
step(3, "Drift", lambda: drift(1.0), lambda d: abs(d) > 1, "Do not forget bot.stop() before you measure.")
step(4, "Best trim", lambda: best_trim({1.0: 20.0, 1.1: -3.0, 1.2: -9.0}), lambda t: t == 1.1, "min(drifts, key=lambda t: abs(drifts[t]))")

print("\n  %.0f degrees per second. A quarter turn takes %.2f s." % (rate, 90 / rate))
drifts = {}
for trim in (1.00, 1.02, 1.04, 1.06, 1.08):
    if bot.mode == "sim":
        bot.x, bot.y, bot.h = 40.0, 90.0, 0.0            # put the robot back, by hand
    drifts[trim] = float(np.mean([drift(trim) for _ in range(2)]))
    print("  trim %.2f  ->  %+6.1f degrees" % (trim, drifts[trim]))
trim = best_trim(drifts)
bot.save_calibration(left_trim=trim)
print("  Best trim for the left track: %.2f. Saved." % trim)
bot.close()

if bot.mode == "sim":
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for t, color, name in ((1.0, "#c2571a", "before"), (trim, "#1f4e5f", "after")):
        b = jl.connect(seed=5); b.motors(0.4 * t, 0.4); b.wait(9); b.stop()
        ax.plot([p["x"] for p in b.trace], [p["y"] for p in b.trace], lw=3, color=color, label="%s, trim %.2f" % (name, t))
    ax.axhline(90, color="#999", ls="--", lw=1); ax.set(xlabel="x (cm)", ylabel="y (cm)", title="Nine seconds 'straight' ahead", ylim=(40, 180)); ax.legend()
    fig.tight_layout(); fig.savefig("w03_straight.png", dpi=120); print("  Chart saved as w03_straight.png")
