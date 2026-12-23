"""
Topic 2 - Week 3 Tuesday
How fast is 0.4? Calibrate your robot

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w03_tue_how_fast_is_point_four.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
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

bot = jl.connect()
POWER = 0.4


def run(seconds):
    """Drive forward for some seconds at POWER and return the measured distance in cm."""
    bot.mark()
    # TODO 1: start both tracks, wait, stop, wait 0.3 more. Then return bot.measured_distance()
    return None      # <- your code here


def fit_line(times, distances):
    """The best line: distance = speed * time + offset. Return (speed, offset)."""
    # TODO 2: np.polyfit(times, distances, 1) returns both numbers
    return None      # <- your code here


def time_for(cm, speed, offset):
    # TODO 3: solve  cm = speed * time + offset  for time
    return None      # <- your code here


step(1, "Run and measure", lambda: run(1.0), lambda d: d > 2, "bot.forward(POWER), bot.wait(seconds), bot.stop()")
step(2, "Fit a line", lambda: fit_line([1, 2, 3], [11, 21, 31]), lambda r: np.allclose(r, [10, 1]), "np.polyfit(times, distances, 1)")
step(3, "Turn it around", lambda: time_for(21, 10, 1), lambda t: abs(t - 2) < 1e-9, "time = (cm - offset) / speed")

times, distances = [1.0, 2.0, 3.0, 4.0, 5.0], []
for t in times:
    distances.append(run(t))
    bot.backward(POWER); bot.wait(t); bot.stop()          # go back for the next run
    print("  %.0f s  ->  %5.1f cm" % (t, distances[-1]))
speed, offset = fit_line(times, distances)
print("\n  Your robot: %.1f cm per second at power %.1f" % (speed, POWER))
bot.save_calibration(cm_per_s=speed, drive_speed=POWER)

wish = 60.0
got = run(time_for(wish, speed, offset))
print("  Wanted %.0f cm, got %.1f cm. Error %+.1f cm, that is %.0f%%" % (wish, got, got - wish, 100 * abs(got - wish) / wish))
bot.close()

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.scatter(times, distances, color="#c2571a", s=60, zorder=3, label="measured")
ax.plot([0, 5.5], [offset, speed * 5.5 + offset], color="#1f4e5f", lw=2.5, label="line")
ax.set(xlabel="time (s)", ylabel="distance (cm)", title="%.1f cm per second at power %.1f" % (speed, POWER)); ax.legend()
fig.tight_layout(); fig.savefig("w03_speed_line.png", dpi=120); print("  Chart saved as w03_speed_line.png")
