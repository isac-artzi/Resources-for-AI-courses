"""
Topic 6 - Week 12 Thursday
The shape dance: your model moves the robot

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w12_thu_shape_dance.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import math
import os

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

def corner(sides):
    """A robot that drives around a polygon turns by 360 degrees in total. How much is it at each corner?"""
    # TODO 1
    return None      # <- your code here


def drive_polygon(bot, sides, cm=20):
    # TODO 2: repeat sides times: bot.drive(cm), then bot.turn(corner(sides)). Return True
    return None      # <- your code here


def circle_speeds(radius, speed, track):
    """The middle of the robot drives at speed on a circle to the left. The inner (left) track is slower.
    Return (left, right) in cm per second."""
    # TODO 3: left = speed * (radius - track / 2) / radius,   right = speed * (radius + track / 2) / radius
    return None      # <- your code here


def drive_circle(bot, radius=18.0, speed=10.0):
    left, right = circle_speeds(radius, speed, jl.TRACK)
    power = lambda v: 0.12 + v * (bot.cal["drive_speed"] - 0.12) / bot.cal["cm_per_s"]       # cm/s back to motor power
    bot.motors(power(left) * bot.cal["left_trim"], power(right))
    bot.wait(2 * math.pi * radius / speed)
    bot.stop()
    return True


def recognize(frame, model, sure=0.6):
    """Return the name of the shape, or "nothing" when there is no object or the model is not sure."""
    crop = jl.crop16(frame)
    # TODO 4: if crop is None: "nothing". Otherwise name, p = model.predict(crop), and the name only if p >= sure
    return None      # <- your code here


labels = ["circle", "square", "triangle"] * 12
model = jl.Softmax.load("shape_model.npz") if os.path.exists("shape_model.npz") else jl.Softmax().fit([jl.crop16(jl.picture(n, k)) for k, n in enumerate(labels)], labels)
step(1, "Corner", lambda: [corner(4), corner(3)], lambda r: r == [90, 120], "360 / sides")
test = jl.connect("sim")
step(2, "Polygon", lambda: drive_polygon(test, 4), lambda r: r and test.now() > 8, "for _ in range(sides): ...")
step(3, "Circle", lambda: circle_speeds(16, 10, 16), lambda r: np.allclose(r, (5, 15)), "Two formulas, only the sign is different.")
step(4, "Recognize", lambda: [recognize(jl.picture("triangle", 50), model), recognize(jl.connect("sim").frame(), model)], lambda r: r == ["triangle", "nothing"], "Check crop is None first.")

DANCE = {"circle": drive_circle, "square": lambda b: drive_polygon(b, 4), "triangle": lambda b: drive_polygon(b, 3, 25)}
print()
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
for ax, card in zip(axes, DANCE):
    bot = jl.connect(world=[jl.thing(card, ahead=22, seed=77, to=1.0)], seed=11, start=(110, 70, 0))
    seen = recognize(bot.frame(), model)
    print("  The card is a %-9s the robot says: %s" % (card + ".", seen))
    bot.wait(1.2)
    if seen in DANCE:
        DANCE[seen](bot)
    if bot.mode == "sim":
        ax.plot([p["x"] for p in bot.trace], [p["y"] for p in bot.trace], color="#c2571a", lw=3)
    ax.set(title="card: %s" % card, aspect="equal", xlabel="cm"); ax.margins(.15); bot.close()
fig.tight_layout(); fig.savefig("w12_dance.png", dpi=120); print("  Map saved as w12_dance.png")
