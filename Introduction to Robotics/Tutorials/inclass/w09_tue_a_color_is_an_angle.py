"""
Topic 5 - Week 9 Tuesday
A color is an angle

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w09_tue_a_color_is_an_angle.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import numpy as np
from PIL import Image
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

TARGETS = {"red": 0, "yellow": 48, "green": 135}           # angles on the color circle, in degrees


def hue(r, g, b):
    """The angle of a color. Red is 0, green is 120, blue is 240."""
    high, low = max(r, g, b), min(r, g, b)
    d = high - low
    if d == 0:
        return 0.0
    # TODO 1: if red is the highest:    60 * ((g - b) / d)      and % 360, so that it is never negative
    #         if green is the highest:  60 * ((b - r) / d + 2)
    #         otherwise:                60 * ((r - g) / d + 4)
    return None      # <- your code here


def angle_between(a, b):
    """On a circle 350 and 10 are only 20 apart."""
    # TODO 2: d = abs(a - b) % 360, then the smaller one of d and 360 - d
    return None      # <- your code here


def name_color(r, g, b):
    """The nearest target. But "none" if the color is too gray: (high - low) / high below 0.4"""
    high, low = max(r, g, b), min(r, g, b)
    if high == 0 or (high - low) / high < 0.4:
        return "none"
    # TODO 3: return the name in TARGETS with the smallest angle_between
    return None      # <- your code here


def old_rule(r, g, b):
    """The kind of rule you wrote in Week 5."""
    return "red" if r > 120 and g < 90 and b < 90 else "green" if g > 120 and r < 90 else "yellow" if r > 150 and g > 130 and b < 90 else "none"


def right_answers(rule, light):
    """Show a red, a yellow and a green ball in this light. Count the right answers of the rule (0 to 3)."""
    good = 0
    for name in TARGETS:
        p = jl.picture("ball", 5, color=name, light=light)
        r, g, b = [float(v) for v in np.median(p[108:128, 102:122].reshape(-1, 3), axis=0)]
        # TODO 4: add 1 to good if rule(r, g, b) is equal to name
        pass      # <- your code here
    return good


step(1, "Hue", lambda: [hue(255, 0, 0), hue(0, 255, 0), hue(0, 0, 255), hue(255, 0, 128)], lambda r: np.allclose(r, [0, 120, 240, 329.88], atol=.1), "Three cases, one for each color that can be the highest.")
step(2, "On a circle", lambda: [angle_between(350, 10), angle_between(10, 100)], lambda r: r == [20, 90], "min(d, 360 - d)")
step(3, "Name it", lambda: [name_color(200, 30, 30), name_color(230, 200, 40), name_color(40, 160, 70), name_color(150, 150, 152)], lambda r: r == ["red", "yellow", "green", "none"], "min(TARGETS, key=...)")
lights = [1.2, 1.0, 0.8, 0.6, 0.45, 0.3]
new = step(4, "Light test", lambda: [right_answers(name_color, l) for l in lights], lambda r: r[1] == 3, "good += rule(r, g, b) == name")
old = [right_answers(old_rule, l) for l in lights]
print("\n  light      ", "  ".join("%4.2f" % l for l in lights))
print("  old rule   ", "  ".join("%4d" % v for v in old), "  of 3")
print("  angle      ", "  ".join("%4d" % v for v in new), "  of 3")
rows = [np.hstack([jl.picture("ball", 5, color=n, light=l) for l in lights]) for n in TARGETS]
Image.fromarray(np.vstack(rows)[::2, ::2]).save("w09_light_test.png"); print("  Pictures saved as w09_light_test.png")
