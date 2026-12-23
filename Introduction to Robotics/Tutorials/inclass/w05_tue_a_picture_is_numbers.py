"""
Topic 3 - Week 5 Tuesday
A picture is a table of numbers

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w05_tue_a_picture_is_numbers.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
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

bot = jl.connect(world="ball")
picture = bot.frame()                # 224 rows, 224 columns, 3 numbers (red, green, blue) from 0 to 255


def center_pixel(p):
    # TODO 1: return the three numbers in row 112, column 112
    return None      # <- your code here


def brightness(p):
    # TODO 2: return the mean of all numbers, as one float
    return None      # <- your code here


def middle(p, size=100):
    """Cut a square of size x size out of the middle."""
    # TODO 3: a = 112 - size // 2      then slice the rows and the columns from a to a + size
    return None      # <- your code here


def is_red(p):
    """A table of True and False: red above 120, AND green below 90, AND blue below 90."""
    # TODO 4: p[:, :, 0] is the red layer, 1 is green, 2 is blue. Combine three tests with & and brackets
    return None      # <- your code here


step(1, "One pixel", lambda: center_pixel(picture), lambda v: len(v) == 3, "picture[row, column]")
step(2, "Brightness", lambda: brightness(np.full((224, 224, 3), 7)), lambda v: v == 7, "p.mean()")
step(3, "The middle", lambda: middle(picture), lambda m: m.shape == (100, 100, 3), "p[a:a + size, a:a + size]")
step(4, "Red mask", lambda: is_red(np.array([[[200, 10, 10], [200, 200, 200]]])), lambda m: m.tolist() == [[True, False]], "(p[:, :, 0] > 120) & (...) & (...)")

print("\n  A picture has %d numbers. Its brightness is %.0f." % (picture.size, brightness(picture)))
shots = []
for k in range(8):
    p = bot.frame()
    bot.log("look", red_pixels=int(is_red(p).sum()), brightness=round(brightness(p), 1))
    print("  t = %4.1f s   red pixels: %4d" % (bot.now(), is_red(p).sum()))
    if k in (0, 4, 7):
        shots.append(np.hstack([p, np.where(is_red(p)[:, :, None], p, 30).astype(np.uint8)]))
    bot.forward(0.35); bot.wait(0.6); bot.stop()
bot.save_log("w05_sensor_log.csv"); bot.close()
Image.fromarray(np.vstack(shots)).save("w05_what_it_sees.png")
print("  Saved w05_sensor_log.csv, and w05_what_it_sees.png (left: picture, right: only the red pixels)")
