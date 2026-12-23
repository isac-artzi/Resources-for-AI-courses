"""
Topic 3 - Week 5 Thursday
How far is it? One camera, one formula

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w05_thu_how_far_is_it.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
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

BALL_CM = 7.0                                    # the real width of the ball
at = lambda cm, seed=1: jl.connect("sim", world=[jl.thing("ball", ahead=cm, base=6.5, color="red")], seed=seed)


def pixel_width(frame):
    """How many pixels wide is the red ball? None if there is no ball."""
    blob = jl.biggest_blob(jl.color_mask(frame, "red"))      # a dictionary: left, top, width, height, cx, cy, area
    # TODO 1: return blob["width"], but return None when blob is None
    return "?"       # <- your code here


def focal_length(known_cm, pixels):
    """From one picture at a known distance:  focal = pixels * distance / real width"""
    # TODO 2
    return None      # <- your code here


def distance(pixels, focal):
    """The same formula, solved for the distance."""
    # TODO 3
    return None      # <- your code here


def percent_error(measured, true):
    # TODO 4: the absolute error as a percentage of the true value
    return None      # <- your code here


step(1, "Pixels", lambda: [pixel_width(at(30).frame()), pixel_width(jl.connect("sim").frame()) or "none"], lambda r: r[0] != "?" and 30 < r[0] < 45 and r[1] == "none", "blob is None when the picture has no red.")
focal = step(2, "Focal length", lambda: focal_length(30, pixel_width(at(30).frame())), lambda f: 130 < f < 190, "pixels * known_cm / BALL_CM")
step(3, "Distance", lambda: distance(70, 100), lambda d: abs(d - 10) < 1e-9, "BALL_CM * focal / pixels")
step(4, "Error", lambda: percent_error(9, 10), lambda e: abs(e - 10) < 1e-9, "100 * abs(measured - true) / true")

print("\n  Focal length of your camera: %.0f pixels" % focal)
true, seen = [12, 15, 20, 30, 40, 50, 60, 80], []
for cm in true:
    seen.append(distance(pixel_width(at(cm, seed=cm).frame()), focal))
    print("  true %2d cm   camera says %5.1f cm   error %4.1f%%" % (cm, seen[-1], percent_error(seen[-1], cm)))
jl.connect("sim").save_calibration(focal=focal)
if jl.on_robot():                                # the real camera: put the ball exactly 30 cm in front of the lens
    bot = jl.connect()
    pixels = pixel_width(bot.frame())
    if pixels:
        print("  Focal length of the real camera: %.0f pixels" % focal_length(30, pixels))
        bot.save_calibration(focal=focal_length(30, pixels))
    else:
        print("  The real camera sees no red ball. Put it 30 cm in front of the lens and run again.")
    bot.close()
fig, ax = plt.subplots(figsize=(6.6, 4.8))
ax.plot([0, 85], [0, 85], "--", color="#999", label="perfect"); ax.plot(true, seen, "o-", color="#c2571a", lw=2, label="camera")
ax.axvline(15.24, color="#1f4e5f", lw=1.5); ax.text(16, 70, "6 inches", color="#1f4e5f")
ax.set(xlabel="true distance (cm)", ylabel="distance from the camera (cm)", title="One camera as a ruler"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("w05_distance.png", dpi=120); print("  Chart saved as w05_distance.png")
