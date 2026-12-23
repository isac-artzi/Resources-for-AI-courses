"""
Topic 3 - Week 6 Thursday
See it, then move: a robot with states

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w06_thu_see_it_then_move.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import numpy as np
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

BALL_CM, TRIGGER = 7.0, 6 * jl.INCH              # react at 6 inches or closer
# the lab aide holds a red ball at 45 cm, then moves it to 13 cm
aide = [jl.thing("ball", ahead=45, base=6.5, color="red", **{"from": 0.5, "to": 3.0}),
        jl.thing("ball", ahead=13, base=6.5, color="red", **{"from": 3.0, "to": 5.0})]
bot = jl.connect(world=aide)                     # on the real robot, your partner is the aide


def look():
    """One measurement: the distance to the red ball in cm, or 999 if there is none."""
    blob = jl.biggest_blob(jl.color_mask(bot.frame(), "red"))
    # TODO 1: use jl.distance_from_width(BALL_CM, pixels, bot.cal["focal"]), or return 999
    return None      # <- your code here


def calm_look():
    # TODO 2: call look() three times and return the median
    return None      # <- your code here


def next_state(state, distance):
    """WAIT -> REACT when the object is near.  REACT -> DONE always (the reaction happens once).  DONE stays DONE."""
    # TODO 3: return the next state
    return None      # <- your code here


def react():
    """Forward 1 foot, then the arm goes up and down twice."""
    # TODO 4: use bot.drive(...) in cm and bot.wave(...). Return True
    return None      # <- your code here


step(1, "One look", look, lambda d: d == 999, "Nothing red may be in front of the camera at the start, so look() must return 999.")
step(2, "Calm look", calm_look, lambda d: d is not None and d > 20, "np.median([look() for _ in range(3)])")
step(3, "States", lambda: [next_state("WAIT", 40), next_state("WAIT", 10), next_state("REACT", 10), next_state("DONE", 5)], lambda r: r == ["WAIT", "REACT", "DONE", "DONE"], "Only WAIT looks at the distance.")

state, bot.rows = "WAIT", []
bot.mark()
while state != "DONE" and bot.now() < 30:
    d = calm_look()
    new = next_state(state, d)
    bot.log("tick", state=state, distance=round(d, 1))
    if new != state:
        print("  t = %4.1f s   distance %5.1f cm   %s -> %s" % (bot.now(), d, state, new))
    state = new
    if state == "REACT":
        step(4, "React", react, lambda r: r is True, "bot.drive(1 * jl.FEET), then bot.wave(2)")
        bot.log("reaction finished", distance=round(d, 1))
if bot.mode == "sim":
    print("  The robot moved %.1f cm (1 foot is 30.5 cm)" % bot.measured_distance())
bot.save_log("w06_trigger_log.csv"); bot.save_map("w06_map.png", "It saw the ball, then it moved"); bot.close()
print("  Saved w06_trigger_log.csv and w06_map.png")
