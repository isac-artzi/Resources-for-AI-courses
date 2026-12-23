"""
Topic 1 - Week 1 Thursday
First safe move: every start needs a stop

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w01_thu_first_safe_move.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
import time

# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

bot = jl.connect()


def safe_speed(speed, limit=0.5):
    """Never faster than the limit, forward or backward."""
    # TODO 1: return speed, but keep it between -limit and +limit (min and max are your friends)
    return None      # <- your code here


def move_for(left, right, seconds):
    """Run both tracks for some seconds, then stop. ALWAYS stop."""
    # TODO 2: inside try: bot.motors(...) with two safe speeds, then bot.wait(seconds)
    #         inside finally: bot.stop()          At the end: return True
    return None      # <- your code here


def accident():
    """Ask for a time that is not a number. Python raises an error in the middle of the move."""
    # TODO 3: in try: call move_for(0.4, 0.4, "two")      in except TypeError: return "stopped safely"
    return None      # <- your code here


def dance():
    # TODO 4: four calls of move_for, 1 second each at 0.4: forward, backward, turn left, turn right
    #         turn left means: left track backward, right track forward.     Then return True
    return None      # <- your code here


def still():
    """True when the tracks really stand still (the simulator can look inside)."""
    return bot.mode == "robot" or (bot._l == 0 and bot._r == 0)


step(1, "Speed limit", lambda: [safe_speed(v) for v in (0.3, 2, -9)], lambda r: r == [0.3, 0.5, -0.5], "max(-limit, min(limit, speed))")
step(2, "Move, then stop", lambda: move_for(0.4, 0.4, 0.5), lambda r: r and still(), "Put bot.stop() inside finally.")
step(3, "Accident", accident, lambda r: r == "stopped safely" and still(), "The finally block runs even when Python raises an error.")
bot.mark()
step(4, "Dance", dance, lambda r: r and still() and bot.now() > 3.9, "forward (+,+)   backward (-,-)   left (-,+)   right (+,-)")

print("\n  The dance took %.1f s of robot time." % bot.now())
if bot.mode == "sim":
    print("  It ends %.1f cm and %+.1f degrees away from the start." % (bot.measured_distance(), bot.measured_turn()))
bot.save_map("w01_dance.png", "Four moves, one safe function")
bot.close()
print("  Map saved as w01_dance.png")
