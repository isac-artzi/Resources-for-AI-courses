"""
Topic 1 - Week 2 Thursday
Ready or not: write the system check

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w02_thu_system_check.py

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

bot = jl.connect(world="ball")


def check_battery(volts):
    """Return (ok, reason). It is ok above 11.0 volts."""
    # TODO 1: return a tuple, for example (True, "12.31 V")
    return None      # <- your code here


def check_camera(picture):
    """A dead camera gives a black picture or a completely flat one."""
    # TODO 2: ok when the mean is above 20 AND the standard deviation is above 5. Reason: both numbers
    return None      # <- your code here


def check_wheels():
    """If the robot turns, the picture must change."""
    before = bot.frame().astype(float)
    bot.left(0.4); bot.wait(0.4); bot.stop()
    after = bot.frame().astype(float)
    bot.right(0.4); bot.wait(0.4); bot.stop()
    # TODO 3: change = the mean of the absolute difference of the two pictures. ok when it is above 5
    return None      # <- your code here


def report(results):
    """results is {"battery": (True, "12.31 V"), ...}. Print one line each. Ready only if ALL are ok."""
    for name, (ok, reason) in results.items():
        print("  %-8s %s  %s" % (name, "PASS" if ok else "FAIL", reason))
        bot.log("check", name=name, ok=bool(ok), reason=reason)
    # TODO 4: return "READY" if every ok is True, otherwise "NOT READY"
    return None      # <- your code here


step(1, "Battery", lambda: [check_battery(v)[0] for v in (12.3, 10.9)], lambda r: r == [True, False], 'return volts > 11.0, "%.2f V" % volts')
step(2, "Camera", lambda: [bool(check_camera(p)[0]) for p in (bot.frame(), np.zeros((224, 224, 3)))], lambda r: r == [True, False], "Use picture.mean() and picture.std().")
step(3, "Wheels", check_wheels, lambda r: bool(r[0]) and len(r) == 2, "np.abs(before - after).mean()")
print()
step(4, "Report", lambda: [report({"demo": (True, "fine")}), report({"demo": (True, "fine"), "test": (False, "broken")})], lambda r: r == ["READY", "NOT READY"], "all(...) is True when every element is True.")

if bot.mode == "sim":
    bot.light = 1.0          # TRY THIS LATER: 0.02 is a camera with its lens cap on
print("\nSYSTEM CHECK of", bot.name)
answer = report({"battery": check_battery(bot.battery()), "camera": check_camera(bot.frame()), "wheels": check_wheels()})
print("  -->", answer)
bot.save_log("w02_system_check.csv")
bot.close()
