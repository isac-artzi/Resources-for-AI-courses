"""
Topic 1 - Week 1 Tuesday
Meet the robot: sense, think, act

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w01_tue_meet_the_robot.py

Simulator or robot? Both. On your laptop this file drives a simulated robot. Upload it to the
robot together with jetank_lab.py, and the real one moves too. Checks that need a prepared
scene always use the simulator, so they also work there.
                                             © 2026 SenSym, LLC and Isac Artzi
"""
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


def jobs():
    """Every part of a robot senses, thinks or acts."""
    # TODO 1: replace each "?" with "sense", "think" or "act"
    return {"camera": "?", "Jetson Nano computer": "?", "track motors": "?", "arm servos": "?", "battery voltage meter": "?"}     # <- your code here


def battery_status(volts):
    """12.4 V or more is "full". At 11.0 V or less it is time to "charge". Between them it is "ok"."""
    # TODO 2: return one of the three words
    return None      # <- your code here


def first_picture():
    # TODO 3: ask the robot for one picture with bot.frame() and return it
    return None      # <- your code here


def decide(volts, picture):
    """Think: may the robot move? "go" only if it need not charge AND the picture is not dark (mean above 40)."""
    # TODO 4: return "go" or "stay"
    return None      # <- your code here


step(1, "Three jobs", jobs, lambda d: list(d.values()) == ["sense", "think", "act", "act", "sense"], "A sensor brings information in. An actuator changes the world.")
step(2, "Battery", lambda: [battery_status(v) for v in (12.5, 11.7, 10.8)], lambda r: r == ["full", "ok", "charge"], "Use if, elif and else, and compare with 12.4 and 11.0.")
picture = step(3, "First picture", first_picture, lambda p: p.shape == (224, 224, 3), "One line: return bot.frame()")
step(4, "Decide", lambda: [decide(12.0, picture), decide(10.5, picture), decide(12.0, picture * 0)], lambda r: r == ["go", "stay", "stay"], "Call battery_status(volts) and compare picture.mean() with 40.")

volts = bot.battery()
print("\n  SENSE  %.2f V, picture brightness %.0f\n  THINK  %s\n  ACT    " % (volts, picture.mean(), decide(volts, picture)), end="")
if decide(volts, picture) == "go":
    bot.wave(1)
    print("the arm waves at you")
bot.close()
Image.fromarray(picture).resize((448, 448)).save("w01_first_picture.png")
print("  Picture saved as w01_first_picture.png")
