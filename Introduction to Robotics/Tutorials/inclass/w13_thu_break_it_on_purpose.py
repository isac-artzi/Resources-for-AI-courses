"""
Topic 7 - Week 13 Thursday
Break it on purpose: find a bug in four tests

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w13_thu_break_it_on_purpose.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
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

# ---- the program of a colleague. Red should mean stop. It does not. ----
def stage_camera(raw):
    """The camera gives blue, green, red. We need red, green, blue."""
    return raw


def stage_color(rgb):
    counts = {n: int(jl.color_mask(rgb, n).sum()) for n in ("red", "yellow", "green", "blue")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 200 else "none"


def stage_decide(color):
    return {"red": "stop", "yellow": "slow", "green": "go"}.get(color, "go")


def robot(raw):
    return stage_decide(stage_color(stage_camera(raw)))
# -------------------------------------------------------------------------


red_rgb = jl.picture("ball", 3, color="red")                   # how the picture should look
red_raw = red_rgb[:, :, ::-1]                                  # what the camera really delivers
print("SYMPTOM: we show a red ball, and the robot says '%s'\n" % robot(red_raw))


def tests():
    """A list of (name of the stage, function without arguments that returns True when the stage is right)."""
    # TODO 1: complete the last two lines: stage_color(red_rgb) must be "red", and stage_decide("red") must be "stop"
    return [("camera", lambda: np.array_equal(stage_camera(red_raw), red_rgb)),
            ("color", lambda: None),      # <- your code here
            ("decide", lambda: None)]      # <- your code here


def first_failure(tests):
    """Run the tests in order. Return the name of the first one that is not True, or "all fine"."""
    # TODO 2
    return None      # <- your code here


def repaired_camera(raw):
    # TODO 3: turn the last axis around, so that blue-green-red becomes red-green-blue: raw[:, :, ::-1]
    return None      # <- your code here


def careful_decide(color):
    """The bug had a helper: 'none' and 'blue' meant "go". What should a robot do when it does not understand?"""
    # TODO 4: the same table, but the answer for every unknown color is the safe one
    return None      # <- your code here


step(1, "Known answers", lambda: [t() for _, t in tests()], lambda r: r == [False, True, True], "One of the three stages is really broken. The other two tests must give True.")
culprit = step(2, "First failure", lambda: first_failure(tests()), lambda n: n == "camera", "Loop, call test(), return the name when it is not True.")
step(3, "Repair", lambda: repaired_camera(red_raw), lambda p: np.array_equal(p, red_rgb), "raw[:, :, ::-1]")
step(4, "Safe answer", lambda: [careful_decide(c) for c in ("red", "green", "none", "blue")], lambda r: r == ["stop", "go", "stop", "stop"], '.get(color, "stop")')

before = {c: robot(jl.picture("ball", 3, color=c)[:, :, ::-1]) for c in ("red", "yellow", "green")}
stage_camera, stage_decide = repaired_camera, careful_decide
after = {c: robot(jl.picture("ball", 3, color=c)[:, :, ::-1]) for c in before}
report = ["SYMPTOM   red ball, robot says %s" % before["red"], "EVIDENCE  the first stage that fails its test: %s" % culprit,
          "CAUSE     the camera delivers blue-green-red, and nobody turned it around", "FIX       raw[:, :, ::-1], and unknown colors now mean stop",
          "PROOF     before %s" % before, "          after  %s" % after, "          all tests: %s" % first_failure(tests())]
print("\n  " + "\n  ".join(report))
open("w13_report.txt", "w").write("\n".join(report)); print("\n  Report saved as w13_report.txt")
