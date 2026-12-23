"""
Topic 5 - Week 9 Thursday
The traffic light robot

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w09_thu_traffic_light_robot.py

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

def main_color(frame, minimum=200):
    """The color with the most pixels, or "none" if every color has fewer than minimum pixels."""
    # TODO 1: counts = {name: jl.color_mask(frame, name).sum() for the three names}, then the largest one
    return None      # <- your code here


# TODO 2: red stops, green is quick (0.5), yellow is slow (0.25). And "none"? Decide for safety: stop
SPEED = {}      # <- your code here


def obey(bot, seconds):
    """Look, decide, act, write a note. Return the list of colors that it saw."""
    seen = []
    while bot.now() < seconds:
        # TODO 3: color = main_color(bot.frame())     bot.forward(SPEED[color])
        #         bot.log("tick", color=color, speed=SPEED[color])     append color to seen     bot.wait(0.05)
        break      # <- your code here
    bot.stop()
    return seen


def reaction_time(rows, color, shown_at):
    """rows is the log: [{"t": 1.05, "color": "green", ...}, ...]. Seconds from shown_at to the first tick with this color."""
    # TODO 4
    return None      # <- your code here


ball = lambda c: jl.picture("ball", 3, color=c)
step(1, "Main color", lambda: [main_color(ball("red")), main_color(ball("green")), main_color(ball("yellow")), main_color(jl.connect("sim").frame())], lambda r: r == ["red", "green", "yellow", "none"], "max(counts, key=counts.get)")
step(2, "The table", lambda: SPEED or None, lambda s: s["red"] == 0 and s["none"] == 0 and s["green"] > s["yellow"] > 0.12, "Four entries. Below 0.12 the tracks do not move.")
bot = jl.connect("sim", world="traffic")                # the aide shows green at 1 s, yellow at 5 s, red at 9 s
seen = step(3, "Obey", lambda: obey(bot, 13), lambda s: set(s) == {"none", "green", "yellow", "red"}, "Remove the break when your lines are there.")
times = step(4, "Reaction", lambda: {c: reaction_time(bot.rows, c, t) for c, t in (("green", 1), ("yellow", 5), ("red", 9))}, lambda d: all(0 <= v < 1 for v in d.values()), 'next(r["t"] for r in rows if r["color"] == color) - shown_at')
print()
for c, t in times.items():
    print("  %-6s reaction after %.2f s" % (c, t))
bot.save_log("w09_traffic_log.csv")
t, v = [r["t"] for r in bot.rows], [r["speed"] for r in bot.rows]
paint = {"none": "#cccccc", "green": "#2e9e52", "yellow": "#e0b020", "red": "#cc3333"}
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(t, [max(x, .02) for x in v], width=.11, color=[paint[r["color"]] for r in bot.rows])
ax.set(xlabel="time (s)", ylabel="speed command", title="What it saw (color) and what it did (height)")
fig.tight_layout(); fig.savefig("w09_traffic.png", dpi=120); bot.close(); print("  Chart saved as w09_traffic.png, log saved as w09_traffic_log.csv")
if jl.on_robot():                                # now for real: your partner holds the cards for 20 seconds
    with jl.connect() as real:
        obey(real, 20)
