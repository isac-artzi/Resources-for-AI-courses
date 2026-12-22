"""Traffic Light: color recognition with hue, confidence and votes."""
import argparse
import json
import os
from collections import deque

import jetank_lab as jl

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.json")) as f:
    CONFIG = json.load(f)


def connect(args, **sim_options):
    """The same call for both bodies of the robot. sim_options are used only by the simulator."""
    if args.mode == "robot":
        return jl.connect("robot", name=args.name or "jetank")
    options = dict(sim_options, seed=args.seed)
    if args.name:
        options["name"] = args.name
    return jl.connect(args.mode, **options)


COLORS = ("red", "yellow", "green")


def look(frame):
    """(color, share). 'none' when the winner has too few pixels or too small a share."""
    counts = {c: int(jl.color_mask(frame, c).sum()) for c in COLORS}
    best = max(counts, key=counts.get)
    share = counts[best] / float(max(1, sum(counts.values())))
    if counts[best] < CONFIG["minimum_pixels"] or share < CONFIG["minimum_share"]:
        return "none", share
    return best, share


class Voter(object):
    """The last answers vote. Without a majority the answer is 'none', and 'none' means stop."""

    def __init__(self, size=None, needed=None):
        self.last = deque(maxlen=size or CONFIG["votes"])
        self.needed = needed or CONFIG["needed"]

    def add(self, answer):
        self.last.append(answer)
        winner = max(set(self.last), key=list(self.last).count)
        return winner if list(self.last).count(winner) >= self.needed else "none"


def run(bot, seconds=14.0):
    voter, decisions = Voter(), []
    while bot.now() < seconds:
        raw, share = look(bot.frame())
        color = voter.add(raw)
        speed = CONFIG["speed"][color]
        bot.motors(speed * bot.cal["left_trim"], speed)
        bot.log("tick", raw=raw, share=round(share, 2), decision=color, speed=speed)
        decisions.append(color)
    bot.stop()
    return decisions


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--seconds", type=float, default=14.0)
    args = p.parse_args(argv)
    with connect(args, world="traffic") as bot:
        decisions = run(bot, args.seconds)
        before = None
        for r in bot.rows:
            if r["event"] == "tick" and r["decision"] != before:
                before = r["decision"]
                print("  t = %5.2f s   %-6s -> speed %.2f" % (r["t"], before, r["speed"]))
        bot.save_log("color_log.csv")
        bot.save_map("map.png", "Traffic light")
    return decisions


if __name__ == "__main__":
    main()
