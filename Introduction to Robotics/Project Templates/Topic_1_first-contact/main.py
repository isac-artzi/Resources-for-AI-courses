"""First Contact: system check, then a safe demonstration of base, arm and wheels."""
import argparse
import json
import os

import numpy as np
from PIL import Image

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


def check_battery(bot):
    volts = bot.battery()
    return volts > CONFIG["minimum_volts"], "%.2f V" % volts


def check_camera(bot):
    """A dead camera is black or completely flat."""
    picture = bot.frame()
    return bool(picture.mean() > 20 and picture.std() > 5), "mean %.0f, spread %.0f" % (picture.mean(), picture.std())


def check_wheels(bot):
    """If the robot turns, the picture must change."""
    before = bot.frame().astype(float)
    bot.left(CONFIG["speed"]); bot.wait(0.4); bot.stop()
    change = np.abs(bot.frame().astype(float) - before).mean()
    bot.right(CONFIG["speed"]); bot.wait(0.4); bot.stop()
    return bool(change > 5), "picture changed by %.1f" % change


def check_arm(bot):
    """The arm must accept two safe positions. Watch it: this check cannot see a loose screw."""
    bot.arm_down(); bot.arm_up(); bot.arm_down()
    return bot.arm_xy == (100.0, 0.0), "moved to (100, 100) and back"


def system_check(bot):
    ready = True
    for name, check in (("battery", check_battery), ("camera", check_camera), ("wheels", check_wheels), ("arm", check_arm)):
        try:
            ok, reason = check(bot)
        except Exception as error:                       # a missing part must not stop the other checks
            ok, reason = False, "%s: %s" % (type(error).__name__, error)
        print("  %-8s %s  %s" % (name, "PASS" if ok else "FAIL", reason))
        bot.log("check", name=name, ok=ok, reason=reason)
        ready = ready and ok
    return ready


def demo(bot):
    s, t = CONFIG["speed"], CONFIG["move_seconds"]
    for name, left, right in (("forward", s, s), ("backward", -s, -s), ("left", -s, s), ("right", s, -s)):
        print("  " + name)
        bot.log(name)
        bot.motors(left, right); bot.wait(t); bot.stop(); bot.wait(0.3)
    print("  arm up and down, twice")
    bot.wave(2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args(argv)
    with connect(args, world="ball") as bot:             # leaving this block always stops the wheels
        print("System check of", bot.name)
        Image.fromarray(bot.frame()).save("first_picture.png")
        ready = system_check(bot)
        print("  -->", "READY" if ready else "NOT READY")
        if ready and not args.check_only:
            demo(bot)
        bot.save_log("system_check.csv")
        bot.save_map("map.png", "First contact")
    return ready


if __name__ == "__main__":
    main()
