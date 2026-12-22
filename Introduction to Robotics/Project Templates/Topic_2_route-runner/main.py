"""Route Runner: drive a route from config.json, and report how well it went."""
import argparse
import json
import math
import os

import numpy as np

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


def drift(bot, trim, seconds=2.5):
    """Drive 'straight' with a stronger left track. How many degrees did the robot turn?"""
    bot.mark(); bot.motors(0.4 * trim, 0.4); bot.wait(seconds); bot.stop(); bot.wait(0.3)
    turned = bot.measured_turn()
    bot.motors(-0.4 * trim, -0.4); bot.wait(seconds); bot.stop(); bot.wait(0.3)       # drive back
    return turned


def calibrate(bot):
    """Three short experiments. On the real robot you type what the tape measure and the protractor say."""
    a, b = drift(bot, 1.00), drift(bot, 1.08)
    trim = jl.clamp(1.00 + 0.08 * a / (a - b), 0.9, 1.2) if a != b else 1.0           # where the line crosses zero
    bot.mark(); bot.motors(0.4 * trim, 0.4); bot.wait(3.0); bot.stop(); bot.wait(0.3)
    cm = bot.measured_distance() / 3.0
    bot.mark(); bot.left(0.4); bot.wait(0.8); bot.stop(); bot.wait(0.3)
    deg = abs(bot.measured_turn()) / 0.8
    return bot.save_calibration(cm_per_s=cm, deg_per_s=deg, left_trim=trim, drive_speed=0.4, turn_speed=0.4)


def predict(route, pose=(0.0, 0.0, 0.0)):
    """Dead reckoning: the list of poses that the robot believes in."""
    poses = [pose]
    for what, amount in route:
        x, y, h = poses[-1]
        if what == "forward_feet":
            x += amount * jl.FEET * math.cos(math.radians(h))
            y += amount * jl.FEET * math.sin(math.radians(h))
        elif what in ("left", "right"):
            h = jl.wrap(h + (amount if what == "left" else -amount))
        poses.append((x, y, h))
    return poses


def run_route(bot, route):
    actions = {"forward_feet": lambda a: bot.drive(a * jl.FEET), "left": bot.turn, "right": lambda a: bot.turn(-a), "wave": lambda a: bot.wave(int(a))}
    for what, amount in route:
        bot.log("start", action=what, amount=amount)
        actions[what](amount)
        bot.stop()
        if bot.mode == "sim":
            x, y, h = bot.truth()
            bot.log("end", action=what, amount=amount, x=round(x, 1), y=round(y, 1), heading=round(h, 1))


def end_error(bot, start, route):
    """How far from the predicted end point? The simulator knows. On the floor you measure."""
    if bot.mode != "sim":
        return float(input("Measure from the target mark to the robot. How many cm? "))
    x, y, _ = predict(route, start)[-1]
    return math.hypot(bot.x - x, bot.y - y)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args(argv)
    route, errors = CONFIG["route"], []
    start = (60.0, 110.0, 0.0)
    if args.calibrate:
        with connect(args) as bot:
            print("Saved", calibrate(bot))
        return None
    for k in range(args.repeat):
        with connect(args, start=start) as bot:
            run_route(bot, route)
            errors.append(end_error(bot, start, route))
            print("  run %2d: %.1f cm away from the target" % (k + 1, errors[-1]))
            if k == 0:
                bot.save_log("route_log.csv")
                bot.save_map("map.png", "Forward 2 ft, right, forward 1 ft, left, wave")
        args.seed += 1
    print("  mean error %.1f cm, worst %.1f cm, runs %d" % (np.mean(errors), max(errors), len(errors)))
    return errors


if __name__ == "__main__":
    main()
