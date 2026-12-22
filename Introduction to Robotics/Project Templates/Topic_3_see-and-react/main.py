"""See and React: camera as distance sensor, one reaction, and a complete log."""
import argparse
import json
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


def measure(bot):
    """Distance to the object in cm, or None when it is not in the picture."""
    blob = jl.biggest_blob(jl.color_mask(bot.frame(), CONFIG["object_color"]))
    return None if blob is None else jl.distance_from_width(CONFIG["object_width_cm"], blob["width"], bot.cal["focal"])


def calm_distance(bot, n=3):
    """Median of n measurements. 'Nothing there' counts as very far away (999)."""
    return float(np.median([measure(bot) or 999.0 for _ in range(n)]))


def next_state(state, distance, trigger_cm):
    if state == "WAIT":
        return "REACT" if distance <= trigger_cm else "WAIT"
    return "DONE"                                        # REACT happens exactly once


def react(bot):
    bot.drive(CONFIG["forward_feet"] * jl.FEET)
    bot.wave(CONFIG["arm_repeats"])


def watch(bot):
    """Run until the reaction is finished or the time is over. Returns the last state."""
    trigger, state = CONFIG["trigger_inches"] * jl.INCH, "WAIT"
    while state != "DONE" and bot.now() < CONFIG["timeout_s"]:
        d = calm_distance(bot)
        new = next_state(state, d, trigger)
        bot.log("tick", state=state, distance_cm=round(d, 1))
        if new != state:
            print("  t = %5.1f s   %6.1f cm   %s -> %s" % (bot.now(), d, state, new))
        state = new
        if state == "REACT":
            bot.log("reaction starts", state=state, distance_cm=round(d, 1))
            react(bot)
            bot.log("reaction ends", state=state)
    bot.stop()
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    args = p.parse_args(argv)
    # in the simulator an aide holds a ball at 45 cm, then at 25 cm, then at 13 cm
    aide = [jl.thing("ball", ahead=a, base=6.5, color=CONFIG["object_color"], **{"from": f, "to": t}) for a, f, t in ((45, 1, 3), (25, 3, 5), (13, 5, 7))]
    with connect(args, world=aide) as bot:
        bot.mark()
        state = watch(bot)
        if bot.mode == "sim":
            print("  finished in state %s, moved %.1f cm" % (state, bot.measured_distance()))
        bot.save_log("sensor_log.csv")
        bot.save_map("map.png", "See and react")
    return state


if __name__ == "__main__":
    main()
