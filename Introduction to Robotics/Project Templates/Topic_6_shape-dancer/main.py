"""Shape Dancer: recognize a shape, then drive it."""
import argparse
import json
import math
import os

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


def drive_polygon(bot, sides):
    for _ in range(sides):
        bot.drive(CONFIG["side_cm"])
        bot.turn(360.0 / sides)


def drive_circle(bot, speed=10.0):
    """The inner track is slower than the outer track."""
    r = CONFIG["radius_cm"]
    power = lambda v: 0.12 + v * (bot.cal["drive_speed"] - 0.12) / bot.cal["cm_per_s"]
    bot.motors(power(speed * (r - jl.TRACK / 2) / r) * bot.cal["left_trim"], power(speed * (r + jl.TRACK / 2) / r))
    bot.wait(2 * math.pi * r / speed)
    bot.stop()


DANCES = {"circle": drive_circle, "square": lambda bot: drive_polygon(bot, 4), "triangle": lambda bot: drive_polygon(bot, 3)}


def load_model():
    path = os.path.join(HERE, "model.npz")
    if not os.path.exists(path):
        raise SystemExit("No model yet. Run:  python collect.py   and then   python train.py")
    return jl.Softmax.load(path)


def recognize(bot, model, looks=3):
    """Three looks. All three must agree, and every one must be sure. Otherwise: 'not sure'."""
    names = []
    for _ in range(looks):
        crop = jl.crop16(bot.frame())
        name, p = model.predict(crop) if crop is not None else ("nothing", 1.0)
        bot.log("look", said=name, sure=round(p, 2))
        names.append(name if p >= CONFIG["sure"] else "not sure")
    return names[0] if len(set(names)) == 1 else "not sure"


def perform(bot, model):
    name = recognize(bot, model)
    print("  I see:", name)
    if name in DANCES:
        bot.wait(1.0)                                    # time to take the card away
        DANCES[name](bot)
    bot.log("finished", said=name)
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--card", default="square", choices=sorted(DANCES), help="simulator: the card that the aide shows")
    p.add_argument("--card-seed", type=int, default=777, help="simulator: another number gives a new card")
    args = p.parse_args(argv)
    model = load_model()
    with connect(args, world=[jl.thing(args.card, ahead=22, seed=args.card_seed, to=1.0)], start=(100.0, 65.0, 0.0)) as bot:
        name = perform(bot, model)
        bot.save_log("dance_log.csv")
        bot.save_map("map.png", "Card: %s, recognized: %s" % (args.card, name))
    return name


if __name__ == "__main__":
    main()
