"""Final Demo: tell five pairs apart, and react to all six things."""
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


def polygon(bot, sides, cm=15):
    for _ in range(sides):
        bot.drive(cm)
        bot.turn(360.0 / sides)


def circle(bot, radius=15.0, speed=9.0):
    power = lambda v: 0.12 + v * (bot.cal["drive_speed"] - 0.12) / bot.cal["cm_per_s"]
    bot.motors(power(speed * (radius - jl.TRACK / 2) / radius) * bot.cal["left_trim"], power(speed * (radius + jl.TRACK / 2) / radius))
    bot.wait(2 * math.pi * radius / speed)
    bot.stop()


REACTIONS = {
    "hand": ("waves", lambda bot: bot.wave(2)),
    "chair": ("backs away", lambda bot: bot.drive(-15)),
    "shoe": ("comes closer", lambda bot: bot.drive(12)),
    "circle": ("drives a circle", circle),
    "square": ("drives a square", lambda bot: polygon(bot, 4)),
    "triangle": ("drives a triangle", lambda bot: polygon(bot, 3)),
}


def load_model():
    path = os.path.join(HERE, "model.npz")
    if not os.path.exists(path):
        import train
        train.main()
    return jl.Softmax.load(path)


def recognize(bot, model, looks=3):
    """The answer needs three looks that agree, and enough confidence. Otherwise the robot says so, and stays."""
    answers = []
    for _ in range(looks):
        crop = jl.crop16(bot.frame())
        name, p = model.predict(crop) if crop is not None else ("nothing", 1.0)
        answers.append(name if p >= CONFIG["sure"] else "not sure")
    return answers[0] if len(set(answers)) == 1 else "not sure"


def show(args, model, thing, seed):
    with connect(args, world=[jl.thing(thing, ahead=25, seed=seed, to=1.0)], start=(100.0, 70.0, 0.0)) as bot:
        if bot.mode == "robot":
            input("Put the %s in front of the robot, then press Enter " % thing)
        said = recognize(bot, model)
        text, action = REACTIONS.get(said, ("stays where it is", lambda b: None))
        print("  shown: %-9s robot says: %-9s and %s" % (thing, said, text))
        bot.wait(1.0)
        action(bot)
        return {"shown": thing, "said": said, "ok": said == thing}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--pair", default="all", choices=["all"] + [str(k + 1) for k in range(len(CONFIG["pairs"]))])
    args = p.parse_args(argv)
    model, rows = load_model(), []
    for k, pair in enumerate(CONFIG["pairs"]):
        if args.pair in ("all", str(k + 1)):
            print("Pair %d: %s against %s" % (k + 1, pair[0], pair[1]))
            rows += [show(args, model, thing, 5000 + 10 * k + i) for i, thing in enumerate(pair)]
    with open("demo_log.csv", "w") as f:
        f.write("shown,said,ok\n" + "".join("%(shown)s,%(said)s,%(ok)s\n" % r for r in rows))
    print("%d of %d right" % (sum(r["ok"] for r in rows), len(rows)))
    return rows


if __name__ == "__main__":
    main()
