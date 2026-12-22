"""Mind the Chair: wall, chair and shoe, with a trained model and a priority list."""
import argparse
import json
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


def load_model():
    path = os.path.join(HERE, "model.npz")
    if not os.path.exists(path):
        import train
        train.main([])
    return jl.Softmax.load(path)


def sense(bot, model):
    """One picture becomes a dictionary of facts."""
    frame = bot.frame()
    blob, crop = jl.biggest_blob(jl.foreground(frame), 100), jl.crop16(frame)
    facts = {"wall": jl.wall_distance(frame, bot.cal["focal"]) or 999.0, "name": "nothing", "sure": 0.0, "distance": 999.0, "error": 0.0}
    if blob and crop is not None:
        name, p = model.predict(crop)
        facts["sure"] = p
        if p >= CONFIG["sure"]:
            facts["name"] = name
            facts["distance"] = jl.distance_from_width(CONFIG[name + "_width_cm"], blob["width"], bot.cal["focal"])
            facts["error"] = (blob["cx"] - jl.SIZE / 2.0) / (jl.SIZE / 2.0)
    return facts


# ---- behaviors: return (left, right), or None for "I do not care"
def wall_stop(f):
    return (0.0, 0.0) if f["wall"] < CONFIG["wall_stop_cm"] else None


def chair_back(f):
    near = CONFIG["chair_back_cm"] + CONFIG["chair_reaction_margin_cm"]       # react a little early: the robot needs time
    return (-0.3, -0.3) if f["name"] == "chair" and f["distance"] < near else None


def shoe_follow(f):
    if f["name"] != "shoe":
        return None
    speed = jl.clamp(0.012 * (f["distance"] - CONFIG["shoe_keep_cm"]), -0.25, 0.30)
    turn = CONFIG["kp"] * f["error"]
    return speed + turn, speed - turn


def cruise(f):
    return CONFIG["cruise"], CONFIG["cruise"]


PRIORITY = [wall_stop, chair_back, shoe_follow, cruise]


def referee(f):
    for behavior in PRIORITY:
        command = behavior(f)
        if command is not None:
            return behavior.__name__, command


def run(bot, model, seconds=12.0):
    winners = []
    while bot.now() < seconds:
        f = sense(bot, model)
        name, (left, right) = referee(f)
        bot.motors(left * bot.cal["left_trim"], right)
        bot.log("tick", behavior=name, seen=f["name"], sure=round(f["sure"], 2), object_cm=round(f["distance"], 1), wall_cm=round(f["wall"], 1))
        winners.append(name)
        bot.wait(0.05)
    bot.stop()
    return winners


SCENES = {"wall": dict(world="wall", start=(160, 90, 0)), "chair": dict(world="chair", start=(80, 90, 0)), "shoe": dict(world="follow")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--scene", default="shoe", choices=sorted(SCENES), help="simulator: what stands in the room")
    p.add_argument("--seconds", type=float, default=12.0)
    args = p.parse_args(argv)
    with connect(args, **SCENES[args.scene]) as bot:
        winners = run(bot, load_model(), args.seconds)
        for name in dict.fromkeys(winners):
            print("  %-12s was in charge %3.0f%% of the time" % (name, 100.0 * winners.count(name) / len(winners)))
        bot.save_log("behavior_log.csv")
        bot.save_map("map.png", "Scene: " + args.scene)
    return winners


if __name__ == "__main__":
    main()
