"""Bug Hunter: hand, chair and shoe. It can break itself on purpose (--bug)."""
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


BUGS = {"none": "the program is healthy",
        "channels": "red and blue are swapped in the camera picture",
        "labels": "chair and hand are swapped after the model",
        "distance": "the distance formula is upside down"}
BUG = "none"


# ---- the four stages. Every stage has one clear input and one clear output.
def stage_camera(frame):
    """RGB picture in, RGB picture out."""
    return frame[:, :, ::-1] if BUG == "channels" else frame


def stage_detect(frame):
    """Picture in, (16 x 16 crop, box) out. (None, None) when nothing is there."""
    box = jl.biggest_blob(jl.foreground(frame), 150)
    return (None, None) if box is None else (jl.crop16(frame), box)


def stage_name(model, crop):
    """Crop in, (name, probability) out."""
    name, p = model.predict(crop)
    if BUG == "labels":
        name = {"chair": "hand", "hand": "chair"}.get(name, name)
    return (name if p >= CONFIG["sure"] else "unknown"), p


def stage_distance(name, box, focal):
    """Name and box in, centimeters out."""
    if name == "unknown":
        return 999.0
    if BUG == "distance":
        return box["width"] * focal / CONFIG["widths_cm"][name] / 100.0
    return jl.distance_from_width(CONFIG["widths_cm"][name], box["width"], focal)


def react(bot, name, distance):
    if name == "chair":
        bot.drive(-CONFIG["chair_back_cm"])
    elif name == "hand":
        bot.wave(1)
        bot.drive(CONFIG["hand_forward_cm"])
    elif name == "shoe":
        bot.cal["drive_speed"], bot.cal["cm_per_s"] = 0.3, bot.cal["cm_per_s"] * 0.18 / (bot.cal["drive_speed"] - 0.12)      # slowly
        bot.drive(jl.clamp(distance - CONFIG["shoe_stop_cm"], 0, 60))
        bot.arm_to(150, -60)                             # tap
        bot.arm_up()


def load_model():
    path = os.path.join(HERE, "model.npz")
    if not os.path.exists(path):
        import train
        train.main()
    return jl.Softmax.load(path)


def perform(bot, model):
    """One look, one reaction. Returns (name, distance)."""
    frame = stage_camera(bot.frame())
    crop, box = stage_detect(frame)
    name, p, distance = "nothing", 1.0, 999.0
    if crop is not None:
        name, p = stage_name(model, crop)
        distance = stage_distance(name, box, bot.cal["focal"])
    bot.log("decision", name=name, sure=round(p, 2), distance_cm=round(distance, 1), bug=BUG)
    bot.wait(0.6)
    react(bot, name, distance)
    return name, distance


def main(argv=None):
    global BUG
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="auto", choices=["auto", "sim", "robot"], help="auto uses the real robot when the program runs on it")
    p.add_argument("--name", default="", help="name of your robot, for its own calibration file")
    p.add_argument("--seed", type=int, default=1, help="simulator only: another number gives other random errors")
    p.add_argument("--object", default="shoe", choices=["hand", "chair", "shoe"], help="simulator: what stands in front of the robot")
    p.add_argument("--bug", default="none", choices=sorted(BUGS))
    args = p.parse_args(argv)
    BUG = args.bug
    with connect(args, world=[jl.thing(args.object, ahead=35, seed=args.seed + 60, to=0.5)], start=(80.0, 90.0, 0.0)) as bot:
        bot.mark()
        name, distance = perform(bot, load_model())
        print("  shown: %s   recognized: %s   distance: %.0f cm" % (args.object, name, distance))
        if bot.mode == "sim":
            print("  moved %.1f cm" % bot.measured_distance())
        bot.save_log("reaction_log.csv")
    return name


if __name__ == "__main__":
    main()
