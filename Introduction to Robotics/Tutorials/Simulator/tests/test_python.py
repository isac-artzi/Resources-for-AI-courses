"""
Tests without a browser. They need only numpy, Pillow and Matplotlib:

    python3 tests/test_python.py                          # every example, activity and challenge
    python3 tests/test_python.py --solutions FOLDER       # also: does every solution get three stars?

A solution is a file with the name of its challenge, for example slalom.py. Solutions are not part of this repository.

© 2026 SenSym, LLC and Isac Artzi
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLASS = os.path.join(os.path.dirname(SIM), "inclass")
sys.path.insert(0, INCLASS)
sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")

args = argparse.ArgumentParser()
args.add_argument("--solutions")
args = args.parse_args()
solutions = args.solutions and os.path.abspath(args.solutions)
bad = []


def check(name, ok, more=""):
    print("%s %s %s" % ("[ OK ]" if ok else "[FAIL]", name, "" if ok else more))
    if not ok:
        bad.append(name)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


harness = {}
exec(compile(read(os.path.join(SIM, "core", "harness.py")), "harness.py", "exec"), harness)


def run(source, name="program.py", **options):
    """The same call that the page makes. The output of the program is thrown away."""
    old, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        return json.loads(harness["_call"]("run", json.dumps(dict(options, source=source, name=name))))
    finally:
        sys.stdout.close()
        sys.stdout = old


START = "import jetank_lab as jl\nworld = jl.World()\nada = world.robot('Ada', 40, 90)\n"

check("generated files", subprocess.call([sys.executable, os.path.join(SIM, "tools", "build.py"), "--check"], stdout=subprocess.DEVNULL) == 0,
      "run tools/build.py")
large = [f for f in glob.glob(os.path.join(SIM, "**", "*.*"), recursive=True) + glob.glob(os.path.join(INCLASS, "*.py")) if os.path.getsize(f) > 64000 and "voice" not in f]
check("no file is larger than 64 KB", not large, str(large))

os.chdir(tempfile.mkdtemp())
for path in sorted(glob.glob(os.path.join(SIM, "examples", "*.py"))) + sorted(glob.glob(os.path.join(INCLASS, "w*.py"))):
    r = run(read(path), os.path.basename(path))
    check(os.path.basename(path), r["ok"], str(r["error"] and r["error"]["raw"])[-300:])

import jetank_challenges as ch
for c in ch.catalog():
    r = run(c["start"])
    check("challenge %s: the first version runs" % c["id"], r["ok"] and len(r["challenge"]["rooms"]) == ch.ROOMS, str(r["error"]))
    check("challenge %s: and is not finished" % c["id"], r["challenge"]["stars"] < 3)
    if solutions:
        r = run(read(os.path.join(solutions, c["id"] + ".py")))
        check("challenge %s: the solution gets 3 stars" % c["id"], r["challenge"]["stars"] == 3, str(r["challenge"]))

r = run(START + "ada.go_to(100, 100)\n", forbid=["go_to"])
check("a locked command stops the program", r["error"] and r["error"]["type"] == "PermissionError" and r["error"]["line"] == 4)
r = run(START + "world.together(ada.plan.go_to(100, 100))\n", forbid=["go_to"])
check("a locked command is locked in a plan too", r["error"] and r["error"]["type"] == "PermissionError")
check("and open again in the next run", run(START + "ada.go_to(100, 100)\n")["ok"])

r = run(START + "for i in range(3):\n    ada.wait(0.5)\n    ada.log('step', error=i * 1.5)\n", steps=True)
check("steps: lines, times and variables", [s[1] for s in r["steps"]][:3] == [1, 2, 3] and any(s[2].get("i") == "2" for s in r["steps"]) and r["steps"][-1][0] >= 1.4,
      str(r["steps"]))
check("logged numbers reach the charts", [q[1] for q in r["runs"][0]["robots"][0]["log"]["error"]] == [0, 1.5, 3])

drive = START + "ada.forward(0.4)\nada.wait(3)\nada.stop()\n"
way = lambda r: r["runs"][0]["robots"][0]["tr"][-1][1]
numbers = {"cm_per_s": 6.0, "deg_per_s": 45.0, "drive_speed": 0.4, "turn_speed": 0.4}
check("a calibration changes the robot, and only for one run", way(run(drive, calibration=numbers)) < way(run(drive)) - 10)
check("a wrong calibration is refused", "error" in json.loads(harness["_call"]("calibration", '{"cm_per_s": 900}')))

rules = read(os.path.join(SIM, "data", "errors.js"))
types = set(re.findall(r'\["(\w+)",', rules))
check("errors: every type in data/errors.js exists", all(hasattr(__builtins__, t) for t in types), str(types))
print("\n%s" % ("Everything works." if not bad else "%d problems: %s" % (len(bad), ", ".join(bad))))
sys.exit(bool(bad))
