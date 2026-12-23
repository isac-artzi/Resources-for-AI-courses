# Topic 1: First Contact

**Connect, run a system check, and move base, arm and wheels safely.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python main.py                                 # check, then the demo
python main.py --check-only                    # only the system check
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

A robot that has not been checked is a risk for itself and for the people next to it. This program connects to the robot, checks battery, camera, wheels and arm, writes a log, and moves only if every check passes.

## Theory

Every robot repeats three steps: sense, think, act. The check uses the sensors to test the actuators: when the wheels turn, the picture must change. The `with` statement guarantees that the wheels stop, even when the program crashes.

## How it works

- `check_battery`, `check_camera`, `check_wheels`, `check_arm` each return `(ok, reason)`
- `system_check` runs all four and decides: READY or NOT READY
- `demo` moves forward, backward, left, right, then the arm goes up and down

All numbers that you may want to change are in `config.json`.

## What it writes

- system_check.csv
- first_picture.png
- map.png (simulator)

## On the real robot

1. Open JupyterLab on the robot: `http://<ip address on its display>:8888`
2. Make a folder with your team name, and upload all files of this project
3. Open a terminal there and run `python3 main.py`. On the robot the program finds the real hardware by itself
4. Calibrate first, once per robot. The file `calibration_<name>.json` belongs to one robot only: use `--name`
5. Shut the robot down with `sudo shutdown -h now`, and wait until its display is dark before you switch it off

## Safety, before every run on the real robot

1. Put the robot on the floor, or on a table with a border. Clear 1 m around it, and 30 cm around the arm.
2. One person watches the robot, with a hand near the power switch. That person does not type.
3. The battery is above 11 V.
4. Always start with `--mode sim`. Then lift the robot on a box for the first real run.

## Limits, honestly

- The simulator is a teaching model. Its speeds and errors are plausible, not measured from your robot
- The camera must see the object in front of a plain, light background
- Distance comes from one camera and a known object width. An object that is cut off at the border of the picture gives a wrong distance

## Make it yours

- Add a check for the gripper
- Show the battery voltage of your last ten sessions as a chart
- Ask the user for Enter before every movement

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
