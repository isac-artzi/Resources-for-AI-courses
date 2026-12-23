# Topic 2: Route Runner

**Forward 2 feet, right 90, forward 1 foot, left 90, wave. And a report about how well it went.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python main.py --calibrate                     # measure your robot once (it writes calibration_<name>.json)
python main.py                                 # run the route
python main.py --repeat 10                     # ten runs, bias and spread
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

A client wants a robot that drives a fixed route. The question is not only whether it can, but how precisely, and how often. This program runs the route, compares belief and truth, and reports bias and spread over many runs.

## Theory

The robot has no idea of centimeters. Calibration turns a time into a distance: `distance = speed x time`. The pose (x, y, heading) is updated after every move with cosine and sine. This is dead reckoning, and its error grows with every move.

## How it works

- `config.json` holds the route as a list: change the route without touching the code
- `calibrate` measures the pull to one side, cm per second, and degrees per second
- `run_route` drives, `predict` computes where the robot should be
- `--repeat 10` measures bias and spread

All numbers that you may want to change are in `config.json`.

## What it writes

- route_log.csv
- map.png (simulator)
- calibration_<name>.json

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

- Add a second route and choose it with an argument
- Calibrate with three runs in place of one, and use the average
- Use slower speeds at the end of each piece

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
