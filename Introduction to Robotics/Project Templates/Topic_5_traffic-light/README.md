# Topic 5: Traffic Light

**Red stops, green goes quickly, yellow goes slowly, and 'not sure' stops too.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python main.py                                 # the aide shows green, yellow, red
python evaluate.py                             # accuracy in bright and dark rooms
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

The robot must recognize red, yellow and green objects in changing light and react correctly, without nervous switching.

## Theory

Hue is an angle on the color circle, and it survives shadows much better than red, green and blue values. The program counts pixels for every color, asks how large the share of the winner is, and lets the last answers vote.

## How it works

- `look` returns a color and a confidence
- `Voter` keeps the last answers and needs a majority
- `SPEED` in config.json connects colors to speeds: perception and action stay apart
- `evaluate.py` measures accuracy in six light conditions

All numbers that you may want to change are in `config.json`.

## What it writes

- color_log.csv
- light_test.csv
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

- One single red is enough to stop, green needs four votes
- Add blue: turn around
- Measure the hue of your own objects and change `color_mask` in the library

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
