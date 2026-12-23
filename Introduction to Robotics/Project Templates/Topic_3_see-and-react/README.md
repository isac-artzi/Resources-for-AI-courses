# Topic 3: See and React

**An object comes closer than 6 inches: drive 1 foot, arm up and down twice, and log everything.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python main.py                                 # wait for the object and react
python analyze.py                              # chart of sensor_log.csv
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

The robot must wait calmly, notice an object at about 6 inches, react once, and leave a log that explains what it saw. It has no distance sensor, only a camera.

## Theory

A pinhole camera makes far things small: `distance = real width x focal length / pixels`. One picture can lie, so the program takes the median of three. A state machine (WAIT, REACT, DONE) makes sure that the reaction happens once.

## How it works

- `measure` finds the colored object and computes its distance
- `calm_distance` is the median of three measurements
- `next_state` holds all rules in one place, so that you can test them without a robot
- `analyze.py` turns the log into a chart for your video

All numbers that you may want to change are in `config.json`.

## What it writes

- sensor_log.csv
- sensor_chart.png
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

- Return to WAIT when the object was away for two seconds
- Use a different object: change its color and width in config.json
- Compare the median with a moving average

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
