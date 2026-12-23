# Topic 8: Final Demo

**Six things, five pairs, one show: with a rehearsal report, a plan B and a fairness check.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python train.py                                # train and test
python rehearse.py                             # GO or NOT YET, and the weakest pair
python main.py --pair all                      # the whole show
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

The robot must tell apart five pairs of objects and shapes, react to each of the six, and do it in front of an audience. The team needs evidence that it is ready, and an honest statement about its limits.

## Theory

One model with six classes. The rehearsal measures every pair on hidden pictures and finds the weakest one. The fairness check measures hands of different skin tones separately, because an average can hide a group that the robot fails.

## How it works

- `train.py` trains one model for hand, chair, shoe, circle, square, triangle
- `rehearse.py` scores the five pairs and every skin tone, and decides GO or NOT YET
- `main.py --pair 1` runs the show for one pair, `--pair all` for all five
- `ETHICS.md` holds the questions for your report

All numbers that you may want to change are in `config.json`.

## What it writes

- model.npz
- rehearsal.txt
- demo_log.csv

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

## Model card

- **Task:** hand, chair, shoe, circle, square, triangle
- **Model:** softmax regression on a 16 x 16 mask, 1,542 numbers. Trained in plain numpy, stored in `model.npz`
- **Data:** drawn pictures until you add your own. A model that is trained on drawings will be weaker on real photos: collect photos with your robot, train again, and report both numbers
- **Do not use it** for anything where a mistake can hurt a person

## Limits, honestly

- The simulator is a teaching model. Its speeds and errors are plausible, not measured from your robot
- The camera must see the object in front of a plain, light background
- Distance comes from one camera and a known object width. An object that is cut off at the border of the picture gives a wrong distance

## Make it yours

- Add your own photos to the training data
- Record a backup video on the day before
- Write a one-page model card for a person who is not technical

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
