# Topic 4: Mind the Chair

**Stop at the wall, back away from a chair at 10 cm, follow a shoe slowly.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python train.py                                # train and test the model, writes model.npz
python main.py --scene wall                    # also: chair, shoe
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

Three behaviors want to control the same two tracks. The robot must recognize a chair and a shoe with a small trained model, see the wall, and always let the most urgent behavior win.

## Theory

The model is one softmax layer on a 16 x 16 mask of the object: supervised learning from labeled examples. The referee is a priority list (Brooks called this idea subsumption in 1986). Following uses P control: the steering is proportional to the error.

## How it works

- `train.py` trains the model on labeled pictures and prints an honest test result
- `sense` turns a picture into facts: name, distance, position, wall
- every behavior returns a command or `None`
- `referee` takes the first command in the priority list

All numbers that you may want to change are in `config.json`.

## What it writes

- model.npz
- behavior_log.csv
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

## Model card

- **Task:** chair or shoe
- **Model:** softmax regression on a 16 x 16 mask, 514 numbers. Trained in plain numpy, stored in `model.npz`
- **Data:** drawn pictures until you add your own. A model that is trained on drawings will be weaker on real photos: collect photos with your robot, train again, and report both numbers
- **Do not use it** for anything where a mistake can hurt a person

## Limits, honestly

- The simulator is a teaching model. Its speeds and errors are plausible, not measured from your robot
- The camera must see the object in front of a plain, light background
- Distance comes from one camera and a known object width. An object that is cut off at the border of the picture gives a wrong distance

## Make it yours

- Add 'wander' for an empty room
- Require two equal answers in a row before the robot reacts
- Replace the drawn training pictures with photos from your robot (see `train.py --folder`)

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
