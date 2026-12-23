# Topic 6: Shape Dancer

**Collect and label pictures, train a model, and let the robot drive the shape that it sees.**

A complete, working project. The same program drives the simulated robot on your laptop and the real Waveshare JETANK. Fork it, run it, understand it, then make it yours.

## Quick start

```bash
pip install -r requirements.txt
python collect.py                              # make the dataset (add --mode robot to use the camera)
python train.py                                # train, test, write model.npz and report.txt
python main.py --card square                   # show a card to the robot
pytest -q                                      # the tests
```

No robot? `--mode sim` is the default on a laptop. The class activities also run without any installation, in the [browser simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html).

## Problem

You own the complete path from data to motion: collect pictures of circles and squares (later triangles), check the labels, train, measure the accuracy honestly, and make the robot drive the recognized shape.

## Theory

Supervised learning: a labeled dataset, a loss, and gradient descent. Softmax gives one probability per class. A confusion matrix on hidden pictures shows which shapes are mixed up. For the dance: a polygon with n sides needs n turns of 360 / n degrees.

## How it works

- `collect.py` fills `dataset/` and `labels.csv` (10 pictures per class, drawn or from the robot camera)
- `train.py` checks the labels, trains, and writes `report.txt` with accuracy and confusion matrix
- `main.py` looks at a card, recognizes it, and dances
- For the second assignment add `triangle` to `classes` in config.json and run all three again

All numbers that you may want to change are in `config.json`.

## What it writes

- dataset/, labels.csv
- model.npz, report.txt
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

- **Task:** circle, square, triangle
- **Model:** softmax regression on a 16 x 16 mask, 771 numbers for three classes. Trained in plain numpy, stored in `model.npz`
- **Data:** drawn pictures until you add your own. A model that is trained on drawings will be weaker on real photos: collect photos with your robot, train again, and report both numbers
- **Do not use it** for anything where a mistake can hurt a person

## Limits, honestly

- The simulator is a teaching model. Its speeds and errors are plausible, not measured from your robot
- The camera must see the object in front of a plain, light background
- Distance comes from one camera and a known object width. An object that is cut off at the border of the picture gives a wrong distance

## Make it yours

- Collect 10 photos of shapes drawn by hand
- Draw accuracy against the number of training pictures
- Let the size of the shape choose the size of the dance

If you use this project in graded work, follow the rules of your course, say what you took, and be ready to explain every line.

---
© 2026 [SenSym, LLC](https://sensym.ai) and Isac Artzi. Nothing in this project was taken from proprietary sources. `jetank_lab.py` uses the maker's open source libraries on the robot: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
