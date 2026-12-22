import json

import numpy as np

import jetank_lab as jl
import main

ROUTE = [["forward_feet", 2], ["right", 90], ["forward_feet", 1], ["left", 90], ["wave", 1]]


def test_prediction():
    x, y, h = main.predict(ROUTE)[-1]
    assert np.allclose((x, y, h), (60.96, -30.48, 0))


def test_route_ends_near_the_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main.calibrate(jl.connect("sim", seed=2))
    bot = jl.connect("sim", start=(60, 110, 0), seed=3)
    main.run_route(bot, ROUTE)
    assert main.end_error(bot, (60, 110, 0), ROUTE) < 8
    assert bot.bumps == 0


def test_calibration_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = main.calibrate(jl.connect("sim"))
    assert 9 < json.load(open(path))["cm_per_s"] < 16
