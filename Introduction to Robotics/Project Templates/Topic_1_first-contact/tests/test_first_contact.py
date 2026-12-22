import numpy as np

import jetank_lab as jl
import main


def test_healthy_robot_is_ready():
    assert main.system_check(jl.connect("sim", world="ball"))


def test_covered_lens_is_found():
    bot = jl.connect("sim")
    bot.light = 0.0
    assert not main.check_camera(bot)[0]


def test_empty_battery_is_found():
    bot = jl.connect("sim")
    bot._volts = 10.5
    assert not main.system_check(bot)


def test_demo_ends_with_still_wheels():
    bot = jl.connect("sim")
    main.demo(bot)
    assert bot._l == 0 and bot._r == 0
    assert np.hypot(bot.x - 40, bot.y - 90) < 5
