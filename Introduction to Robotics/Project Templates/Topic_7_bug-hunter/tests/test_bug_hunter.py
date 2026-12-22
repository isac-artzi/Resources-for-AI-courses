import pytest

import experiment
import main
import selftest


@pytest.fixture(autouse=True)
def healthy():
    main.BUG = "none"
    yield
    main.BUG = "none"


def test_healthy_program_passes():
    assert selftest.run(main.load_model()) is None


@pytest.mark.parametrize("bug, stage", [("channels", "camera"), ("labels", "name"), ("distance", "distance")])
def test_every_bug_is_found(bug, stage):
    main.BUG = bug
    assert selftest.run(main.load_model()) == stage


def test_reactions():
    for name in ("hand", "chair", "shoe"):
        assert main.main(["--mode", "sim", "--object", name]) == name


def test_trials_and_interval():
    rows = experiment.run(12)
    assert sum(r["ok"] for r in rows) >= 11
    low, high = experiment.interval(1.0, 5)
    assert 0.56 < low < 0.57 and high == 1.0
