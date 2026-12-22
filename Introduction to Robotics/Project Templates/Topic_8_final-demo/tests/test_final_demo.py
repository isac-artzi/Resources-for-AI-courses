import main
import rehearse
import train


def test_model():
    assert train.main() > 0.9


def test_every_pair_and_every_tone():
    model = main.load_model()
    go, reasons = rehearse.decide(rehearse.pair_scores(model), rehearse.tone_rates(model))
    assert go, reasons


def test_the_decision_can_say_no():
    good = {t: 1.0 for t in range(5)}
    assert not rehearse.decide({("a", "b"): 9}, good)[0]
    assert not rehearse.decide({("a", "b"): 20}, {0: 1.0, 4: 0.2})[0]


def test_the_show():
    rows = main.main(["--mode", "sim", "--pair", "2"])
    assert [r["ok"] for r in rows] == [True, True]
