import evaluate
import jetank_lab as jl
import main


def test_colors_in_normal_light():
    assert evaluate.accuracy(1.0) == 1.0


def test_empty_room_means_stop():
    color, _ = main.look(jl.connect("sim").frame())
    assert color == "none" and main.CONFIG["speed"][color] == 0


def test_one_wrong_answer_changes_nothing():
    v = main.Voter(5, 3)
    assert [v.add(a) for a in ("green", "green", "green", "red", "green")][-2:] == ["green", "green"]


def test_the_whole_sequence():
    bot = jl.connect("sim", world="traffic")
    order = [c for c in dict.fromkeys(main.run(bot)) if c != "none"]
    assert order == ["green", "yellow", "red"]
