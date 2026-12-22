import jetank_lab as jl
import main


def test_states():
    assert main.next_state("WAIT", 40, 15.24) == "WAIT"
    assert main.next_state("WAIT", 15, 15.24) == "REACT"
    assert main.next_state("REACT", 5, 15.24) == "DONE"


def test_distance_is_close_to_the_truth():
    bot = jl.connect("sim", world=[jl.thing("ball", ahead=15, base=6.5, color="red")])
    assert abs(main.calm_distance(bot) - 15) < 1.5


def test_no_object_no_reaction():
    bot = jl.connect("sim")
    assert main.watch(bot) == "WAIT"
    assert bot.truth()[0] == 40.0


def test_reaction_moves_one_foot():
    bot = jl.connect("sim", world=[jl.thing("ball", ahead=12, base=6.5, color="red", to=1.0)])
    bot.mark()
    assert main.watch(bot) == "DONE"
    assert abs(bot.measured_distance() - 30.5) < 4
