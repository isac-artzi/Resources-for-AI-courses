import collect
import jetank_lab as jl
import main
import train


def test_from_data_to_dance():
    collect.main([])
    assert train.main() > 0.85
    model = main.load_model()
    for card in main.DANCES:
        for seed in (901, 902, 903):                     # three new cards of every shape
            bot = jl.connect("sim", world=[jl.thing(card, ahead=22, seed=seed, to=1.0)], start=(100, 65, 0))
            assert main.recognize(bot, model) == card


def test_square_closes():
    bot = jl.connect("sim", start=(100, 65, 0), seed=4)
    bot.mark()
    main.drive_polygon(bot, 4)
    assert bot.measured_distance() < 6


def test_nothing_is_not_a_shape():
    bot = jl.connect("sim")
    assert main.recognize(bot, main.load_model()) == "nothing"
