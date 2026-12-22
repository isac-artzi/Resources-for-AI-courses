import jetank_lab as jl
import main
import train

FAR = {"wall": 90, "name": "nothing", "sure": 1, "distance": 999, "error": 0}


def test_model_on_hidden_pictures():
    assert train.main([]) > 0.9


def test_danger_comes_first():
    assert main.referee(dict(FAR, wall=5, name="shoe", distance=40))[0] == "wall_stop"
    assert main.referee(dict(FAR, name="chair", distance=9))[0] == "chair_back"
    assert main.referee(dict(FAR, name="shoe", distance=60))[0] == "shoe_follow"
    assert main.referee(FAR)[0] == "cruise"


def test_scenes_without_accident():
    model = main.load_model()
    expected = {"wall": "wall_stop", "chair": "chair_back", "shoe": "shoe_follow"}
    for scene, behavior in expected.items():
        bot = jl.connect("sim", **main.SCENES[scene])
        winners = main.run(bot, model, 11)
        assert behavior in winners, scene
        assert bot.bumps == 0, scene
