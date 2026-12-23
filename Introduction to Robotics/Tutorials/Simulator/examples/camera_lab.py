# Camera lab: pan, tilt, zoom, resolution, depth, and a perfect detector.
import numpy as np
from PIL import Image
import jetank_lab as jl

world = jl.World(size=(240, 180))
ada = world.robot("Ada", 40, 90)
world.ball(130, 105, diameter=7, color="red")
world.cube(110, 75, size=6, color="blue")
world.tree(185, 130)
world.picture("chair", 160, 60)

ada.look(tilt=0, pan=40)
ada.look(tilt=0, pan=-40)
ada.look(tilt=0, pan=0)

# 1. Zoom changes the focal length, not the distance
for z in (1, 2, 3):
    ada.zoom(z)
    ball = jl.biggest_blob(jl.color_mask(ada.frame(), "red"))
    if ball:
        print("zoom %d: %3d pixels wide -> %.0f cm" % (z, ball["width"], jl.distance_from_width(7.0, ball["width"], ada.focal)))
ada.zoom(1)

# 2. Compare your own measurement with a perfect detector
for thing in ada.see():
    print("%-12s at %5.1f cm, box %d x %d pixels" % (thing["name"], thing["distance"], thing["width"], thing["height"]))

# 3. A sharp picture next to a depth picture (near is bright)
color, depth = ada.frame(448), ada.depth(448)
near = np.clip(255 - depth * 1.2, 0, 255).astype(np.uint8)
Image.fromarray(np.hstack([color, np.dstack([near] * 3)])).save("color_and_depth.png")

# 4. A bad day for the camera
ada.camera_noise, world.light = 12, 0.5
Image.fromarray(ada.frame(448)).save("dark_and_noisy.png")
