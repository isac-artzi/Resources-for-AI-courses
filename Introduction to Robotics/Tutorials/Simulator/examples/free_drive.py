# Free drive: change anything and press Run.
import jetank_lab as jl

# --- scene (made with the scene builder) ---
world = jl.World(size=(240, 180), theme="lab")
ada = world.robot("Ada", 40, 90)
ball = world.ball(120, 90)
world.tree(170, 135)
world.cone(185, 60)
# --- end of scene ---

ada.forward(0.6)
world.wait(4)            # the ball is in the way: physics decides what happens
ada.stop()
world.wait(1)

ada.turn(60)
ada.wave()

picture = ada.frame()    # what the robot sees now: 224 x 224 x 3 numbers
print("Ada is at", ada.position, "and the ball is at", (round(ball.x), round(ball.y)))
print("Average brightness of the picture: %.0f" % picture.mean())
