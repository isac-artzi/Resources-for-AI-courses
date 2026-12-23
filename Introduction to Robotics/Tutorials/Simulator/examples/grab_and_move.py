# Grab a cube and move it: first with one command, then by hand.
import jetank_lab as jl

world = jl.World(size=(240, 180))
ada = world.robot("Ada", 40, 90)
red, blue = world.cube(120, 130, color="red"), world.cube(120, 45, color="blue")
goal = world.zone(200, 130, 40, 40, color="green", name="goal")

# 1. One command does everything: drive there, grab, lift
world.caption("One command: pick and place")
ada.pick(red)
ada.place(goal)
print("Red is in the goal:", goal.contains(red))

# 2. The same thing by hand, step by step
world.caption("By hand: every step is yours")
ada.go_to(85, 45, heading=0)
ada.gripper(1)                  # open
ada.arm_to(150, -95)            # 150 mm ahead, 95 mm below the shoulder: near the floor
while ada.distance_to(blue) > 19.2:
    ada.forward(0.2)
    ada.wait(0.05)
ada.stop()
ada.gripper(0)                  # close
ada.arm_to(130, 20)             # lift
print("Ada holds:", ada.holding)

# 3. On top of the other cube
world.caption("Stack it")
print("Placed at", ada.place(red), "- height of the blue cube: %.0f cm" % blue.z)
world.caption("")
ada.wave(1)
