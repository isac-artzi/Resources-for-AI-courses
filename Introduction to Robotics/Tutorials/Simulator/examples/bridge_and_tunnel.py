# Bridge, tunnel, and what physics does with speed, weight and height.
import jetank_lab as jl

world = jl.World(size=(300, 200), theme="garden")
world.bridge(150, 145, top=40, slope=55, width=36, height=14)
world.tunnel(150, 50, length=70, width=34, clearance=26)
world.wall(150, 73, 150, 126, 22)
ada, bob = world.robot("Ada", 30, 145), world.robot("Bob", 30, 50)
ball = world.ball(150, 145, color="yellow")         # it waits on top of the bridge
world.tree(270, 100, 50)

world.camera("follow", ada)
world.caption("Uphill the same power gives less speed")
ada.go_to(122, 145, heading=0)

world.camera("studio", corner=2, zoom=1.3)
world.caption("Ada pushes the ball, and gravity takes over")
while ada.x < 195:                                  # stay in the middle: steer against the error
    error = (145 - ada.y) * 0.03 - ada.heading * 0.015
    ada.motors(0.6 - error, 0.6 + error)
    world.wait(0.1)
ada.stop()
world.wait(2)
print("The ball rolled to", (round(ball.x), round(ball.y)))

world.camera("follow", bob)
world.caption("Bob raises his arm. Does he still fit?")
bob.arm_to(100, 150)
bob.motors(0.5, 0.48)
world.wait(6)
bob.stop()
print("Bob stopped at x = %.0f. Bumps: %d" % (bob.x, bob.bumps))

world.caption("Arm down, and through")
bob.back_off(8)
bob.arm_to(150, -40)
bob.go_to(255, 50)
world.caption("")
print("Bob is at", bob.position)
