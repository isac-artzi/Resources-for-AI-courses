# A tour of the simulator, with a voice. It directs its own cameras.
# Press Pause at any time and look around yourself. The yellow lines are the ones that the voice talks about.
import jetank_lab as jl

world = jl.World(size=(420, 300), theme="lab")

# --- the scene ---
maze = jl.random_maze(rows=3, cols=4, seed=11)
world.maze(maze, x=10, y=170, cell=40)
exit_zone = world.zone(198, 270, 24, 24, color="yellow", name="exit")
world.bridge(310, 235, top=40, slope=50, width=38, height=13)
world.tunnel(310, 150, length=70, width=34, clearance=26)
for x, y, h in [(395, 195, 55), (225, 195, 40), (395, 275, 45)]:
    world.tree(x, y, h)
world.box(120, 95, 60, 22, 20, name="shelf")
dock = world.zone(215, 45, 70, 70, color="green", name="SHIPPING")
red, blue, can = world.cube(70, 40, color="red"), world.cube(70, 140, color="blue"), world.can(330, 40, color="purple")
ball = world.ball(312, 235, color="yellow", diameter=7)
chair = world.picture("chair", 395, 95)

ada = world.robot("Ada", 30, 90, 0, "orange")
bob = world.robot("Bob", 235, 235, 0, "teal")
cleo = world.robot("Cleo", 30, 190, 0, "purple")
dax = world.robot("Dax", 380, 40, 180, "green")

# --- 1. hello ---
world.camera("orbit", angle=-35, turn=4)
world.narrate("""Welcome to the SenSym robot simulator. Four robots share this room, and one Python program
              controls all of them. You can read the program next to the picture, while we watch.""", show="world = jl.World(")
world.together(ada.plan.wave(1), bob.plan.wave(1), cleo.plan.wave(1), dax.plan.wave(1))
world.wait(9.5)
world.narrate("""First, a habit that is worth copying. The program describes the whole scene before anything moves.
              Walls, trees, cubes and robots, and every important thing gets a name. When code reads like a list
              of things, mistakes are easy to see.""", show="exit_zone = world.zone", lines=9, wait=True)

# --- 2. grab and move ---
world.camera("follow", ada)
world.narrate("""Now watch Ada. One command, pick, hides four smaller steps. Find a way. Line up. Close the gripper.
              Lift. Good code gives a long job a short name.""", show="ada.pick(red)")
ada.pick(red)
world.wait(2)
world.camera("studio", ada, corner=1, zoom=2.2)
world.narrate("""Look at the small map. It shows where every robot is, and which way it looks. The picture in the
              corner is what the camera of Ada sees at this moment.""", show="ada.place(205, 35)")
ada.place(205, 35)

# --- 3. everybody at once ---
world.camera("top")
world.narrate("""Next, three robots work at the same time. Look for the word plan in the code. ada.pick does something
              now. ada.plan.pick only describes it, for later. Then world.together runs all the plans side by side.""",
              show="world.together([ada", lines=3)
world.narrate("""Cleo found her way out of the maze with Dijkstra's algorithm. It is more than sixty years old, and it
              always continues from the cheapest place that it has reached so far. Here is a question for you.
              What would she do, if somebody closed the only way out?""", show="cleo.plan.go_to(exit_zone)", after=17)
world.together([ada.plan.pick(blue), ada.plan.place(red)],
               cleo.plan.go_to(exit_zone),
               [dax.plan.pick(can), dax.plan.place(232, 62)])

# --- 4. physics ---
world.camera("follow", bob)
world.narrate("""Bob drives up the bridge. Uphill, the same power gives less speed. A program that only counts seconds
              would stop too early.""", show="bob.go_to(276, 235")
bob.go_to(276, 235, heading=0)
world.wait(5)
world.camera("studio", bob, corner=2, zoom=1.8)
world.narrate("""These four lines are the heart of robotics. Measure the error, correct a little, repeat. Ten times per
              second, Bob compares where he is with where he should be. And the ball? No program controls the ball.
              That is only physics.""", show="while bob.x < 350:", lines=4)
while bob.x < 350:
    error = (235 - bob.y) * 0.03 - bob.heading * 0.015
    bob.motors(0.6 - error, 0.6 + error)
    world.wait(0.1)
bob.stop()
world.wait(5.5)

# --- 5. the camera of the robot ---
dax.go_to(250, 150, heading=0)
world.camera("robot", dax)
world.narrate("""This is the room, as Dax sees it. For a program, this picture is only numbers. About one hundred and
              fifty thousand numbers. Everything that a robot wants to know, it has to find in there.""",
              show="dax.look(tilt=0, pan=25)", lines=3)
world.wait(4)
dax.look(tilt=0, pan=25)
world.wait(2)
dax.look(tilt=0, pan=-25)
world.wait(2)
dax.look(tilt=0, pan=0)
world.wait(3)
world.narrate("""The zoom makes far things bigger, but Dax did not move. A program that measures distance by size must
              know the zoom.""", show="dax.zoom(2.5)")
dax.zoom(2.5)
world.wait(7.5)
dax.zoom(1)
world.camera("follow", dax)
world.narrate("""One more thing to remember. This is a model, not reality. A real robot slips, its battery gets weak, and
              nobody tells it where the walls are. So test your idea here first, and then measure again on the real one.""",
              show="dax.go_to(372, 150)")
dax.go_to(372, 150)
world.wait(9)

# --- 6. the end ---
world.camera("split", ada)
world.narrate("""Now it is your turn. Change one number in this program, and predict what will happen before you press
              Run. Or open the scene builder, and invent your own room. Have fun!""", show="world.camera(\"split\", ada)")
world.together(ada.plan.wave(2), bob.plan.wave(2), cleo.plan.wave(2), dax.plan.wave(2))
world.wait(4)
world.camera("orbit", angle=30, turn=8)
world.wait(4)

print("Ada stacked the blue cube on the red one:", round(blue.z), "cm high")
print("In the shipping zone:", [t.name for t in (red, blue, can) if dock.contains(t)])
print("Bumps:", {r.name: r.bumps for r in (ada, bob, cleo, dax)})
