# Tidy up: nobody tells the robot where things go. It computes the places from conditions.
import jetank_lab as jl

world = jl.World(size=(260, 180), theme="garden")
ada = world.robot("Ada", 40, 90)
tree = world.tree(130, 90, height=55)
world.tree(215, 40, height=35)
world.box(60, 150, 30, 20, 14)
shelf = world.zone(215, 135, 60, 50, color="yellow", name="store")
toys = [world.cube(100, 40, color="red"), world.can(170, 60, color="blue"), world.cube(150, 150, color="purple")]

stored = []
for toy in toys:
    # Conditions: inside the store, and at least 14 cm away from everything that is already there
    x, y = world.free_spot(inside=shelf, away_from=stored, distance=14, robot=ada)
    print("%s goes to (%.0f, %.0f)" % (toy.name, x, y))
    if ada.pick(toy) and ada.place(x, y):
        stored.append(toy)

# One more: as close as possible to the big tree, but not closer than 45 cm
x, y = world.free_spot(near=tree, away_from=tree, distance=45, robot=ada)
print("Ada waits at (%.0f, %.0f), %.0f cm from the tree" % (x, y, ((x - tree.x) ** 2 + (y - tree.y) ** 2) ** .5))
ada.go_to(x, y)
ada.say("All tidy!")
ada.wave()
print("Stored:", sum(shelf.contains(t) for t in toys), "of", len(toys))
