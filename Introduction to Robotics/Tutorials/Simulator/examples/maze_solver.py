# Find the way out of a maze. Change the seed: every number is another maze.
import jetank_lab as jl

SEED = 7
world = jl.World(size=(260, 220))
world.maze(jl.random_maze(rows=5, cols=6, seed=SEED), x=10, y=10, cell=40)
goal = world.zone(230, 190, 26, 26, color="green", name="exit")
ada = world.robot("Ada", 30, 30)

world.camera("top")
way = world.path(ada, goal.x, goal.y)          # look for a way first ...
print("The way has", len(way) - 1, "pieces:", [(round(x), round(y)) for x, y in way])

ada.go_to(goal)                                # ... then drive it
world.camera("orbit", angle=20)
ada.wave()
print("Out after %.0f seconds, with %d bumps." % (world.t, ada.bumps))
world.save_map("maze.png", "Ada finds the way out")
