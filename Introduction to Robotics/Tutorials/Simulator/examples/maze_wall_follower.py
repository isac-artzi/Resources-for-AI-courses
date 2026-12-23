# The same maze as "Find the way out of a maze", but without a map: Ada keeps her right hand on the wall.
# Run both programs, then open the tab Compare: who is faster, and why?
import math
import jetank_lab as jl

SEED, ROWS, COLUMNS, CELL = 7, 5, 6, 40
world = jl.World(size=(260, 220), limit=1500)
world.maze(jl.random_maze(rows=ROWS, cols=COLUMNS, seed=SEED), x=10, y=10, cell=CELL)
goal = world.zone(230, 190, 26, 26, color="green", name="exit")
ada = world.robot("Ada", 30, 30)
world.camera("top")


def free(pan):
    """Turn the camera (0 ahead, 90 left, -90 right) and measure: is this corridor open?"""
    ada.look(tilt=0, pan=pan)
    return ada.depth(32)[16, 16] > 25


def turn_to(heading):
    """Turn on the spot until Ada looks in this direction."""
    while abs(jl.wrap(heading - ada.heading)) > 1.5:
        error = jl.wrap(heading - ada.heading)
        speed = jl.clamp(abs(error) * 0.012, 0.17, 0.5) * (1 if error > 0 else -1)
        ada.motors(-speed, speed)
        ada.wait(0.04)
    ada.stop()
    ada.wait(0.1)


def one_cell(heading):
    """Drive one cell. Steer back to the middle of the corridor all the time."""
    a = math.radians(heading)
    x = 30 + CELL * round((ada.x + CELL * math.cos(a) - 30) / CELL)
    y = 30 + CELL * round((ada.y + CELL * math.sin(a) - 30) / CELL)
    while True:
        dx, dy = x - ada.x, y - ada.y
        ahead = dx * math.cos(a) + dy * math.sin(a)
        side = -dx * math.sin(a) + dy * math.cos(a)
        if ahead < 1.5:
            break
        steer = jl.clamp((side * 3 + jl.wrap(heading - ada.heading)) * 0.012, -0.2, 0.2)
        ada.motors(0.5 - steer, 0.5 + steer)
        ada.wait(0.04)
    ada.stop()
    ada.wait(0.1)


heading, cells = 0, 0
while not goal.contains(ada):
    for turn in (-90, 0, 90, 180):              # the rule: right, else ahead, else left, else back
        if turn == 180 or free(turn):
            heading = jl.wrap(heading + turn)
            break
    ada.look(tilt=0, pan=0)
    turn_to(heading)
    one_cell(heading)
    cells += 1

ada.stop()
world.camera("orbit", angle=20)
ada.wave()
print("Out after %.0f seconds and %d cells, with %d bumps." % (world.t, cells, ada.bumps))
