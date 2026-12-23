# Two robots share the work. world.together() lets them move at the same time.
import jetank_lab as jl

world = jl.World(size=(300, 200), theme="warehouse")
ada, bob = world.robot("Ada", 30, 60), world.robot("Bob", 30, 150)
world.box(160, 100, 70, 24, 24, name="shelf")
world.box(75, 185, 60, 24, 18, name="crates")
dock = world.zone(255, 100, 60, 90, color="green", name="SHIPPING")
parcels = [world.cube(90, 30, color="red"), world.cube(130, 170, color="yellow"),
           world.cube(150, 30, color="blue"), world.can(190, 170, color="purple")]

lanes = {ada: [parcels[0], parcels[2]], bob: [parcels[1], parcels[3]]}
places = {parcels[0]: (245, 65), parcels[2]: (268, 78), parcels[1]: (245, 135), parcels[3]: (268, 122)}

def work(robot):
    jobs = []
    for parcel in lanes[robot]:
        jobs += [robot.plan.pick(parcel), robot.plan.place(*places[parcel])]
    return jobs

world.camera("orbit", angle=-25)
print("Everything worked:", world.together(work(ada), work(bob)))
world.together(ada.plan.wave(), bob.plan.wave())
print("Delivered: %d of %d in %.0f seconds" % (sum(dock.contains(p) for p in parcels), len(parcels), world.t))
print("Bumps:", ada.bumps + bob.bumps)
