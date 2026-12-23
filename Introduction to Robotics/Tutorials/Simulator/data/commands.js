/* Robot Simulator: the text of the tab Commands: [command, what it does, 1 = only in the simulator]
   © 2026 SenSym, LLC and Isac Artzi */
window.SIM_COMMANDS = [
  [
    "Build a world",
    [
      ['world = jl.World(size=(240, 180), theme="lab")', "A room in cm. Themes: lab, warehouse, garden, night", 1],
      ['ada = world.robot("Ada", 40, 90, heading=0)', "Put a robot in it, as many as you like", 1],
      ["world.cube(x, y)  can  ball  cone", "Things that robots can push. Cube and can: also grab", 1],
      ["world.box  wall  tree  tunnel  ramp  platform  bridge", "Things that stay where they are", 1],
      ["world.maze(jl.random_maze(4, 5, seed=1), 10, 10)", "Walls from a drawing with # signs", 1],
      ['world.zone(x, y, 40, 40, name="goal")', "Paint a target on the floor", 1],
    ],
  ],
  [
    "Drive",
    [
      ["ada.forward(0.5)   ada.left(0.4)   ada.stop()", "Set the tracks. They keep turning until you say stop"],
      ["ada.motors(0.5, 0.3)", "Left and right track, -1 to 1"],
      ["ada.wait(2)   world.wait(2)", "Let 2 seconds pass (for everybody)"],
      ["ada.drive(50)   ada.turn(90)", "By time, from the calibration, like the real robot"],
      ["ada.go_to(200, 120)", "Find a way around obstacles and drive it", 1],
      ["ada.follow(bob, seconds=10)", "Drive behind another robot", 1],
    ],
  ],
  [
    "Grab and move",
    [
      ["ada.pick(cube)", "Drive there, grab it, lift it", 1],
      ["ada.place(200, 120)   ada.place(goal)   ada.place(cube2)", "At a point, in a zone, or on top of something", 1],
      ["world.free_spot(near=ada, away_from=[tree], distance=50)", "Compute a place that fits your conditions", 1],
      ["ada.arm_to(150, 0)   ada.gripper(0)", "By hand: millimeters, 0 is closed and 1 is open"],
    ],
  ],
  [
    "Camera",
    [
      ["picture = ada.frame()", "224 x 224 x 3 numbers. frame(448) is sharper (simulator)"],
      ["ada.look(10)", "Tilt the camera up"],
      ["ada.look(tilt=0, pan=45)   ada.zoom(2)", "Turn it sideways, look closer", 1],
      ["ada.depth()   ada.see()", "Distance for every pixel. A perfect detector", 1],
    ],
  ],
  [
    "Several robots at once",
    [
      ["world.together(ada.plan.go_to(200, 50), bob.plan.pick(cube))", "Both work at the same time", 1],
      ["world.together([ada.plan.pick(c), ada.plan.place(goal)], bob.plan.wave())", "A list is done step by step", 1],
    ],
  ],
  [
    "Show it",
    [
      ['ada.say("Hello")', "Text above the robot", 1],
      [
        'world.narrate("Watch this", wait=True)',
        'Speaks, with subtitles. show="ada.pick" marks that line of your program',
        1,
      ],
      ['world.caption("Now the difficult part")', "Text at the bottom of the view", 1],
      ['world.camera("follow", ada)', "Direct the camera: orbit, top, follow, robot, studio, split", 1],
      ['world.save_map("map.png")', "A map with all paths", 1],
    ],
  ],
  [
    "Challenges and exercises",
    [
      [
        'import jetank_challenges as ch   world, ada, box = ch.start("stop_in_the_box")',
        "Build a room of a challenge. The tab Challenges writes this line for you",
        1,
      ],
      ["ch.energy(ada)   ch.travelled(ada)", "Joules used and centimeters driven so far", 1],
      ['ch.forbid("go_to", "path")', "Lock commands for the rest of the program", 1],
      ['ada.log("step", error=e)', "Write numbers down. The tab Charts draws them"],
    ],
  ],
];
