/* Made by tools/build.py. Do not change this file by hand.   © 2026 SenSym, LLC and Isac Artzi */
window.SIM_CHALLENGES = [
 {
  "id": "stop_in_the_box",
  "title": "Stop in the box",
  "level": 1,
  "goal": "Drive forward and stop with the middle of Ada inside the green box. The box is at another place in every room.",
  "third": "At most 6, 8 and 11 seconds in the three rooms",
  "limit": [
   "time",
   [
    6,
    8,
    11
   ]
  ],
  "topic": "Topic 2: movement",
  "forbidden": [
   "go_to",
   "path"
  ],
  "hints": [
   "ada.distance_to(box) tells you how far away the box is right now.",
   "Use a while loop: drive as long as the distance is large, then stop.",
   "A fast robot needs a moment to stop. Slow down for the last centimeters."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada, box = ch.start(\"stop_in_the_box\")\n\n# This works in room 1 only. Make it work everywhere.\nada.forward(0.5)\nada.wait(5.5)\nada.stop()\n\nprint(\"Distance to the middle of the box: %.0f cm\" % ada.distance_to(box))\n"
 },
 {
  "id": "four_corners",
  "title": "Four corners",
  "level": 1,
  "goal": "Visit all four yellow fields, in any order. The corners have other places in every room.",
  "third": "At most 35 seconds in every room",
  "limit": [
   "time",
   35
  ],
  "topic": "Topic 2: movement",
  "forbidden": [
   "go_to",
   "path"
  ],
  "hints": [
   "Write a function drive_to(field) and call it four times.",
   "The direction to a field: math.degrees(math.atan2(field.y - ada.y, field.x - ada.x)). Compare it with ada.heading.",
   "jl.wrap(angle) brings every angle between -180 and 180. Without it, Ada sometimes turns the long way round.",
   "Do not turn first and drive then. Drive all the time, and steer with a small difference between the two tracks."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nimport math\n\nworld, ada, fields = ch.start(\"four_corners\")        # fields is a list of four\n\n\ndef direction(field):\n    \"\"\"How many degrees must Ada turn to look at the field? Left is positive.\"\"\"\n    return jl.wrap(math.degrees(math.atan2(field.y - ada.y, field.x - ada.x)) - ada.heading)\n\n\nfor field in fields:\n    print(\"%s: %.0f cm away, turn %.0f degrees\" % (field.name, ada.distance_to(field), direction(field)))\n    # Your code: drive until ada.distance_to(field) is small\nada.stop()\n"
 },
 {
  "id": "find_the_ball",
  "title": "Find the red ball",
  "level": 2,
  "goal": "Somewhere in the room is a red ball. Find it with the camera, and stop in front of it: less than 35 cm from its middle, looking at it, without touching it. The blue cube is not a ball.",
  "third": "At most 15 seconds in every room",
  "limit": [
   "time",
   15
  ],
  "topic": "Topic 3: sensors",
  "forbidden": [
   "go_to",
   "path",
   "see",
   "depth",
   "distance_to",
   "pick",
   "free_spot",
   "follow"
  ],
  "hints": [
   "jl.biggest_blob(jl.color_mask(picture, \"red\")) finds the red spot, or returns None.",
   "Turn slowly until the blob is in the middle of the picture. The middle is at cx = 112.",
   "The ball is 7 cm wide. jl.distance_from_width(7, blob[\"width\"]) is its distance from the camera.",
   "The camera sits 10 cm in front of the middle of Ada."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada = ch.start(\"find_the_ball\")\n\n\ndef red_blob():\n    \"\"\"The red spot in the picture: a dictionary with cx, width ... or None.\"\"\"\n    return jl.biggest_blob(jl.color_mask(ada.frame(), \"red\"))\n\n\nprint(\"I see:\", red_blob())\n# Your code: turn until you see the ball, drive toward it, and stop in time\n"
 },
 {
  "id": "slalom",
  "title": "Slalom",
  "level": 2,
  "goal": "Drive through all the gates from left to right, in the right order, and stop in the green field. Do not move a single cone.",
  "third": "At most 30 seconds in every room",
  "limit": [
   "time",
   30
  ],
  "topic": "Topic 2: movement",
  "forbidden": [
   "go_to",
   "path"
  ],
  "hints": [
   "Every gate is a field with x and y. Drive to the middle of one after the other.",
   "Your function from \"Four corners\" works here too.",
   "Too fast in a curve means wide in a curve. Try a smaller speed when the direction is wrong."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nimport math\n\nworld, ada, gates, goal = ch.start(\"slalom\")         # gates is a list, from left to right\n\nprint(\"There are\", len(gates), \"gates\")\n# Your code\n"
 },
 {
  "id": "out_of_the_maze",
  "title": "Out of the maze, without a map",
  "level": 3,
  "goal": "Find the way to the green field. Ada has no map: go_to() is locked. She can turn her camera and measure distances with ada.depth(). Every room is another maze.",
  "third": "Not more than 2 bumps in every room",
  "limit": [
   "bumps",
   2
  ],
  "topic": "Topic 4: decisions",
  "forbidden": [
   "go_to",
   "path",
   "see",
   "free_spot",
   "follow"
  ],
  "hints": [
   "Put one hand on the wall and never take it off: this rule leads out of every maze of this kind.",
   "One corridor is 40 cm wide, so think in steps of 40 cm: look, decide, turn, drive one step.",
   "Right-hand rule: right if it is free, else straight on, else left, else turn around.",
   "After every step, correct your heading to 0, 90, 180 or 270 degrees. Small errors grow."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada, goal = ch.start(\"out_of_the_maze\")\n\n\ndef free(pan):\n    \"\"\"cm to the next wall. pan: 0 is straight ahead, 90 is left, -90 is right.\"\"\"\n    ada.look(tilt=0, pan=pan)\n    return ada.depth()[112, 112]\n\n\nprint(\"ahead %.0f   left %.0f   right %.0f\" % (free(0), free(90), free(-90)))\n# Your code: repeat until goal.contains(ada)\n"
 },
 {
  "id": "sort_the_cubes",
  "title": "Sort the cubes",
  "level": 2,
  "goal": "Bring every red cube into the red field and every blue cube into the blue field. The number of cubes changes.",
  "third": "At most 60, 85 and 110 seconds in the three rooms",
  "limit": [
   "time",
   [
    60,
    85,
    110
   ]
  ],
  "topic": "Topic 5: color",
  "forbidden": [],
  "hints": [
   "Every cube knows its color: cube.color is \"red\" or \"blue\".",
   "world.free_spot(inside=field, away_from=stored, distance=12, robot=ada) finds an empty place in a field.",
   "The nearest cube first saves time: min(cubes, key=ada.distance_to)."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada, cubes, fields = ch.start(\"sort_the_cubes\")     # fields[\"red\"] and fields[\"blue\"]\n\nfor cube in cubes:\n    print(cube.name, cube.color, \"at\", (cube.x, cube.y))\n\nada.pick(cubes[0])\nada.place(fields[\"red\"])            # is this always the right field?\n"
 },
 {
  "id": "team_work",
  "title": "Team work",
  "level": 3,
  "goal": "Ada and Bob bring all parcels to the green dock.",
  "third": "At most 55 seconds in every room. One robot after the other is too slow",
  "limit": [
   "time",
   55
  ],
  "topic": "Topic 8: the complete robot",
  "forbidden": [],
  "hints": [
   "ada.plan.pick(p) does nothing now, it only describes the work. world.together(...) does it.",
   "A list of plans is done step by step: [ada.plan.pick(p), ada.plan.place(200, 50)].",
   "Give every parcel its own place in the dock, and give each robot the parcels on its own side."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada, bob, parcels, dock = ch.start(\"team_work\")\n\nfor parcel in parcels:                      # this works, but Bob is bored\n    ada.pick(parcel)\n    ada.place(dock)\n"
 },
 {
  "id": "low_battery",
  "title": "Low battery",
  "level": 3,
  "goal": "Visit all flags. The order is yours, and it decides how much energy Ada needs.",
  "third": "At most 480 joules in every room",
  "limit": [
   "energy",
   480
  ],
  "topic": "Topic 7: optimizing",
  "forbidden": [],
  "hints": [
   "Always the nearest flag next is a good start. Is it always the best?",
   "world.path(ada, x, y) returns the points of the way without driving it.",
   "Five flags have only 120 different orders. A computer can try them all: itertools.permutations(flags)."
  ],
  "start": "import jetank_lab as jl\nimport jetank_challenges as ch\n\nworld, ada, flags = ch.start(\"low_battery\")\n\nfor flag in flags:                          # is this a good order?\n    ada.go_to(flag)\nprint(\"Energy used: %.0f joules\" % ch.energy(ada))\n"
 }
];
