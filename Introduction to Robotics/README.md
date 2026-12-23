# Introduction to Robotics

## ▶ [Open the course](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/) · [Open the robot simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html)

Eight topics from the first safe movement to a robot that recognizes what it sees, with 30 in-class activities and eight complete projects. Every activity runs in the browser, on a laptop, and on a real [Waveshare JETANK](https://www.waveshare.com/product/robotics/mobile-robots/jetson-series-ai-robots/jetank-ai-kit.htm).

The tutorial files in this folder are HTML. **Use the links** - github.com displays `.html` files as source code.

| Topic | Subject | Weeks | Pages | Project |
|---|---|---|---|---|
| 1 | First Contact and System Check | 1-2 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_1_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_1_-_First_Contact/Lecture_Notes_Topic_1_First_Contact.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_1_-_First_Contact/Exercises_Topic_1_First_Contact.html) | [First Contact](./Project%20Templates/Topic_1_first-contact) |
| 2 | Movement and Control | 3-4 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_2_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_2_-_Movement_and_Control/Lecture_Notes_Topic_2_Movement_and_Control.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_2_-_Movement_and_Control/Exercises_Topic_2_Movement_and_Control.html) | [Route Runner](./Project%20Templates/Topic_2_route-runner) |
| 3 | Sensors: From Light to Numbers to Action | 5-6 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_3_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_3_-_Sensors/Lecture_Notes_Topic_3_Sensors.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_3_-_Sensors/Exercises_Topic_3_Sensors.html) | [See and React](./Project%20Templates/Topic_3_see-and-react) |
| 4 | Artificial Intelligence in Robotics | 7-8 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_4_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_4_-_AI_in_Robotics/Lecture_Notes_Topic_4_AI_in_Robotics.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_4_-_AI_in_Robotics/Exercises_Topic_4_AI_in_Robotics.html) | [Mind the Chair](./Project%20Templates/Topic_4_mind-the-chair) |
| 5 | Color, Confidence and Speed | 9-10 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_5_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_5_-_Color_and_AI_in_the_Loop/Lecture_Notes_Topic_5_Color_and_AI_in_the_Loop.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_5_-_Color_and_AI_in_the_Loop/Exercises_Topic_5_Color_and_AI_in_the_Loop.html) | [Traffic Light](./Project%20Templates/Topic_5_traffic-light) |
| 6 | Train Your Own Model: Shapes | 11-12 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_6_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_6_-_Training_a_Shape_Model/Lecture_Notes_Topic_6_Training_a_Shape_Model.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_6_-_Training_a_Shape_Model/Exercises_Topic_6_Training_a_Shape_Model.html) | [Shape Dancer](./Project%20Templates/Topic_6_shape-dancer) |
| 7 | Debugging and Optimizing | 13-14 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_7_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_7_-_Debugging_and_Optimizing/Lecture_Notes_Topic_7_Debugging_and_Optimizing.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_7_-_Debugging_and_Optimizing/Exercises_Topic_7_Debugging_and_Optimizing.html) | [Bug Hunter](./Project%20Templates/Topic_7_bug-hunter) |
| 8 | Final Demonstration, Reflection and Ethics | 15 | [Big idea](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Big_Idea/Topic_8_Big_Idea.html) · [Lecture notes](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_8_-_Demonstration_and_Ethics/Lecture_Notes_Topic_8_Demonstration_and_Ethics.html) · [Exercises](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Topic_8_-_Demonstration_and_Ethics/Exercises_Topic_8_Demonstration_and_Ethics.html) | [Final Demo](./Project%20Templates/Topic_8_final-demo) |

## In this folder

- [`Tutorials/`](./Tutorials) - lecture notes, exercises, big idea pages, the browser simulator (source files)
- [`Tutorials/inclass/`](./Tutorials/inclass) - 30 starter files with TODOs, and the robot library: `jetank_lab.py` (simulated and real robot), `jetank_world.py` and `jetank_eye.py` (scenes and camera of the simulator), `jetank_challenges.py` (challenges with stars)
- [`Tutorials/Simulator/`](./Tutorials/Simulator) - the SenSym Robot Simulator: `Robot_Simulator.html`, the page for instructors, example programs and tests. [`DEVELOPERS.md`](./Tutorials/Simulator/DEVELOPERS.md) explains how it is built and how to add to it
- [`Project Templates/`](./Project%20Templates) - eight complete, tested projects

## One library, two bodies

```python
import jetank_lab as jl

bot = jl.connect()      # a simulated robot on your laptop, the real one when the program runs on the robot
bot.drive(60)           # centimeters
bot.turn(90)            # degrees, left is positive
picture = bot.frame()   # 224 x 224 x 3, RGB
```

Needs only `numpy`, `pillow` and `matplotlib`. Works with Python 3.6 (the robot) and newer.

## The SenSym Robot Simulator

[**Open it**](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html) and press **Demo** for a narrated tour of about two and a half minutes. For a screen that repeats the tour by itself, add `?demo=1` to the address.

- Real Python in the browser, nothing to install
- Six camera views, a map with positions, and the current action of every robot
- A scene builder: mazes, tunnels, ramps, bridges, trees, cubes to grab, several robots
- Physics for pushing, weight, slopes, rolling, falling and collisions
- Nine example programs, eight challenges and the 30 class activities in one menu

**For learning**

- **Challenges** - eight tasks with one to three stars. Each one is played in three different rooms, so remembered numbers are not enough
- **Steps** - line by line, forward and backward, with all variables and the robot at that moment
- **Charts** - speed, distance, energy, battery, and every number that a program writes with `log()`. Click to jump to a moment, or download as CSV
- **Compare** - two runs at the same time in the same room, with time, distance, bumps and energy
- **Errors in plain words** - what happened, in which line, and what to try. The original Python message is one click away

**For sharing and teaching**

- **Share** - a link that contains the whole program, for a Padlet post. A program from a link never starts by itself
- **More** - record a replay as a video, drive like your real robot (from its calibration file), export results
- **[Page for instructors](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Instructor.html)** - make links for assignments with locked commands, and collect the results of a class in a table. A student can change a result file, so run the program again when it counts
- The scene builder also works with the keyboard and a screen reader

Build a scene with the scene builder, or write it in Python:

```python
world = jl.World(size=(240, 180))
ada = world.robot("Ada", 40, 90)
cube = world.cube(120, 130)
world.narrate("Watch how Ada finds the cube", show="ada.pick")   # speaks, with subtitles
ada.pick(cube)
ada.place(200, 60)
```

**Simulator or real robot?** `forward`, `turn`, `drive`, `frame`, `arm_to`, `gripper`, `look`, `battery` and the logs are the same on both. `World`, `go_to`, `pick`, `place`, `follow`, `see`, `depth`, `narrate`, camera pan and zoom exist only in the simulator: it knows where everything is, the real robot does not.

The simulator is a teaching model: its speeds, errors and pictures are plausible, not measured from a real JETANK. Calibrate every real robot first (Week 3).

## Copyright and origin

© 2026 SenSym, LLC and Isac Artzi. SenSym™ is a trademark of [SenSym, LLC](https://sensym.ai).

The simulator, the robot library, the activities and the projects were developed by SenSym and Isac Artzi. Nothing in them was taken from proprietary sources. The license is the one of [this repository](../README.md#license).

They build on open source software:

- On the robot, `jetank_lab.py` calls the makers' libraries [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot). The length of the arm links comes from the JETANK library
- The simulator runs on [Pyodide](https://pyodide.org), [Three.js](https://threejs.org), [CodeMirror](https://codemirror.net), NumPy, Pillow and Matplotlib
- The recorded voice of the tour was made with the open [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) speech model
- The connection steps follow the student guide that our lab assistant Audrey wrote while testing the robots

JETANK is a product of Waveshare. SenSym is not affiliated with Waveshare.
