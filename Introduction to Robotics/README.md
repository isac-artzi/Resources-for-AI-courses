# Introduction to Robotics

## ▶ [Open the course](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/) · [Open the robot simulator](https://isac-artzi.github.io/Resources-for-AI-courses/introduction-to-robotics/Simulator/Robot_Simulator.html)

Eight topics from the first safe movement to a robot that recognizes what it sees, with 30 in-class activities and eight complete projects. Everything runs in three places without changes: in the browser, on a laptop, and on a real [Waveshare JETANK](https://www.waveshare.com/product/robotics/mobile-robots/jetson-series-ai-robots/jetank-ai-kit.htm).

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
- [`Tutorials/inclass/`](./Tutorials/inclass) - 30 starter files with TODOs, and `jetank_lab.py`, the robot library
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

The simulator is a teaching model: its speeds, errors and pictures are plausible, not measured from a real JETANK. Calibrate every real robot first (Week 3).

## Credits

- The connection steps follow the student guide that our lab assistant Audrey wrote while testing the robots
- On the robot, `jetank_lab.py` calls the makers' open source libraries: [JETANK](https://github.com/waveshare/JETANK) (MIT license) and [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot)
- The browser simulator uses [Pyodide](https://pyodide.org), [Three.js](https://threejs.org) and [CodeMirror](https://codemirror.net)

Created by Isac Artzi.
