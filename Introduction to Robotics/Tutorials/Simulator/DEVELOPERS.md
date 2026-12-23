# SenSym Robot Simulator: how it is built, and how to add to it

No framework and no build server: plain scripts that a browser loads one after the other. The page works from a website and also when somebody opens `Robot_Simulator.html` from a folder.

## Three rules

1. **Python computes, JavaScript shows.** A program runs to its end in Python, in its own thread. The page gets the complete run and replays it. Physics, cameras and scoring are Python, in `../inclass/`.
2. **One feature, one file.** Features never call each other. They listen to events.
3. **Texts and lists are data.** Programs, challenges, commands and error explanations live in `data/`, not in the code.

## What is where

| Place | What it does |
|---|---|
| `Robot_Simulator.html`, `Instructor.html` | The two pages. They contain almost no code |
| `modules.js` | The list of all scripts, in loading order, and the public address |
| `core/core.js` | Events, storage in the browser, files, tabs, menu, windows |
| `core/app.js` | Run, Stop, output, camera buttons, replay bar |
| `core/programs.js` | The editor and the menu of programs |
| `core/python.js`, `core/harness.py` | Python in its own thread. The harness runs a program and packs the result |
| `core/view.js`, `core/models.js` | The 3D view, and how robots, things and rooms look |
| `core/link.js`, `core/measure.js` | Programs in links. Time, distance, energy and bumps of a run |
| `features/` | One file per feature: builder, challenges, steps, charts, compare, errors, share, video, ... |
| `data/` | Lists and texts. `challenges.js` is made by `tools/build.py` |
| `examples/` | Example programs |
| `classroom/` | Script and style of the page for instructors |
| `offline/` | Copies for opening the page from a folder. Made by `tools/build.py`, never changed by hand |
| `voice/` | The recorded voice of the tour |
| `tests/` | Tests with and without a browser |
| `../inclass/jetank_lab.py` | The robot library: small simulator and real robot |
| `../inclass/jetank_world.py`, `jetank_eye.py` | Worlds, physics, several robots, and what their cameras see |
| `../inclass/jetank_challenges.py` | The challenges, their rooms and their scoring |

## Add an example program

1. Put `my_example.py` into `examples/`.
2. Add `["my_example.py", "Title in the menu"]` to `data/programs.js`.
3. Run `python3 tools/build.py`.

Class activities need no list: every file `../inclass/w05_tue_....py` appears in the menu. Its second line names the week, its third line is the title.

## Add a challenge

Add one function to `../inclass/jetank_challenges.py`:

```python
@challenge("park", "Park", 1, topic="Topic 2: movement",
           goal="Stop between the two crates.",
           third="At most 10 seconds in every room", limit=("time", 10),     # or "bumps", "energy", "distance"
           forbidden=("go_to", "path"),                                       # locked commands
           hints=("First hint", "Second hint"),
           start=HEAD + 'world, ada, spot = ch.start("park")\n\n# Your code\n')
def _park(room):                                                              # room is 1, 2 or 3
    w = jl.World(size=(240, 160), seed=room)
    ada = w.robot("Ada", 30, 80)
    spot = w.zone((120, 150, 180)[room - 1], 80, 40, 40)

    def check():                                                              # solved? and one sentence that says why
        return spot.contains(ada), "Ada is %.0f cm away from the spot." % ada.distance_to(spot)
    return (w, ada, spot), check
```

Then write a solution, run `tools/build.py`, and run the tests with your solution. Choose the limit for the third star about a quarter above your own result.

## Add a feature

Create `features/lap_counter.js` and add its name to `modules.js`:

```js
/* Feature: counts the runs. */
Sim.feature("lap_counter", S => {
  "use strict";
  const page = S.ui.tab({ id: "laps", label: "Laps", order: 70 });
  let n = 0;
  S.on("result", r => {
    if (r.ok) page.textContent = ++n + " programs finished";
  });
});
```

If a feature breaks, the browser console says which one, and all others keep working. To remove a feature, delete its line in `modules.js`.

**Events**

| Event | Data | When |
|---|---|---|
| `program` | `{name, program, show}` | Another program is in the editor |
| `edit` | | The text in the editor changed |
| `options` | the options | Before a run. Add wishes here: `o.steps = true`, `o.forbid = ["go_to"]`, `o.calibration = {...}` |
| `run` | the options | A run starts |
| `print` | `{text, kind}` | The program prints something |
| `result` | see below | The run is finished |
| `show` | a run | The view shows another run |
| `tick` | | After every new picture. Keep it fast |
| `play`, `end`, `view` | | Playing or paused, replay finished, camera changed |
| `python`, `ready` | status text | Python is loading, Python is ready |
| `open` | | Page start. Return a promise with `true` if the feature opened a program itself |

**A result** has `ok`, `error` (`type`, `message`, `line`, `raw`), `runs`, `files`, `steps`, `challenge` (`stars`, `rooms`), `source`, `name` and `title`. **A run** has `size`, `theme`, `seconds`, `robots`, `things`, `zones` and `captions`. The columns of a robot's track are in `core/measure.js`.

**Helpers:** `S.ui.tab`, `S.ui.menu`, `S.ui.dialog`, `S.ui.hint`, `S.ui.announce` (screen readers), `S.ui.el`, `S.store`, `S.download`, `S.mark` (mark lines), `S.measure(run)`, and the view: `S.view.seek(t)`, `S.view.play(true)`, `S.view.run`, `S.view.t`.

## Explain an error better

Add a line to `data/errors.js`: error type, pattern of the message, what it means, what to do. The first line that fits wins, so put special cases above general ones.

## Addresses

| Address | Effect |
|---|---|
| `?program=maze_solver.py` | Opens a program from the menu. Challenges are `challenge_<name>.py` |
| `?lock=go_to,path` | Locks commands |
| `?task=...` | Shows a task above the program |
| `?demo=1` | Repeats the tour, for a screen in a hallway |
| `#p=...` | A whole program, made by Share. It never starts by itself |

## Before you publish

```
python3 tools/build.py
python3 tests/test_python.py
python3 tests/test_page.py --all
```

- `tools/build.py` keeps the copies in `offline/` and the lists in `data/` up to date. The tests fail if you forget it.
- Files stay below 64 KB, except the voice.
- Python files work with Python 3.6, because the real robot has it.
- If you change a sentence of the tour in `examples/showcase.py`, that sentence has no recording any more, and the browser reads it. Record it again, or leave the text alone.
- Results, stars, programs and calibration stay in the student's browser. The simulator has no server and sends nothing.

© 2026 SenSym, LLC and Isac Artzi. Developed by SenSym and Isac Artzi. Nothing was taken from proprietary sources.
