"""
Tests of the page in a real browser. They need Playwright:

    pip install playwright && playwright install chromium
    python3 tests/test_page.py                       # about two minutes
    python3 tests/test_page.py --all                 # also every program in the menu
    python3 tests/test_page.py --solutions FOLDER    # also the solutions of activities and challenges (see test_python.py)

The page loads Pyodide, Three.js and CodeMirror from the internet. Without internet: --routes FILE names a Python file with a
function route(route) that answers these requests from local copies, and maybe LAUNCH, a dictionary for the browser.

© 2026 SenSym, LLC and Isac Artzi
"""
import argparse
import functools
import glob
import http.server
import json
import os
import runpy
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = argparse.ArgumentParser()
args.add_argument("--all", action="store_true")
args.add_argument("--solutions", action="append", default=[])
args.add_argument("--routes")
args = args.parse_args()
hook = runpy.run_path(args.routes) if args.routes else {}
bad = []


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=os.path.dirname(SIM)))
threading.Thread(target=server.serve_forever, daemon=True).start()
PAGE = "http://127.0.0.1:%d/Simulator/Robot_Simulator.html" % server.server_port


def check(name, ok, more=""):
    print("%s %s %s" % ("[ OK ]" if ok else "[FAIL]", name, "" if ok else str(more)[:400]), flush=True)
    if not ok:
        bad.append(name)


def ready(page):
    page.wait_for_function("window.simReady && window.simPage", timeout=180000)


def write(page, text):
    page.evaluate("t => Sim.editor.setValue(t)", text)


def run(page):
    page.click("#run")
    page.wait_for_function("window.lastRun", timeout=180000)
    return page.evaluate("({ok: lastRun.ok, error: lastRun.error, runs: lastRun.runs.length, challenge: lastRun.challenge, "
                         "steps: lastRun.steps && lastRun.steps.length, out: document.getElementById('out').textContent})")


def menu(page, label):
    page.click("#more")
    page.click("#menu >> text=" + label)


def choose(page, name):
    page.select_option("#prog", name)
    page.wait_for_function("n => Sim.programs.now == n", arg=name)
    page.wait_for_timeout(120)


START = "import jetank_lab as jl\nworld = jl.World()\nada = world.robot('Ada', 40, 90)\n"
DRIVE = START + "ada.forward(0.5)\nada.wait(2)\nada.stop()\n"

with sync_playwright() as pw:
    browser = pw.chromium.launch(**hook.get("LAUNCH", {}))

    def context(w=1360, h=850):
        c = browser.new_context(viewport={"width": w, "height": h})
        if "route" in hook:
            c.route(lambda u: not u.startswith(("http://127.0.0.1", "file:", "blob:", "data:")), hook["route"])
        return c

    def open_page(c, url):
        p = c.new_page()
        p.on("pageerror", lambda e: check("no script error", False, e))
        p.on("console", lambda m: m.type == "error" and "voice" not in m.location.get("url", "") and check("no error in the console", False, m.text))
        p.goto(url)
        return p

    c = context()
    p = open_page(c, PAGE)
    ready(p)
    r = run(p)
    check("free drive runs and plays", r["ok"] and r["runs"] == 1 and p.evaluate("Sim.view.playing || Sim.view.t > 0"), r)

    # --- builder: to the program and back, by keyboard
    choose(p, "mine.py")
    p.click("#tab-build")
    p.click("[data-m=Warehouse]")
    p.click("[data-k=cube]")
    p.click("text=Place the cube in the middle")
    for k in ("ArrowLeft", "ArrowUp", "Shift+ArrowUp"):
        p.keyboard.press(k)
    check("builder: the keyboard moves a thing", "145, 106" in p.text_content("#live"), p.text_content("#live"))
    before = p.evaluate("Sim.build.python()")
    p.click("[data-a=apply]")
    r = run(p)
    p.click("#tab-build")
    check("builder: scene to Python and back", r["ok"] and before == p.evaluate("Sim.build.python()"), r["out"])
    p.click("#tab-code")

    # --- challenges
    p.click("#tab-challenges")
    p.click(".cards button:first-child")
    p.wait_for_timeout(200)
    r = run(p)
    check("challenge: one star for one room", r["challenge"]["stars"] == 1 and p.locator("#p-challenges .score tr.no").count() == 2, r)
    p.click("text=Give me a hint")
    p.click("text=All challenges")
    check("challenge: the star is kept", "★☆☆" in p.text_content(".cards"))

    # --- steps
    choose(p, "mine.py")
    write(p, START + "for i in range(4):\n    ada.wait(0.5)\n")
    p.click("#tab-steps")
    r = run(p)
    p.click("#p-steps >> text=Next ▶")
    p.click("[title='Last step']")
    check("steps: variables and line", r["steps"] > 8 and "3" in p.text_content(".vars") and p.locator(".step-line").count() == 1, p.text_content("#p-steps"))
    p.click("text=◀ Back")
    check("steps: the clock goes with them", p.evaluate("!Sim.view.playing && Sim.view.t >= 1.5"))

    # --- charts
    write(p, START + "for i in range(20):\n    ada.motors(0.3, 0.3)\n    ada.log('step', error=20 - i)\n    ada.wait(0.1)\nada.stop()\n")
    p.click("#tab-charts")
    run(p)
    p.wait_for_timeout(300)
    check("charts: speed, distance and the logged signal", p.locator(".chart").count() == 3 and "log: error" in p.text_content("#p-charts"))
    box = p.locator(".chart canvas").first.bounding_box()
    p.mouse.click(box["x"] + box["width"] * .6, box["y"] + 50)
    check("charts: a click goes to that moment", p.evaluate("!Sim.view.playing && Sim.view.t > 0.8 && Sim.view.t < 1.5"), p.evaluate("Sim.view.t"))

    # --- compare
    p.click("#tab-compare")
    run(p)
    p.locator("[name=run-A]").first.check()
    n = p.locator("[name=run-B]").count()
    p.locator("[name=run-A]").nth(n - 2).check()
    p.locator("[name=run-B]").nth(n - 1).check()
    check("compare: two runs", n >= 4 and "Compared with A" in p.text_content("#p-compare") or "same numbers" in p.text_content("#p-compare"), p.text_content("#p-compare"))

    # --- errors
    p.click("#tab-code")
    for text, line, word in ((START + "ada.forwrd(1)\n", 4, "“forward”"), (START + "if ada.x > 3\n    ada.stop()\n", 4, "colon"), (START + "print(speeed)\n", 4, "“speeed”"),
                             (START + "blob = None\nprint(blob['cx'])\n", 5, "None"), (START + "while True:\n    ada.wait(1)\n", 5, "while loops"),
                             (START + "ada.drive()\n", 4, "between the brackets"), (START + "  ada.stop()\n", 4, "too far to the right")):
        write(p, text)
        r = run(p)
        told = p.text_content(".problem")
        check("error in plain words: " + text.split("\n")[3], r["error"] and r["error"]["line"] == line and word in told, (r["error"], told))

    # --- stop
    write(p, "while True:\n    pass\n")
    p.click("#run")
    p.wait_for_timeout(700)
    p.click("#stop")
    p.wait_for_function("window.lastRun", timeout=20000)
    p.wait_for_function("Sim.python.ready", timeout=180000)
    write(p, DRIVE)
    check("Stop ends an endless loop, and Python comes back", run(p)["ok"])

    # --- share
    p.click("#share")
    url = p.input_value(".window textarea")
    p.keyboard.press("Escape")
    q = open_page(c, url)
    ready(q)
    check("share: the link brings the program and does not start it", q.evaluate("Sim.editor.getValue()") == DRIVE and not q.evaluate("window.lastRun")
          and "came from a link" in q.text_content("#p-code"))
    q.close()

    # --- video
    menu(p, "Record a video")
    if p.locator(".window .go").count():
        with p.expect_download(timeout=90000) as d:
            p.click(".window .go")
        check("video: a file arrives", os.path.getsize(d.value.path()) > 5000)
    else:
        print("[ -- ] video: this browser cannot record")
        p.keyboard.press("Escape")

    # --- calibration
    f = os.path.join(tempfile.mkdtemp(), "calibration_test.json")
    with open(f, "w") as o:
        json.dump({"cm_per_s": 6, "deg_per_s": 45, "drive_speed": .4, "turn_speed": .4}, o)
    x = "lastRun.runs[0].robots[0].tr.slice(-1)[0][1]"
    far = p.evaluate(x)
    menu(p, "Drive like my real robot")
    p.set_input_files(".window input", f)
    p.wait_for_selector(".window", state="detached")
    run(p)
    near = p.evaluate(x)
    menu(p, "Drive like my real robot")
    p.click("text=Use the standard robot again")
    run(p)
    check("calibration: slower, and back", near < far - 8 and abs(p.evaluate(x) - far) < 1, (far, near))

    # --- assignment, results, instructor
    q = open_page(c, PAGE + "?program=maze_solver.py&lock=go_to,path&task=Find%20out")
    ready(q)
    r = run(q)
    check("assignment: task and locked commands", r["error"]["type"] == "PermissionError" and "Find out" in q.text_content("#p-code"), r)
    menu(q, "Export my results")
    q.fill(".window input", "Test Person")
    with q.expect_download() as d:
        q.click(".window .go")
    f = os.path.join(tempfile.mkdtemp(), "results.json")
    d.value.save_as(f)
    q.goto(PAGE.replace("Robot_Simulator", "Instructor"))
    q.set_input_files("#files", f)
    q.wait_for_selector("#results td")
    check("instructor: the table", "Test Person" in q.text_content("#results") and "1 of 24" in q.text_content("#results"), q.text_content("#results"))
    q.check("input[value=see]")
    check("instructor: the link", "lock=see" in q.input_value("#link"))
    q.close()

    # --- every program in the menu
    if args.all or args.solutions:
        p.evaluate("Sim.view.quality(true)")
        for name in p.eval_on_selector_all("#prog option", "o => o.map(e => e.value)"):
            if args.all and name != "mine.py":
                choose(p, name)
                r = run(p)
                check(name, r["ok"], r["error"])
            for folder in args.solutions:
                for f in glob.glob(os.path.join(folder, name.replace("challenge_", ""))):
                    choose(p, name)
                    with open(f, encoding="utf-8") as o:
                        write(p, o.read())
                    r = run(p)
                    check(name + ", solution", r["ok"] and (not r["challenge"] or r["challenge"]["stars"] == 3), r["error"] or r["out"][-300:])
    c.close()

    # --- narrow screens, and opened from a folder
    c = context(390, 800)
    p = open_page(c, PAGE + "?program=challenge_slalom.py")
    ready(p)
    run(p)
    for tab in ("code", "build", "challenges", "steps", "charts", "compare", "help"):
        p.click("#tab-" + tab)
        p.wait_for_timeout(150)
        w = p.evaluate("document.documentElement.scrollWidth")
        check("phone: %s fits" % tab, w <= 390, w)
    c.close()
    c = context()
    p = open_page(c, "file://" + os.path.join(SIM, "Robot_Simulator.html"))
    ready(p)
    r = run(p)
    choose(p, "maze_wall_follower.py")
    check("opened from a folder", r["ok"] and "wall" in p.evaluate("Sim.editor.getValue()"))
    p.click("#share")
    check("opened from a folder: links use the public address", p.input_value(".window textarea").startswith("https://"))
    p.keyboard.press("Escape")
    p.click("#demo")
    p.wait_for_function("window.lastRun", timeout=180000)
    check("the demo runs", p.evaluate("lastRun.ok && lastRun.name == 'showcase.py' && Sim.view.playing"))
    browser.close()

print("\n%s" % ("Everything works." if not bad else "%d problems: %s" % (len(bad), ", ".join(bad))))
sys.exit(bool(bad))
