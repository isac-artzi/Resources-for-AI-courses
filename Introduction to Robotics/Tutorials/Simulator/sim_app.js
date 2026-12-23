/* Robot Simulator: programs, editor, Python in a worker, and all buttons.   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim, V = S.view, $ = i => document.getElementById(i), PY = "https://cdn.jsdelivr.net/pyodide/v0.27.0/full/", OFF = window.SIM_FILES;
  const EX = [["showcase.py", "Demo: a tour of the simulator"], ["free_drive.py", "Free drive"], ["maze_solver.py", "Find the way out of a maze"], ["grab_and_move.py", "Grab a cube and move it"], ["tidy_up.py", "Tidy up: the robot computes where things go"], ["warehouse_team.py", "Two robots share the work"], ["bridge_and_tunnel.py", "Bridge, tunnel and physics"], ["camera_lab.py", "Camera lab: pan, tilt, zoom, depth"]];
  const ACTS =/*ACTS*/[["w01_tue_meet_the_robot.py", "Week 1 Tue: Meet the robot: sense, think, act"], ["w01_thu_first_safe_move.py", "Week 1 Thu: First safe move: every start needs a stop"], ["w02_tue_move_the_arm.py", "Week 2 Tue: Move the arm, and find out where it cannot go"], ["w02_thu_system_check.py", "Week 2 Thu: Ready or not: write the system check"], ["w03_tue_how_fast_is_point_four.py", "Week 3 Tue: How fast is 0.4? Calibrate your robot"], ["w03_thu_quarter_turn.py", "Week 3 Thu: A quarter turn, and a robot that pulls to one side"], ["w04_tue_where_am_i.py", "Week 4 Tue: Where am I? Follow the robot with pencil and paper"], ["w04_thu_run_the_route.py", "Week 4 Thu: Run the route, then measure the miss"], ["w05_tue_a_picture_is_numbers.py", "Week 5 Tue: A picture is a table of numbers"], ["w05_thu_how_far_is_it.py", "Week 5 Thu: How far is it? One camera, one formula"], ["w06_tue_noisy_numbers.py", "Week 6 Tue: Noisy numbers: do not believe one measurement"], ["w06_thu_see_it_then_move.py", "Week 6 Thu: See it, then move: a robot with states"], ["w07_tue_rules_or_examples.py", "Week 7 Tue: Rules or examples? Two ways to know a chair"], ["w07_thu_test_it_honestly.py", "Week 7 Thu: Test it honestly: training, testing, and who gets confused with whom"], ["w08_tue_follow_the_shoe.py", "Week 8 Tue: Follow the shoe: the farther away, the harder you push"], ["w08_thu_who_is_in_charge.py", "Week 8 Thu: Who is in charge? Wall, chair and shoe at the same time"], ["w09_tue_a_color_is_an_angle.py", "Week 9 Tue: A color is an angle"], ["w09_thu_traffic_light_robot.py", "Week 9 Thu: The traffic light robot"], ["w10_tue_are_you_sure.py", "Week 10 Tue: Are you sure? A robot that asks for a second look"], ["w10_thu_faster_loop.py", "Week 10 Thu: Faster: how many times per second does your robot think?"], ["w11_tue_build_a_dataset.py", "Week 11 Tue: Build a dataset that you can trust"], ["w11_thu_teach_it_a_circle.py", "Week 11 Thu: Teach it a circle: training is rolling downhill"], ["w12_tue_three_shapes.py", "Week 12 Tue: Three shapes, and an honest report card"], ["w12_thu_shape_dance.py", "Week 12 Thu: The shape dance: your model moves the robot"], ["w13_tue_read_the_black_box.py", "Week 13 Tue: Read the black box"], ["w13_thu_break_it_on_purpose.py", "Week 13 Thu: Break it on purpose: find a bug in four tests"], ["w14_tue_one_change_at_a_time.py", "Week 14 Tue: One change at a time: better, or just lucky?"], ["w14_thu_hand_chair_shoe.py", "Week 14 Thu: Hand, chair, shoe: three things, one robot"], ["w15_tue_dress_rehearsal.py", "Week 15 Tue: The dress rehearsal: go or no go"], ["w15_thu_who_does_it_fail.py", "Week 15 Thu: Should it? Find out who your robot fails"]]/*END*/;
  const params = new URLSearchParams(location.search), kiosk = params.get("demo") == "1";

  // ------------------------------------------------------------ files: from the web, or from the bundle when the page is opened from a folder
  async function text(path) { if (OFF) { const t = OFF[path + "#1"] ? OFF[path + "#1"] + OFF[path + "#2"] : OFF[path]; if (t === undefined) throw new Error(path + " is not in the offline files"); return t; } const r = await fetch(path, { cache: "no-cache" }); if (!r.ok) throw new Error(path + ": " + r.status); return r.text(); }
  const pathOf = n => EX.some(e => e[0] == n) ? "examples/" + n : "../inclass/" + n;

  // ------------------------------------------------------------ editor and programs
  const ed = S.editor = CodeMirror($("edit"), { lineNumbers: true, mode: "python", indentUnit: 4, value: "", extraKeys: { "Ctrl-Enter": () => run(), "Cmd-Enter": () => run(), Tab: c => c.somethingSelected() ? c.indentSelection("add") : c.replaceSelection("    ") } });
  const store = { get(k) { try { return localStorage.getItem("jetank:" + k); } catch (e) { return null; } }, set(k, v) { try { v == null ? localStorage.removeItem("jetank:" + k) : localStorage.setItem("jetank:" + k, v); } catch (e) { } } };
  const opt = a => `<option value="${a[0]}">${a[1]}</option>`; $("prog").innerHTML = `<optgroup label="Examples">${EX.map(opt).join("")}</optgroup><option value="mine.py">My own program</option><optgroup label="Class activities">${ACTS.map(opt).join("")}</optgroup>`;
  const MINE = "# My own program. Build a scene with the scene builder, or start here.\nimport jetank_lab as jl\n\n# --- scene (made with the scene builder) ---\nworld = jl.World(size=(240, 180), theme=\"lab\")\nada = world.robot(\"Ada\", 40, 90, 0, \"orange\")\n# --- end of scene ---\n\nada.forward(0.5)\nworld.wait(3)\nada.stop()\nprint(\"Ada is at\", ada.position)\n";
  let current = "free_drive.py", original = "", loading = false;
  async function load(name, fresh, show) { let t; try { t = name == "mine.py" ? MINE : await text(pathOf(name)); } catch (e) { say("Could not load " + name + ". Check your connection and choose it again.\n", "err"); return; } current = name; original = t; const old = name == "free_drive.py" ? null : store.get(name); loading = true; ed.setValue(!fresh && old || t); loading = false; if (fresh) store.set(name, null); $("prog").value = name; S.build.reset(); marks(); if (S.build.open) S.build.enter(); else if (show || !V.run) peek(); }
  S.ownProgram = () => store.get("mine.py");
  S.newProgram = () => { current = "mine.py"; original = MINE; $("prog").value = current; };
  let hl = []; function marks() { hl.forEach(l => ed.removeLineClass(l, "background", "scene-line")); hl = []; let on = false; ed.eachLine(l => { if (l.text.startsWith(S.sceneMarks[0])) on = true; if (on) hl.push(ed.addLineClass(l, "background", "scene-line")); if (l.text.startsWith(S.sceneMarks[1])) on = false; }); }
  ed.on("change", () => { if (!loading && ed.getValue() != original) store.set(current, ed.getValue()); clearTimeout(marks.t); marks.t = setTimeout(marks, 200); });
  $("prog").onchange = () => { load($("prog").value, false, true); };
  function peek() { const p = S.build.parse(ed.getValue()); V.preview({ size: p ? p.size : [240, 180], theme: p ? p.theme : "lab", things: [], zones: [], robots: [{ name: "Ada", x: 40, y: 90, h: 0, color: [225, 115, 30] }] }); }
  let sure = 0; $("reset").onclick = () => { if (!sure) { sure = 1; $("reset").textContent = "Really? Click again"; setTimeout(() => { sure = 0; $("reset").textContent = "Start over"; }, 3000); } else { sure = 0; $("reset").textContent = "Start over"; load(current, true); } };
  $("save").onclick = () => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([ed.getValue()], { type: "text/x-python" })); a.download = current; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); };
  function say(t, c) { const s = document.createElement("span"); if (c) s.className = c; s.textContent = t; $("out").appendChild(s); $("out").scrollTop = 1e9; }

  // ------------------------------------------------------------ tabs and the view buttons
  S.tab = p => { for (const b of $("tabs").children) { b.classList.toggle("on", b.dataset.p == p); b.setAttribute("aria-selected", b.dataset.p == p); } for (const k of ["code", "build", "help"]) $("p-" + k).hidden = k != p; if (p == "build") S.build.enter(); else if (S.build.open) S.build.leave(); if (p == "code") ed.refresh(); };
  $("tabs").onclick = e => { if (e.target.dataset.p) S.tab(e.target.dataset.p); };
  $("views").onclick = e => { if (e.target.dataset.v) V.set(e.target.dataset.v, true); };
  $("toggles").onclick = e => { const t = e.target.dataset.t; if (t) { V[t] = !V[t]; try { localStorage.setItem("jetank:show", JSON.stringify([V.map, V.labels, V.paths, V.inset])); } catch (x) { } sync(); V.poke(); } };
  try { const o = JSON.parse(localStorage.getItem("jetank:show")); if (o) [V.map, V.labels, V.paths, V.inset] = o; } catch (e) { }
  $("home").onclick = () => { V.home(); if (V.name != "orbit") V.set("orbit", true); }; $("fast").onclick = () => { V.quality(!V.fast); store.set("fast", V.fast ? "1" : null); sync(); }; $("full").onclick = () => { document.fullscreenElement ? document.exitFullscreen() : $("view").requestFullscreen && $("view").requestFullscreen(); };
  $("cam").onclick = () => { V.program = !V.program; const r = V.run && V.run.robots[V.robot]; if (V.program && !(r && r.frames.length)) { V.program = false; $("hint").hidden = false; $("hint").textContent = "This robot took no pictures with frame()"; setTimeout(() => { $("hint").hidden = true; }, 2600); } V.poke(); };
  const st = V.cams.studio; $("corner").onclick = e => { const i = [...$("corner").children].indexOf(e.target); if (i >= 0) { st.corner = i; V.director = false; V.poke(900); sync(); } }; for (const k of ["pan", "tilt", "zoom"]) $(k).oninput = () => { st[k] = k == "pan" ? -$(k).value : +$(k).value; if (k != "zoom") st.track = false; V.director = false; V.poke(700); sync(); }; $("track").onchange = () => { st.track = $("track").checked; V.director = false; V.poke(900); };
  function sync() { for (const b of $("views").children) { b.classList.toggle("on", b.dataset.v == V.name); b.setAttribute("aria-pressed", b.dataset.v == V.name); } for (const b of $("toggles").children) { b.classList.toggle("on", !!V[b.dataset.t]); b.setAttribute("aria-pressed", !!V[b.dataset.t]); } $("fast").classList.toggle("on", V.fast); $("studio").hidden = V.name != "studio" || V.director && V.run && V.run.cams.length > 0; [...$("corner").children].forEach((b, i) => b.classList.toggle("on", i == st.corner)); $("pan").value = -st.pan; $("tilt").value = st.tilt; $("zoom").value = st.zoom; $("track").checked = st.track; }
  V.onview = sync; sync();

  // ------------------------------------------------------------ voice, brand, about
  const vo = S.voice; if (store.get("voice") == "off") vo.on = false;
  vo.onchange = () => { $("voice").hidden = !vo.has(); $("voice").textContent = vo.on ? "Voice on" : "Voice off"; $("voice").setAttribute("aria-pressed", vo.on); $("sound").hidden = !(vo.on && vo.blocked && vo.has()); };
  $("voice").onclick = () => { vo.toggle(); store.set("voice", vo.on ? null : "off"); }; $("sound").onclick = () => vo.unlock();
  for (const b of ["about", "about2"]) $(b).onclick = () => $("box").showModal();

  // ------------------------------------------------------------ playback
  let runs = [], loop = false; const pp = () => { $("pp").textContent = V.playing ? "Pause" : V.run && V.t >= V.end - .01 ? "Play again" : "Play"; }; V.onplay = pp; V.onshow = pp;
  $("pp").onclick = () => V.play(!V.playing); $("seek").oninput = () => { if (V.run) { V.playing = false; V.seek($("seek").value * V.end); pp(); } }; $("speed").onchange = () => { V.speed = +$("speed").value; S.voice.speed(); }; $("which").onchange = () => V.show(runs[+$("which").value]);
  V.ontick = () => { if (V.run && document.activeElement != $("seek") || V.playing) $("seek").value = V.end ? V.t / V.end : 0; const c = V.t.toFixed(1) + " s"; if ($("clock").textContent != c) $("clock").textContent = c; }; V.onend = () => { if (loop) setTimeout(() => { if (loop && !V.playing) V.play(true); }, 2500); };

  // ------------------------------------------------------------ Python, in its own thread
  const HARNESS = String.raw`
import sys, os, io, json, base64, time, traceback, math
import jetank_lab as jl

def _record(cls):
    """Class activities use the small simulator. Write down what its robot does, for the 3D view."""
    def act(self, text):
        a = self.__dict__.setdefault("actions", [[0.0, "ready"]])
        if getattr(self, "_quiet", 0) == 0 and a[-1][1] != text:
            if a[-1][0] == round(self._t, 2):
                a.pop()
            a.append([round(self._t, 2), text])
    def wrap(name, text):
        old = getattr(cls, name)
        def new(self, *args, **kw):
            act(self, text(self, *args, **kw))
            self._quiet = getattr(self, "_quiet", 0) + 1
            try:
                return old(self, *args, **kw)
            finally:
                self._quiet -= 1
        setattr(cls, name, new)
    def wheels(self, l, r):
        s, d = float(l) + float(r), float(r) - float(l)
        if abs(s) < .02 and abs(d) < .02:
            return "stopped"
        if abs(d) > abs(s):
            return "turning " + ("left" if d > 0 else "right")
        return ("driving forward" if s > 0 else "driving backward") + ("" if abs(d) < .1 else ", curving " + ("left" if d > 0 else "right"))
    wrap("motors", wheels)
    wrap("drive", lambda self, cm: "driving %.0f cm" % cm)
    wrap("turn", lambda self, g: "turning %s %.0f°" % ("left" if g >= 0 else "right", abs(g)))
    wrap("arm_to", lambda self, x, y, seconds=1.0: "moving the arm")
    wrap("wave", lambda self, times=2: "waving")
    wrap("gripper", lambda self, o: "opening the gripper" if o > .5 else "closing the gripper")
    wrap("look", lambda self, g: "looking up" if g > 0 else "looking down" if g < 0 else "looking ahead")
    old = cls.frame
    def frame(self):
        im = old(self)
        f = self.__dict__.setdefault("frames", [])
        if len(f) < 150 and (not f or self._t - f[-1][0] > .15):
            f.append([round(self._t, 2), im])
        return im
    cls.frame = frame
_record(jl.SimRobot)

def _jpg(im):
    from PIL import Image
    p = Image.fromarray(im)
    if p.size[0] > 256:
        p = p.resize((256, 256))
    f = io.BytesIO(); p.save(f, "JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()

def _png(im):
    f = io.BytesIO(); im.save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()

def _small(b):
    """One robot of the small simulator -> the format of the 3D view."""
    b._note()
    T, tr = b.trace, []
    for i, p in enumerate(T):
        q = T[i + 1] if i + 1 < len(T) else p
        dt = max(q["t"] - p["t"], .001)
        a = math.radians(p["h"])
        v = ((q["x"] - p["x"]) * math.cos(a) + (q["y"] - p["y"]) * math.sin(a)) / dt if q is not p else 0
        w = math.radians(jl.wrap(q["h"] - p["h"])) / dt * jl.TRACK / 2 if q is not p else 0
        tr.append([p["t"], p["x"], p["y"], 0, p["h"], 0, 0, p["ax"], p["ay"], p["g"], p["tilt"], 0, 1, round(v - w, 1), round(v + w, 1), 12, -1])
    th = []
    for i, o in enumerate(b.things):
        im = b._sprite(o)
        seen, on = [], []
        for p in T:
            pos = next((e for e in p["o"] if e[0] == i), None)
            if pos is None:
                continue
            if on and p["t"] - on[-1][1] < .12:
                on[-1][1] = p["t"]
            else:
                on.append([p["t"], p["t"]])
            if not seen or abs(seen[-1][1] - pos[1]) + abs(seen[-1][2] - pos[2]) > .05:
                seen.append([p["t"], pos[1], pos[2], 0, 0])
        c = jl.COLORS.get(o["color"] or ("red" if o["kind"] == "ball" else "black"))
        th.append({"kind": "picture", "what": o["kind"], "name": o["kind"], "x": seen[0][1] if seen else o["x"], "y": seen[0][2] if seen else o["y"], "z": 0, "yaw": 0, "w": o["w"],
                   "h": o["w"] * im.size[1] / im.size[0], "base": o["base"], "color": list(c), "track": seen, "on": on, "img": _png(im) if o["kind"] in ("hand", "circle", "square", "triangle") else None})
    return {"size": list(b.room), "theme": "lab", "seconds": round(b.now(), 2), "zones": [], "captions": [], "cams": [], "things": th,
            "robots": [{"name": "JETANK" if b.name == "sim" else b.name, "color": [225, 115, 30], "tr": tr, "actions": b.__dict__.get("actions", [[0, "ready"]]), "frames": [[t, _jpg(f)] for t, f in b.__dict__.get("frames", [])]}]}

def _big(w):
    for r in w.robots:
        r._note()
    th = []
    for t in w.things:
        s = t.spec()
        if t.track:
            s["x"], s["y"], s["z"], s["yaw"] = t.start
            s["track"] = [[0] + list(t.start)] + t.track
        if t.kind == "picture":
            s["img"] = _png(t.image) if s["what"] in ("hand", "circle", "square", "triangle") else None
        th.append(s)
    return {"size": list(w.size), "theme": w.theme, "seconds": round(w.t, 2), "captions": w.captions, "voice": w.voice, "cams": w.cameras, "things": th,
            "zones": [{"x": z.x, "y": z.y, "w": z.w, "d": z.d, "color": list(w.rgb(z.color)), "name": z.name} for z in w.zones],
            "robots": [{"name": r.name, "color": list(w.rgb(r.color)), "tr": r.trace, "actions": r.actions, "frames": [[t, _jpg(f)] for t, f in r.frames]} for r in w.robots]}

def _run(src, name):
    jl._LIVE.clear()
    before = {f: os.path.getmtime(f) for r, _, fs in os.walk(".") for f in [os.path.join(r, x) for x in fs]}
    ok = True
    try:
        exec(compile(src, name, "exec"), {"__name__": "__main__"})
    except SystemExit:
        pass
    except BaseException:
        ok = False
        e = traceback.format_exc().split("\n")
        cut = next((i for i, l in enumerate(e) if name in l), 1)
        print("\n".join(e[:1] + e[cut:]), file=sys.stderr)
    runs = []
    for b in jl._LIVE:
        if hasattr(b, "robots"):
            if b.robots or b.things:
                runs.append(_big(b))
        elif len(b.trace) >= 3:
            runs.append(_small(b))
    files = []
    for r, _, fs in os.walk("."):
        for x in sorted(fs):
            p = os.path.join(r, x)
            if x.endswith((".png", ".csv", ".txt", ".json", ".npz")) and (p not in before or os.path.getmtime(p) != before[p]):
                files.append([p[2:], base64.b64encode(open(p, "rb").read()).decode()])
    return json.dumps({"ok": ok, "runs": runs[-12:], "files": files[:30]})
`;
  const WORKER = `
importScripts("${PY}pyodide.js");let py;const post=(k,v)=>postMessage([k,v]);
onmessage=async e=>{const[k,v]=e.data;try{if(k=="boot"){py=await loadPyodide({indexURL:"${PY}"});post("status","Loading numpy…");await py.loadPackage(["numpy","pillow","matplotlib"],{messageCallback(){}});for(const n in v.files)py.FS.writeFile(n,v.files[n]);
py.setStdout({batched:m=>post("out",m+"\\n")});py.setStderr({batched:m=>post("err",m+"\\n")});await py.runPythonAsync(v.harness);post("ready")}
else if(k=="run"){post("done",py.globals.get("_run")(v[0],v[1]))}}catch(x){post("fail",String(x))}};`;
  let W = null, ready = false, busy = false, files = null, waiting = null;
  const status = t => { $("status").textContent = t; };
  async function boot() {
    ready = busy = false; $("run").disabled = true; status("Loading Python…");
    try { if (!files) { files = {}; for (const n of ["jetank_lab.py", "jetank_eye.py", "jetank_world.py"]) files[n] = await text("../inclass/" + n); } W = new Worker(URL.createObjectURL(new Blob([WORKER], { type: "text/javascript" }))); W.onmessage = e => hear(...e.data); W.onerror = e => hear("fail", e.message || "The Python worker could not start."); W.postMessage(["boot", { files, harness: HARNESS }]); } catch (e) { hear("fail", String(e)); }
  }
  function hear(k, v) {
    if (k == "status") status(v); else if (k == "out") say(v, /^\[ OK \]/.test(v) ? "ok" : ""); else if (k == "err") say(v, "err"); else if (k == "ready") { ready = window.simReady = true; status("Ready"); $("run").disabled = false; if (waiting) { const w = waiting; waiting = null; w(); } }
    else if (k == "done") finish(JSON.parse(v)); else if (k == "fail") { if (!ready) { status("Python did not load"); say("Python could not be loaded. Check your internet connection, then reload this page.\n" + v + "\n", "err"); } else { say(v + "\n", "err"); finish({ ok: false, runs: [], files: [] }); } }
  }
  function run() { if (!ready || busy) return; busy = true; window.lastRun = null; S.tab("code"); $("out").textContent = ""; $("files").innerHTML = ""; $("run").hidden = true; $("stop").hidden = false; status("Running…"); V.playing = false; run.t = performance.now(); W.postMessage(["run", [ed.getValue(), current]]); }
  $("run").onclick = () => { loop = false; run(); }; $("stop").onclick = () => { W.terminate(); say("Stopped.\n", "dim"); $("run").hidden = false; $("stop").hidden = true; loop = false; boot(); };
  function finish(r) {
    busy = false; $("run").hidden = false; $("stop").hidden = true; status(r.ok ? "Ready" : "Stopped with an error"); runs = r.runs; $("which").innerHTML = runs.map((q, i) => `<option value="${i}">run ${i + 1} (${q.seconds.toFixed(0)} s)</option>`).join(""); $("which").hidden = runs.length < 2; if (runs.length) { $("which").value = runs.length - 1; if (!V.name || V.name == "top" && S.build.open) V.set("orbit"); V.show(runs[runs.length - 1]); }
    for (const [n, d] of r.files) { const png = n.endsWith("png"), u = `data:${png ? "image/png" : "application/octet-stream"};base64,${d}`, f = document.createElement(png && !n.includes("/") ? "figure" : "span"), a = document.createElement("a"); a.href = u; a.download = n.split("/").pop(); a.textContent = "Download " + n; f.appendChild(a); if (f.tagName == "FIGURE") { const i = new Image(); i.src = u; i.alt = n; f.appendChild(i); } $("files").appendChild(f); } ed.refresh(); r.ms = Math.round(performance.now() - run.t); window.lastRun = r;
  }
  $("demo").onclick = async () => { const go = async () => { await load("showcase.py", true); loop = true; [V.map, V.labels, V.paths, V.inset] = [true, true, true, true]; V.speed = 1; $("speed").value = 1; sync(); run(); }; if (busy) return; if (ready) go(); else { waiting = go; status("The demo starts when Python is ready…"); } };

  // ------------------------------------------------------------ help
  const HELP = [["Build a world", [["world = jl.World(size=(240, 180), theme=\"lab\")", "A room in cm. Themes: lab, warehouse, garden, night", 1], ["ada = world.robot(\"Ada\", 40, 90, heading=0)", "Put a robot in it, as many as you like", 1], ["world.cube(x, y)  can  ball  cone", "Things that robots can push. Cube and can: also grab", 1], ["world.box  wall  tree  tunnel  ramp  platform  bridge", "Things that stay where they are", 1], ["world.maze(jl.random_maze(4, 5, seed=1), 10, 10)", "Walls from a drawing with # signs", 1], ["world.zone(x, y, 40, 40, name=\"goal\")", "Paint a target on the floor", 1]]],
  ["Drive", [["ada.forward(0.5)   ada.left(0.4)   ada.stop()", "Set the tracks. They keep turning until you say stop"], ["ada.motors(0.5, 0.3)", "Left and right track, -1 to 1"], ["ada.wait(2)   world.wait(2)", "Let 2 seconds pass (for everybody)"], ["ada.drive(50)   ada.turn(90)", "By time, from the calibration, like the real robot"], ["ada.go_to(200, 120)", "Find a way around obstacles and drive it", 1], ["ada.follow(bob, seconds=10)", "Drive behind another robot", 1]]],
  ["Grab and move", [["ada.pick(cube)", "Drive there, grab it, lift it", 1], ["ada.place(200, 120)   ada.place(goal)   ada.place(cube2)", "At a point, in a zone, or on top of something", 1], ["world.free_spot(near=ada, away_from=[tree], distance=50)", "Compute a place that fits your conditions", 1], ["ada.arm_to(150, 0)   ada.gripper(0)", "By hand: millimeters, 0 is closed and 1 is open"]]],
  ["Camera", [["picture = ada.frame()", "224 x 224 x 3 numbers. frame(448) is sharper (simulator)"], ["ada.look(10)", "Tilt the camera up"], ["ada.look(tilt=0, pan=45)   ada.zoom(2)", "Turn it sideways, look closer", 1], ["ada.depth()   ada.see()", "Distance for every pixel. A perfect detector", 1]]],
  ["Several robots at once", [["world.together(ada.plan.go_to(200, 50), bob.plan.pick(cube))", "Both work at the same time", 1], ["world.together([ada.plan.pick(c), ada.plan.place(goal)], bob.plan.wave())", "A list is done step by step", 1]]],
  ["Show it", [["ada.say(\"Hello\")", "Text above the robot", 1], ["world.narrate(\"Watch this\", wait=True)", "Speaks, with subtitles. show=\"ada.pick\" marks that line of your program", 1], ["world.caption(\"Now the difficult part\")", "Text at the bottom of the view", 1], ["world.camera(\"follow\", ada)", "Direct the camera: orbit, top, follow, robot, studio, split", 1], ["world.save_map(\"map.png\")", "A map with all paths", 1]]]];
  $("p-help").innerHTML = `<p>Every command also works on your laptop. Commands marked <span class="sim">simulator</span> do not exist on the real robot, because it has no map of the room.</p>` + HELP.map(([h, r]) => `<h3>${h}</h3><table>${r.map(([c, t, s]) => `<tr><td><code>${c.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/ {3}/g, "<br>")}</code></td><td>${t}${s ? ' <span class="sim">simulator</span>' : ""}</td></tr>`).join("")}</table>`).join("") + `<h3>Mouse and keys</h3><table><tr><td>Drag, scroll</td><td>Look around, zoom. Works in every camera except Robot</td></tr><tr><td>Shift + drag, or right button</td><td>Move the view sideways</td></tr><tr><td>Arrow keys, + and -, space</td><td>The same without a mouse. Space plays and pauses (click the view first)</td></tr></table>`;

  if (store.get("fast")) V.quality(true); if (kiosk) $("demo").click(); const want = params.get("program"); if (!kiosk) load(want && (ACTS.some(a => a[0] == want) || EX.some(a => a[0] == want)) ? want : "free_drive.py"); boot();
})();
