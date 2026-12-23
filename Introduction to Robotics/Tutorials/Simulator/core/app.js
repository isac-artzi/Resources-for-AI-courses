/* Robot Simulator: the page. Run and Stop, the output, the replay bar, the camera buttons. Everything else is a feature.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim,
    V = S.view,
    P = S.programs,
    $ = S.$,
    ui = S.ui;

  // ------------------------------------------------------------ output
  S.say = (text, css) => {
    $("out").append(ui.el("span", { textContent: text, className: css || "" }));
    $("out").scrollTop = 1e9;
  };
  S.on("print", ({ text, kind }) => S.say(text, kind == "err" ? "err" : /^\[ OK \]/.test(text) ? "ok" : ""));
  const status = t => ($("status").textContent = t);
  S.on("python", t => {
    status(t);
    $("run").disabled = !S.python.ready;
  });

  // ------------------------------------------------------------ run a program
  S.runs = [];
  S.run = async () => {
    if (!S.python.ready || S.python.busy) return;
    window.lastRun = null;
    const now = S.tab.get(S.tab.now);
    if (!now.stay) S.tab("code");
    $("out").textContent = "";
    $("files").innerHTML = "";
    $("run").hidden = true;
    $("stop").hidden = false;
    status("Running…");
    V.playing = false;
    const options = { source: S.editor.getValue(), name: P.now },
      t0 = performance.now();
    S.emit("options", options); // features add their wishes: steps, calibration, forbid
    S.emit("run", options);
    let r;
    try {
      r = await S.python.call("run", options);
    } catch (e) {
      if (e.message != "stopped") S.say(e.message + "\n", "err");
      r = { ok: false, stopped: e.message == "stopped", error: null, runs: [], files: [], challenge: null };
    }
    $("run").hidden = false;
    $("stop").hidden = true;
    if (r.stopped) S.say("Stopped.\n", "dim");
    else status(r.ok ? "Ready" : "Stopped with an error");
    Object.assign(r, { name: P.now, title: P.title(), source: options.source, ms: Math.round(performance.now() - t0) });
    show(r);
    S.emit("result", r);
    window.lastRun = r;
  };
  $("run").onclick = S.run;
  $("stop").onclick = () => S.python.stop();

  function show(r) {
    if (r.runs.length || !r.stopped) S.runs = r.runs;
    $("which").innerHTML = S.runs
      .map((q, i) => `<option value="${i}">${ui.esc(q.label || "run " + (i + 1))} (${q.seconds.toFixed(0)} s)</option>`)
      .join("");
    $("which").hidden = S.runs.length < 2;
    if (r.runs.length) {
      const n = r.challenge ? 0 : r.runs.length - 1; // a challenge starts with room 1
      $("which").value = n;
      V.show(r.runs[n]);
    }
    for (const [name, data] of r.files) {
      const png = name.endsWith("png"),
        href = `data:${png ? "image/png" : "application/octet-stream"};base64,${data}`,
        a = ui.el("a", { href, download: name.split("/").pop(), textContent: "Download " + name });
      $("files").append(
        png && !name.includes("/")
          ? ui.el("figure", {}, a, ui.el("img", { src: href, alt: name }))
          : ui.el("span", {}, a),
      );
    }
    S.editor.refresh();
  }

  // ------------------------------------------------------------ the tab with the program
  ui.tab({ id: "code", label: "Program", order: 10 });
  ui.menu({
    label: "Start over with this program",
    order: 10,
    run: () => {
      const d = ui.dialog(
        "Start over?",
        ui.el("p", {
          textContent: "Your changes to “" + P.title() + "” will be deleted, and you get the original program again.",
        }),
      );
      d.body.append(
        ui.el("button", {
          className: "go",
          textContent: "Yes, delete my changes",
          onclick: () => {
            d.close();
            P.load(P.now, { fresh: true });
          },
        }),
      );
    },
  });
  ui.menu({
    label: "Download the program (.py)",
    order: 20,
    run: () => S.download(P.now, S.editor.getValue(), "text/x-python"),
  });

  // ------------------------------------------------------------ camera buttons
  $("views").onclick = e => e.target.dataset.v && V.set(e.target.dataset.v, true);
  $("toggles").onclick = e => {
    const t = e.target.dataset.t;
    if (!t) return;
    V[t] = !V[t];
    S.store.set("show", JSON.stringify([V.map, V.labels, V.paths, V.inset]));
    sync();
    V.poke();
  };
  const old = S.store.json("show", null);
  if (old) [V.map, V.labels, V.paths, V.inset] = old;
  $("home").onclick = () => {
    V.home();
    if (V.name != "orbit") V.set("orbit", true);
  };
  $("fast").onclick = () => {
    V.quality(!V.fast);
    S.store.set("fast", V.fast ? "1" : null);
    sync();
  };
  $("full").onclick = () =>
    document.fullscreenElement
      ? document.exitFullscreen()
      : $("view").requestFullscreen && $("view").requestFullscreen();
  $("cam").onclick = () => {
    V.program = !V.program;
    const r = V.run && V.run.robots[V.robot];
    if (V.program && !(r && r.frames.length)) {
      V.program = false;
      ui.hint("This robot took no pictures with frame()", 2.6);
    }
    V.poke();
  };
  const st = V.cams.studio;
  $("corner").onclick = e => {
    const i = [...$("corner").children].indexOf(e.target);
    if (i < 0) return;
    st.corner = i;
    V.director = false;
    V.poke(900);
    sync();
  };
  for (const k of ["pan", "tilt", "zoom"])
    $(k).oninput = () => {
      st[k] = k == "pan" ? -$(k).value : +$(k).value;
      if (k != "zoom") st.track = false;
      V.director = false;
      V.poke(700);
      sync();
    };
  $("track").onchange = () => {
    st.track = $("track").checked;
    V.director = false;
    V.poke(900);
  };
  const press = (row, on) => {
    for (const b of row.children) {
      b.classList.toggle("on", on(b));
      b.setAttribute("aria-pressed", on(b));
    }
  };
  const sync = (S.sync = () => {
    press($("views"), b => b.dataset.v == V.name);
    press($("toggles"), b => !!V[b.dataset.t]);
    $("fast").classList.toggle("on", V.fast);
    $("studio").hidden = V.name != "studio" || (V.director && V.run && V.run.cams.length > 0);
    press($("corner"), b => [...$("corner").children].indexOf(b) == st.corner);
    $("pan").value = -st.pan;
    $("tilt").value = st.tilt;
    $("zoom").value = st.zoom;
    $("track").checked = st.track;
  });
  S.on("view", sync);
  sync();

  // ------------------------------------------------------------ the replay bar
  const label = () => {
    $("pp").textContent = V.playing ? "Pause" : V.run && V.t >= V.end - 0.01 ? "Play again" : "Play";
  };
  S.on("play", label);
  S.on("show", label);
  $("pp").onclick = () => V.play(!V.playing);
  S.pause = () => V.playing && V.play(false);
  $("seek").oninput = () => {
    if (!V.run) return;
    S.pause();
    V.seek($("seek").value * V.end);
  };
  $("speed").onchange = () => {
    V.speed = +$("speed").value;
    S.voice.speed();
  };
  $("which").onchange = () => V.show(S.runs[+$("which").value]);
  S.on("tick", () => {
    if ((V.run && document.activeElement != $("seek")) || V.playing) $("seek").value = V.end ? V.t / V.end : 0;
    const c = V.t.toFixed(1) + " s";
    if ($("clock").textContent != c) {
      $("clock").textContent = c;
      $("seek").setAttribute("aria-valuetext", c);
    }
  });

  // ------------------------------------------------------------ start
  S.start = async () => {
    S.startFeatures();
    S.tab("code");
    if (S.store.get("fast")) V.quality(true);
    sync();
    S.python.boot();
    const first = S.params.get("program");
    if (!(await S.emit("open"))) await P.load(P.all[first] ? first : "free_drive.py");
    window.simPage = true;
  };
})();
