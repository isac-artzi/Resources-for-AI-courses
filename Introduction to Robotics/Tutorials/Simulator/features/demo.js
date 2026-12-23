/* Feature: the button Demo, and ?demo=1 for an unattended screen. Runs examples/showcase.py again and again.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("demo", S => {
  "use strict";
  const V = S.view,
    $ = S.$;
  let loop = false,
    wanted = false,
    mine = false;
  async function go() {
    wanted = false;
    await S.programs.load("showcase.py", { fresh: true });
    [V.map, V.labels, V.paths, V.inset] = [true, true, true, true];
    V.speed = +($("speed").value = 1);
    S.sync();
    S.tab("code");
    loop = mine = true;
    S.run();
  }
  $("demo").onclick = () => {
    if (S.python.busy) return;
    if (S.python.ready) return go();
    wanted = true;
    $("status").textContent = "The demo starts when Python is ready…";
  };
  S.on("ready", () => {
    if (wanted) go();
  });
  S.on("run", () => {
    if (!mine) loop = false; // the student started something else
    mine = false;
  });
  S.on("result", r => {
    if (r.stopped) loop = false;
  });
  S.on("end", () => {
    if (loop) setTimeout(() => loop && !V.playing && V.play(true), 2500);
  });
  if (S.params.get("demo") == "1") {
    S.on("open", () => S.programs.load("showcase.py", { fresh: true }));
    wanted = true;
  }
});
