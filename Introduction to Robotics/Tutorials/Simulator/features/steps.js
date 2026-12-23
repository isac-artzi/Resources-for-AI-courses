/* Feature: step by step. Python writes down which line ran at which moment and which variables changed (class _Steps in core/harness.py).
   This panel walks through that list, forward and backward, and the robots stand where they stood at that line.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("steps", S => {
  "use strict";
  const V = S.view,
    { el, esc } = S.ui;
  const page = S.ui.tab({
    id: "steps",
    label: "Steps",
    order: 40,
    code: true,
    stay: true,
    enter: () => draw(),
    leave: () => S.mark("step-line", []),
  });
  let steps = null, // [[time, line, {variable: text}, number of the world], ...]
    result = null,
    at = 0,
    old = false, // the program was changed after this run
    first = []; // the times, for a quick search

  const info = el("p"),
    slider = el("input", { type: "range", min: 0, value: 0, step: 1, oninput: () => go(+slider.value) }),
    count = el("span", { className: "dim" }),
    vars = el("table", { className: "vars" });
  slider.setAttribute("aria-label", "Step");
  const button = (text, label, fn) => {
    const b = el("button", { textContent: text, title: label, onclick: fn });
    b.setAttribute("aria-label", label);
    return b;
  };
  const bar = el(
    "div",
    { className: "row" },
    button("⏮", "First step", () => go(0)),
    button("◀ Back", "One line back", () => go(at - 1)),
    button("Next ▶", "Next line", () => go(at + 1)),
    button("⏭", "Last step", () => go(steps.length - 1)),
    slider,
    count,
  );
  page.append(info, bar, vars);

  S.on("options", o => {
    if (S.tab.now == "steps") o.steps = true;
  });
  S.on("result", r => {
    if (r.stopped) return;
    result = r;
    steps = r.steps && r.steps.length ? r.steps : null;
    first = steps ? steps.map(s => s[0]) : [];
    old = false;
    at = 0;
    if (S.tab.now != "steps") return;
    S.pause();
    if (r.error && steps) at = steps.length - 1; // show where it stopped
    draw();
  });
  S.on("program", () => {
    steps = result = null;
    draw();
  });
  S.on("edit", () => {
    if (!steps || old) return;
    old = true;
    if (S.tab.now == "steps") draw();
  });

  function go(n) {
    S.pause();
    at = Math.max(0, Math.min(steps.length - 1, n));
    draw();
  }
  function draw(quiet) {
    bar.hidden = vars.hidden = !steps;
    info.hidden = !!steps && !old && !(result && result.stepsFull);
    if (!steps) {
      info.textContent =
        "Press Run while this tab is open. Then walk through your program line by line, forward and backward, and watch the variables and the robot together.";
      S.mark("step-line", []);
      return;
    }
    info.textContent = old
      ? "You changed the program. Press Run to see the new steps."
      : `This program is long. You see its first ${steps.length} steps.`;
    if (S.tab.now != "steps") return;
    const [t, line, , world] = steps[at];
    if (!quiet && S.runs.length) {
      const i = S.runs.findIndex(q => q.world == world);
      if (i >= 0 && S.runs[i] != V.run) {
        S.$("which").value = i;
        V.show(S.runs[i]);
        S.pause();
      }
      V.seek(t);
    }
    slider.max = steps.length - 1;
    slider.value = at;
    slider.setAttribute("aria-valuetext", `Step ${at + 1}, line ${line}`);
    count.textContent = `Step ${at + 1} of ${steps.length} · line ${line} · ${t.toFixed(2)} s`;
    if (!old) S.mark("step-line", [line - 1], true);
    // the variables at this moment: all changes until now
    const now = new Map();
    for (let i = 0; i <= at; i++)
      for (const k in steps[i][2]) {
        now.delete(k);
        now.set(k, [steps[i][2][k], i]);
      }
    vars.innerHTML =
      `<tr><th>Variable</th><th>Value</th></tr>` +
      [...now]
        .reverse()
        .slice(0, 40)
        .map(
          ([k, [v, i]]) => `<tr class="${i == at ? "new" : ""}"><td><code>${esc(k)}</code></td><td>${esc(v)}</td></tr>`,
        )
        .join("");
  }
  // while the replay runs, the marked line follows it
  S.on("tick", () => {
    if (!steps || !V.playing || S.tab.now != "steps" || !V.run) return;
    const world = V.run.world;
    let n = V.find(first, V.t);
    while (n > 0 && steps[n][3] > world) n--;
    if (n != at) {
      at = n;
      draw(true);
    }
  });
});
