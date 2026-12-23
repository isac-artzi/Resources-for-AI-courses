/* Feature: for classes. A link from Instructor.html can lock commands (?lock=go_to,path) and show a task (?task=...).
   Students export their results as a file, and Instructor.html collects these files.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("assignment", S => {
  "use strict";
  const { el, dialog } = S.ui,
    lock = (S.params.get("lock") || "").split(",").filter(n => /^[a-z]\w*$/.test(n)),
    task = (S.params.get("task") || "").slice(0, 600);
  let last = null;
  if (lock.length || task) {
    const box = el("div", { className: "note" });
    if (task) box.append(el("div", { textContent: task }));
    if (lock.length)
      box.append(
        el("div", {}, "Locked in this exercise: ", el("b", { textContent: lock.map(n => n + "()").join(", ") })),
      );
    S.$("edit").before(box);
  }
  S.on("options", o => {
    if (lock.length) o.forbid = lock;
  });
  S.on("result", r => {
    if (!r.stopped) last = r;
  });
  S.ui.menu({
    label: "Export my results",
    order: 50,
    run: () => {
      const stars = S.store.json("stars", {}),
        solved = Object.keys(stars).length,
        name = el("input", { type: "text", maxLength: 60, autocomplete: "off" });
      const d = dialog(
        "Export my results",
        el("p", {
          textContent: `The file contains ${last ? "your last run (“" + last.title + "”) and its program" : "no run yet"}, and ${solved} solved ${solved == 1 ? "challenge" : "challenges"} with the programs. It is saved on your computer and sent nowhere. Hand it in the way your instructor asked for.`,
        }),
        el("label", { className: "field" }, "Your name", name),
        el("button", {
          className: "go",
          textContent: "Save the file",
          onclick: () => {
            const who = name.value.trim();
            if (!who) return name.focus();
            const m = last && last.runs.length ? S.measure(last.runs[last.challenge ? 0 : last.runs.length - 1]) : null;
            S.download(
              "results_" + who.replace(/[^\p{L}\d]+/gu, "_") + ".json",
              JSON.stringify(
                {
                  format: "sensym-robot-results",
                  version: 1,
                  name: who,
                  made: new Date().toISOString(),
                  lock,
                  last: last && {
                    program: last.name,
                    title: last.title,
                    ok: last.ok,
                    measures: m,
                    challenge: last.challenge,
                    source: last.source,
                  },
                  challenges: stars,
                },
                null,
                1,
              ),
              "application/json",
            );
            d.close();
          },
        }),
      );
      name.focus();
    },
  });
  S.ui.menu({ label: "For instructors", order: 60, run: () => window.open("Instructor.html", "_blank", "noopener") });
});
