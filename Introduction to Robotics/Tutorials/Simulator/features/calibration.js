/* Feature: the simulated robot drives like the real one. Reads the file calibration_<name>.json that a real robot
   writes in week 3, and sends it to Python with every run (jl.behave_like in jetank_lab.py).
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("calibration", S => {
  "use strict";
  const { el, dialog, esc } = S.ui;
  const get = () => S.store.json("calibration", null);
  S.on("options", o => {
    const c = get();
    if (!c) return;
    o.calibration = c.numbers;
    S.say(`The robots drive like ${c.name}.\n`, "dim");
  });
  S.ui.menu({
    label: "Drive like my real robot",
    order: 40,
    run: () => {
      const c = get(),
        note = el("p"),
        file = el("input", { type: "file", accept: ".json", onchange: () => read(file.files[0]) });
      note.setAttribute("role", "status");
      file.setAttribute("aria-label", "Calibration file");
      const d = dialog(
        "Drive like my real robot",
        el("p", {
          textContent:
            "Your robot measured its own speed in week 3 and saved it in a file such as calibration_ada.json. Open this file here, and the simulated robots get the same speed and the same pull to one side. The camera, the arm and the rooms stay as they are.",
        }),
        c
          ? el("p", {
              innerHTML: `Now in use: <b>${esc(c.name)}</b>, ${(+c.numbers.cm_per_s || 0).toFixed(1)} cm/s and ${(+c.numbers.deg_per_s || 0).toFixed(0)} degrees per second.`,
            })
          : el("p", { textContent: "Now in use: the standard robot." }),
        file,
        note,
        c
          ? el("button", {
              textContent: "Use the standard robot again",
              onclick: () => {
                S.store.set("calibration", null);
                d.close();
                S.ui.hint("Standard robot", 3);
              },
            })
          : null,
      );
      async function read(f) {
        if (!f) return;
        try {
          const numbers = JSON.parse(await f.text());
          if (!numbers || typeof numbers != "object" || !("cm_per_s" in numbers))
            throw new Error("This file is not a calibration.");
          const r = await S.python.call("calibration", numbers);
          if (r.error) throw new Error(r.error);
          S.store.set(
            "calibration",
            JSON.stringify({ name: f.name.replace(/^calibration_?|\.json$/g, "") || "my robot", numbers }),
          );
          d.close();
          S.ui.hint("The robots drive like yours now. Run a program.", 5);
        } catch (e) {
          note.textContent =
            e instanceof SyntaxError
              ? "This file is not a calibration."
              : e.message == "Python is busy"
                ? "Wait until Python is ready, then choose the file again."
                : e.message;
        }
      }
    },
  });
});
