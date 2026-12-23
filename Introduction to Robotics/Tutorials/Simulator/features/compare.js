/* Feature: compare two runs. The first one is shown as usual, the second one with transparent robots in the same room.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("compare", S => {
  "use strict";
  const V = S.view,
    { el } = S.ui,
    MOST = 8;
  const page = S.ui.tab({ id: "compare", label: "Compare", order: 60, stay: true, enter: () => draw() });
  let list = [], // {number, title, run, measures}
    a = null,
    b = null,
    count = 0;
  S.on("result", r => {
    if (!r.runs.length) return;
    const run = r.runs[r.challenge ? 0 : r.runs.length - 1];
    list.push({ number: ++count, title: r.title, run, sum: S.measure(run) });
    if (list.length > MOST)
      list.splice(
        list.findIndex(q => q != a && q != b),
        1,
      );
    if (S.tab.now == "compare") {
      a = b;
      b = list[list.length - 1];
      if (!a) [a, b] = [b, null];
      show();
      draw();
    }
  });
  const same = () => a && b && String(a.run.size) == String(b.run.size) && a.run.things.length == b.run.things.length;
  function show() {
    if (!a) return;
    V.show(a.run);
    if (b && b != a && same()) V.ghosts(b.run);
  }
  function draw() {
    if (!list.length) {
      page.replaceChildren(
        el("p", {
          textContent:
            "Run a program, change something, and run it again. Then choose two runs here, and both drive through the room at the same time. A good start: the two maze programs in the menu. One computes the way with a map, the other one follows the wall.",
        }),
      );
      return;
    }
    const pick = (which, q) => {
      const i = el("input", {
        type: "radio",
        name: "run-" + which,
        checked: (which == "A" ? a : b) == q,
        onchange: () => {
          if (which == "A") a = q;
          else b = q;
          show();
          draw();
          page.querySelector(`[name=run-${which}]:checked`).focus();
        },
      });
      i.setAttribute("aria-label", `Run ${q.number} as ${which}`);
      return i;
    };
    const cell = (...c) => el("td", {}, ...c);
    page.replaceChildren(
      el("p", { textContent: "A is solid, B is transparent. Things that B moves are not shown." }),
      el(
        "table",
        { className: "runs" },
        el(
          "tr",
          {},
          ...["A", "B", "Run", "Time", "Distance", "Bumps", "Energy"].map(t => el("th", { textContent: t })),
        ),
        ...list.map(q =>
          el(
            "tr",
            {},
            cell(pick("A", q)),
            cell(pick("B", q)),
            cell(`${q.number}. ${q.title}`),
            cell(q.sum.time.toFixed(1) + " s"),
            cell(q.sum.distance.toFixed(0) + " cm"),
            cell(String(q.sum.bumps)),
            cell(q.sum.energy.toFixed(0) + " J"),
          ),
        ),
      ),
    );
    if (a && b && a != b) {
      const d = (k, unit, less, more) => {
        const x = b.sum[k] - a.sum[k];
        return Math.abs(x) < 0.05 ? null : `${Math.abs(x).toFixed(k == "time" ? 1 : 0)} ${unit} ${x < 0 ? less : more}`;
      };
      const words = [
        d("time", "s", "faster", "slower"),
        d("distance", "cm", "shorter", "longer"),
        d("bumps", "bumps", "fewer", "more"),
        d("energy", "J", "less energy", "more energy"),
      ].filter(Boolean);
      page.append(
        el("p", {
          className: "goal",
          textContent: words.length
            ? "Compared with A, B is: " + words.join(", ") + "."
            : "Both runs have the same numbers.",
        }),
        el("p", {
          textContent: same() ? "" : "These two runs are from different rooms, so only the numbers are compared.",
        }),
      );
    }
    page.append(
      el(
        "div",
        { className: "row" },
        el("button", { textContent: "Play both again", disabled: !a, onclick: show }),
        el("button", {
          textContent: "Clear the list",
          onclick: () => {
            list = [];
            a = b = null;
            draw();
          },
        }),
      ),
    );
  }
});
