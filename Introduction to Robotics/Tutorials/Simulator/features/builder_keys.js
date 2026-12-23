/* Feature: the scene builder without a mouse, and for screen readers. Adds a list of all things to the panel of features/builder.js.
   Arrow keys move the chosen thing 5 cm (with Shift 1 cm), R turns it, Delete removes it.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("builder_keys", S => {
  "use strict";
  const B = S.build,
    ui = S.ui;
  const place = o => (o.k == "wall" ? `from ${o.x}, ${o.y} to ${o.x2}, ${o.y2}` : `at ${o.x}, ${o.y}`),
    tell = o => B.label(o) + " " + place(o) + (o.heading ? ", heading " + o.heading + " degrees" : "");

  S.on("builder", page => {
    if (B.tool()) {
      const kind = B.tool();
      page.querySelector(".tools").after(
        ui.el(
          "div",
          { className: "row" },
          ui.el("button", {
            textContent: "Place the " + B.kinds[kind].label.toLowerCase() + " in the middle of the room",
            onclick: () => {
              const [w, d] = B.size(),
                o = B.make(kind, Math.round(w / 10) * 5, Math.round(d / 10) * 5);
              if (kind == "wall") Object.assign(o, { x: o.x - 30, x2: o.x + 30, y2: o.y });
              B.change(items => (items.push(o), o));
              focus(o);
            },
          }),
        ),
      );
    }
    const items = B.items();
    if (!items.length) return;
    const list = ui.el("div", { className: "things", onkeydown: keys });
    list.setAttribute("role", "group");
    list.setAttribute("aria-label", "Things in this scene. Arrow keys move, R turns, Delete removes.");
    items.forEach((o, i) => {
      const b = ui.el("button", { textContent: tell(o), onclick: () => B.select(o) });
      b.dataset.item = i;
      b.classList.toggle("on", o == B.selected());
      b.setAttribute("aria-pressed", o == B.selected());
      list.append(b);
    });
    page.append(
      ui.el("h3", { textContent: "Things in this scene" }),
      ui.el("p", {
        textContent: "Choose one, then use the arrow keys (5 cm, with Shift 1 cm). R turns it, Delete removes it.",
      }),
      list,
    );
  });
  const focus = o => {
    const b = document.querySelector(`#p-build [data-item="${B.items().indexOf(o)}"]`);
    if (b) b.focus();
    ui.announce(tell(o));
  };
  function keys(e) {
    const i = e.target.dataset.item,
      o = i !== undefined && B.items()[i],
      move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!o) return;
    if (move) {
      e.preventDefault();
      const step = e.shiftKey ? 1 : 5,
        [w, d] = B.size(),
        limit = (v, most) => Math.max(0, Math.min(most, v));
      B.change(() => {
        const x = limit(o.x + move[0] * step, w) - o.x,
          y = limit(o.y + move[1] * step, d) - o.y;
        o.x += x;
        o.y += y;
        if (o.x2 !== undefined) {
          o.x2 += x;
          o.y2 += y;
        }
        return o;
      });
      focus(o);
    } else if (e.key.toLowerCase() == "r" && o.heading !== undefined && !e.ctrlKey && !e.metaKey) {
      B.change(() => {
        o.heading = ((o.heading + 15 + 180) % 360) - 180;
        return o;
      });
      focus(o);
    } else if (e.key == "Delete" || e.key == "Backspace") {
      e.preventDefault();
      const name = B.label(o);
      B.change(items => (items.splice(items.indexOf(o), 1), null));
      const rest = B.items();
      if (rest.length) focus(rest[Math.min(i, rest.length - 1)]);
      ui.announce(name + " deleted");
    }
  }
});
