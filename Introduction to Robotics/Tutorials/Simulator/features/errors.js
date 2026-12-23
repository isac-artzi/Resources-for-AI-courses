/* Feature: errors in plain words. The texts are in data/errors.js.   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("errors", S => {
  "use strict";
  const { el, esc } = S.ui;
  const box = el("div", { className: "problem", hidden: true });
  box.setAttribute("role", "alert");
  S.$("edit").after(box);

  /* how many letters must change to get from a to b */
  function distance(a, b) {
    let row = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      const next = [i];
      for (let j = 1; j <= b.length; j++)
        next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] != b[j - 1]));
      row = next;
    }
    return row[b.length];
  }
  const COMMON = [
    "print",
    "range",
    "len",
    "min",
    "max",
    "abs",
    "round",
    "sum",
    "sorted",
    "True",
    "False",
    "None",
    "while",
    "for",
    "if",
    "int",
    "float",
    "str",
    "list",
    "dict",
    "math",
    "jl",
  ];
  function nearest(word, names) {
    let best = null,
      least = Math.max(1, Math.floor(word.length / 3)) + 0.5;
    for (const n of names) {
      const d = distance(word.toLowerCase(), n.toLowerCase());
      if (n != word && d < least) [best, least] = [n, d];
    }
    return best;
  }
  /* error: {type, message, line, names, attributes}. Returns {what, hint} */
  S.explain = error => {
    const message = error.message || error.type;
    for (const [type, pattern, what, hint] of window.SIM_ERRORS) {
      if (type && type != error.type) continue;
      const m = message.match(pattern) || (type && String(pattern) == "/./" && [message]);
      if (!m && type) continue;
      const word = (m && m[m.length - 1]) || "",
        near = /^\w+$/.test(word)
          ? nearest(word, error.type == "NameError" ? error.names.concat(COMMON) : error.attributes)
          : null;
      const fill = t =>
        t
          .replace(/\{near\?(.*?\{near\}.*?)\}/, near ? "$1" : "")
          .replace("{near}", near)
          .replace("{message}", () => message)
          .replace(/\$(\d)/g, (_, i) => (m && m[i]) || "");
      return { what: fill(what), hint: fill(hint) };
    }
  };

  function hide() {
    box.hidden = true;
    S.mark("error-line", []);
  }
  S.on("run", hide);
  S.on("program", hide);
  S.on("edit", () => S.mark("error-line", []));
  S.on("result", r => {
    const e = r.error;
    if (!e) return;
    const { what, hint } = S.explain(e),
      where = (e.line ? "Line " + e.line : "Error") + (e.room ? ", in room " + e.room : "");
    S.say(`${where}: ${what}\n`, "err");
    box.replaceChildren(
      el(
        "div",
        { className: "row" },
        el("b", { textContent: where }),
        e.line ? el("button", { textContent: "Show me", onclick: () => jump(e.line) }) : null,
      ),
      el("p", { innerHTML: esc(what) }),
      el("p", { className: "todo", textContent: hint }),
      el("details", {}, el("summary", { textContent: "What Python says" }), el("pre", { textContent: e.raw.trim() })),
    );
    box.hidden = false;
    if (S.$("p-code").hidden) S.tab("code");
    S.editor.refresh();
    if (e.line) S.mark("error-line", [e.line - 1], true);
  });
  function jump(line) {
    S.editor.setCursor(line - 1, 0);
    S.editor.focus();
    S.mark("error-line", [line - 1], true);
  }
});
