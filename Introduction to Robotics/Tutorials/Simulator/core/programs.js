/* Robot Simulator: the editor and the programs in the menu.
   Sim.programs.add({name, title, group, text}) adds one. text: a string, or a function that returns it (or a promise).
   keep: false starts it without the changes of the last visit.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim,
    $ = S.$,
    P = (S.programs = { all: {}, groups: [], now: null, original: "" });
  const editor = (S.editor = window.CodeMirror($("edit"), {
    lineNumbers: true,
    mode: "python",
    indentUnit: 4,
    value: "",
    extraKeys: {
      "Ctrl-Enter": () => S.run(),
      "Cmd-Enter": () => S.run(),
      Esc: () => $("run").focus(), // a way out of the editor for keyboard users
      Tab: c => (c.somethingSelected() ? c.indentSelection("add") : c.replaceSelection("    ")),
    },
  }));
  editor.getInputField().setAttribute("aria-label", "Your Python program. Press Escape to leave the editor.");

  P.add = p => {
    P.all[p.name] = p;
    if (!P.groups.includes(p.group)) P.groups.push(p.group);
    clearTimeout(P.timer);
    P.timer = setTimeout(draw, 0);
  };
  function draw() {
    const esc = S.ui.esc;
    $("prog").innerHTML = P.groups
      .map(g => {
        const row = Object.values(P.all)
          .filter(p => p.group == g)
          .map(p => `<option value="${esc(p.name)}">${esc(p.title)}</option>`)
          .join("");
        return g ? `<optgroup label="${esc(g)}">${row}</optgroup>` : row;
      })
      .join("");
    if (P.now) $("prog").value = P.now;
  }

  let loading = false;
  /* fresh: the original, without the changes of the student. show: show its room at once. */
  P.load = async (name, { fresh = false, show = true } = {}) => {
    const p = P.all[name];
    if (!p) return false;
    let text;
    try {
      text = typeof p.text == "function" ? await p.text() : p.text;
    } catch (e) {
      S.emit("print", {
        text: "Could not load " + name + ". Check your connection and choose it again.\n",
        kind: "err",
      });
      return false;
    }
    P.now = name;
    P.original = text;
    const mine = p.keep === false ? null : S.store.get(name);
    loading = true;
    editor.setValue((!fresh && mine) || text);
    loading = false;
    if (fresh) S.store.set(name, null);
    draw();
    S.emit("program", { name, program: p, show });
    return true;
  };
  P.title = () => (P.all[P.now] ? P.all[P.now].title : P.now);
  /* Make "My own program" the current one, without changing the text in the editor. */
  P.own = () => {
    P.now = "mine.py";
    P.original = window.SIM_PROGRAMS.mine;
    draw();
  };
  P.hasOwn = () => S.store.get("mine.py");
  $("prog").onchange = () => P.load($("prog").value);
  editor.on("change", () => {
    if (!loading && editor.getValue() != P.original) S.store.set(P.now, editor.getValue());
    S.emit("edit");
  });

  // marked lines: Sim.mark("name-of-a-css-class", [lines]) replaces the lines that had this class before
  const marks = {};
  S.mark = (css, lines, scroll) => {
    for (const h of marks[css] || []) editor.removeLineClass(h, "background", css);
    lines = lines.filter(l => l >= 0 && l < editor.lineCount());
    marks[css] = lines.map(l => editor.addLineClass(l, "background", css));
    if (!scroll || !lines.length || $("p-code").hidden) return;
    const y = editor.heightAtLine(lines[0], "local"),
      box = editor.getScrollInfo();
    if (y < box.top + 20 || y + 22 * lines.length > box.top + box.clientHeight - 20)
      editor.scrollTo(null, Math.max(0, y - 70));
  };

  for (const g of window.SIM_PROGRAMS.groups)
    for (const [name, title, options] of g.programs)
      P.add({
        name,
        title,
        group: g.title,
        ...options,
        text: name == "mine.py" ? window.SIM_PROGRAMS.mine : () => S.file(g.folder + name),
      });
})();
