/* The page for instructors: links for assignments, and a table of the results that students export.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim,
    $ = id => document.getElementById(id);
  // commands that make an exercise too easy, with a word about what they do
  const COMMANDS = {
    go_to: "drives there, around obstacles",
    path: "computes the way",
    pick: "drives there and grabs",
    place: "drives there and puts down",
    follow: "follows another robot",
    see: "names things in the picture",
    depth: "measures distances",
    distance_to: "distance to a thing",
    free_spot: "finds an empty place",
    turn: "turns by an angle",
    drive: "drives a distance",
    back_off: "drives back a little",
  };
  const option = (value, text) => Object.assign(document.createElement("option"), { value, textContent: text });
  const group = (label, rows) => {
    const g = Object.assign(document.createElement("optgroup"), { label });
    g.append(...rows.map(r => option(...r)));
    $("program").append(g);
  };
  group(
    "Challenges",
    window.SIM_CHALLENGES.map(c => ["challenge_" + c.id + ".py", c.title]),
  );
  for (const g of window.SIM_PROGRAMS.groups) if (g.title) group(g.title, g.programs);
  for (const name in COMMANDS) {
    const l = document.createElement("label"),
      i = Object.assign(document.createElement("input"), { type: "checkbox", value: name });
    l.append(
      i,
      " " + name + "() ",
      Object.assign(document.createElement("span"), { className: "dim", textContent: COMMANDS[name] }),
    );
    $("locks").append(l);
  }
  async function make() {
    const lock = [...$("locks").querySelectorAll("input:checked")].map(i => i.value);
    $("link").value = $("try").href = await S.link({ program: $("program").value, lock, task: $("task").value.trim() });
    $("copied").textContent = "";
  }
  for (const id of ["program", "task", "locks"]) $(id).addEventListener("input", make);
  make();
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText($("link").value);
      $("copied").textContent = "Copied";
    } catch (e) {
      $("link").select();
      $("copied").textContent = "Press Ctrl+C or Cmd+C to copy.";
    }
  };

  // ------------------------------------------------------------ results
  let people = [];
  const stars = n => "★★★".slice(0, n) + "☆☆☆".slice(n),
    count = v => Math.max(0, Math.min(3, Math.round(+v) || 0));
  $("files").onchange = async () => {
    const bad = [];
    for (const f of $("files").files)
      try {
        const r = JSON.parse(await f.text());
        if (r.format != "sensym-robot-results" || typeof r.name != "string") throw new Error();
        r.challenges = r.challenges || {};
        const old = people.findIndex(p => p.name == r.name);
        if (old < 0) people.push(r);
        else if (String(people[old].made) <= String(r.made)) people[old] = r; // the newer file of the same student
      } catch (e) {
        bad.push(f.name);
      }
    people.sort((a, b) => a.name.localeCompare(b.name));
    $("message").textContent =
      people.length +
      (people.length == 1 ? " student" : " students") +
      (bad.length ? ". Not a result file: " + bad.join(", ") : "");
    $("files").value = "";
    draw();
  };
  const td = (...c) => {
    const e = document.createElement("td");
    e.append(...c);
    return e;
  };
  function open(text, source, title) {
    const a = Object.assign(document.createElement("a"), { textContent: text, target: "_blank", rel: "noopener" });
    if (typeof source != "string") return text;
    S.link({ source, title }).then(u => (a.href = u));
    a.title = "Open this program in the simulator";
    return a;
  }
  const sum = p => window.SIM_CHALLENGES.reduce((a, c) => a + count((p.challenges[c.id] || {}).stars), 0);
  function draw() {
    if (!people.length) return $("results").replaceChildren();
    const table = document.createElement("table"),
      head = document.createElement("tr");
    for (const t of [
      "Name",
      "Stars",
      ...window.SIM_CHALLENGES.map(c => c.title),
      "Last program",
      "Time",
      "Distance",
      "Bumps",
      "Handed in",
    ])
      head.append(Object.assign(document.createElement("th"), { textContent: t }));
    table.append(head);
    for (const p of people) {
      const tr = document.createElement("tr"),
        l = p.last || {},
        m = l.measures || {};
      tr.append(td(p.name), td(sum(p) + " of " + window.SIM_CHALLENGES.length * 3));
      for (const c of window.SIM_CHALLENGES) {
        const q = p.challenges[c.id];
        tr.append(td(q ? open(stars(count(q.stars)), q.source, p.name + ", " + c.title) : ""));
      }
      const n = (v, u) => (isFinite(v) && v !== null ? (+v).toFixed(u == " s" ? 1 : 0) + u : "");
      tr.append(
        td(l.source ? open("Open " + (l.title || l.program), l.source, p.name) : ""),
        td(n(m.time, " s")),
        td(n(m.distance, " cm")),
        td(n(m.bumps, "")),
        td(String(p.made || "").slice(0, 10)),
      );
      table.append(tr);
    }
    const b = Object.assign(document.createElement("button"), {
      textContent: "Download the table (CSV)",
      onclick: csv,
    });
    $("results").replaceChildren(table, document.createElement("br"), b);
  }
  function csv() {
    // a leading = + - @ would be a formula in a spreadsheet program
    const cell = v =>
      '"' +
      String(v === undefined || v === null ? "" : v)
        .replace(/^[=+\-@\t]/, "'$&")
        .replace(/"/g, '""') +
      '"';
    const rows = [
      [
        "name",
        "stars",
        ...window.SIM_CHALLENGES.map(c => c.id),
        "last_program",
        "time_s",
        "distance_cm",
        "bumps",
        "energy_j",
        "handed_in",
      ],
    ];
    for (const p of people) {
      const l = p.last || {},
        m = l.measures || {};
      rows.push([
        p.name,
        sum(p),
        ...window.SIM_CHALLENGES.map(c => count((p.challenges[c.id] || {}).stars)),
        l.title,
        m.time,
        m.distance,
        m.bumps,
        m.energy,
        p.made,
      ]);
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([rows.map(r => r.map(cell).join(",")).join("\n") + "\n"], { type: "text/csv" }),
    );
    a.download = "robot_results.csv";
    a.click();
  }
})();
