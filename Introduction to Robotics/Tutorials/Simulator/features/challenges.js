/* Feature: challenges with stars. The challenges themselves live in ../inclass/jetank_challenges.py;
   tools/build.py copies their texts into data/challenges.js. The scoring happens in Python.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("challenges", S => {
  "use strict";
  const { el, esc } = S.ui,
    P = S.programs,
    all = window.SIM_CHALLENGES,
    file = c => "challenge_" + c.id + ".py",
    byFile = name => all.find(c => file(c) == name);
  const tab = { id: "challenges", label: "Challenges", order: 30, stay: true, enter: () => draw() },
    page = S.ui.tab(tab);
  let now = null, // the open challenge
    last = null, // its last result
    hints = 0;
  for (const c of all) P.add({ name: file(c), title: "Challenge: " + c.title, group: "Challenges", text: c.start });

  const best = () => S.store.json("stars", {}),
    stars = n => "★★★".slice(0, n) + "☆☆☆".slice(n),
    starsEl = n => {
      const e = el("span", { className: "stars", textContent: stars(n) });
      e.setAttribute("role", "img");
      e.setAttribute("aria-label", n + " of 3 stars");
      return e;
    };

  function draw() {
    tab.code = !!now;
    page.classList.toggle("open", !!now);
    page.replaceChildren(...(now ? detail(now) : list()));
  }
  function list() {
    const got = best(),
      sum = all.reduce((a, c) => a + ((got[c.id] || {}).stars || 0), 0);
    return [
      el(
        "p",
        {},
        `One star: solved in room 1. Two stars: solved in all three rooms, where the numbers are different. Three stars: also fast, careful or economical. You have ${sum} of ${all.length * 3}.`,
      ),
      el(
        "div",
        { className: "cards" },
        ...all.map(c => {
          const b = el(
            "button",
            { onclick: () => open(c) },
            el("b", { textContent: c.title }),
            starsEl((got[c.id] || {}).stars || 0),
            el("span", { className: "dim", textContent: c.topic + " · " + ["easy", "medium", "hard"][c.level - 1] }),
          );
          return b;
        }),
      ),
    ];
  }
  function detail(c) {
    const got = (best()[c.id] || {}).stars || 0,
      out = [
        el(
          "div",
          { className: "row head" },
          el("button", { textContent: "‹ All challenges", onclick: close }),
          el("b", { textContent: c.title }),
          starsEl(got),
        ),
        el("p", { className: "goal", textContent: c.goal }),
      ];
    if (last) out.push(table(last));
    out.push(el("p", { innerHTML: `<b>Third star:</b> ${esc(c.third)}.` }));
    if (c.forbidden.length)
      out.push(el("p", { innerHTML: "<b>Locked:</b> " + c.forbidden.map(f => `<code>${f}()</code>`).join(", ") }));
    if (hints) out.push(el("ol", {}, ...c.hints.slice(0, hints).map(t => el("li", { textContent: t }))));
    if (hints < c.hints.length)
      out.push(
        el("button", {
          textContent: hints ? "Next hint" : "Give me a hint",
          onclick: () => {
            hints++;
            draw();
          },
        }),
      );
    return out;
  }
  function table(r) {
    const [key] = r.rooms[0].limit || [],
      unit = S.UNITS[key] || "";
    const rows = r.rooms.map(
      q =>
        `<tr class="${q.ok ? "yes" : "no"}"><td>Room ${q.room}</td><td>${q.ok ? "✓" : "✗"} ${esc(q.why)}</td><td>${q.time === undefined ? "" : q.time.toFixed(1) + " s"}</td><td>${q.limit ? (q.extra ? "★ " : "") + `${q[key]} of ${q.limit[1]} ${key == "bumps" ? "bumps" : unit}` : ""}</td></tr>`,
    );
    return el("table", {
      className: "score",
      innerHTML: `<tr><th>Room</th><th>Result</th><th>Time</th><th>Third star</th></tr>${rows.join("")}`,
    });
  }
  async function open(c) {
    await P.load(file(c));
    S.tab("challenges");
  }
  function close() {
    now = null;
    draw();
    S.tab("challenges");
  }
  S.on("program", ({ name }) => {
    const c = byFile(name) || null;
    if (c != now) {
      now = c;
      last = null;
      hints = 0;
    }
    draw();
    if (S.tab.now == "challenges") S.tab("challenges");
    else if (c && S.tab.now == "code") S.tab("challenges");
  });
  S.on("result", r => {
    if (!r.challenge) return;
    const got = best(),
      c = all.find(q => q.id == r.challenge.id),
      n = r.challenge.stars,
      before = (got[c.id] || {}).stars || 0;
    // only for the challenge's own program: a program from a link is somebody else's work
    if (r.name == file(c) && n && n >= before) {
      got[c.id] = { stars: n, rooms: r.challenge.rooms, source: r.source };
      S.store.set("stars", JSON.stringify(got));
    }
    last = r.challenge;
    S.say(
      `${c.title}: ${stars(n)}  ${n} of 3 stars${n > before && r.name == file(c) ? ". New personal best!" : ""}\n`,
      n ? "ok" : "",
    );
    for (const q of r.challenge.rooms) S.say(`Room ${q.room}: ${q.why}\n`, q.ok ? "ok" : "err");
    if (now) draw();
  });
});
