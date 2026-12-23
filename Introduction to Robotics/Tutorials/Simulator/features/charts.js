/* Feature: live charts. One small chart per signal, one line per robot. The cursor moves with the replay, a click goes to that moment.
   Every number that a program writes with bot.log("step", name=value) becomes a chart too.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("charts", S => {
  "use strict";
  const V = S.view,
    { el } = S.ui,
    R = S.ROW;
  const page = S.ui.tab({ id: "charts", label: "Charts", order: 50, stay: true, enter: () => build() });
  /* name: [title, unit, value(row, number, robot)] */
  const SIGNALS = {
    speed: ["Speed", "cm/s", q => (q[R.left] + q[R.right]) / 2],
    turning: ["Difference of the tracks (right minus left)", "cm/s", q => q[R.right] - q[R.left]],
    heading: ["Heading", "degrees", q => q[R.heading]],
    distance: ["Distance driven", "cm", (q, i, r) => S.sums(r)[i][0]],
    energy: ["Energy used", "J", (q, i, r) => S.sums(r)[i][1]],
    height: ["Height above the floor", "cm", q => q[R.z]],
    volts: ["Battery", "V", q => q[R.volts]],
  };
  const chosen = new Set(S.store.json("charts", ["speed", "distance"])),
    off = new Set(); // logged signals are shown unless switched off
  let charts = [];

  const rows = (name, robot) => {
    if (name.startsWith("log:")) return (robot.log || {})[name.slice(4)] || [];
    const f = SIGNALS[name][2];
    return robot.tr.map((q, i) => [q[0], f(q, i, robot)]);
  };
  const title = name => (name.startsWith("log:") ? ["log: " + name.slice(4), ""] : SIGNALS[name]);

  function build() {
    const run = V.run;
    charts = [];
    if (!run) {
      page.replaceChildren(
        el("p", { textContent: "Press Run. The charts show speed, distance and more while the robots move." }),
      );
      return;
    }
    const logged = [...new Set(run.robots.flatMap(r => Object.keys(r.log || {})))].map(k => "log:" + k),
      on = n => (n.startsWith("log:") ? !off.has(n) : chosen.has(n));
    const chips = el(
      "div",
      { className: "chips" },
      ...[...Object.keys(SIGNALS), ...logged].map(n => {
        const b = el("button", {
          textContent: title(n)[0].replace(/ \(.*/, ""),
          onclick: () => {
            const set = n.startsWith("log:") ? off : chosen;
            set.has(n) ? set.delete(n) : set.add(n);
            S.store.set("charts", JSON.stringify([...chosen]));
            build();
          },
        });
        b.classList.toggle("on", on(n));
        b.setAttribute("aria-pressed", on(n));
        return b;
      }),
    );
    page.replaceChildren(chips);
    if (run.robots.length > 1)
      page.append(
        el(
          "div",
          { className: "legend" },
          ...run.robots.map(r =>
            el("span", { innerHTML: `<i style="background:rgb(${r.color})"></i>${S.ui.esc(r.name)}` }),
          ),
        ),
      );
    for (const n of [...Object.keys(SIGNALS), ...logged].filter(on)) {
      const canvas = el("canvas", { height: 118 }),
        value = el("span", { className: "dim" }),
        [t, unit] = title(n);
      const jump = e => {
        const b = canvas.getBoundingClientRect(),
          c = charts.find(q => q.canvas == canvas);
        S.pause();
        V.seek(((e.clientX - b.left - c.left) / (b.width - c.left - 8)) * run.seconds);
      };
      canvas.onpointerdown = e => {
        canvas.setPointerCapture(e.pointerId);
        jump(e);
      };
      canvas.onpointermove = e => e.buttons && jump(e);
      page.append(
        el(
          "figure",
          { className: "chart" },
          el("figcaption", {}, el("b", { textContent: t + (unit ? ` (${unit})` : "") }), value),
          canvas,
        ),
      );
      const lines = run.robots.map(r => ({ rows: rows(n, r), color: `rgb(${r.color})`, name: r.name }));
      let lo = Infinity,
        hi = -Infinity;
      for (const l of lines)
        for (const q of l.rows) {
          lo = Math.min(lo, q[1]);
          hi = Math.max(hi, q[1]);
        }
      if (lo > 0 && lo < hi * 0.6) lo = 0;
      if (hi - lo < 1e-9) ((lo -= 1), (hi += 1));
      canvas.setAttribute("role", "img");
      canvas.setAttribute(
        "aria-label",
        `${t}: from ${lo.toFixed(1)} to ${hi.toFixed(1)} ${unit} in ${run.seconds.toFixed(1)} seconds`,
      );
      charts.push({ canvas, value, lines, lo, hi, unit, left: 44 });
    }
    page.append(
      el(
        "div",
        { className: "row" },
        el("button", { textContent: "Download the numbers (CSV)", onclick: csv }),
        el("span", { className: "dim", textContent: 'Tip: ada.log("step", error=e) in a loop draws your own signal.' }),
      ),
    );
    paint();
  }
  const nice = span => {
    const p = 10 ** Math.floor(Math.log10(span / 3)),
      m = span / 3 / p;
    return p * (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10);
  };
  function paint() {
    const run = V.run;
    if (!run || S.tab.now != "charts") return;
    const dpr = Math.min(2, devicePixelRatio || 1),
      css = getComputedStyle(page),
      soft = css.getPropertyValue("--soft"),
      line = css.getPropertyValue("--line");
    for (const c of charts) {
      const W = c.canvas.clientWidth,
        H = 118;
      if (!W) return;
      if (c.canvas.width != Math.round(W * dpr)) {
        c.canvas.width = Math.round(W * dpr);
        c.canvas.height = H * dpr;
        c.image = null;
      }
      const g = c.canvas.getContext("2d"),
        X = t => c.left + (t / (run.seconds || 1)) * (W - c.left - 8),
        Y = v => H - 20 - ((v - c.lo) / (c.hi - c.lo)) * (H - 30);
      if (!c.image) {
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, W, H);
        g.font = "11.5px system-ui, sans-serif";
        g.fillStyle = soft;
        g.strokeStyle = line;
        g.lineWidth = 1;
        g.textAlign = "right";
        const sy = nice(c.hi - c.lo),
          digits = Math.max(0, -Math.floor(Math.log10(sy)));
        for (let v = Math.ceil(c.lo / sy) * sy; v <= c.hi + 1e-9; v += sy) {
          g.beginPath();
          g.moveTo(c.left, Y(v));
          g.lineTo(W - 8, Y(v));
          g.stroke();
          g.fillText((Math.abs(v) < 1e-9 ? 0 : v).toFixed(digits), c.left - 6, Y(v) + 4);
        }
        g.textAlign = "center";
        const sx = nice(run.seconds);
        for (let t = 0; t <= run.seconds - sx * 0.2; t += sx) g.fillText(+t.toFixed(2) + (t ? "" : " s"), X(t), H - 4);
        g.lineWidth = 2;
        g.lineJoin = "round";
        for (const l of c.lines) {
          g.strokeStyle = l.color;
          g.beginPath();
          l.rows.forEach((q, i) => g[i ? "lineTo" : "moveTo"](X(q[0]), Y(q[1])));
          g.stroke();
        }
        c.image = document.createElement("canvas");
        c.image.width = c.canvas.width;
        c.image.height = c.canvas.height;
        c.image.getContext("2d").drawImage(c.canvas, 0, 0);
      }
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.clearRect(0, 0, c.canvas.width, c.canvas.height);
      g.drawImage(c.image, 0, 0);
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const x = X(Math.min(V.t, run.seconds));
      g.strokeStyle = "#4f46e5";
      g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(x, 6);
      g.lineTo(x, H - 20);
      g.stroke();
      const now = c.lines.map(l => (l.rows.length ? l.rows[V.find(l.rows, V.t, 0)] : null));
      now.forEach((q, i) => {
        if (!q) return;
        g.fillStyle = c.lines[i].color;
        g.strokeStyle = "#fff";
        g.beginPath();
        g.arc(X(q[0]), Y(q[1]), 4, 0, 7);
        g.fill();
        g.stroke();
      });
      c.value.textContent =
        now.map((q, i) => (q ? (c.lines.length > 1 ? c.lines[i].name + " " : "") + q[1].toFixed(1) : "")).join("   ") +
        " " +
        c.unit;
    }
  }
  function csv() {
    const names = Object.keys(SIGNALS),
      out = [["robot", "t", "x", "y", ...names].join(",")];
    for (const r of V.run.robots)
      r.tr.forEach((q, i) =>
        out.push([r.name, q[0], q[1], q[2], ...names.map(n => +SIGNALS[n][2](q, i, r).toFixed(3))].join(",")),
      );
    S.download("run.csv", out.join("\n") + "\n", "text/csv");
  }
  S.on("show", () => S.tab.now == "charts" && build());
  S.on("tick", paint);
  new ResizeObserver(() => paint()).observe(page);
});
