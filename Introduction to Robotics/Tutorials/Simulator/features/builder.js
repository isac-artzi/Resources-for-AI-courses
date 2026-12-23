/* Feature: the scene builder. Place things with the mouse, and get the Python that builds the same scene.
   Placing things with the keyboard: features/builder_keys.js.   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("builder", S => {
  "use strict";
  const V = S.view,
    P = S.programs,
    $ = S.$,
    page = S.ui.tab({
      id: "build",
      label: "Scene builder",
      order: 20,
      enter: () => S.build.enter(),
      leave: () => S.build.leave(),
    }),
    r1 = v => Math.round(v * 10) / 10;
  const COLORS = {
    red: [205, 40, 40],
    green: [40, 160, 70],
    blue: [45, 95, 205],
    yellow: [235, 200, 40],
    orange: [225, 115, 30],
    purple: [130, 70, 175],
    white: [236, 236, 232],
    black: [38, 38, 42],
    grey: [150, 152, 156],
    brown: [140, 95, 55],
    pink: [230, 120, 160],
    teal: [30, 145, 145],
  };
  // every kind: label, its fields in the order of the Python command (name, default, step, min, max), color
  const F = (n, d, st, a, b) => ({ n, d, st: st || 1, a, b }),
    H = F("heading", 0, 15, -180, 345);
  const KINDS = {
    robot: { label: "Robot", f: [H], color: "orange", named: 1 },
    cube: { label: "Cube", f: [F("size", 5, 0.5, 2, 30)], color: "red", named: 1, var: 1 },
    can: { label: "Can", f: [F("diameter", 5, 0.5, 2, 20), F("height", 8, 1, 2, 40)], color: "blue", named: 1, var: 1 },
    ball: { label: "Ball", f: [F("diameter", 6, 0.5, 2, 30)], color: "orange", named: 1, var: 1 },
    cone: { label: "Cone", f: [F("height", 12, 1, 5, 40)], var: 1 },
    box: {
      label: "Crate",
      f: [F("width", 20, 1, 3, 200), F("depth", 20, 1, 3, 200), F("height", 15, 1, 2, 80), H],
      color: "brown",
    },
    wall: { label: "Wall", drag: 1, f: [F("height", 20, 1, 3, 60)], color: "white" },
    maze: {
      label: "Maze",
      f: [F("rows", 4, 1, 2, 9), F("columns", 5, 1, 2, 12), F("seed", 1, 1, 1, 999), F("cell", 40, 1, 32, 70)],
    },
    tunnel: {
      label: "Tunnel",
      f: [F("length", 60, 5, 20, 200), H, F("width", 32, 1, 26, 80), F("clearance", 26, 1, 14, 60)],
      color: "grey",
    },
    ramp: {
      label: "Ramp",
      f: [F("length", 60, 5, 20, 200), F("width", 32, 1, 24, 100), F("height", 10, 1, 2, 40), H],
      color: "teal",
    },
    platform: {
      label: "Platform",
      f: [F("length", 40, 5, 10, 200), F("width", 32, 1, 10, 200), F("height", 10, 1, 2, 40), H],
      color: "teal",
    },
    bridge: {
      label: "Bridge",
      f: [
        H,
        F("top", 40, 5, 20, 120),
        F("slope", 50, 5, 20, 120),
        F("width", 32, 1, 24, 80),
        F("height", 10, 1, 3, 30),
      ],
      color: "teal",
    },
    tree: { label: "Tree", f: [F("height", 45, 5, 15, 120)] },
    zone: {
      label: "Zone",
      f: [F("width", 40, 5, 10, 300), F("depth", 40, 5, 10, 300)],
      color: "green",
      named: 1,
      var: 1,
    },
    picture: { label: "Course object", f: [], what: 1 },
  };
  const WHAT = ["chair", "shoe", "hand", "ball", "circle", "square", "triangle"],
    NAMES = ["Ada", "Bob", "Cleo", "Dax", "Eve", "Finn", "Gus", "Hana"],
    BC = ["orange", "teal", "purple", "green", "red", "yellow"];
  let B = { size: [240, 180], theme: "lab", items: [] },
    tool = null,
    sel = null,
    undo = [],
    open = false,
    dirty = false,
    ghost = null,
    moving = null;
  S.build = {
    get open() {
      return open;
    },
  };

  // ------------------------------------------------------------ geometry of a scene, the same as in jetank_world.py
  function mazeRows(rows, cols, seed) {
    let a = (seed * 2654435761) >>> 0 || 1;
    const R = () => {
        a = (a * 1664525 + 1013904223) >>> 0;
        return a / 4294967296;
      },
      g = Array.from({ length: 2 * rows + 1 }, () => Array(2 * cols + 1).fill("#")),
      st = [[0, 0]],
      seen = new Set(["0,0"]);
    g[1][1] = " ";
    while (st.length) {
      const [i, j] = st[st.length - 1],
        n = [
          [i + 1, j],
          [i - 1, j],
          [i, j + 1],
          [i, j - 1],
        ].filter(([p, q]) => p >= 0 && q >= 0 && p < rows && q < cols && !seen.has(p + "," + q));
      if (!n.length) {
        st.pop();
        continue;
      }
      const [p, q] = n[(R() * n.length) | 0];
      g[i + p + 1][j + q + 1] = g[2 * p + 1][2 * q + 1] = " ";
      seen.add(p + "," + q);
      st.push([p, q]);
    }
    g[2 * rows - 1][0] = g[1][2 * cols] = " ";
    return g.map(x => x.join(""));
  }
  function mazeWalls(rows, x, y, cell) {
    const n = rows.length,
      out = [],
      full = (i, j) => i >= 0 && i < n && rows[i][j] == "#",
      X = j => x + (j * cell) / 2,
      Y = i => y + ((n - 1 - i) * cell) / 2;
    for (let i = 0; i < n; i += 2)
      for (let j = 0; j < rows[i].length;) {
        let k = j;
        while (full(i, k + 1) && full(i, j)) k++;
        if (k > j + 1) out.push([X(j + (j % 2)), Y(i), X(k - (k % 2)), Y(i)]);
        j = k + 1;
      }
    const m = Math.max(...rows.map(r => r.length));
    for (let j = 0; j < m; j += 2)
      for (let i = 0; i < n;) {
        let k = i;
        while (full(k + 1, j) && full(i, j)) k++;
        if (k > i + 1) out.push([X(j), Y(k - (k % 2)), X(j), Y(i + (i % 2))]);
        i = k + 1;
      }
    return out;
  }
  const turn = (x, y, d) => {
    const a = (d * Math.PI) / 180;
    return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  };
  function wallSpec(a, b, c, d, h, col) {
    const n = Math.hypot(c - a, d - b) || 1;
    return {
      kind: "wall",
      x: (a + c) / 2,
      y: (b + d) / 2,
      yaw: (Math.atan2(d - b, c - a) * 180) / Math.PI,
      w: n + 3,
      d: 3,
      h,
      color: col,
    };
  }
  function specs(o) {
    const c = COLORS[o.color] || COLORS.grey,
      b = { x: o.x, y: o.y, yaw: o.heading || 0, color: c, z: 0 };
    switch (o.k) {
      case "cube":
        return [{ ...b, kind: "cube", w: o.size, d: o.size, h: o.size }];
      case "can":
        return [{ ...b, kind: "can", r: o.diameter / 2, h: o.height }];
      case "ball":
        return [{ ...b, kind: "ball", r: o.diameter / 2, h: o.diameter }];
      case "cone":
        return [{ ...b, kind: "cone", r: o.height * 0.28, h: o.height, color: COLORS.orange }];
      case "box":
        return [{ ...b, kind: "box", w: o.width, d: o.depth, h: o.height }];
      case "wall":
        return [wallSpec(o.x, o.y, o.x2, o.y2, o.height, c)];
      case "maze":
        return mazeWalls(mazeRows(o.rows, o.columns, o.seed), o.x, o.y, o.cell).map(w =>
          wallSpec(...w, 16, COLORS.white),
        );
      case "tunnel":
        return [{ ...b, kind: "tunnel", w: o.length, d: o.width, clearance: o.clearance, h: o.clearance + 2 }];
      case "ramp":
        return [{ ...b, kind: "ramp", w: o.length, d: o.width, h: o.height }];
      case "platform":
        return [{ ...b, kind: "platform", w: o.length, d: o.width, h: o.height }];
      case "bridge": {
        const [ux, uy] = turn((o.top + o.slope) / 2, 0, o.heading);
        return [
          { ...b, kind: "ramp", x: o.x - ux, y: o.y - uy, w: o.slope, d: o.width, h: o.height },
          { ...b, kind: "platform", w: o.top, d: o.width, h: o.height },
          { ...b, kind: "ramp", x: o.x + ux, y: o.y + uy, w: o.slope, d: o.width, h: o.height, yaw: o.heading + 180 },
        ];
      }
      case "tree":
        return [{ ...b, kind: "tree", height: o.height, h: o.height }];
      case "picture": {
        const w = { ball: 7, circle: 10, square: 10, triangle: 10, chair: 12, shoe: 14, hand: 10 }[o.what],
          q = ["ball", "chair", "shoe"].includes(o.what);
        return [
          {
            ...b,
            kind: "picture",
            what: o.what,
            w,
            h: o.what == "chair" ? 16 : w,
            base: q ? 0 : 4,
            color: COLORS[{ ball: "red", hand: "brown" }[o.what] || "black"],
          },
        ];
      }
    }
    return [];
  }
  function ground(x, y, list) {
    let z = 0;
    for (const s of list)
      if (s.kind == "ramp" || s.kind == "platform") {
        const [u, v] = turn(x - s.x, y - s.y, -s.yaw);
        if (Math.abs(u) <= s.w / 2 && Math.abs(v) <= s.d / 2)
          z = Math.max(z, s.kind == "ramp" ? (s.h * (u + s.w / 2)) / s.w : s.h);
      }
    return z;
  }
  function reach(o) {
    if (o.k == "wall") return 0;
    if (o.k == "maze") return 0;
    return Math.max(
      5,
      ...["size", "diameter", "width", "depth", "length"].filter(n => o[n]).map(n => o[n] / 2),
      o.k == "robot" ? 12 : 0,
      o.k == "tree" ? o.height * 0.24 : 0,
      o.k == "bridge" ? o.top / 2 : 0,
    );
  }
  function draw() {
    const items = ghost ? B.items.concat([ghost]) : B.items,
      solid = [].concat(...items.map(specs));
    for (const s of solid) if (!["ramp", "platform", "wall", "tunnel"].includes(s.kind)) s.z = ground(s.x, s.y, solid);
    V.preview({
      size: B.size,
      theme: B.theme,
      things: solid,
      zones: items
        .filter(o => o.k == "zone")
        .map(o => ({ x: o.x, y: o.y, w: o.width, d: o.depth, color: COLORS[o.color], name: o.name || "" })),
      robots: items
        .filter(o => o.k == "robot")
        .map(o => ({ name: o.name, x: o.x, y: o.y, h: o.heading, z: ground(o.x, o.y, solid), color: COLORS[o.color] })),
    });
    ring();
  }
  let halo = null;
  function ring() {
    const T = window.THREE;
    if (halo) {
      S.dispose(halo);
      halo = null;
    }
    const o = sel;
    if (!o || !V.objects) return;
    let g;
    if (o.k == "wall" || o.k == "maze") {
      const a =
        o.k == "wall"
          ? [Math.min(o.x, o.x2) - 4, Math.min(o.y, o.y2) - 4, Math.max(o.x, o.x2) + 4, Math.max(o.y, o.y2) + 4]
          : [o.x - 5, o.y - 5, o.x + o.columns * o.cell + 5, o.y + o.rows * o.cell + 5];
      const s = new T.Shape(
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
        ].map(([i, j]) => new T.Vector2(i ? a[2] : a[0], j ? a[3] : a[1])),
      );
      s.holes.push(
        new T.Path(
          [
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1],
          ].map(([i, j]) => new T.Vector2(i ? a[2] - 1.3 : a[0] + 1.3, j ? a[3] - 1.3 : a[1] + 1.3)),
        ),
      );
      g = new T.ShapeGeometry(s);
    } else {
      const R = reach(o) + 3;
      g = new T.RingGeometry(R, R + 1.4, 56);
      g.translate(o.x, o.y, 0);
    }
    halo = new T.Mesh(
      g,
      new T.MeshBasicMaterial({ color: 0xff7a1a, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = 0.5;
    halo.renderOrder = 9;
    V.robots;
    S.scene.add(halo);
    V.poke();
  }

  // ------------------------------------------------------------ Python in, Python out
  const START = "# --- scene (made with the scene builder) ---",
    END = "# --- end of scene ---";
  const ident = n => {
    let s = n
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");
    if (!s || /^\d/.test(s)) s = "thing_" + s;
    return s;
  };
  function python() {
    const L = [START, `world = jl.World(size=(${B.size[0]}, ${B.size[1]}), theme="${B.theme}")`],
      used = new Set(["world", "jl"]),
      count = {},
      vname = (b, o) => {
        if (o && o.v && !used.has(o.v)) {
          used.add(o.v);
          return o.v;
        }
        let n = b,
          i = 2;
        while (used.has(n)) n = b + "_" + i++;
        used.add(n);
        return n;
      };
    for (const o of B.items) {
      const K = KINDS[o.k],
        a = K.f.map(f => r1(o[f.n]));
      count[o.k] = (count[o.k] || 0) + 1;
      if (o.k == "robot")
        L.push(
          `${vname(ident(o.name), o)} = world.robot(${JSON.stringify(o.name)}, ${r1(o.x)}, ${r1(o.y)}, ${a[0]}, "${o.color}")`,
        );
      else if (o.k == "wall")
        L.push(`world.wall(${[o.x, o.y, o.x2, o.y2].map(r1).join(", ")}, ${a[0]}, color="${o.color}")`);
      else if (o.k == "maze")
        L.push(
          `world.maze([${mazeRows(o.rows, o.columns, o.seed)
            .map(r => JSON.stringify(r))
            .join(
              ",\n            ",
            )}], ${r1(o.x)}, ${r1(o.y)}, ${o.cell})   # maze ${o.rows} x ${o.columns}, seed ${o.seed}`,
        );
      else if (o.k == "picture") L.push(`world.picture("${o.what}", ${r1(o.x)}, ${r1(o.y)})`);
      else {
        const args = [r1(o.x), r1(o.y), ...a];
        if (K.color) args.push(`color="${o.color}"`);
        if (o.name) args.push(`name=${JSON.stringify(o.name)}`);
        L.push(
          (K.var ? vname(o.name ? ident(o.name) : o.k + "_" + count[o.k], o) + " = " : "") +
            `world.${o.k}(${args.join(", ")})`,
        );
      }
    }
    L.push(END);
    return L.join("\n");
  }
  function parse(src) {
    const i = src.indexOf(START),
      j = src.indexOf(END);
    if (i < 0 || j < i) return null;
    const N = { size: [240, 180], theme: "lab", items: [] },
      t = src.slice(i, j);
    let m;
    if ((m = t.match(/World\(size=\(([\d.]+), *([\d.]+)\), *theme="(\w+)"/))) {
      N.size = [+m[1], +m[2]];
      N.theme = m[3];
    }
    const re =
      /(?:(\w+) = )?world\.(\w+)\(((?:\[[^\]]*\]|"[^"]*"|[^()"\[\]])*)\)(?: +# maze (\d+) x (\d+), seed (\d+))?/g;
    while ((m = re.exec(t))) {
      const v = m[1];
      m.splice(1, 1);
      const k = m[1],
        K = KINDS[k];
      if (!K) continue;
      const o = { k },
        a = [],
        kw = {};
      if (v) o.v = v;
      if (k == "maze") {
        const q = m[2]
          .slice(m[2].indexOf("]") + 1)
          .split(",")
          .slice(1)
          .map(Number);
        if (!m[3]) continue;
        N.items.push({ k, x: q[0], y: q[1], cell: q[2], rows: +m[3], columns: +m[4], seed: +m[5] });
        continue;
      }
      for (const p of m[2].match(/(?:"[^"]*"|[^,])+/g) || []) {
        const e = p.trim(),
          w = e.match(/^(\w+) *= *(.*)$/);
        const val = s => (s[0] == '"' ? JSON.parse(s) : +s);
        if (w) kw[w[1]] = val(w[2]);
        else a.push(val(e));
      }
      if (k == "robot")
        Object.assign(o, { name: a[0], x: a[1], y: a[2], heading: a[3] || 0, color: a[4] || kw.color || "orange" });
      else if (k == "wall")
        Object.assign(o, { x: a[0], y: a[1], x2: a[2], y2: a[3], height: a[4] || 20, color: kw.color || "white" });
      else if (k == "picture") Object.assign(o, { what: a[0], x: a[1], y: a[2] });
      else {
        o.x = a[0];
        o.y = a[1];
        K.f.forEach((f, n) => {
          o[f.n] = a[n + 2] !== undefined ? a[n + 2] : kw[f.n] !== undefined ? kw[f.n] : f.d;
        });
        if (K.color) o.color = kw.color || K.color;
        if (kw.name) o.name = kw.name;
      }
      if (isFinite(o.x) && isFinite(o.y)) N.items.push(o);
    }
    return N;
  }
  S.sceneMarks = [START, END];
  function apply() {
    // write the scene into the program
    const ed = S.editor,
      src = ed.getValue(),
      i = src.indexOf(START),
      j = src.indexOf(END);
    let out;
    if (i >= 0 && j > i) out = src.slice(0, i) + python() + src.slice(j + END.length);
    else {
      const r = B.items.find(o => o.k == "robot"),
        v = r ? r.v || ident(r.name) : null;
      out =
        "import jetank_lab as jl\n\n" +
        python() +
        "\n\n# Your program starts here\n" +
        (v
          ? `${v}.forward(0.5)\nworld.wait(2)\n${v}.stop()\nprint("${r.name} is at", ${v}.position)\n`
          : "world.wait(1)\n");
      P.own();
    }
    ed.setValue(out);
    dirty = false;
    panel();
  }

  // ------------------------------------------------------------ the panel
  const keep = () => {
    undo.push(JSON.stringify(B));
    if (undo.length > 60) undo.shift();
    dirty = true;
  };
  function make(k, x, y) {
    const K = KINDS[k],
      o = { k, x, y };
    for (const f of K.f) o[f.n] = f.d;
    if (K.color) o.color = K.color;
    if (K.what) o.what = "chair";
    if (k == "robot") {
      const u = B.items.filter(i => i.k == "robot");
      o.name = NAMES.find(n => !u.some(i => i.name == n)) || "Robot " + (u.length + 1);
      o.color = BC[u.length % BC.length];
    }
    if (k == "maze") {
      o.columns = Math.min(5, Math.max(2, Math.floor((B.size[0] - 6) / 40)));
      o.rows = Math.min(4, Math.max(2, Math.floor((B.size[1] - 6) / 40)));
      o.x = Math.max(3, Math.round((B.size[0] - o.columns * 40) / 2));
      o.y = Math.max(3, Math.round((B.size[1] - o.rows * 40) / 2));
    }
    return o;
  }
  const TEMPL = {
    "Maze race": () => ({
      size: [220, 180],
      theme: "lab",
      items: [
        { k: "maze", rows: 4, columns: 5, seed: 4, cell: 40, x: 10, y: 10 },
        { k: "robot", name: "Ada", x: 30, y: 30, heading: 0, color: "orange" },
        { k: "zone", x: 190, y: 150, width: 25, depth: 25, color: "green", name: "goal" },
      ],
    }),
    "Bridge and tunnel": () => ({
      size: [280, 180],
      theme: "garden",
      items: [
        { k: "bridge", x: 130, y: 130, heading: 0, top: 40, slope: 50, width: 36, height: 12, color: "teal" },
        { k: "tunnel", x: 130, y: 50, length: 70, heading: 0, width: 34, clearance: 26, color: "grey" },
        { k: "tree", x: 45, y: 90, height: 50 },
        { k: "tree", x: 130, y: 90, height: 38 },
        { k: "tree", x: 225, y: 92, height: 55 },
        { k: "robot", name: "Ada", x: 25, y: 130, heading: 0, color: "orange" },
        { k: "robot", name: "Bob", x: 25, y: 50, heading: 0, color: "teal" },
      ],
    }),
    Warehouse: () => ({
      size: [300, 200],
      theme: "warehouse",
      items: [
        { k: "zone", x: 255, y: 150, width: 60, depth: 60, color: "green", name: "SHIPPING" },
        { k: "box", x: 150, y: 100, width: 60, depth: 24, height: 22, heading: 0, color: "brown" },
        { k: "box", x: 150, y: 170, width: 50, depth: 24, height: 18, heading: 0, color: "brown" },
        { k: "cube", x: 80, y: 35, size: 5, color: "red" },
        { k: "cube", x: 120, y: 35, size: 5, color: "blue" },
        { k: "can", x: 160, y: 35, diameter: 5, height: 8, color: "yellow" },
        { k: "robot", name: "Ada", x: 30, y: 100, heading: 0, color: "orange" },
        { k: "robot", name: "Bob", x: 30, y: 160, heading: 0, color: "teal" },
      ],
    }),
    "Obstacle course": () => ({
      size: [260, 180],
      theme: "lab",
      items: [
        { k: "cone", x: 80, y: 80, height: 12 },
        { k: "cone", x: 110, y: 110, height: 12 },
        { k: "cone", x: 140, y: 80, height: 12 },
        { k: "cone", x: 170, y: 110, height: 12 },
        { k: "wall", x: 200, y: 0, x2: 200, y2: 70, height: 20, color: "white" },
        { k: "zone", x: 235, y: 30, width: 30, depth: 30, color: "green", name: "goal" },
        { k: "robot", name: "Ada", x: 30, y: 90, heading: 0, color: "orange" },
      ],
    }),
  };
  function panel() {
    const h = [
      `<h3>Place</h3><p>Choose a thing, then click on the floor. Draw a wall by dragging. Drag things to move them.</p><div class="tools">${Object.entries(
        KINDS,
      )
        .map(([k, v]) => `<button data-k="${k}" class="${tool == k ? "on" : ""}">${v.label}</button>`)
        .join("")}</div>`,
    ];
    if (sel) {
      const K = KINDS[sel.k];
      h.push(`<h3>${K.label}${sel.name ? " · " + esc(sel.name) : ""}</h3><div class="props">`);
      const num = (n, l, st, a, b) =>
        h.push(
          `<label>${l}<input type="number" data-n="${n}" value="${r1(sel[n])}" step="${st}"${a !== undefined ? ` min="${a}"` : ""}${b !== undefined ? ` max="${b}"` : ""}></label>`,
        );
      if (K.named) h.push(`<label>name<input data-n="name" value="${esc(sel.name || "")}" maxlength="18"></label>`);
      num("x", "x (cm)", 1);
      num("y", "y (cm)", 1);
      if (sel.k == "wall") {
        num("x2", "end x", 1);
        num("y2", "end y", 1);
      }
      for (const f of K.f) num(f.n, f.n, f.st, f.a, f.b);
      if (K.color)
        h.push(
          `<label>color<select data-n="color">${Object.keys(COLORS)
            .map(c => `<option${c == sel.color ? " selected" : ""}>${c}</option>`)
            .join("")}</select></label>`,
        );
      if (K.what)
        h.push(
          `<label>object<select data-n="what">${WHAT.map(c => `<option${c == sel.what ? " selected" : ""}>${c}</option>`).join("")}</select></label>`,
        );
      h.push(
        `</div><div class="row">${K.f.includes(H) ? '<button data-a="rot">Turn 45°</button>' : ""}<button data-a="copy">Copy</button><button data-a="del">Delete</button></div>`,
      );
    }
    h.push(
      `<h3>Scene</h3><div class="row"><button class="go" data-a="apply">Put the scene into my program</button><button data-a="undo"${undo.length ? "" : " disabled"}>Undo</button><button data-a="clear"${B.items.length ? "" : " disabled"}>Clear</button></div><p>${dirty ? "Your program does not have the latest scene yet." : B.items.length ? "Your program has this scene. Press Run." : S.editor.getValue().includes("World(") && !S.editor.getValue().includes(START) ? "This program builds its scene in its own lines, so the builder starts with an empty room. Your new scene goes into “My own program”." : "The scene is empty. Start with a robot, or with a ready-made scene."}</p><div class="props"><label>width (cm)<input type="number" data-r="0" value="${B.size[0]}" min="80" max="600" step="10"></label><label>depth (cm)<input type="number" data-r="1" value="${B.size[1]}" min="80" max="600" step="10"></label><label>room<select data-r="theme">${["lab", "warehouse", "garden", "night"].map(t => `<option${t == B.theme ? " selected" : ""}>${t}</option>`).join("")}</select></label></div><h3>Ready-made scenes</h3><div class="row">${Object.keys(
        TEMPL,
      )
        .map(t => `<button data-m="${t}">${t}</button>`)
        .join("")}</div>`,
    );
    // the panel is drawn again after every change: give the focus back to the same button or field
    const a = document.activeElement,
      had = page.contains(a) && Object.entries(a.dataset)[0];
    page.innerHTML = h.join("");
    S.emit("builder", page);
    if (had) {
      const again = page.querySelector(`[data-${had[0]}="${had[1]}"]`);
      if (again) again.focus();
    }
  }
  const esc = S.ui.esc;
  const hint = t => S.ui.hint(t);
  const remove = () => {
    if (!sel) return;
    keep();
    B.items = B.items.filter(o => o != sel);
    sel = null;
    draw();
    panel();
  };
  page.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (!b) return;
    const d = b.dataset;
    if (d.k) {
      tool = tool == d.k ? null : d.k;
      sel = null;
      if (V.name != "top" && V.name != "orbit") V.set("top", true);
      hint(
        tool
          ? tool == "wall"
            ? "Drag on the floor to draw a wall"
            : "Click on the floor to place: " + KINDS[tool].label
          : "",
      );
      ring();
      panel();
    } else if (d.m) {
      keep();
      B = TEMPL[d.m]();
      sel = tool = null;
      hint("");
      draw();
      V.home();
      panel();
    } else if (d.a == "del") remove();
    else if (d.a == "clear") {
      keep();
      B.items = [];
      sel = null;
      draw();
      panel();
    } else if (d.a == "undo") {
      B = JSON.parse(undo.pop());
      sel = null;
      dirty = true;
      draw();
      panel();
    } else if (d.a == "rot") {
      keep();
      sel.heading = ((sel.heading + 45 + 180) % 360) - 180;
      draw();
      panel();
    } else if (d.a == "copy") {
      keep();
      const o = JSON.parse(JSON.stringify(sel));
      o.x += 15;
      o.y += 15;
      if (o.x2 !== undefined) {
        o.x2 += 15;
        o.y2 += 15;
      }
      if (o.k == "robot") o.name = make("robot", 0, 0).name;
      else delete o.name;
      delete o.v;
      B.items.push(o);
      sel = o;
      draw();
      panel();
    } else if (d.a == "apply") {
      if (!S.editor.getValue().includes(START) && P.hasOwn() && !apply.sure) {
        apply.sure = true;
        b.textContent = "This replaces “My own program”. Click again";
        setTimeout(() => {
          apply.sure = false;
          if (open) panel();
        }, 4000);
        return;
      }
      apply.sure = false;
      apply();
      S.tab("code");
    }
  });
  page.addEventListener("change", e => {
    const i = e.target,
      n = i.dataset.n,
      r = i.dataset.r;
    if (n && sel) {
      keep();
      if (i.type == "number") {
        let v = parseFloat(i.value);
        if (!isFinite(v)) v = sel[n];
        if (i.min !== "") v = Math.max(+i.min, v);
        if (i.max !== "") v = Math.min(+i.max, v);
        sel[n] = v;
      } else if (n == "name") {
        const v = i.value.trim();
        if (v) sel.name = v;
        else if (sel.k != "robot") delete sel.name;
        if (sel.k == "robot" && B.items.some(o => o != sel && o.name == sel.name)) sel.name += " 2";
      } else sel[n] = i.value;
      draw();
      panel();
    } else if (r !== undefined) {
      keep();
      if (r == "theme") B.theme = i.value;
      else {
        B.size[+r] = Math.max(80, Math.min(600, parseFloat(i.value) || 240));
      }
      draw();
      V.home();
      panel();
    }
  });

  // ------------------------------------------------------------ the mouse on the floor
  const snap = v => Math.round(v / 5) * 5,
    inside = (p, m) => ({
      x: Math.max(m || 0, Math.min(B.size[0] - (m || 0), snap(p.x))),
      y: Math.max(m || 0, Math.min(B.size[1] - (m || 0), snap(p.y))),
    });
  function hit(p) {
    let best = null;
    for (const o of B.items) {
      let d;
      if (o.k == "wall") {
        const L = (o.x2 - o.x) ** 2 + (o.y2 - o.y) ** 2 || 1,
          t = Math.max(0, Math.min(1, ((p.x - o.x) * (o.x2 - o.x) + (p.y - o.y) * (o.y2 - o.y)) / L));
        d = Math.hypot(p.x - o.x - t * (o.x2 - o.x), p.y - o.y - t * (o.y2 - o.y)) - 5;
      } else if (o.k == "maze")
        d =
          Math.min(
            ...mazeWalls(mazeRows(o.rows, o.columns, o.seed), o.x, o.y, o.cell).map(w => {
              const L = (w[2] - w[0]) ** 2 + (w[3] - w[1]) ** 2,
                t = Math.max(0, Math.min(1, ((p.x - w[0]) * (w[2] - w[0]) + (p.y - w[1]) * (w[3] - w[1])) / L));
              return Math.hypot(p.x - w[0] - t * (w[2] - w[0]), p.y - w[1] - t * (w[3] - w[1]));
            }),
          ) - 4;
      else d = Math.hypot(p.x - o.x, p.y - o.y) - reach(o) - 1;
      const rank = (o.k == "zone" ? 1000 : 0) + d;
      if (d < 0 && (!best || rank < best[0])) best = [rank, o];
    }
    return best && best[1];
  }
  V.ondown = (p, ev) => {
    if (!open || ev.button || p.view == "robot" || p.view == "studio") return false;
    const q = inside(p);
    if (tool == "wall") {
      keep();
      ghost = { ...make("wall", q.x, q.y), x2: q.x, y2: q.y };
      moving = "wall";
      return true;
    }
    if (tool) {
      if (p.x < -5 || p.y < -5 || p.x > B.size[0] + 5 || p.y > B.size[1] + 5) return false;
      keep();
      const o = make(tool, q.x, q.y);
      if (tool != "maze") {
        const m = tool == "robot" ? 15 : 5;
        Object.assign(o, inside(p, m));
      }
      B.items.push(o);
      sel = o;
      if (!ev.shiftKey && ["maze", "bridge", "tunnel"].includes(tool)) {
        tool = null;
        hint("");
      }
      draw();
      panel();
      moving = null;
      return true;
    }
    const o = hit(p);
    if (o) {
      sel = o;
      keep();
      undo.last = true;
      moving = { o, dx: o.x - p.x, dy: o.y - p.y, first: true };
      ring();
      panel();
      return true;
    }
    if (sel) {
      sel = null;
      ring();
      panel();
    }
    return false;
  };
  V.onmove = p => {
    if (!p || !moving) return;
    if (moving == "wall") {
      const q = inside(p);
      if (q.x != ghost.x2 || q.y != ghost.y2) {
        ghost.x2 = q.x;
        ghost.y2 = q.y;
        if (Math.hypot(ghost.x2 - ghost.x, ghost.y2 - ghost.y) > 1) draw();
      }
      return;
    }
    const o = moving.o,
      free = ["maze", "wall"].includes(o.k),
      q = free
        ? { x: snap(p.x + moving.dx), y: snap(p.y + moving.dy) }
        : inside({ x: p.x + moving.dx, y: p.y + moving.dy }, o.k == "robot" ? 15 : 5),
      x = q.x,
      y = q.y;
    if (x == o.x && y == o.y) return;
    moving.first = false;
    if (o.x2 !== undefined) {
      o.x2 += x - o.x;
      o.y2 += y - o.y;
    }
    o.x = x;
    o.y = y;
    draw();
  };
  V.onup = () => {
    if (moving == "wall") {
      if (Math.hypot(ghost.x2 - ghost.x, ghost.y2 - ghost.y) > 4) {
        B.items.push(ghost);
        sel = ghost;
      } else undo.pop();
      ghost = null;
      draw();
      panel();
    } else if (moving) {
      if (moving.first) {
        undo.pop();
      }
      panel();
    }
    moving = null;
  };
  V.onkey = ev => {
    if (!open) return false;
    if ((ev.key == "Delete" || ev.key == "Backspace") && sel) {
      remove();
      return true;
    }
    if (ev.key == "Escape") {
      tool = null;
      sel = null;
      hint("");
      ring();
      panel();
      return true;
    }
    if (ev.key == "r" && sel && sel.heading !== undefined) {
      keep();
      sel.heading = ((sel.heading + 15 + 180) % 360) - 180;
      draw();
      panel();
      return true;
    }
    if (ev.key == "z" && (ev.ctrlKey || ev.metaKey) && undo.length) {
      B = JSON.parse(undo.pop());
      sel = null;
      draw();
      panel();
      return true;
    }
    return false;
  };
  S.build.enter = () => {
    open = true;
    if (!dirty) {
      const p = parse(S.editor.getValue());
      if (p) {
        B = p;
        undo = [];
      }
    }
    sel = null;
    tool = null;
    draw();
    if (V.name == "robot" || V.name == "split" || V.name == "studio" || V.name == "follow") V.set("orbit", true);
    panel();
  };
  S.build.leave = () => {
    open = false;
    tool = sel = null;
    hint("");
    ring();
  };
  S.build.parse = parse;
  // for other features
  Object.assign(S.build, {
    kinds: KINDS,
    items: () => B.items,
    size: () => B.size,
    tool: () => tool,
    selected: () => sel,
    label: o => KINDS[o.k].label + (o.name ? " " + o.name : ""),
    /* change the scene: fn gets the list of things and may return the one to select */
    change(fn) {
      keep();
      const o = fn(B.items);
      sel = o === undefined ? sel : o;
      if (sel && !B.items.includes(sel)) sel = null;
      tool = null;
      hint("");
      draw();
      panel();
    },
    select(o) {
      sel = o;
      ring();
      panel();
    },
    make,
  });
  S.build.python = python;

  // ------------------------------------------------------------ the lines of the scene in the editor, and the empty room before a program runs
  let timer;
  const paint = () => {
    const L = S.editor.getValue().split("\n"),
      a = L.findIndex(l => l.startsWith(START)),
      b = L.findIndex(l => l.startsWith(END));
    S.mark("scene-line", a < 0 || b < a ? [] : Array.from({ length: b - a + 1 }, (_, i) => a + i));
  };
  S.on("edit", () => {
    clearTimeout(timer);
    timer = setTimeout(paint, 200);
  });
  S.on("program", ({ show }) => {
    dirty = false;
    paint();
    if (open) S.build.enter();
    else if (show || !V.run) {
      const p = parse(S.editor.getValue());
      V.preview({
        size: p ? p.size : [240, 180],
        theme: p ? p.theme : "lab",
        things: [],
        zones: [],
        robots: [{ name: "Ada", x: 40, y: 90, h: 0, color: COLORS.orange }],
      });
    }
  });
  S.on("result", () => {
    if (!V.name || (V.name == "top" && open)) V.set("orbit");
  });
});
