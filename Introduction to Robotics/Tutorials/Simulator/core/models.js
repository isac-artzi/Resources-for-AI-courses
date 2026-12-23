/* Robot Simulator: everything that can be seen. Robots, objects and rooms for Three.js.
   Units: 1 = 1 cm. The x of the lab is x here, the y of the lab is -z, and up is y.        © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const T = window.THREE,
    RB = window.RoundedBoxGeometry,
    D2R = Math.PI / 180;
  const S = (window.Sim = window.Sim || {});

  // ------------------------------------------------------------ small helpers
  const col = c =>
    Array.isArray(c) ? new T.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, T.SRGBColorSpace) : new T.Color(c);
  const mat = (c, o) => new T.MeshStandardMaterial(Object.assign({ color: col(c), roughness: 0.65, metalness: 0 }, o));
  function mesh(g, m, x, y, z, parent) {
    const o = new T.Mesh(g, m);
    o.position.set(x || 0, y || 0, z || 0);
    o.castShadow = o.receiveShadow = true;
    if (parent) parent.add(o);
    return o;
  }
  const box = (w, h, d, m, x, y, z, p) => mesh(new T.BoxGeometry(w, h, d), m, x, y, z, p);
  const round = (w, h, d, r, m, x, y, z, p) => mesh(new RB(w, h, d, 3, r), m, x, y, z, p);
  const cyl = (r, h, m, x, y, z, p, n, r2) =>
    mesh(new T.CylinderGeometry(r2 === undefined ? r : r2, r, h, n || 24), m, x, y, z, p);
  function rnd(seed) {
    let a = seed >>> 0 || 1;
    return () => {
      a = (a * 1664525 + 1013904223) >>> 0;
      return a / 4294967296;
    };
  }
  function canvas(w, h, draw, repeat) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    draw(c.getContext("2d"), w, h);
    const t = new T.CanvasTexture(c);
    t.colorSpace = T.SRGBColorSpace;
    t.anisotropy = 8;
    if (repeat) {
      t.wrapS = t.wrapT = T.RepeatWrapping;
      t.repeat.set(repeat[0], repeat[1]);
    }
    return t;
  }
  S.dispose = function (o) {
    o.traverse(m => {
      if (m.geometry) m.geometry.dispose();
      if (m.material && !m.material.shared) {
        if (m.material.map) m.material.map.dispose();
        m.material.dispose();
      }
    });
    if (o.parent) o.parent.remove(o);
  };
  const share = m => {
    m.shared = true;
    return m;
  };
  const M = {
    // materials that all robots share
    black: share(mat(0x1b1d20, { roughness: 0.55 })),
    rubber: share(mat(0x17181a, { roughness: 0.95 })),
    steel: share(mat(0xb9c0c6, { metalness: 0.85, roughness: 0.32 })),
    alu: share(mat(0x8d969e, { metalness: 0.8, roughness: 0.38 })),
    dark: share(mat(0x33383e, { metalness: 0.55, roughness: 0.45 })),
    pcb: share(mat(0x0f4a33, { roughness: 0.5 })),
    gold: share(mat(0xd2a748, { metalness: 0.9, roughness: 0.3 })),
    chip: share(mat(0x111214, { roughness: 0.35 })),
    white: share(mat(0xe9ebec, { roughness: 0.5 })),
    blue: share(mat(0x2257b8, { roughness: 0.4 })),
    glass: share(new T.MeshPhysicalMaterial({ color: 0x0a1424, roughness: 0.05, metalness: 0.2, clearcoat: 1 })),
    servo: share(mat(0x24272b, { roughness: 0.42, metalness: 0.15 })),
  };

  // the same arm geometry as jetank_lab.py
  S.ik = function (x, y) {
    const A = 90,
      B = 160,
      c = Math.max(-1, Math.min(1, (x * x + y * y - A * A - B * B) / (2 * A * B))),
      e = -Math.acos(c);
    return [Math.atan2(y, x) - Math.atan2(B * Math.sin(e), A + B * Math.cos(e)), e];
  };

  // ------------------------------------------------------------ the robot
  const PADS = 30,
    TR = 2.75,
    TX = 6.7,
    TLEN = 4 * TX + 2 * Math.PI * TR; // the track is a loop around two wheels
  function onTrack(s, out) {
    // s in cm along the loop -> x, y, angle
    s = ((s % TLEN) + TLEN) % TLEN;
    const L = 2 * TX,
      C = Math.PI * TR;
    if (s < L) {
      out[0] = -TX + s;
      out[1] = 2 * TR;
      out[2] = 0;
    } else if (s < L + C) {
      const a = (s - L) / TR;
      out[0] = TX + TR * Math.sin(a);
      out[1] = TR + TR * Math.cos(a);
      out[2] = -a;
    } else if (s < 2 * L + C) {
      out[0] = TX - (s - L - C);
      out[1] = 0;
      out[2] = -Math.PI;
    } else {
      const a = (s - 2 * L - C) / TR;
      out[0] = -TX - TR * Math.sin(a);
      out[1] = TR - TR * Math.cos(a);
      out[2] = -Math.PI - a;
    }
  }

  S.makeRobot = function (color, name) {
    const g = new T.Group(),
      body = new T.Group();
    g.add(body);
    body.rotation.order = "ZXY";
    const paint = mat(color, { roughness: 0.32, metalness: 0.15 });
    // tracks
    const wheels = [],
      belts = [],
      pad = new T.BoxGeometry(1.25, 0.55, 3.7),
      hub = new T.CylinderGeometry(2.25, 2.25, 3.1, 28),
      road = new T.CylinderGeometry(1.25, 1.25, 3.1, 20);
    for (const s of [-1, 1]) {
      const z = 7.55 * s;
      for (const x of [-TX, TX]) {
        const w = new T.Group();
        w.position.set(x, 0.28 + TR, z);
        body.add(w);
        wheels.push([w, s, 2.25]);
        const h = mesh(hub, M.dark, 0, 0, 0, w);
        h.rotation.x = Math.PI / 2;
        const c = cyl(1.3, 3.5, M.steel, 0, 0, 0, w);
        c.rotation.x = Math.PI / 2;
        for (let k = 0; k < 6; k++) {
          const a = (k * Math.PI) / 3,
            b = cyl(0.3, 3.4, paint, 1.72 * Math.cos(a), 1.72 * Math.sin(a), 0, w, 10);
          b.rotation.x = Math.PI / 2;
        }
      }
      for (const x of [-3.2, 0, 3.2]) {
        const r = mesh(road, M.alu, x, 1.6, z, body);
        r.rotation.x = Math.PI / 2;
      }
      const belt = new T.InstancedMesh(pad, M.rubber, PADS);
      belt.position.set(0, 0.28, z);
      belt.castShadow = true;
      belt.frustumCulled = false;
      body.add(belt);
      belts.push([belt, s]);
      round(13.4, 1.5, 0.7, 0.3, paint, 0, 3.4, z + s * 1.95, body);
    }
    // chassis: two plates, standoffs, battery box
    round(17.4, 0.5, 10.6, 0.22, M.alu, 0, 3.1, 0, body);
    round(17.4, 0.45, 11, 0.2, M.dark, 0, 7.05, 0, body);
    round(12, 2.7, 8.4, 0.5, M.black, -1.2, 4.9, 0, body);
    box(0.12, 1.6, 6, paint, -7.3, 4.9, 0, body);
    for (const x of [-7.8, 7.8]) for (const z of [-4.7, 4.7]) cyl(0.32, 3.6, M.gold, x, 5.1, z, body, 8);
    round(1.1, 2.6, 11.4, 0.5, paint, 9.1, 4.3, 0, body);
    for (const z of [-4, 4]) {
      const l = cyl(
        0.62,
        0.35,
        new T.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff1cf, emissiveIntensity: 1.5 }),
        9.75,
        4.4,
        z,
        body,
        18,
      );
      l.rotation.z = Math.PI / 2;
    }
    // expansion board and Jetson Nano
    box(10.4, 0.22, 9.4, M.pcb, -3, 7.9, 0, body);
    for (const [x, z, w, d] of [
      [1.2, 3, 1.3, 1.3],
      [1.3, -2.6, 1, 1.6],
      [-7.3, 3.2, 0.9, 0.9],
    ])
      box(w, 0.28, d, M.chip, x, 8.14, z, body);
    for (const [x, z] of [
      [0.6, 0.4],
      [1.7, 0.4],
      [-7.4, -2.2],
    ])
      cyl(0.36, 0.8, M.steel, x, 8.4, z, body, 12);
    box(8, 0.2, 7.6, M.pcb, -3.4, 9.15, 0, body);
    for (const x of [-6.9, 0.1]) for (const z of [-3.4, 3.4]) cyl(0.2, 1.1, M.gold, x, 8.6, z, body, 8);
    box(4.6, 0.5, 4.6, M.alu, -3.2, 9.5, 0, body);
    for (let k = 0; k < 11; k++) box(4.6, 1.5, 0.16, M.alu, -3.2, 10.4, -2.2 + k * 0.44, body);
    for (const [z, m, w] of [
      [-2.7, M.steel, 1.6],
      [-0.8, M.blue, 1.3],
      [0.8, M.blue, 1.3],
      [2.7, M.steel, 1.1],
    ])
      box(1.5, 1.25, w, m, -7, 9.9, z, body);
    for (let k = 0; k < 12; k++) box(0.13, 0.55, 0.13, M.gold, -0.3, 9.5, -2.9 + k * 0.52, body);
    for (const z of [-4.5, 4.5]) {
      const a = new T.Group();
      a.position.set(-7.8, 7.4, z);
      a.rotation.set(z > 0 ? 0.3 : -0.3, 0, 0.22);
      body.add(a);
      cyl(0.38, 1.2, M.gold, 0, 0.5, 0, a, 12);
      cyl(0.3, 6.4, M.black, 0, 4.2, 0, a, 12, 0.2);
    }
    const oled = canvas(256, 96, (c, w, h) => {
      c.fillStyle = "#020608";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#9fe8ff";
      c.font = "bold 46px Arial";
      c.textAlign = "center";
      c.fillText(String(name).slice(0, 9), w / 2, 52);
      c.fillRect(24, 70, 208, 6);
    });
    const screen = mesh(new T.PlaneGeometry(4.2, 1.6), new T.MeshBasicMaterial({ map: oled }), -8.78, 5.9, 0, body);
    screen.rotation.y = -Math.PI / 2;
    screen.castShadow = false;
    const led = new T.MeshStandardMaterial({ color: 0x22aa55, emissive: 0x22ff77, emissiveIntensity: 1.4 });
    mesh(new T.SphereGeometry(0.35, 12, 8), led, 2.2, 8.2, -3.9, body);
    // arm
    const base = new T.Group();
    base.position.set(4, 7.3, 0);
    body.add(base);
    cyl(2.7, 0.8, M.black, 0, 0.3, 0, base, 32);
    cyl(2.35, 0.5, M.steel, 0, 0.9, 0, base, 32);
    round(3.6, 3.4, 2.5, 0.3, M.servo, 0, 2.7, 0, base);
    for (const z of [-1.6, 1.6]) round(2.6, 5.2, 0.28, 0.12, M.alu, 0, 3.4, z, base);
    const link = (len, w) => {
      const l = new T.Group();
      for (const s of [-1, 1]) {
        const sh = new T.Shape();
        sh.absarc(0, 0, 1.25, Math.PI / 2, Math.PI * 1.5);
        sh.lineTo(len, -0.95);
        sh.absarc(len, 0, 0.95, -Math.PI / 2, Math.PI / 2);
        sh.lineTo(0, 1.25);
        const hole = new T.Path();
        hole.moveTo(len * 0.3, -0.45);
        hole.lineTo(len * 0.72, -0.38);
        hole.absarc(len * 0.72, 0, 0.38, -Math.PI / 2, Math.PI / 2);
        hole.lineTo(len * 0.3, 0.45);
        hole.absarc(len * 0.3, 0, 0.45, Math.PI / 2, Math.PI * 1.5);
        sh.holes.push(hole);
        mesh(
          new T.ExtrudeGeometry(sh, {
            depth: 0.24,
            bevelEnabled: true,
            bevelSize: 0.06,
            bevelThickness: 0.05,
            bevelSegments: 2,
            curveSegments: 14,
          }),
          paint,
          0,
          0,
          s * w - 0.12,
          l,
        );
        const j = cyl(0.62, 0.3, M.steel, 0, 0, s * (w + 0.3), l, 18);
        j.rotation.x = Math.PI / 2;
      }
      return l;
    };
    const L1 = link(9, 1.95),
      L2 = link(12.2, 1.45);
    L1.position.set(4, 12, 0);
    body.add(L1);
    L2.position.set(9, 0, 0);
    L1.add(L2);
    round(3.6, 1.9, 2.2, 0.25, M.servo, 8.3, 0.1, 0, L1);
    round(3.2, 2, 2.1, 0.25, M.servo, 11.3, 0, 0, L2);
    const wrist = new T.Group();
    wrist.position.set(13, 0, 0);
    L2.add(wrist);
    round(1.2, 1.5, 5.4, 0.25, M.dark, 0.2, 0, 0, wrist);
    const claw = new T.Shape();
    claw.moveTo(0, -0.5);
    claw.lineTo(3.2, -0.42);
    claw.quadraticCurveTo(4.9, -0.3, 5.2, 0.5);
    claw.lineTo(4.7, 0.62);
    claw.quadraticCurveTo(4.2, 0.25, 3, 0.25);
    claw.lineTo(0, 0.5);
    claw.closePath();
    const clawG = new T.ExtrudeGeometry(claw, {
      depth: 1.2,
      bevelEnabled: true,
      bevelSize: 0.08,
      bevelThickness: 0.08,
      bevelSegments: 2,
    });
    const fingers = [-1, 1].map(s => {
      const f = new T.Group();
      wrist.add(f);
      const m = mesh(clawG, M.steel, 0.6, 0, 0, f);
      m.rotation.x = s > 0 ? -Math.PI / 2 : Math.PI / 2;
      m.position.y = s > 0 ? -0.6 : 0.6;
      box(3, 1.3, 0.16, M.rubber, 3.1, 0, -s * 0.3, f);
      return [f, s];
    });
    // camera head
    const neck = new T.Group();
    neck.position.set(8.2, 7.2, 0);
    body.add(neck);
    cyl(0.7, 1.6, M.dark, 0, 0.8, 0, neck, 18);
    for (const z of [-1.85, 1.85]) round(1.3, 2.6, 0.22, 0.1, M.alu, 0, 2.6, z, neck);
    box(1, 0.25, 3.8, M.alu, 0, 1.6, 0, neck);
    const head = new T.Group();
    head.position.set(0, 2.8, 0);
    neck.add(head);
    round(1.7, 2.5, 3.3, 0.35, M.black, 0, 0, 0, head);
    const barrel = cyl(0.95, 1.1, M.dark, 1.2, 0, 0, head, 28);
    barrel.rotation.z = Math.PI / 2;
    const ring = mesh(new T.TorusGeometry(0.95, 0.12, 10, 30), paint, 1.75, 0, 0, head);
    ring.rotation.y = Math.PI / 2;
    const lens = mesh(new T.SphereGeometry(0.78, 24, 14, 0, Math.PI * 2, 0, Math.PI / 2), M.glass, 1.62, 0, 0, head);
    lens.rotation.z = -Math.PI / 2;
    lens.scale.y = 0.5;
    const o = new T.Object3D(),
      p = [0, 0, 0];
    g.userData = { head, neck, wheels: 0 };
    let lastL = null,
      lastR = null;
    g.pose = function (s) {
      g.position.set(s.x, s.z, -s.y);
      g.rotation.y = s.h * D2R;
      body.rotation.z = s.pitch * D2R;
      body.rotation.x = -s.roll * D2R;
      const a = S.ik(s.ax, s.ay);
      L1.rotation.z = a[0];
      L2.rotation.z = a[1];
      for (const [f, k] of fingers) f.position.z = k * (0.35 + s.g * 3.5);
      neck.rotation.y = s.pan * D2R;
      head.rotation.z = s.tilt * D2R;
      led.emissive.setHex(s.moving ? 0xffa028 : 0x22ff77);
      if (s.dl !== lastL || s.dr !== lastR) {
        for (const [b, side] of belts) {
          const d = side < 0 ? s.dl : s.dr;
          for (let k = 0; k < PADS; k++) {
            onTrack((k * TLEN) / PADS + d, p);
            o.position.set(p[0], p[1], 0);
            o.rotation.z = p[2];
            o.updateMatrix();
            b.setMatrixAt(k, o.matrix);
          }
          b.instanceMatrix.needsUpdate = true;
        }
        for (const [w, side, r] of wheels) w.rotation.z = -(side < 0 ? s.dl : s.dr) / r;
        lastL = s.dl;
        lastR = s.dr;
      }
    };
    return g;
  };

  // ------------------------------------------------------------ objects
  const wood = (seed, tone) =>
    canvas(256, 256, (c, w, h) => {
      const r = rnd(seed),
        k = tone || [156, 112, 66];
      for (let i = 0; i < 4; i++) {
        const f = 0.86 + r() * 0.25;
        c.fillStyle = `rgb(${k.map(v => (v * f) | 0)})`;
        c.fillRect(0, i * 64, w, 64);
        c.strokeStyle = `rgba(60,35,12,.16)`;
        for (let j = 0; j < 7; j++) {
          c.beginPath();
          const y = i * 64 + r() * 64;
          c.moveTo(0, y);
          c.bezierCurveTo(80, y + r() * 9 - 4, 170, y + r() * 9 - 4, 256, y);
          c.stroke();
        }
        c.fillStyle = "rgba(40,22,8,.55)";
        c.fillRect(0, i * 64, w, 2);
      }
    });
  const concrete = (seed, base) =>
    canvas(256, 256, (c, w, h) => {
      const r = rnd(seed);
      c.fillStyle = base || "#a9acaf";
      c.fillRect(0, 0, w, h);
      for (let i = 0; i < 1500; i++) {
        c.fillStyle = r() < 0.5 ? "rgba(255,255,255,.05)" : "rgba(0,0,0,.05)";
        const s = 1 + r() * 5;
        c.fillRect(r() * w, r() * h, s, s);
      }
    });
  const SHOE = [
    [8, 56],
    [58, 50],
    [74, 88],
    [128, 104],
    [154, 126],
    [154, 138],
    [8, 138],
  ];
  const extrude = (pts, w, d, m, flip) => {
    const xs = pts.map(p => p[0]),
      ys = pts.map(p => p[1]),
      x0 = Math.min(...xs),
      k = w / (Math.max(...xs) - x0),
      y1 = Math.max(...ys),
      s = new T.Shape();
    pts.forEach((p, i) => s[i ? "lineTo" : "moveTo"]((p[0] - x0) * k - w / 2, (y1 - p[1]) * k));
    s.closePath();
    const g = new T.ExtrudeGeometry(s, {
      depth: d,
      bevelEnabled: true,
      bevelSize: 0.3,
      bevelThickness: 0.3,
      bevelSegments: 3,
    });
    g.translate(0, 0, -d / 2);
    return mesh(g, m);
  };

  S.makeThing = function (o) {
    const g = new T.Group(),
      c = o.color || [150, 152, 156];
    let spin = null;
    switch (o.kind) {
      case "cube": {
        const m = round(o.w, o.h, o.d, o.w * 0.09, mat(c, { roughness: 0.42 }), 0, o.h / 2, 0, g);
        m.name = "cube";
        break;
      }
      case "can": {
        cyl(o.r, o.h * 0.9, mat(c, { roughness: 0.35 }), 0, o.h / 2, 0, g, 36);
        for (const y of [0.025, 0.975]) cyl(o.r * 1.02, o.h * 0.05, M.steel, 0, o.h * y, 0, g, 36);
        cyl(o.r * 1.005, o.h * 0.22, M.white, 0, o.h * 0.52, 0, g, 36);
        break;
      }
      case "ball": {
        const t = canvas(256, 128, (x, w, h) => {
          x.fillStyle = `rgb(${c})`;
          x.fillRect(0, 0, w, h);
          x.fillStyle = "rgba(255,255,255,.88)";
          x.fillRect(0, h * 0.44, w, h * 0.12);
          x.fillRect(0, 0, w, 7);
          x.fillRect(0, h - 7, w, 7);
        });
        spin = mesh(
          new T.SphereGeometry(o.r, 36, 24),
          new T.MeshStandardMaterial({ map: t, roughness: 0.32 }),
          0,
          o.r,
          0,
          g,
        );
        break;
      }
      case "box": {
        const crate = c[0] > c[2] + 30 && c[0] < 190,
          m = new T.MeshStandardMaterial(
            crate ? { map: wood(7, c), roughness: 0.8 } : { color: col(c), roughness: 0.55 },
          );
        round(o.w, o.h, o.d, 0.35, m, 0, o.h / 2, 0, g);
        if (crate && Math.min(o.w, o.d, o.h) > 7) {
          const e = mat(
            c.map(v => v * 0.72),
            { roughness: 0.8 },
          );
          for (const y of [0.7, o.h - 0.7]) {
            for (const s of [-1, 1]) {
              box(o.w + 0.5, 1.4, 0.4, e, 0, y, s * (o.d / 2 + 0.06), g);
              box(0.4, 1.4, o.d + 0.5, e, s * (o.w / 2 + 0.06), y, 0, g);
            }
          }
          for (const a of [-1, 1])
            for (const b of [-1, 1])
              box(1.4, o.h - 0.1, 1.4, e, a * (o.w / 2 - 0.45), o.h / 2, b * (o.d / 2 - 0.45), g);
        }
        break;
      }
      case "wall": {
        const m = mat(c, { roughness: 0.6 });
        box(o.w, o.h, o.d, m, 0, o.h / 2, 0, g);
        box(o.w + 0.15, 0.7, o.d + 0.5, M.alu, 0, o.h + 0.1, 0, g);
        box(o.w + 0.1, 1.4, o.d + 0.12, M.dark, 0, 0.7, 0, g);
        break;
      }
      case "tunnel": {
        const w2 = o.d / 2,
          H = o.clearance,
          s = new T.Shape(),
          t = 3;
        s.moveTo(-w2 - t, 0);
        s.lineTo(-w2 - t, H * 0.72);
        s.quadraticCurveTo(-w2 - t, H + t, -w2 * 0.5, H + t);
        s.lineTo(w2 * 0.5, H + t);
        s.quadraticCurveTo(w2 + t, H + t, w2 + t, H * 0.72);
        s.lineTo(w2 + t, 0);
        s.lineTo(w2, 0);
        s.lineTo(w2, H - 5);
        s.quadraticCurveTo(w2, H, w2 - 5, H);
        s.lineTo(-w2 + 5, H);
        s.quadraticCurveTo(-w2, H, -w2, H - 5);
        s.lineTo(-w2, 0);
        s.closePath();
        const e = new T.ExtrudeGeometry(s, { depth: o.w, bevelEnabled: false, curveSegments: 18 }),
          tex = concrete(5);
        tex.wrapS = tex.wrapT = T.RepeatWrapping;
        tex.repeat.set(0.03, 0.03);
        const m = mesh(
          e,
          new T.MeshStandardMaterial({
            map: tex,
            color: col(c.map(v => Math.min(255, v * 1.45))),
            roughness: 0.85,
            side: T.DoubleSide,
          }),
          -o.w / 2,
          0,
          0,
          g,
        );
        m.rotation.y = Math.PI / 2;
        const hz = canvas(512, 32, (x, w, h) => {
          x.fillStyle = "#f2c037";
          x.fillRect(0, 0, w, h);
          x.fillStyle = "#1c1c1e";
          for (let i = -1; i < 17; i++) {
            x.beginPath();
            x.moveTo(i * 32, h);
            x.lineTo(i * 32 + 16, h);
            x.lineTo(i * 32 + 32, 0);
            x.lineTo(i * 32 + 16, 0);
            x.fill();
          }
        });
        for (const s of [-1, 1]) {
          const p = mesh(
            new T.PlaneGeometry(o.d - 2, 1.7),
            new T.MeshStandardMaterial({ map: hz, roughness: 0.6 }),
            s * (o.w / 2 + 0.06),
            H + 1.3,
            0,
            g,
          );
          p.rotation.y = (s * Math.PI) / 2;
          p.castShadow = false;
        }
        const lamp = new T.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff0d0, emissiveIntensity: 1.6 });
        for (let x = -o.w / 2 + 9; x < o.w / 2 - 4; x += 16) {
          const l = box(6, 0.35, 1.4, lamp, x, H - 0.25, 0, g);
          l.castShadow = false;
        }
        break;
      }
      case "ramp":
      case "platform": {
        const L = o.w / 2,
          s = new T.Shape();
        s.moveTo(-L, 0);
        s.lineTo(L, 0);
        s.lineTo(L, o.h);
        if (o.kind == "platform") s.lineTo(-L, o.h);
        s.closePath();
        const e = new T.ExtrudeGeometry(s, { depth: o.d, bevelEnabled: false });
        e.translate(0, 0, -o.d / 2);
        mesh(e, mat(c, { roughness: 0.7 }), 0, 0, 0, g);
        const len = o.kind == "ramp" ? Math.hypot(o.w, o.h) : o.w,
          top = canvas(256, 256, (x, w, h) => {
            x.fillStyle = "#3b4046";
            x.fillRect(0, 0, w, h);
            const r = rnd(3);
            for (let i = 0; i < 2600; i++) {
              x.fillStyle = `rgba(255,255,255,${r() * 0.09})`;
              x.fillRect(r() * w, r() * h, 2, 2);
            }
            x.fillStyle = "#f2c037";
            x.fillRect(0, 0, w, 9);
            x.fillRect(0, h - 9, w, 9);
            if (o.kind == "ramp") {
              x.fillStyle = "rgba(255,255,255,.75)";
              for (const u of [58, 128, 198]) {
                x.beginPath();
                x.moveTo(u - 14, h / 2 - 30);
                x.lineTo(u + 14, h / 2);
                x.lineTo(u - 14, h / 2 + 30);
                x.lineTo(u - 2, h / 2 + 30);
                x.lineTo(u + 26, h / 2);
                x.lineTo(u - 2, h / 2 - 30);
                x.fill();
              }
            }
          });
        const p = mesh(
          new T.PlaneGeometry(len, o.d - 0.2),
          new T.MeshStandardMaterial({ map: top, roughness: 0.95 }),
          0,
          (o.kind == "ramp" ? o.h / 2 : o.h) + 0.08,
          0,
        );
        p.castShadow = false;
        p.rotation.x = -Math.PI / 2;
        const k = new T.Group();
        k.rotation.z = 0;
        p.position.y = 0.08;
        k.add(p);
        k.position.y = o.kind == "ramp" ? o.h / 2 : o.h;
        if (o.kind == "ramp") k.rotation.z = Math.atan2(o.h, o.w);
        g.add(k);
        break;
      }
      case "tree": {
        const H = o.height || o.h,
          r = rnd(Math.round(o.x * 7 + o.y * 13) + 5);
        cyl(H * 0.055, H * 0.6, mat(0x6b4a2e, { roughness: 0.95 }), 0, H * 0.3, 0, g, 10, H * 0.032);
        cyl(H * 0.2, H * 0.035, mat(0x4a3626, { roughness: 1 }), 0, H * 0.016, 0, g, 28);
        for (let i = 0; i < 9; i++) {
          const q = i == 0 ? H * 0.2 : H * (0.11 + r() * 0.06),
            a = r() * 6.28,
            d = i == 0 ? 0 : H * (0.08 + r() * 0.09),
            ge = new T.IcosahedronGeometry(q, 2),
            pos = ge.attributes.position;
          for (let k = 0; k < pos.count; k++) {
            const x = pos.getX(k),
              y = pos.getY(k),
              z = pos.getZ(k),
              n = 1 + 0.13 * Math.sin(x * 2.3 + i) * Math.cos(z * 2.1 + y * 1.7);
            pos.setXYZ(k, x * n, y * n, z * n);
          }
          ge.computeVertexNormals();
          mesh(
            ge,
            mat([44 + r() * 34, 108 + r() * 44, 50 + r() * 22], { roughness: 0.9, flatShading: true }),
            d * Math.cos(a),
            H * (0.7 + (i ? (r() - 0.4) * 0.3 : 0.02)),
            d * Math.sin(a),
            g,
          );
        }
        break;
      }
      case "cone": {
        const m = mat(c, { roughness: 0.5 });
        round(o.r * 2.1, 0.7, o.r * 2.1, 0.25, m, 0, 0.35, 0, g);
        const f = y => o.r * 0.78 * (1 - y / o.h) + 0.35;
        const ring = (a, b, q) => cyl(f(a), b - a, q, 0, (a + b) / 2, 0, g, 32, f(b));
        ring(0.7, o.h * 0.4, m);
        ring(o.h * 0.4, o.h * 0.62, M.white);
        ring(o.h * 0.62, o.h, m);
        break;
      }
      case "picture":
        thingFromCourse(o, g);
        break;
      default:
        box(5, 5, 5, mat(c), 0, 2.5, 0, g);
    }
    g.userData.spin = spin;
    return g;
  };

  /* The objects of the class activities. Chair, shoe, ball and cards are solid here. A hand stays a picture. */
  function thingFromCourse(o, g) {
    const y = o.base || 0,
      w = o.w,
      c = o.color || [40, 40, 44];
    if (o.what == "ball") {
      const b = new T.Mesh(new T.SphereGeometry(w / 2, 36, 24), mat(c, { roughness: 0.35 }));
      b.position.y = y + w / 2;
      b.castShadow = true;
      g.add(b);
      if (y > 1) cyl(0.35, y, M.alu, 0, y / 2, 0, g, 10);
    } else if (o.what == "chair") {
      const m = new T.MeshStandardMaterial({ map: wood(11, [168, 104, 54]), roughness: 0.7 }),
        h = o.h,
        s = h * 0.58,
        a = w * 0.46;
      for (const x of [-1, 1])
        for (const z of [-1, 1]) box(w * 0.11, x < 0 ? h : s, w * 0.11, m, x * a, (x < 0 ? h : s) / 2, z * a * 0.85, g);
      round(w * 1.02, w * 0.12, w * 0.92, 0.3, m, 0, s, 0, g);
      for (const k of [0.72, 0.86, 0.97]) box(w * 0.08, h * 0.07, w * 0.8, m, -a, h * k, 0, g);
      g.userData.face = true;
    } else if (o.what == "shoe") {
      const m = extrude(SHOE, w, w * 0.28, mat(0x2f2c33, { roughness: 0.6 }), 1);
      m.position.y = w * 0.13;
      g.add(m);
      round(w * 1.04, w * 0.13, w * 0.36, 0.5, mat(0x96302a), 0, w * 0.07, 0, g);
      for (let k = 0; k < 3; k++) {
        const l = box(w * 0.1, 0.35, w * 0.3, M.white, w * (-0.02 + k * 0.1), w * (0.42 - k * 0.06), 0, g);
        l.rotation.z = -0.35;
      }
      g.userData.face = true;
    } else if (o.img) {
      const t = new T.TextureLoader().load(o.img);
      t.colorSpace = T.SRGBColorSpace;
      const p = new T.Mesh(
        new T.PlaneGeometry(w, o.h),
        new T.MeshStandardMaterial({ map: t, alphaTest: 0.4, side: T.DoubleSide, roughness: 0.8 }),
      );
      p.position.y = y + o.h / 2;
      p.castShadow = true;
      g.add(p);
      g.userData.face = true;
      g.userData.flat = true;
      if (o.what != "hand") {
        cyl(0.3, y + 1, M.alu, 0, y / 2, -0.3, g, 10);
      }
    } else box(w, w, 0.6, mat(c), 0, y + w / 2, 0, g);
  }

  // ------------------------------------------------------------ rooms
  const THEMES = {
    lab: {
      sky: [0xdfe7ec, 0xf6f8f9],
      floor: "#c9cdd0",
      arena: "#b9bdc1",
      line: "rgba(60,72,84,.30)",
      ink: "#4a5762",
      sun: 2.6,
      hemi: 0.55,
      env: 0.75,
      wall: 0xf1f3f4,
      fog: 0xe4eaee,
    },
    warehouse: {
      sky: [0xb9bdbf, 0xd8d6cf],
      floor: "#8f908e",
      arena: "#a4a39e",
      line: "rgba(50,48,40,.34)",
      ink: "#3f3d36",
      sun: 2.3,
      hemi: 0.5,
      env: 0.55,
      wall: 0xd9d5c9,
      fog: 0xc6c6c2,
    },
    garden: {
      sky: [0x8fc4ec, 0xe6f3fb],
      floor: "#7fa65c",
      arena: "#93b56c",
      line: "rgba(30,60,20,.25)",
      ink: "#2d4a1e",
      sun: 3.4,
      hemi: 0.8,
      env: 0.6,
      wall: 0xe4d6bb,
      fog: 0xd3e8f4,
    },
    night: {
      sky: [0x0b1120, 0x1a2438],
      floor: "#20262f",
      arena: "#39424d",
      line: "rgba(150,190,230,.26)",
      ink: "#a9c3dc",
      sun: 1.1,
      hemi: 0.25,
      env: 0.22,
      wall: 0x59636f,
      fog: 0x131b2a,
    },
  };
  S.THEMES = THEMES;
  S.makeRoom = function (size, theme, zones) {
    const g = new T.Group(),
      th = THEMES[theme] || THEMES.lab,
      W = size[0],
      H = size[1],
      r = rnd(9);
    g.userData.theme = th;
    // the arena floor, with a scale at its edges
    const px = Math.min(8, 2048 / Math.max(W, H)),
      tex = canvas(Math.round(W * px), Math.round(H * px), (c, w, h) => {
        c.fillStyle = th.arena;
        c.fillRect(0, 0, w, h);
        for (let i = 0; i < 5200; i++) {
          c.fillStyle = r() < 0.5 ? "rgba(255,255,255,.045)" : "rgba(0,0,0,.04)";
          const s = 1 + r() * (theme == "garden" ? 9 : 4);
          c.fillRect(r() * w, r() * h, s, theme == "garden" ? 2 : s);
        }
        c.strokeStyle = th.line;
        c.lineWidth = px * 0.35;
        c.beginPath();
        for (let x = 30; x < W; x += 30) {
          c.moveTo(x * px, 0);
          c.lineTo(x * px, h);
        }
        for (let y = 30; y < H; y += 30) {
          c.moveTo(0, h - y * px);
          c.lineTo(w, h - y * px);
        }
        c.stroke();
        for (const z of zones || []) {
          const a = [(z.x - z.w / 2) * px, h - (z.y + z.d / 2) * px, z.w * px, z.d * px];
          c.fillStyle = `rgba(${z.color},.38)`;
          c.fillRect(...a);
          c.strokeStyle = `rgb(${z.color})`;
          c.lineWidth = px * 1.1;
          c.setLineDash([px * 4, px * 2.4]);
          c.strokeRect(a[0] + px * 0.6, a[1] + px * 0.6, a[2] - px * 1.2, a[3] - px * 1.2);
          c.setLineDash([]);
          if (z.name && !/^zone \d+$/.test(z.name)) {
            c.fillStyle = theme == "night" ? "#fff" : "#20303a";
            c.font = `600 ${px * Math.min(7, (z.w / z.name.length) * 1.4)}px Arial`;
            c.textAlign = "center";
            c.fillText(z.name, z.x * px, h - z.y * px + px * 2);
          }
        }
        c.fillStyle = th.ink;
        c.font = `600 ${px * 4.4}px Arial`;
        c.textAlign = "center";
        for (let x = 30; x < W; x += 30) c.fillText(x, x * px, h - px * 2.4);
        c.textAlign = "left";
        for (let y = 30; y < H; y += 30) c.fillText(y, px * 1.6, h - y * px + px * 1.5);
      });
    const f = mesh(
      new T.PlaneGeometry(W, H),
      new T.MeshStandardMaterial({ map: tex, roughness: theme == "garden" ? 0.95 : 0.55, metalness: 0 }),
      W / 2,
      0,
      -H / 2,
      g,
    );
    f.rotation.x = -Math.PI / 2;
    f.castShadow = false;
    f.name = "floor";
    // walls: seen only from inside, so that they never hide the scene
    const wm = new T.MeshStandardMaterial({ color: th.wall, roughness: 0.7 }),
      tape = new T.MeshStandardMaterial({ color: 0x235fc8, roughness: 0.5 }),
      rail = theme == "garden" ? mat(0x9a7448, { roughness: 0.9 }) : M.alu,
      hh = 20;
    for (const [w, x, z, a] of [
      [W, W / 2, -H, 0],
      [W, W / 2, 0, Math.PI],
      [H, 0, -H / 2, Math.PI / 2],
      [H, W, -H / 2, -Math.PI / 2],
    ]) {
      for (const [h, y, m, d] of [
        [hh, hh / 2, wm, 0],
        [4, 2, tape, 0.12],
      ]) {
        const p = mesh(new T.PlaneGeometry(w, h), m, x + Math.sin(a) * d, y, z + Math.cos(a) * d, g);
        p.rotation.y = a;
        p.castShadow = false;
      }
      const top = round(w + 3, 1.2, 1.8, 0.4, rail, x - Math.sin(a) * 0.9, hh + 0.4, z - Math.cos(a) * 0.9, g);
      top.rotation.y = a;
      const foot = box(w + 3, 0.5, 1.5, rail, x - Math.sin(a) * 0.9, 0.25, z - Math.cos(a) * 0.9, g);
      foot.rotation.y = a;
    }
    for (const x of [-0.9, W + 0.9])
      for (const z of [0.9, -H - 0.9])
        round(2.8, hh + 2.4, 2.8, 0.5, theme == "garden" ? rail : M.dark, x, hh / 2 + 0.8, z, g);
    // the big room around it
    const big = mesh(
      new T.CircleGeometry(900, 64),
      new T.MeshStandardMaterial({ color: new T.Color(th.floor), roughness: 0.8 }),
      W / 2,
      -0.6,
      -H / 2,
      g,
    );
    big.rotation.x = -Math.PI / 2;
    big.castShadow = false;
    const sky = mesh(
      new T.SphereGeometry(1500, 32, 16),
      new T.ShaderMaterial({
        side: T.BackSide,
        depthWrite: false,
        fog: false,
        uniforms: { a: { value: new T.Color(th.sky[0]) }, b: { value: new T.Color(th.sky[1]) } },
        vertexShader:
          "varying float h;void main(){h=normalize(position).y;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
        fragmentShader:
          "varying float h;uniform vec3 a,b;void main(){gl_FragColor=vec4(mix(b,a,smoothstep(0.,.5,h)),1.);\n#include <colorspace_fragment>\n}",
      }),
      W / 2,
      0,
      -H / 2,
      g,
    );
    sky.castShadow = sky.receiveShadow = false;
    const props = new T.Group();
    g.add(props);
    g.userData.props = props;
    (theme == "garden" ? garden : theme == "warehouse" ? racks : bench)(props, W, H, theme, r);
    return g;
  };
  function bench(p, W, H, theme, r) {
    const top = mat(theme == "night" ? 0x3b3f45 : 0xe3d7c3, { roughness: 0.5 }),
      leg = M.dark,
      white = mat(theme == "night" ? 0x4a525c : 0xf4f5f6);
    const table = (x, z, w, d, a) => {
      const g = new T.Group();
      g.position.set(x, 0, z);
      g.rotation.y = a || 0;
      p.add(g);
      round(w, 3, d, 0.8, top, 0, 73, 0, g);
      for (const i of [-1, 1]) for (const k of [-1, 1]) box(4, 72, 4, leg, i * (w / 2 - 6), 36, k * (d / 2 - 6), g);
      return g;
    };
    const a = table(W / 2, -H - 95, 200, 62);
    for (const [x, c] of [
      [-48, "#0d2733"],
      [22, "#11202b"],
    ]) {
      round(54, 32, 2, 0.8, M.black, x, 98, -10, a);
      const t = canvas(256, 150, (q, w, h) => {
        q.fillStyle = c;
        q.fillRect(0, 0, w, h);
        q.fillStyle = "#58c1d8";
        for (let i = 0; i < 9; i++) q.fillRect(14 + (i % 3) * 10, 14 + i * 14, 40 + r() * 130, 5);
        q.strokeStyle = "#f0914a";
        q.lineWidth = 3;
        q.beginPath();
        for (let i = 0; i < 12; i++) q.lineTo(120 + i * 11, 90 - Math.sin(i * 0.8) * 24 - i * 2);
        q.stroke();
      });
      const s = mesh(new T.PlaneGeometry(51, 29), new T.MeshBasicMaterial({ map: t }), x, 98, -8.9, a);
      s.castShadow = false;
      box(6, 10, 3, M.dark, x, 79, -11, a);
      round(20, 1.2, 14, 0.5, M.dark, x, 75, -10, a);
    }
    round(30, 16, 18, 1.5, mat(0xb5342b, { roughness: 0.4 }), 76, 82.5, 0, a);
    box(14, 2, 2, M.dark, 76, 92, 0, a);
    round(44, 1.6, 15, 0.5, white, -14, 75.3, 14, a);
    const b = table(-105, -H * 0.55, 150, 60, Math.PI / 2);
    for (let k = 0; k < 4; k++)
      round(
        18,
        14,
        24,
        1,
        mat([0x2f6f8f, 0xd08a2e, 0x4f8a52, 0x8a5fa3][k], { roughness: 0.6 }),
        -52 + k * 31,
        81.5,
        0,
        b,
      );
    const board = new T.Group();
    board.position.set(W + 125, 0, -H * 0.6);
    board.rotation.y = -Math.PI / 2 + 0.12;
    p.add(board);
    round(150, 90, 3, 1, M.alu, 0, 128, 0, board);
    const wt = canvas(512, 300, (q, w, h) => {
      q.fillStyle = theme == "night" ? "#8d99a5" : "#fdfdfc";
      q.fillRect(0, 0, w, h);
      q.strokeStyle = "#1f4e5f";
      q.fillStyle = "#1f4e5f";
      q.lineWidth = 4;
      q.font = "bold 30px Arial";
      ["sense", "think", "act"].forEach((s, i) => {
        q.strokeRect(36 + i * 158, 70, 120, 64);
        q.fillText(s, 96 + i * 158 - q.measureText(s).width / 2, 112);
        if (i < 2) {
          q.beginPath();
          q.moveTo(160 + i * 158, 102);
          q.lineTo(188 + i * 158, 102);
          q.stroke();
        }
      });
      q.strokeStyle = "#c2571a";
      q.beginPath();
      q.moveTo(412, 142);
      q.bezierCurveTo(400, 260, 110, 260, 96, 146);
      q.stroke();
    });
    const w = mesh(
      new T.PlaneGeometry(144, 84),
      new T.MeshStandardMaterial({ map: wt, roughness: 0.3 }),
      0,
      128,
      1.7,
      board,
    );
    w.castShadow = false;
    for (const s of [-1, 1]) box(4, 172, 4, M.dark, s * 70, 86, -3, board);
    {
      // the SenSym banner
      const t = canvas(660, 554, (q, w, h) => {
        q.fillStyle = "#fff";
        q.fillRect(0, 0, w, h);
        const c = q.createLinearGradient(60, 0, 600, 0);
        [
          ["#0097a7", 0],
          ["#4f7bbd", 0.4],
          ["#8d5fa8", 0.55],
          ["#cf4a86", 0.78],
          ["#ef5b52", 1],
        ].forEach(([k, v]) => c.addColorStop(v, k));
        q.fillStyle = c;
        q.font = "150px Georgia, 'Times New Roman', serif";
        q.textAlign = "center";
        q.fillText("SenSym", w / 2, 300);
        q.font = "34px Arial, sans-serif";
        q.fillStyle = "#4b4a6b";
        q.fillText("The opposite of a black box", w / 2, 390);
      });
      for (const i of [-1, 1]) box(3, 104, 3, leg, 128 + i * 30, 52, 0, board);
      round(76, 64, 2.4, 1, mat(0xffffff, { roughness: 0.5 }), 128, 132, 0, board);
      const s = mesh(
        new T.PlaneGeometry(66, 55.4),
        new T.MeshBasicMaterial({ map: t, color: theme == "night" ? 0x8a93a0 : 0xffffff }),
        128,
        132,
        1.4,
        board,
      );
      s.castShadow = false;
    }
    for (const [x, z] of [
      [-95, -H - 100],
      [W + 100, -H - 95],
    ])
      plant(p, x, z, r);
  }
  function plant(p, x, z, r) {
    cyl(17, 34, mat(0xd9d4cb), x, 17, z, p, 32, 21);
    const m = mat(0x3d7a47, { roughness: 0.8, side: T.DoubleSide });
    for (let i = 0; i < 16; i++) {
      const l = mesh(new T.SphereGeometry(6, 8, 6), m, x, 60, z, p);
      const a = i * 2.4;
      l.scale.set(0.45, 5.4 + r() * 2.4, 1.1);
      l.position.set(x + Math.cos(a) * 15, 60 + r() * 14, z + Math.sin(a) * 15);
      l.rotation.set(Math.sin(a) * 0.5, -a, -Math.cos(a) * 0.5);
    }
  }
  function racks(p, W, H, theme, r) {
    const post = mat(0x2b5fa5, { roughness: 0.5 }),
      beam = mat(0xd9772b, { roughness: 0.5 }),
      tones = [
        [178, 134, 86],
        [160, 118, 74],
        [196, 156, 108],
      ];
    for (const [x, z, a, n] of [
      [W / 2, -H - 120, 0, 3],
      [-130, -H / 2, Math.PI / 2, 2],
      [W + 130, -H / 2, -Math.PI / 2, 2],
    ]) {
      const g = new T.Group();
      g.position.set(x, 0, z);
      g.rotation.y = a;
      p.add(g);
      for (let i = 0; i <= n; i++) for (const d of [-22, 22]) box(5, 200, 5, post, (i - n / 2) * 110, 100, d, g);
      for (let k = 0; k < 3; k++)
        for (let i = 0; i < n; i++) {
          const cx = (i - n / 2 + 0.5) * 110,
            y = 12 + k * 66;
          for (const d of [-22, 22]) box(108, 6, 3, beam, cx, y, d, g);
          box(106, 2, 44, M.alu, cx, y + 3, 0, g);
          for (let q = 0; q < 3; q++)
            if (r() < 0.82) {
              const s = 22 + r() * 9,
                h = 18 + r() * 26;
              round(
                s,
                h,
                32,
                0.6,
                mat(tones[(i + q + k) % 3], { roughness: 0.9 }),
                cx - 34 + q * 34,
                y + 4 + h / 2,
                0,
                g,
              );
            }
        }
    }
  }
  function garden(p, W, H, theme, r) {
    for (let i = 0; i < 26; i++) {
      const a = (i / 26) * 6.28 + r() * 0.15,
        d = 330 + r() * 260,
        t = S.makeThing({ kind: "tree", x: i * 9, y: i * 5, h: 150, height: 130 + r() * 120 });
      t.position.set(W / 2 + Math.cos(a) * d, -1, -H / 2 + Math.sin(a) * d);
      p.add(t);
    }
    const m = mat(0xf3efe6, { roughness: 0.8 });
    for (let k = 0; k < 22; k++) {
      box(7, 62, 2.5, m, W / 2 - 230 + k * 22, 31, -H - 150, p);
    }
    for (const y of [18, 48]) box(480, 6, 2, m, W / 2, y, -H - 152, p);
  }
})();
