/* Robot Simulator: the 3D view. Cameras, playback, the map with positions, and the action display.   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const T = window.THREE,
    S = window.Sim,
    $ = i => document.getElementById(i),
    D2R = Math.PI / 180;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)),
    wrap = a => ((((a + 540) % 360) + 360) % 360) - 180;
  const css = c => `rgb(${c[0]},${c[1]},${c[2]})`;
  const canvas = $("c"),
    ren = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  ren.autoClear = false;
  ren.toneMapping = T.ACESFilmicToneMapping;
  ren.toneMappingExposure = 1.02;
  ren.shadowMap.enabled = true;
  ren.shadowMap.type = T.PCFSoftShadowMap;
  ren.shadowMap.autoUpdate = false;
  const scene = new T.Scene(),
    pm = new T.PMREMGenerator(ren);
  scene.environment = pm.fromScene(new window.RoomEnvironment(), 0.04).texture;
  const hemi = new T.HemisphereLight(0xffffff, 0x8d8a84, 0.6),
    sun = new T.DirectionalLight(0xfff4e4, 2.6);
  scene.add(hemi, sun, sun.target);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.35;
  sun.shadow.radius = 4;
  const lamps = new T.Group();
  scene.add(lamps);

  // ------------------------------------------------------------ what is on the stage
  const V = (S.view = {
    run: null,
    t: 0,
    playing: false,
    speed: 1,
    name: "orbit",
    robot: 0,
    paths: true,
    labels: true,
    inset: true,
    map: true,
    director: true,
    fast: false,
    wake: 0,
    live: null,
  });
  let room = null,
    roomKey = "",
    bots = [],
    things = [],
    trails = [],
    size = [240, 180];
  const wake = ms => {
    V.wake = Math.max(V.wake, performance.now() + (ms || 400));
  };
  V.poke = wake;

  function setRoom(sz, theme, zones) {
    const key = JSON.stringify([sz, theme, zones, V.fast]);
    if (key == roomKey) return;
    roomKey = key;
    const other = !room || sz[0] != size[0] || sz[1] != size[1];
    size = sz;
    if (room) S.dispose(room);
    room = S.makeRoom(sz, theme, zones);
    scene.add(room);
    const th = room.userData.theme;
    room.userData.props.visible = !V.fast;
    sun.intensity = th.sun;
    hemi.intensity = th.hemi;
    scene.environmentIntensity = th.env;
    scene.fog = new T.Fog(th.fog, 700, 1700);
    const R = Math.hypot(sz[0], sz[1]) / 2 + 30;
    sun.target.position.set(sz[0] / 2, 0, -sz[1] / 2);
    sun.position.set(sz[0] / 2 - R * 0.55, R * 1.5, -sz[1] / 2 + R * 0.75);
    Object.assign(sun.shadow.camera, { left: -R, right: R, top: R, bottom: -R, near: 10, far: R * 4 });
    sun.shadow.camera.updateProjectionMatrix();
    while (lamps.children.length) lamps.remove(lamps.children[0]);
    if (theme == "night")
      for (const [x, z, c] of [
        [0.2, -0.25, 0xffd9a0],
        [0.8, -0.75, 0xa0d0ff],
      ]) {
        const l = new T.SpotLight(c, 90000, 0, 0.62, 0.7, 2);
        l.position.set(sz[0] * x, 170, sz[1] * z);
        l.target.position.set(sz[0] * x, 0, sz[1] * z);
        lamps.add(l, l.target);
      }
    if (other) home();
  }
  function home() {
    const m = Math.max(size[0], size[1] * 1.25);
    Object.assign(cams.orbit, { x: size[0] * 0.56, y: 4, z: -size[1] / 2 + 4, az: -90 + 18, el: 42, d: m * 1.38 });
    Object.assign(cams.top, { x: size[0] / 2, z: -size[1] / 2, k: 1 });
    Object.assign(cams.studio, { pan: 0, tilt: 0, zoom: 1 });
    Object.assign(cams.follow, { az: 0, el: 24, d: 72 });
    wake();
  }
  V.home = home;

  function clear() {
    for (const b of bots) S.dispose(b);
    for (const o of things) S.dispose(o);
    for (const l of trails) S.dispose(l);
    V.ghosts(null);
    bots = [];
    things = [];
    trails = [];
  }
  function addThing(o) {
    const g = S.makeThing(o);
    g.position.set(o.x, o.z || 0, -o.y);
    g.rotation.y = (o.yaw || 0) * D2R;
    scene.add(g);
    return g;
  }

  function roll(r) {
    // how far each track has moved at every row
    let a = 0,
      b = 0;
    r.roll = r.tr.map((q, i) => {
      if (i) {
        const p = r.tr[i - 1];
        a += p[13] * (q[0] - p[0]);
        b += p[14] * (q[0] - p[0]);
      }
      return [a, b];
    });
  }
  V.show = function (run) {
    // a finished program: play it
    clear();
    setRoom(run.size, run.theme, run.zones || []);
    V.run = run;
    V.live = null;
    for (const r of run.robots) {
      const g = S.makeRobot(r.color, r.name);
      scene.add(g);
      bots.push(g);
      roll(r);
      const pts = [];
      let last = null;
      for (const q of r.tr)
        if (!last || Math.hypot(q[1] - last[1], q[2] - last[2]) > 0.8) {
          pts.push(new T.Vector3(q[1], q[3] + 0.7, -q[2]));
          last = q;
        }
      const line =
        pts.length > 1
          ? new T.Mesh(
              new T.TubeGeometry(
                new T.CatmullRomCurve3(pts, false, "centripetal"),
                Math.min(900, pts.length * 3),
                0.38,
                5,
              ),
              new T.MeshBasicMaterial({ color: css(r.color), transparent: true, opacity: 0.75 }),
            )
          : new T.Group();
      const L = [0];
      r.tr.forEach((q, i) => {
        if (i) L.push(L[i - 1] + Math.hypot(q[1] - r.tr[i - 1][1], q[2] - r.tr[i - 1][2]));
      });
      line.userData.len = L;
      scene.add(line);
      trails.push(line);
    }
    for (const o of run.things) things.push(addThing(o));
    V.end = run.seconds;
    V.t = 0;
    V.playing = true;
    V.robot = Math.min(V.robot, bots.length - 1);
    if (V.robot < 0) V.robot = 0;
    V.director = !!(run.cams && run.cams.length);
    V.cut = -1;
    V.shot = -1;
    labels();
    S.voice && S.voice.reset(run);
    S.emit("show", run);
    wake(2000);
  };
  // transparent robots of another run in the same room, for the comparison
  let shades = [];
  V.ghosts = function (run) {
    for (const g of shades) {
      S.dispose(g.body);
      S.dispose(g.path);
    }
    shades = [];
    if (!run || !V.run) return;
    for (const r of run.robots) {
      if (!r.roll) roll(r);
      const g = S.makeRobot(r.color, r.name);
      g.traverse(m => {
        if (!m.isMesh) return;
        m.material = m.material.clone();
        Object.assign(m.material, { transparent: true, opacity: 0.32, depthWrite: false });
        m.castShadow = false;
      });
      scene.add(g);
      const path = new T.Line(
        new T.BufferGeometry().setFromPoints(
          r.tr.filter((q, i) => i % 3 == 0).map(q => new T.Vector3(q[1], q[3] + 0.9, -q[2])),
        ),
        new T.LineBasicMaterial({ color: css(r.color), transparent: true, opacity: 0.55 }),
      );
      scene.add(path);
      shades.push({ body: g, robot: r, path });
    }
    V.end = Math.max(V.run.seconds, run.seconds);
    wake(500);
  };
  V.preview = function (p) {
    // the scene builder: show it before anything runs
    clear();
    setRoom(p.size, p.theme, p.zones);
    V.run = null;
    V.live = p;
    V.playing = false;
    V.t = 0;
    V.end = 0;
    S.voice && S.voice.reset();
    for (const r of p.robots) {
      const g = S.makeRobot(r.color, r.name);
      scene.add(g);
      bots.push(g);
      g.pose(rest(r));
    }
    for (const o of p.things) things.push(addThing(o));
    labels();
    S.emit("play");
    wake(800);
  };
  V.objects = () => things;
  V.robots = () => bots;
  const rest = r => ({
    x: r.x,
    y: r.y,
    z: r.z || 0,
    h: r.h || 0,
    pitch: r.pitch || 0,
    roll: 0,
    ax: 150,
    ay: -40,
    g: 1,
    tilt: 0,
    pan: 0,
    zoom: 1,
    dl: 0,
    dr: 0,
  });

  // ------------------------------------------------------------ time
  function find(rows, t, k) {
    let i = 0,
      j = rows.length - 1;
    while (i < j) {
      const m = (i + j + 1) >> 1;
      (k === undefined ? rows[m] : rows[m][k]) <= t ? (i = m) : (j = m - 1);
    }
    return i;
  }
  function state(r, t) {
    const i = find(r.tr, t, 0),
      a = r.tr[i],
      b = r.tr[Math.min(i + 1, r.tr.length - 1)],
      k = b[0] > a[0] ? clamp((t - a[0]) / (b[0] - a[0]), 0, 1) : 0,
      m = n => a[n] + (b[n] - a[n]) * k,
      A = r.roll[i],
      B = r.roll[Math.min(i + 1, r.roll.length - 1)];
    return {
      x: m(1),
      y: m(2),
      z: m(3),
      h: a[4] + wrap(b[4] - a[4]) * k,
      pitch: m(5),
      roll: m(6),
      ax: m(7),
      ay: m(8),
      g: m(9),
      tilt: m(10),
      pan: m(11),
      zoom: a[12],
      vl: a[13],
      vr: a[14],
      volts: a[15],
      hold: a[16],
      dl: A[0] + (B[0] - A[0]) * k,
      dr: A[1] + (B[1] - A[1]) * k,
      moving: Math.abs(a[13]) + Math.abs(a[14]) > 0.4,
    };
  }
  V.states = () => (V.run ? V.run.robots.map(r => state(r, V.t)) : V.live ? V.live.robots.map(rest) : []);
  V.action = (r, t) => {
    const i = find(r.actions, t, 0);
    return r.actions.length && r.actions[i][0] <= t + 0.001 ? r.actions[i][1] : "";
  };
  const q1 = new T.Quaternion(),
    ax = new T.Vector3();
  function stage() {
    if (!V.run) return;
    V.now = V.states();
    trails.forEach((l, i) => {
      const L = l.userData.len,
        n = L.length - 1;
      if (l.geometry && L[n])
        l.geometry.setDrawRange(
          0,
          Math.floor(((l.geometry.index.count / 30) * L[find(V.run.robots[i].tr, V.t, 0)]) / L[n]) * 30,
        );
    });
    bots.forEach((b, i) => {
      b.pose(V.now[i]);
    });
    for (const g of shades) {
      g.body.pose(state(g.robot, V.t));
      g.path.visible = V.paths;
      g.path.geometry.setDrawRange(0, Math.floor(find(g.robot.tr, V.t, 0) / 3) + 1);
    }
    V.run.things.forEach((o, i) => {
      const g = things[i],
        tr = o.track;
      let x = o.x,
        y = o.y,
        z = o.z || 0,
        yaw = o.yaw || 0;
      if (tr && tr.length) {
        const k = find(tr, V.t, 0),
          a = tr[k],
          b = tr[Math.min(k + 1, tr.length - 1)],
          f = b[0] > a[0] ? clamp((V.t - a[0]) / (b[0] - a[0]), 0, 1) : 0;
        if (a[0] <= V.t) {
          x = a[1] + (b[1] - a[1]) * f;
          y = a[2] + (b[2] - a[2]) * f;
          z = a[3] + (b[3] - a[3]) * f;
          yaw = a[4] + wrap(b[4] - a[4]) * f;
        }
        const s = g.userData.spin;
        if (s) {
          if (!o.spins) {
            o.spins = [new T.Quaternion()];
            for (let n = 1; n < tr.length; n++) {
              const dx = tr[n][1] - tr[n - 1][1],
                dy = tr[n][2] - tr[n - 1][2],
                d = Math.hypot(dx, dy);
              ax.set(dy, 0, dx);
              o.spins.push(
                d > 1e-6
                  ? new T.Quaternion()
                      .setFromAxisAngle(ax.set(-dy, 0, -dx).normalize(), d / o.r)
                      .multiply(o.spins[n - 1])
                  : o.spins[n - 1],
              );
            }
          }
          s.quaternion.copy(q1.copy(o.spins[k]).slerp(o.spins[Math.min(k + 1, tr.length - 1)], f));
        }
      }
      g.position.set(x, z, -y);
      g.rotation.y = yaw * D2R;
      g.visible = !o.on || o.on.some(w => V.t >= w[0] - 0.01 && V.t <= w[1] + 0.06);
      o.now = [x, y];
      if (g.userData.face && V.now[0]) {
        const s = V.now[0];
        g.rotation.y = Math.atan2(s.x - x, -(s.y - y));
      }
    });
  }
  V.seek = t => {
    V.t = clamp(t, 0, V.end || 0);
    wake();
  };
  V.play = on => {
    if (!V.run) return;
    if (on && V.t >= V.end - 0.01) {
      V.t = 0;
      V.director = !!(V.run.cams && V.run.cams.length);
      V.shot = -1;
    }
    V.playing = on;
    if (!on && S.voice) S.voice.pause();
    wake();
    S.emit("play");
  };

  // ------------------------------------------------------------ cameras
  const cams = (V.cams = {
    orbit: { x: 120, y: 4, z: -86, az: -66, el: 38, d: 245 },
    top: { x: 120, z: -90, k: 1 },
    follow: { az: 0, el: 24, d: 72 },
    robot: {},
    studio: { corner: 0, pan: 0, tilt: 0, zoom: 1, track: false },
  });
  const kinds = ["orbit", "top", "follow", "robot"],
    eyes = {},
    look = new T.Vector3(),
    tmp = new T.Vector3();
  for (const k of ["orbit", "top", "follow", "robot", "studio", "inset"]) {
    eyes[k] = new T.PerspectiveCamera(40, 1, 1.5, 4000);
    eyes[k].userData = { pos: new T.Vector3(), quat: new T.Quaternion(), fov: 40, first: true };
  }
  const aim = new T.PerspectiveCamera();
  let head = 0;
  function target(k, aspect) {
    // where this camera should be right now
    const c = cams[k],
      s = (V.now || [])[V.robot] ||
        (V.live && V.live.robots[V.robot] && rest(V.live.robots[V.robot])) || {
          x: size[0] / 2,
          y: size[1] / 2,
          z: 0,
          h: 0,
          tilt: 0,
          pan: 0,
          zoom: 1,
          pitch: 0,
        };
    aim.up.set(0, 1, 0);
    let fov = 38;
    if (k == "orbit") {
      const a = c.az * D2R,
        e = c.el * D2R,
        d = c.d * Math.max(1, 1.25 / aspect);
      aim.position.set(c.x - d * Math.cos(e) * Math.cos(a), c.y + d * Math.sin(e), c.z - d * Math.cos(e) * Math.sin(a));
      look.set(c.x, c.y, c.z);
    } else if (k == "top") {
      fov = 20;
      const h = Math.max(size[1] + 26, (size[0] + 26) / aspect) / 2 / Math.tan(10 * D2R) / c.k;
      aim.position.set(c.x, h, c.z);
      aim.up.set(0, 0, -1);
      look.set(c.x, 0, c.z);
    } else if (k == "follow") {
      const a = (head + 180 + c.az) * D2R,
        e = c.el * D2R;
      aim.position.set(
        s.x + c.d * Math.cos(e) * Math.cos(a),
        s.z + 8 + c.d * Math.sin(e),
        -s.y - c.d * Math.cos(e) * Math.sin(a),
      );
      look.set(s.x + 14 * Math.cos(head * D2R), s.z + 9, -s.y - 14 * Math.sin(head * D2R));
    } else if (k == "studio") {
      const m = 34,
        x = c.corner % 2 ? size[0] + m : -m,
        z = c.corner < 2 ? m : -size[1] - m;
      aim.position.set(x, 96, z);
      if (c.track) look.set(s.x, s.z + 8, -s.y);
      else look.set(size[0] / 2, 6, -size[1] / 2);
      fov = 52 / c.zoom;
    } else {
      const a = s.h * D2R,
        p = s.pitch * D2R,
        b = (s.h + s.pan) * D2R,
        e = s.tilt * D2R + p * Math.cos(s.pan * D2R);
      aim.position.set(s.x + 10 * Math.cos(a), s.z + 10 + 10 * Math.sin(p), -s.y - 10 * Math.sin(a));
      look.set(
        aim.position.x + Math.cos(b) * Math.cos(e),
        aim.position.y + Math.sin(e),
        aim.position.z - Math.sin(b) * Math.cos(e),
      );
      fov = (2 * Math.atan(0.7 / (s.zoom || 1))) / D2R;
      if (aspect < 1) fov = (2 * Math.atan(Math.tan((fov * D2R) / 2) / aspect)) / D2R;
    }
    aim.lookAt(look);
    if (k == "studio" && !c.track) {
      aim.rotateOnWorldAxis(tmp.set(0, 1, 0), c.pan * D2R);
      aim.rotateX(c.tilt * D2R);
    }
    return fov;
  }
  let blend = 1;
  const from = { pos: new T.Vector3(), quat: new T.Quaternion(), fov: 40 };
  function place(k, aspect, dt, main) {
    const e = eyes[k],
      u = e.userData,
      fov = target(k, aspect),
      hard = k == "robot" || k == "inset" || u.first;
    const f = hard ? 1 : 1 - Math.exp(-dt * (k == "follow" ? 7 : 11));
    u.pos.lerp(aim.position, f);
    u.quat.slerp(aim.quaternion, f);
    u.fov += (fov - u.fov) * f;
    u.first = false;
    if (
      u.pos.distanceToSquared(aim.position) > 0.02 ||
      Math.abs(u.fov - fov) > 0.02 ||
      1 - Math.abs(u.quat.dot(aim.quaternion)) > 1e-7
    )
      wake(120);
    e.position.copy(u.pos);
    e.quaternion.copy(u.quat);
    e.fov = u.fov;
    if (main && blend < 1) {
      const s = blend * blend * (3 - 2 * blend);
      e.position.lerpVectors(from.pos, u.pos, s);
      e.quaternion.slerpQuaternions(from.quat, u.quat, s);
      e.fov = from.fov + (u.fov - from.fov) * s;
    }
    e.near = k == "robot" || k == "inset" ? 1 : k == "top" ? 60 : 4;
    e.aspect = aspect;
    e.updateProjectionMatrix();
    return e;
  }
  V.set = function (name, byHand) {
    if (byHand) V.director = false;
    if (name != V.name) {
      const cur = eyes[V.name == "split" ? "orbit" : V.name];
      from.pos.copy(cur.position);
      from.quat.copy(cur.quaternion);
      from.fov = cur.fov;
      blend = V.name == "split" || name == "split" ? 1 : 0;
      const n = eyes[name];
      if (n) n.userData.first = true;
    }
    V.name = name;
    wake(1500);
    S.emit("view");
  };
  function direct() {
    // camera orders that the program gave
    const L = V.run && V.run.cams;
    if (!L || !L.length || !V.director) return;
    const i = find(L, V.t, 0);
    if (L[i][0] > V.t + 0.001) return;
    if (i == V.shot) {
      const q = L[i][1];
      if (q.view == "orbit" && q.turn) cams.orbit.az = -90 + (q.angle || 0) + q.turn * (V.t - L[i][0]);
      return;
    }
    V.shot = i;
    const o = L[i][1];
    if (o.robot !== undefined) V.robot = o.robot;
    const c = cams[o.view];
    if (o.view == "orbit") {
      if (o.x !== undefined) {
        c.x = o.x;
        c.z = -o.y;
      } else if (o.robot !== undefined) {
        const s = V.states()[o.robot];
        c.x = s.x;
        c.z = -s.y;
      } else {
        c.x = size[0] * 0.56;
        c.z = -size[1] / 2 + 4;
      }
      c.d = o.distance || Math.max(size[0], size[1] * 1.25) * 1.25;
      if (o.angle !== undefined) c.az = -90 + o.angle;
      if (o.height !== undefined) c.el = o.height;
    }
    if (o.view == "studio")
      Object.assign(c, {
        corner: (o.corner || 1) - 1,
        zoom: o.zoom || 1,
        pan: o.pan || 0,
        tilt: o.tilt || 0,
        track: o.robot !== undefined,
      });
    if (o.view == "follow") {
      c.az = o.angle || 0;
      c.d = o.distance || 72;
      c.el = o.height || 24;
    }
    if (o.view == "top") {
      c.k = o.zoom || 1;
      c.x = o.x !== undefined ? o.x : size[0] / 2;
      c.z = o.y !== undefined ? -o.y : -size[1] / 2;
    }
    V.set(o.view, false);
  }

  // ------------------------------------------------------------ mouse, finger, keys
  let rects = [];
  const ray = new T.Raycaster(),
    floor = new T.Plane(new T.Vector3(0, 1, 0), 0),
    touches = new Map();
  let grab = null;
  const under = (x, y) => rects.find(r => x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h) || rects[0];
  function floorAt(ev) {
    const b = canvas.getBoundingClientRect(),
      x = ev.clientX - b.left,
      y = ev.clientY - b.top,
      r = under(x, y);
    if (!r) return null;
    ray.setFromCamera(new T.Vector2(((x - r.x) / r.w) * 2 - 1, 1 - ((y - r.y) / r.h) * 2), eyes[r.k]);
    const p = ray.ray.intersectPlane(floor, new T.Vector3());
    return p ? { x: p.x, y: -p.z, view: r.k } : null;
  }
  V.floorAt = floorAt;
  const zoomBy = (k, f) => {
    const c = cams[k];
    if (k == "orbit") c.d = clamp(c.d * f, 30, 900);
    else if (k == "top") c.k = clamp(c.k / f, 0.6, 9);
    else if (k == "follow") c.d = clamp(c.d * f, 26, 320);
    else if (k == "studio") c.zoom = clamp(c.zoom / f, 1, 9);
    V.director = false;
    wake(600);
    S.emit("view");
  };
  canvas.addEventListener("pointerdown", ev => {
    canvas.focus({ preventScroll: true });
    touches.set(ev.pointerId, [ev.clientX, ev.clientY]);
    try {
      canvas.setPointerCapture(ev.pointerId);
    } catch (e) {}
    const p = floorAt(ev);
    if (!p) return;
    if (touches.size == 1 && V.ondown && V.ondown(p, ev)) {
      grab = { tool: true };
      return;
    }
    const pan = ev.button == 2 || ev.shiftKey;
    grab = { k: p.view, x: ev.clientX, y: ev.clientY, pan };
  });
  canvas.addEventListener("pointermove", ev => {
    if (!touches.has(ev.pointerId)) {
      V.onhover && V.onhover(floorAt(ev), ev);
      return;
    }
    const old = touches.get(ev.pointerId);
    if (touches.size == 2 && grab && !grab.tool) {
      const d = () => {
          const [a, b] = [...touches.values()];
          return Math.hypot(a[0] - b[0], a[1] - b[1]) || 1;
        },
        d0 = d();
      touches.set(ev.pointerId, [ev.clientX, ev.clientY]);
      zoomBy(grab.k, d0 / d());
      return;
    }
    touches.set(ev.pointerId, [ev.clientX, ev.clientY]);
    if (!grab) return;
    if (grab.tool) {
      V.onmove && V.onmove(floorAt(ev), ev);
      wake();
      return;
    }
    const dx = ev.clientX - old[0],
      dy = ev.clientY - old[1],
      c = cams[grab.k];
    V.director = false;
    const r = rects.find(q => q.k == grab.k) || { h: 500 };
    if (grab.k == "orbit") {
      if (grab.pan) {
        const s = (c.d / r.h) * 0.75,
          a = c.az * D2R;
        c.x += (Math.sin(a) * dx + Math.cos(a) * dy) * s;
        c.z += (-Math.cos(a) * dx + Math.sin(a) * dy) * s;
        c.x = clamp(c.x, -80, size[0] + 80);
        c.z = clamp(c.z, -size[1] - 80, 80);
      } else {
        c.az += dx * 0.32;
        c.el = clamp(c.el + dy * 0.28, 3, 89);
      }
    } else if (grab.k == "top") {
      const s = (size[1] + 26) / r.h / c.k;
      c.x -= dx * s;
      c.z -= dy * s;
    } else if (grab.k == "follow") {
      c.az -= dx * 0.4;
      c.el = clamp(c.el + dy * 0.3, 4, 85);
    } else if (grab.k == "studio") {
      c.track = false;
      c.pan = clamp(c.pan + (dx * 0.16) / c.zoom, -75, 75);
      c.tilt = clamp(c.tilt + (dy * 0.16) / c.zoom, -40, 45);
    }
    wake(600);
    S.emit("view");
  });
  const up = ev => {
    touches.delete(ev.pointerId);
    if (grab && grab.tool) V.onup && V.onup(floorAt(ev), ev);
    if (!touches.size) grab = null;
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener(
    "wheel",
    ev => {
      ev.preventDefault();
      const p = floorAt(ev),
        b = canvas.getBoundingClientRect(),
        r = under(ev.clientX - b.left, ev.clientY - b.top);
      if (r) zoomBy(r.k, Math.exp(clamp(ev.deltaY, -120, 120) * 0.0016));
    },
    { passive: false },
  );
  canvas.addEventListener("keydown", ev => {
    if (V.onkey && V.onkey(ev)) {
      ev.preventDefault();
      return;
    }
    const k = V.name == "split" ? "orbit" : V.name,
      c = cams[k],
      st = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
    if (st) {
      ev.preventDefault();
      V.director = false;
      if (k == "studio") {
        c.track = false;
        c.pan = clamp(c.pan - (st[0] * 3) / c.zoom, -75, 75);
        c.tilt = clamp(c.tilt + (st[1] * 3) / c.zoom, -40, 45);
      } else if (k == "top") {
        c.x += (st[0] * 8) / c.k;
        c.z -= (st[1] * 8) / c.k;
      } else if (c.az !== undefined) {
        c.az += st[0] * 6;
        c.el = clamp(c.el + st[1] * 4, 3, 89);
      }
      wake(700);
      S.emit("view");
    } else if (ev.key == "+" || ev.key == "=") zoomBy(k, 0.88);
    else if (ev.key == "-") zoomBy(k, 1.14);
    else if (ev.key == " ") {
      ev.preventDefault();
      V.play(!V.playing);
    }
  });

  // ------------------------------------------------------------ labels, action display, map
  let tags = [];
  function labels() {
    const box = $("tags");
    box.innerHTML = "";
    const L = (V.run || V.live || { robots: [] }).robots;
    tags = L.map(r => {
      const d = document.createElement("div");
      d.className = "tag";
      d.style.setProperty("--c", css(r.color));
      d.innerHTML = "<b></b><span></span>";
      d.firstChild.textContent = r.name;
      box.appendChild(d);
      return d;
    });
    $("rows").innerHTML = "";
  }
  function drawTags(r) {
    const e = eyes[r.k],
      on = V.labels && r.k != "robot";
    $("tags").style.display = on ? "" : "none";
    if (!on) return;
    (V.run ? V.now : V.live ? V.live.robots.map(rest) : []).forEach((s, i) => {
      const d = tags[i];
      if (!d) return;
      tmp.set(s.x, s.z + 31, -s.y).project(e);
      const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.05 && Math.abs(tmp.y) < 1.1;
      d.style.display = vis ? "" : "none";
      if (!vis) return;
      d.style.transform = `translate(${(r.x + ((tmp.x + 1) / 2) * r.w).toFixed(1)}px,${(r.y + ((1 - tmp.y) / 2) * r.h).toFixed(1)}px) translate(-50%,-100%)`;
      const a = V.run ? V.action(V.run.robots[i], V.t) : "";
      if (d.lastChild.textContent != a) d.lastChild.textContent = a;
    });
  }
  let feed = "";
  function drawMap() {
    const c = $("map"),
      src = V.run || V.live;
    $("info").style.display = V.map && src ? "" : "none";
    const plain = V.name == "top" || V.name == "split";
    c.style.display = plain ? "none" : "";
    if (!V.map || !src) return;
    const W = c.clientWidth || 210,
      k = W / (size[0] + 8),
      H = Math.round((size[1] + 8) * k),
      dpr = Math.min(2, devicePixelRatio || 1);
    if (c.width != Math.round(W * dpr) || c.height != Math.round(H * dpr)) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
      c.style.height = H + "px";
    }
    const x = c.getContext("2d"),
      X = v => (v + 4) * k,
      Y = v => H - (v + 4) * k;
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.fillStyle = "#f6f7f8";
    x.fillRect(0, 0, W, H);
    x.strokeStyle = "#dfe4e8";
    x.lineWidth = 1;
    x.beginPath();
    for (let i = 30; i < size[0]; i += 30) {
      x.moveTo(X(i), Y(0));
      x.lineTo(X(i), Y(size[1]));
    }
    for (let i = 30; i < size[1]; i += 30) {
      x.moveTo(X(0), Y(i));
      x.lineTo(X(size[0]), Y(i));
    }
    x.stroke();
    for (const z of src.zones || []) {
      x.fillStyle = `rgba(${z.color},.35)`;
      x.fillRect(X(z.x - z.w / 2), Y(z.y + z.d / 2), z.w * k, z.d * k);
    }
    src.things.forEach(o => {
      if (o.on && !o.on.some(w => V.t >= w[0] && V.t <= w[1] + 0.06)) return;
      const p = o.now || [o.x, o.y],
        dark = Math.min(...o.color) > 200 ? [120, 130, 138] : o.color;
      x.save();
      x.translate(X(p[0]), Y(p[1]));
      x.rotate(-(o.yaw || 0) * D2R);
      x.fillStyle = css(dark);
      if (o.kind == "tree") {
        x.fillStyle = "rgba(60,130,66,.75)";
        x.beginPath();
        x.arc(0, 0, (o.height || 40) * 0.24 * k, 0, 7);
        x.fill();
      } else if (o.kind == "ramp" || o.kind == "platform") {
        x.globalAlpha = 0.55;
        x.fillRect((-o.w / 2) * k, (-o.d / 2) * k, o.w * k, o.d * k);
        if (o.kind == "ramp") {
          x.globalAlpha = 1;
          x.strokeStyle = "#fff";
          x.lineWidth = 1.5;
          x.beginPath();
          x.moveTo(-4, -5);
          x.lineTo(3, 0);
          x.lineTo(-4, 5);
          x.stroke();
        }
      } else if (o.kind == "tunnel") {
        x.globalAlpha = 0.35;
        x.fillRect((-o.w / 2) * k, (-o.d / 2) * k, o.w * k, o.d * k);
        x.globalAlpha = 1;
        for (const s of [-1, 1]) x.fillRect((-o.w / 2) * k, (s * (o.d / 2 + 1.5) - 1.5) * k, o.w * k, 3 * k);
      } else if (o.r) {
        x.beginPath();
        x.arc(0, 0, Math.max(2, o.r * k), 0, 7);
        x.fill();
      } else {
        const w = Math.max(3, o.w * k),
          d = Math.max(2, (o.d || 3) * k);
        x.fillRect(-w / 2, -d / 2, w, d);
      }
      x.restore();
    });
    if (V.run)
      V.run.robots.forEach(r => {
        x.strokeStyle = css(r.color);
        x.globalAlpha = 0.6;
        x.lineWidth = 1.6;
        x.beginPath();
        const n = find(r.tr, V.t, 0);
        for (let i = 0; i <= n; i += 4) x[i ? "lineTo" : "moveTo"](X(r.tr[i][1]), Y(r.tr[i][2]));
        x.stroke();
        x.globalAlpha = 1;
      });
    const st = V.run ? V.now : V.live.robots.map(rest);
    st.forEach((s, i) => {
      x.save();
      x.translate(X(s.x), Y(s.y));
      x.rotate(-s.h * D2R);
      x.fillStyle = css(src.robots[i].color);
      x.strokeStyle = i == V.robot ? "#111" : "#fff";
      x.lineWidth = i == V.robot ? 1.8 : 1;
      const L = Math.max(6, 11 * k);
      x.beginPath();
      x.moveTo(L * 1.25, 0);
      x.lineTo(-L, L * 0.85);
      x.lineTo(-L * 0.55, 0);
      x.lineTo(-L, -L * 0.85);
      x.closePath();
      x.fill();
      x.stroke();
      x.restore();
    });
    const R = $("rows");
    if (R.children.length != st.length) {
      R.innerHTML = "";
      st.forEach((s, i) => {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td><button type=button></button></td><td></td><td></td><td></td><td></td>";
        const b = tr.querySelector("button");
        b.textContent = src.robots[i].name;
        b.style.setProperty("--c", css(src.robots[i].color));
        b.title = "Choose this robot for the cameras";
        b.onclick = () => {
          V.robot = i;
          S.emit("view");
          wake(900);
        };
        R.appendChild(tr);
      });
    }
    st.forEach((s, i) => {
      const td = R.children[i].children,
        h = ((Math.round(s.h) % 360) + 360) % 360,
        v = V.run && V.t < V.end - 0.01 ? Math.abs((s.vl + s.vr) / 2) : 0;
      const a = [
        Math.round(s.x) + ", " + Math.round(s.y),
        h + "°",
        v.toFixed(0),
        s.z > 0.5 ? "+" + s.z.toFixed(0) : "0",
      ];
      for (let n = 0; n < 4; n++) if (td[n + 1].textContent != a[n]) td[n + 1].textContent = a[n];
      R.children[i].className = i == V.robot ? "sel" : "";
    });
  }
  function drawFeed() {
    const F = $("feed");
    F.style.display = V.labels && V.run ? "" : "none";
    if (!V.labels || !V.run) return;
    const all = [];
    V.run.robots.forEach((r, i) => {
      const k = find(r.actions, V.t, 0);
      for (let j = Math.max(0, k - 3); j <= k; j++)
        if (r.actions[j] && r.actions[j][0] <= V.t + 0.001) all.push([r.actions[j][0], i, r.actions[j][1], j == k]);
    });
    all.sort((a, b) => b[0] - a[0]);
    const key = JSON.stringify(all.slice(0, 5));
    if (key == feed) return;
    feed = key;
    F.innerHTML = "";
    for (const a of all.slice(0, 5)) {
      const d = document.createElement("div");
      d.style.setProperty("--c", css(V.run.robots[a[1]].color));
      d.className = a[3] ? "now" : "";
      d.innerHTML = "<time></time><b></b><span></span>";
      d.children[0].textContent = a[0].toFixed(1);
      d.children[1].textContent = V.run.robots[a[1]].name;
      d.children[2].textContent = a[2];
      F.appendChild(d);
    }
  }

  // ------------------------------------------------------------ the loop
  let last = performance.now(),
    W = 0,
    H = 0;
  const shot = { i: -1, r: -1 };
  function draw(ms) {
    requestAnimationFrame(draw);
    const dt = Math.min(0.1, (ms - last) / 1000);
    last = ms;
    const box = $("view"),
      w = box.clientWidth,
      h = box.clientHeight;
    if (w != W || h != H) {
      W = w;
      H = h;
      ren.setPixelRatio(Math.min(devicePixelRatio || 1, V.fast ? 1 : 1.75));
      ren.setSize(w, h, false);
      wake();
    }
    if (V.playing && !(S.voice && S.voice.hold())) {
      V.t += dt * V.speed;
      if (V.t >= V.end) {
        V.t = V.end;
        V.playing = false;
        S.emit("play");
        S.emit("end");
      }
      wake(120);
    }
    if (ms > V.wake || !w || document.hidden || !room) return;
    direct();
    stage();
    const s = (V.now || [])[V.robot];
    if (s) head += wrap(s.h - head) * (1 - Math.exp(-dt * 3.2));
    if (blend < 1) {
      blend = Math.min(1, blend + dt / 0.9);
      wake(100);
    }
    const m = 3;
    rects =
      V.name == "split"
        ? kinds.map((k, i) => ({
            k,
            x: i % 2 ? (w + m) / 2 : 0,
            y: i > 1 ? (h + m) / 2 : 0,
            w: (w - m) / 2,
            h: (h - m) / 2,
          }))
        : [{ k: V.name, x: 0, y: 0, w, h }];
    ren.shadowMap.enabled = true;
    ren.shadowMap.needsUpdate = !V.fast;
    sun.castShadow = !V.fast;
    ren.setScissorTest(false);
    ren.setViewport(0, 0, w, h);
    ren.setClearColor(0x10181d, 1);
    ren.clear();
    ren.setScissorTest(true);
    const paint = (k, r, main) => {
      const e = place(k == "inset" ? "robot" : k, r.w / r.h, dt, main),
        own = (k == "robot" || k == "inset") && bots[V.robot];
      if (own) own.visible = false;
      for (const l of trails) l.visible = V.paths && !own;
      const y = h - r.y - r.h;
      ren.setViewport(r.x, y, r.w, r.h);
      ren.setScissor(r.x, y, r.w, r.h);
      ren.clearDepth();
      ren.render(scene, e);
      if (own) own.visible = true;
    };
    for (const r of rects) paint(r.k, r, V.name != "split");
    const cam = $("cam"),
      show = V.inset && V.name != "robot" && V.name != "split" && bots.length;
    cam.style.display = show ? "" : "none";
    if (show) {
      const b = cam.getBoundingClientRect(),
        o = canvas.getBoundingClientRect(),
        r = V.run && V.run.robots[V.robot],
        F = r && r.frames;
      let i = -1;
      if (V.program && F && F.length) {
        i = find(F, V.t, 0);
        if (F[i][0] > V.t + 0.02) i = -1;
      }
      const img = $("shot");
      if (i >= 0) {
        if (shot.i != i || shot.r != F) {
          img.src = F[i][1];
          shot.i = i;
          shot.r = F;
        }
        img.style.display = "";
        $("camlabel").textContent = r.name + " · picture " + (i + 1);
      } else {
        img.style.display = "none";
        $("camlabel").textContent = ((V.run || V.live).robots[V.robot] || { name: "" }).name + " · camera";
        paint("inset", { x: b.left - o.left + 3, y: b.top - o.top + 3, w: b.width - 6, h: b.height - 6 }, false);
      }
    }
    ren.setScissorTest(false);
    drawTags(rects[0]);
    drawMap();
    drawFeed();
    let cap = (S.voice && S.voice.subtitle()) || "";
    if (!cap && V.run && V.run.captions && V.run.captions.length) {
      const i = find(V.run.captions, V.t, 0);
      if (V.run.captions[i][0] <= V.t + 0.001) cap = V.run.captions[i][1];
    }
    const C = $("caption");
    C.style.right = V.map ? $("info").offsetWidth + 20 + "px" : "10px";
    if (C.textContent != cap) {
      C.textContent = cap;
      C.style.display = cap ? "" : "none";
    }
    for (const e of document.querySelectorAll("#names span")) e.style.display = V.name == "split" ? "" : "none";
    S.emit("tick");
    V.drawn = (V.drawn || 0) + 1;
  }
  V.quality = fast => {
    V.fast = fast;
    W = 0;
    const src = V.run || V.live;
    roomKey = "";
    if (src) setRoom(src.size, src.theme, src.zones || []);
    wake();
  };
  S.scene = scene;
  V.canvas = canvas;
  V.find = find;
  V.size = () => size;
  V.stage = stage;
  V.snap = () => {
    blend = 1;
    for (const k in eyes) eyes[k].userData.first = true;
    wake(300);
  };
  requestAnimationFrame(draw);
})();
