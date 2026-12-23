/* Robot Simulator: numbers about a run. The same definitions as in jetank_challenges.py.
   A row of a robot's track: [t, x, y, z, heading, pitch, roll, armX, armY, gripper, tilt, pan, zoom, left cm/s, right cm/s, volts, holds]
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim;
  S.ROW = { t: 0, x: 1, y: 2, z: 3, heading: 4, left: 13, right: 14, volts: 15 };
  S.sums = robot => {
    // distance and energy from the start to every row
    if (robot.sums) return robot.sums;
    let d = 0,
      e = 0;
    return (robot.sums = robot.tr.map((q, i) => {
      if (i) {
        const p = robot.tr[i - 1];
        d += Math.hypot(q[1] - p[1], q[2] - p[2]);
        e += (q[0] - p[0]) * (2 + 0.25 * (Math.abs(q[13]) + Math.abs(q[14])));
      }
      return [d, e];
    }));
  };
  S.measure = run => {
    const last = run.robots.map(r => S.sums(r)[r.tr.length - 1] || [0, 0]),
      add = i => last.reduce((a, b) => a + b[i], 0);
    return {
      time: run.seconds,
      distance: add(0),
      energy: add(1),
      bumps: run.robots.reduce((a, r) => a + (r.bumps || 0), 0),
    };
  };
  S.UNITS = { time: "s", distance: "cm", energy: "J", bumps: "" };
})();
