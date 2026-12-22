/* Small helper for the interactive demos: sliders on top, one canvas, one sentence below. Created by Isac Artzi */
function demo(id, sliders, H0, draw, animate) {
  const root = document.getElementById(id), box = document.createElement("div"), cv = document.createElement("canvas"), out = document.createElement("div");
  const v = {}, h = { t: 0 };
  box.className = "controls ctl"; out.className = "readout say"; out.setAttribute("aria-live", "polite");
  cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Interactive drawing. The sentence below describes the result.");
  root.append(box, cv, out);
  sliders.forEach(([key, label, min, max, step, val]) => {
    const w = document.createElement("div"), l = document.createElement("label"), i = document.createElement("input"), b = document.createElement("b");
    const check = min === 0 && max === 1 && step === 1;
    w.className = "control"; i.id = id + key; l.htmlFor = i.id; v[key] = val;
    if (check) { i.type = "checkbox"; i.checked = !!val; i.style.width = i.style.height = "22px"; l.textContent = label; }
    else { Object.assign(i, { type: "range", min, max, step }); i.value = val; l.append(label + ": ", b); b.textContent = val; }
    i.addEventListener("input", () => { v[key] = check ? +i.checked : +i.value; if (!check) b.textContent = i.value; h.t = 0; run(); });
    w.append(l, i); box.append(w);
  });
  const c = cv.getContext("2d"), W = 880, H = H0 || 300;
  const r = Math.min(2, window.devicePixelRatio || 1); cv.width = W * r; cv.height = H * r; cv.style.width = "100%"; cv.style.maxWidth = W + "px"; cv.style.height = "auto";
  const g = {
    rect(x, y, w, k, f) { c.fillStyle = f; c.fillRect(x, y, w, k); },
    dot(x, y, q, f) { c.fillStyle = f; c.beginPath(); c.arc(x, y, Math.max(0, q), 0, 7); c.fill(); },
    ringline(x, y, q, s, w) { c.strokeStyle = s; c.lineWidth = w; c.beginPath(); c.arc(x, y, q, 0, 7); c.stroke(); },
    ring(x, y, a, b, f) { c.fillStyle = f; c.beginPath(); c.arc(x, y, b, 0, 2 * Math.PI); c.closePath(); c.moveTo(x + a, y); c.arc(x, y, a, 0, 2 * Math.PI); c.fill("evenodd"); },
    wedge(x, y, a, b, p, q, f) { c.fillStyle = f; c.beginPath(); c.arc(x, y, b, p / 57.2958, q / 57.2958, true); c.arc(x, y, a, q / 57.2958, p / 57.2958); c.fill(); },
    line(x, y, a, b, s, w, d) { c.strokeStyle = s; c.lineWidth = w || 1; c.setLineDash(d || []); c.lineCap = "round"; c.beginPath(); c.moveTo(x, y); c.lineTo(a, b); c.stroke(); c.setLineDash([]); },
    arrow(x, y, a, b, s, w) { this.line(x, y, a, b, s, w); const q = Math.atan2(b - y, a - x); for (const k of [2.6, -2.6]) this.line(a, b, a + 12 * Math.cos(q + k), b + 12 * Math.sin(q + k), s, w); },
    text(t, x, y, f, s) { c.fillStyle = f || "#333"; c.font = "600 " + (s || 15) + "px -apple-system,'Segoe UI',Roboto,Arial,sans-serif"; c.fillText(t, x, y); },
    rng(s) { return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; },
    gauss(q) { return Math.sqrt(-2 * Math.log(q() + 1e-9)) * Math.cos(6.28318 * q()); }
  };
  function run() { c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, W, H); out.innerHTML = draw(v, g, W, H, h); }
  cv.addEventListener("click", e => { if (!h.hit) return; const q = cv.getBoundingClientRect(); h.hit((e.clientX - q.left) * W / q.width, (e.clientY - q.top) * H / q.height); run(); });
  run();
  if (animate) { let last = 0; const f = n => { if (last && h.t < 3) { h.t += Math.min(.05, (n - last) / 1000); run(); } last = n; requestAnimationFrame(f); }; requestAnimationFrame(f); }
}
