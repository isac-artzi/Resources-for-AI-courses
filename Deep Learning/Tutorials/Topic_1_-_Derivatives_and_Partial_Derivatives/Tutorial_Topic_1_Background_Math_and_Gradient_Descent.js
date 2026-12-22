/* ============================================================================
   Helpers
   ============================================================================ */
function map(v, a, b, c, d) { return c + (v - a) / (b - a) * (d - c); }
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

/* ============================================================================
   §1.1 Numerical vs analytic derivative
   ============================================================================ */
(function () {
  const c = document.getElementById('d1-canvas');
  const ctx = c.getContext('2d');
  const fSel = document.getElementById('d1-f');
  const hIn = document.getElementById('d1-h');
  const out = document.getElementById('d1-readout');
  const funcs = {
    cubic: { f: x => x**3 - 3*x, fp: x => 3*x*x - 3, name: 'x³ − 3x', fpName: '3x² − 3' },
    sinx2: { f: x => Math.sin(x*x), fp: x => 2*x*Math.cos(x*x), name: 'sin(x²)', fpName: '2x·cos(x²)' },
    exp:   { f: x => Math.exp(-x*x), fp: x => -2*x*Math.exp(-x*x), name: 'e^(−x²)', fpName: '−2x·e^(−x²)' },
    tanh:  { f: x => Math.tanh(x), fp: x => 1 - Math.tanh(x)**2, name: 'tanh(x)', fpName: '1 − tanh²(x)' },
  };
  function draw() {
    const W = c.width, H = c.height;
    ctx.clearRect(0,0,W,H);
    const f = funcs[fSel.value], h = +hIn.value;
    const xmin = -3, xmax = 3, ymin = -3, ymax = 3;
    const px = x => 40 + (x-xmin)/(xmax-xmin) * (W-60);
    const py = y => H - 30 - (y-ymin)/(ymax-ymin) * (H-50);
    // axes
    ctx.strokeStyle = '#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(px(0), 20); ctx.lineTo(px(0), H-30); ctx.stroke();
    // f
    ctx.strokeStyle = '#1F4E79'; ctx.lineWidth = 2.2; ctx.beginPath();
    for (let i=0; i<=400; i++) {
      const x = xmin + (xmax-xmin) * i/400;
      const y = f.f(x);
      (i?ctx.lineTo:ctx.moveTo).call(ctx, px(x), py(y));
    }
    ctx.stroke();
    // analytic derivative
    ctx.strokeStyle = '#C00000'; ctx.lineWidth = 2.2; ctx.beginPath();
    for (let i=0; i<=400; i++) {
      const x = xmin + (xmax-xmin) * i/400;
      const y = f.fp(x);
      (i?ctx.lineTo:ctx.moveTo).call(ctx, px(x), py(y));
    }
    ctx.stroke();
    // numerical derivative as dots
    ctx.fillStyle = '#1A1A1A';
    for (let i=0; i<60; i++) {
      const x = xmin + (xmax-xmin) * i/60;
      const num = (f.f(x+h) - f.f(x-h)) / (2*h);
      ctx.beginPath(); ctx.arc(px(x), py(num), 2.2, 0, Math.PI*2); ctx.fill();
    }
    // legend
    ctx.fillStyle = '#1F4E79'; ctx.font='bold 12px sans-serif';
    ctx.fillText('f(x) = ' + f.name, 60, 28);
    ctx.fillStyle = '#C00000';
    ctx.fillText("f′(x) = " + f.fpName + '  (analytic)', 60, 46);
    ctx.fillStyle = '#1A1A1A';
    ctx.fillText('finite-difference (dots)', 60, 64);
    out.textContent = `h = ${h.toFixed(3)} — smaller h gives a closer approximation; too small is dominated by floating-point noise`;
  }
  fSel.onchange = draw; hIn.oninput = draw; draw();
})();

/* ============================================================================
   §1.2 2-D gradient field + click-to-descend
   ============================================================================ */
(function () {
  const c = document.getElementById('d2-canvas');
  const ctx = c.getContext('2d');
  const clearBtn = document.getElementById('d2-clear');
  const out = document.getElementById('d2-readout');
  const xmin = -2, xmax = 6, ymin = -4, ymax = 2;
  const W = c.width, H = c.height;
  const px = x => 40 + (x-xmin)/(xmax-xmin) * (W-60);
  const py = y => H - 30 - (y-ymin)/(ymax-ymin) * (H-50);
  function L(w, b) { return (w-2)**2 + (b+1)**2; }
  function grad(w, b) { return [2*(w-2), 2*(b+1)]; }
  const paths = [];
  function draw() {
    ctx.clearRect(0,0,W,H);
    // contour fill
    for (let i=0;i<60;i++) for (let j=0;j<40;j++) {
      const w = xmin + (xmax-xmin) * (i+0.5)/60;
      const b = ymin + (ymax-ymin) * (j+0.5)/40;
      const v = L(w, b);
      const t = clamp(v/40, 0, 1);
      const r = Math.round(255 - t*100);
      const g = Math.round(255 - t*60);
      const bl = Math.round(255 - t*30);
      ctx.fillStyle = `rgb(${r},${g},${bl})`;
      ctx.fillRect(px(w) - (W-60)/60/2, py(b) - (H-50)/40/2, (W-60)/60+1, (H-50)/40+1);
    }
    // contour rings
    ctx.strokeStyle = '#1F4E79';
    [1, 4, 9, 16, 25].forEach(level => {
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (let a=0; a<=Math.PI*2 + 0.05; a += Math.PI/40) {
        const w = 2 + Math.sqrt(level)*Math.cos(a);
        const b = -1 + Math.sqrt(level)*Math.sin(a);
        if (a===0) ctx.moveTo(px(w), py(b)); else ctx.lineTo(px(w), py(b));
      }
      ctx.stroke();
    });
    // gradient arrows
    for (let i=1; i<8; i++) for (let j=1; j<6; j++) {
      const w = xmin + (xmax-xmin) * i/8;
      const b = ymin + (ymax-ymin) * j/6;
      const g = grad(w, b);
      const len = Math.sqrt(g[0]**2 + g[1]**2);
      if (len < 0.1) continue;
      const dx = -g[0] / len * 18;
      const dy =  g[1] / len * 18;  // canvas y flipped
      ctx.strokeStyle = '#555'; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(px(w), py(b)); ctx.lineTo(px(w)+dx, py(b)+dy); ctx.stroke();
      // arrowhead
      const a = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(px(w)+dx, py(b)+dy);
      ctx.lineTo(px(w)+dx - 6*Math.cos(a-0.35), py(b)+dy - 6*Math.sin(a-0.35));
      ctx.lineTo(px(w)+dx - 6*Math.cos(a+0.35), py(b)+dy - 6*Math.sin(a+0.35));
      ctx.closePath(); ctx.fillStyle = '#555'; ctx.fill();
    }
    // minimum
    ctx.fillStyle = '#1B7340';
    ctx.beginPath(); ctx.arc(px(2), py(-1), 7, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#1A1A1A'; ctx.font='12px sans-serif';
    ctx.fillText('minimum (2, −1)', px(2)+10, py(-1)-6);
    // paths
    paths.forEach(p => {
      ctx.strokeStyle = p.color; ctx.lineWidth = 2;
      ctx.beginPath();
      p.points.forEach((pt, i) => { (i?ctx.lineTo:ctx.moveTo).call(ctx, px(pt[0]), py(pt[1])); });
      ctx.stroke();
      ctx.fillStyle = p.color;
      ctx.beginPath(); ctx.arc(px(p.points[0][0]), py(p.points[0][1]), 5, 0, Math.PI*2); ctx.fill();
    });
  }
  function descend(w0, b0) {
    const points = [[w0, b0]];
    let w = w0, b = b0;
    for (let i=0; i<60; i++) {
      const g = grad(w, b);
      w -= 0.1 * g[0]; b -= 0.1 * g[1];
      points.push([w, b]);
      if (Math.abs(g[0]) + Math.abs(g[1]) < 0.01) break;
    }
    return points;
  }
  c.addEventListener('click', (e) => {
    const rect = c.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * c.width / rect.width;
    const cy = (e.clientY - rect.top) * c.height / rect.height;
    const w0 = xmin + (cx - 40) / (W-60) * (xmax - xmin);
    const b0 = ymin + (H - 30 - cy) / (H-50) * (ymax - ymin);
    const colors = ['#C00000', '#8E44AD', '#1F4E79', '#1B7340', '#F9A825'];
    paths.push({ points: descend(w0, b0), color: colors[paths.length % colors.length] });
    out.textContent = `Path ${paths.length}: start (${w0.toFixed(2)}, ${b0.toFixed(2)}) → ${descend(w0, b0).length} steps`;
    draw();
  });
  clearBtn.onclick = () => { paths.length = 0; draw(); out.textContent = 'Click anywhere on the plot to start a path.'; };
  draw();
})();

/* ============================================================================
   §2 Chain rule walkthrough
   ============================================================================ */
(function () {
  const c = document.getElementById('d3-canvas');
  const ctx = c.getContext('2d');
  const xIn = document.getElementById('d3-x');
  const out = document.getElementById('d3-readout');
  const W = c.width, H = c.height;
  function f(x) { return Math.sin(x*x); }
  function g(x) { return x*x; }
  function h(u) { return Math.sin(u); }
  function gp(x) { return 2*x; }
  function hp(u) { return Math.cos(u); }
  function fp(x) { return hp(g(x)) * gp(x); }
  function panel(ox, oy, w, ht, label, drawFn) {
    ctx.fillStyle = 'white';
    ctx.strokeStyle = '#CFD7DF';
    ctx.fillRect(ox, oy, w, ht);
    ctx.strokeRect(ox, oy, w, ht);
    ctx.fillStyle = '#1F4E79'; ctx.font = 'bold 12px sans-serif';
    ctx.fillText(label, ox + 8, oy + 16);
    drawFn(ox, oy, w, ht);
  }
  function plot(xmin, xmax, ymin, ymax, ox, oy, w, ht, color, fn, marker, markVal) {
    const px = x => ox + (x-xmin)/(xmax-xmin) * w;
    const py = y => oy + ht - (y-ymin)/(ymax-ymin) * ht;
    // axes
    ctx.strokeStyle = '#EFF2F5'; ctx.beginPath();
    ctx.moveTo(ox, py(0)); ctx.lineTo(ox+w, py(0)); ctx.stroke();
    if (xmin < 0) { ctx.beginPath(); ctx.moveTo(px(0), oy+20); ctx.lineTo(px(0), oy+ht); ctx.stroke(); }
    // curve
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    for (let i=0; i<=200; i++) {
      const x = xmin + (xmax-xmin) * i/200;
      const y = fn(x);
      (i?ctx.lineTo:ctx.moveTo).call(ctx, px(x), py(y));
    }
    ctx.stroke();
    if (marker) {
      const y = fn(markVal);
      ctx.fillStyle = '#C00000';
      ctx.beginPath(); ctx.arc(px(markVal), py(y), 5, 0, Math.PI*2); ctx.fill();
    }
  }
  function draw() {
    ctx.clearRect(0,0,W,H);
    const x = +xIn.value;
    const u = g(x);
    const fx = f(x);
    const gpx = gp(x), hpu = hp(u), fpx = fp(x);
    // panel sizes
    const pw = 270, ph = 200;
    panel(20, 60, pw, ph, 'g(x) = x²', (ox, oy, w, ht) => {
      plot(-3, 3, 0, 9, ox+10, oy+30, w-20, ht-50, '#1F4E79', g, true, x);
    });
    panel(310, 60, pw, ph, 'h(u) = sin(u)', (ox, oy, w, ht) => {
      plot(0, 9, -1.2, 1.2, ox+10, oy+30, w-20, ht-50, '#1F4E79', h, true, u);
    });
    panel(600, 60, pw, ph, 'f(x) = h(g(x))', (ox, oy, w, ht) => {
      plot(-3, 3, -1.2, 1.2, ox+10, oy+30, w-20, ht-50, '#1F4E79', f, true, x);
    });
    out.innerHTML =
`x = ${x.toFixed(2)}    u = g(x) = ${u.toFixed(3)}    f(x) = ${fx.toFixed(3)}
  g'(x) = 2x      = ${gpx.toFixed(3)}
  h'(u) = cos(u)  = ${hpu.toFixed(3)}
  f'(x) = h'(g(x)) · g'(x) = ${hpu.toFixed(3)} × ${gpx.toFixed(3)} = ${fpx.toFixed(3)}`;
  }
  xIn.oninput = draw; draw();
})();

/* ============================================================================
   §3 Backprop on a tiny network
   ============================================================================ */
(function () {
  const out = document.getElementById('bp-out');
  const inputs = ['bp-x','bp-y','bp-w','bp-b','bp-act'].map(id => document.getElementById(id));
  function sigmoid(z) { return 1/(1+Math.exp(-z)); }
  function update() {
    const [xEl, yEl, wEl, bEl, actEl] = inputs;
    const x = +xEl.value, y = +yEl.value, w = +wEl.value, b = +bEl.value;
    const act = actEl.value;
    const z = w*x + b;
    let a, dadz;
    if (act === 'sigmoid') { a = sigmoid(z); dadz = a*(1-a); }
    else if (act === 'tanh') { a = Math.tanh(z); dadz = 1 - a*a; }
    else if (act === 'relu') { a = Math.max(0, z); dadz = z > 0 ? 1 : 0; }
    else { a = z; dadz = 1; }
    const L = 0.5 * (a - y)**2;
    const dL_da = a - y;
    const dL_dw = dL_da * dadz * x;
    const dL_db = dL_da * dadz;
    out.textContent =
`Forward pass:
  z = w·x + b      = ${w.toFixed(3)} · ${x.toFixed(3)} + ${b.toFixed(3)} = ${z.toFixed(3)}
  a = σ(z)         = ${act}(${z.toFixed(3)}) = ${a.toFixed(3)}
  L = ½(a − y)²    = ½·(${a.toFixed(3)} − ${y.toFixed(3)})² = ${L.toFixed(4)}

Backward pass (chain rule, outside in):
  ∂L/∂a   = (a − y)        = ${dL_da.toFixed(3)}
  ∂a/∂z   = σ'(z)          = ${dadz.toFixed(3)}
  ∂z/∂w   = x              = ${x.toFixed(3)}
  ∂z/∂b   = 1

  ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w  = ${dL_da.toFixed(3)} × ${dadz.toFixed(3)} × ${x.toFixed(3)} = ${dL_dw.toFixed(4)}
  ∂L/∂b = ∂L/∂a · ∂a/∂z · ∂z/∂b  = ${dL_da.toFixed(3)} × ${dadz.toFixed(3)} × 1            = ${dL_db.toFixed(4)}

# In PyTorch:
w_torch.grad  =>  ${dL_dw.toFixed(4)}
b_torch.grad  =>  ${dL_db.toFixed(4)}`;
  }
  inputs.forEach(el => { el.oninput = update; el.onchange = update; });
  update();
})();

/* ============================================================================
   §4 Gradient descent stepper
   ============================================================================ */
(function () {
  const c = document.getElementById('gd-canvas'); const ctx = c.getContext('2d');
  const lr = document.getElementById('gd-lr'), w0 = document.getElementById('gd-w0');
  const stepBtn = document.getElementById('gd-step');
  const autoBtn = document.getElementById('gd-auto');
  const resetBtn = document.getElementById('gd-reset');
  const out = document.getElementById('gd-readout');
  let w = +w0.value, step = 0, trail = [];
  function L(w) { return (w-3)**2; }
  function dL(w) { return 2*(w-3); }
  function reset() { w = +w0.value; step = 0; trail = [[w, L(w)]]; draw(); }
  function update() { w = w - (+lr.value) * dL(w); step++; trail.push([w, L(w)]); draw(); }
  function draw() {
    const W = c.width, H = c.height; ctx.clearRect(0,0,W,H);
    const wmin = -2, wmax = 8, lmin = 0, lmax = 30;
    const px = w => (w-wmin)/(wmax-wmin) * (W-60) + 40;
    const py = l => H - 30 - Math.min(1, l/lmax) * (H - 50);
    ctx.strokeStyle = '#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(px(0), 20); ctx.lineTo(px(0), H-30); ctx.stroke();
    // loss curve
    ctx.strokeStyle = '#1F4E79'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i=0;i<=100;i++) {
      const wv = wmin + (wmax-wmin)*i/100;
      (i?ctx.lineTo:ctx.moveTo).call(ctx, px(wv), py(L(wv)));
    }
    ctx.stroke();
    // trail
    if (trail.length > 1) {
      ctx.strokeStyle = '#C00000'; ctx.lineWidth = 1.5; ctx.setLineDash([3,3]); ctx.beginPath();
      trail.forEach((p, i) => { const x = px(clamp(p[0], wmin, wmax)), y = py(Math.min(p[1], lmax));
        (i?ctx.lineTo:ctx.moveTo).call(ctx, x, y); });
      ctx.stroke(); ctx.setLineDash([]);
    }
    // minimum
    ctx.fillStyle = '#1B7340';
    ctx.beginPath(); ctx.arc(px(3), py(0), 5, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#555'; ctx.font='12px sans-serif';
    ctx.fillText('minimum at w = 3', px(3)+8, py(0)+4);
    // current
    ctx.fillStyle = '#C00000';
    ctx.beginPath(); ctx.arc(px(clamp(w, wmin, wmax)), py(Math.min(L(w), lmax)), 6, 0, Math.PI*2); ctx.fill();
    out.textContent = `step ${step}: w = ${w.toFixed(3)}, L(w) = ${L(w).toFixed(3)}, ∂L/∂w = ${dL(w).toFixed(3)}, η = ${(+lr.value).toFixed(2)}`;
  }
  stepBtn.onclick = update;
  autoBtn.onclick = () => { for (let i=0;i<30;i++) update(); };
  resetBtn.onclick = reset; lr.oninput = draw; w0.oninput = reset; reset();
})();

/* ============================================================================
   §5 Learning rate sweep
   ============================================================================ */
(function () {
  const c = document.getElementById('lr-canvas'); const ctx = c.getContext('2d');
  function L(w) { return (w-3)**2; }
  function traj(lr, w0, n) { const o = [w0]; let w=w0; for (let i=0;i<n;i++) { w -= lr*2*(w-3); o.push(w); } return o; }
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const wmin=-3, wmax=9, lmax=40;
    const px = w => 40 + (w-wmin)/(wmax-wmin)*(W-60);
    const py = l => H - 30 - Math.min(1, l/lmax)*(H-50);
    ctx.setLineDash([5,4]); ctx.strokeStyle = '#888'; ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i=0;i<=200;i++) { const w = wmin+(wmax-wmin)*i/200;
      (i?ctx.lineTo:ctx.moveTo).call(ctx, px(w), py(L(w))); }
    ctx.stroke(); ctx.setLineDash([]);
    const runs = [
      { lr:0.05, color:'#1B7340' },
      { lr:0.30, color:'#1F4E79' },
      { lr:1.10, color:'#C00000' },
    ];
    runs.forEach(r => {
      const tr = traj(r.lr, -1, 30);
      ctx.strokeStyle = r.color; ctx.lineWidth = 2; ctx.beginPath();
      tr.forEach((w,i) => { const x = px(clamp(w,wmin,wmax)), y = py(Math.min(L(w), lmax));
        (i?ctx.lineTo:ctx.moveTo).call(ctx, x, y); });
      ctx.stroke();
      tr.forEach(w => { ctx.fillStyle = r.color;
        ctx.beginPath(); ctx.arc(px(clamp(w,wmin,wmax)), py(Math.min(L(w),lmax)), 3, 0, Math.PI*2); ctx.fill(); });
    });
  }
  draw();
})();

/* ============================================================================
   §6 2-D click-to-descend on stretched bowl
   ============================================================================ */
(function () {
  const c = document.getElementById('d6-canvas'); const ctx = c.getContext('2d');
  const lrIn = document.getElementById('d6-lr');
  const clearBtn = document.getElementById('d6-clear');
  const out = document.getElementById('d6-readout');
  const xmin=-3, xmax=4, ymin=-3, ymax=2;
  const W=c.width, H=c.height;
  const px = w => 40 + (w-xmin)/(xmax-xmin) * (W-60);
  const py = b => H - 30 - (b-ymin)/(ymax-ymin) * (H-50);
  function L(w, b) { return (w-1)**2 + 4*(b+1)**2; }
  function grad(w, b) { return [2*(w-1), 8*(b+1)]; }
  const paths = [];
  function draw() {
    ctx.clearRect(0,0,W,H);
    // shaded bowl
    for (let i=0;i<80;i++) for (let j=0;j<60;j++) {
      const w = xmin+(xmax-xmin)*(i+0.5)/80, b = ymin+(ymax-ymin)*(j+0.5)/60;
      const v = L(w,b); const t = clamp(v/30, 0, 1);
      ctx.fillStyle = `rgb(${Math.round(255-t*100)},${Math.round(255-t*60)},${Math.round(255-t*30)})`;
      ctx.fillRect(px(w)-(W-60)/80/2, py(b)-(H-50)/60/2, (W-60)/80+1, (H-50)/60+1);
    }
    // elliptical contours
    ctx.strokeStyle = '#1F4E79'; ctx.lineWidth = 0.8;
    [1,4,9,16].forEach(level => {
      ctx.beginPath();
      for (let a=0; a<=Math.PI*2+0.05; a+=Math.PI/40) {
        const w = 1 + Math.sqrt(level)*Math.cos(a);
        const b = -1 + Math.sqrt(level/4)*Math.sin(a);
        if (a===0) ctx.moveTo(px(w), py(b)); else ctx.lineTo(px(w), py(b));
      }
      ctx.stroke();
    });
    ctx.fillStyle = '#1B7340';
    ctx.beginPath(); ctx.arc(px(1), py(-1), 6, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#1A1A1A'; ctx.font='12px sans-serif';
    ctx.fillText('(1, −1)', px(1)+10, py(-1)-4);
    // paths
    paths.forEach(p => {
      ctx.strokeStyle = p.color; ctx.lineWidth = 2;
      ctx.beginPath();
      p.points.forEach((pt,i) => { (i?ctx.lineTo:ctx.moveTo).call(ctx, px(pt[0]), py(pt[1])); });
      ctx.stroke();
      ctx.fillStyle = p.color;
      ctx.beginPath(); ctx.arc(px(p.points[0][0]), py(p.points[0][1]), 5, 0, Math.PI*2); ctx.fill();
    });
  }
  function descend(w0, b0, lr) {
    const pts = [[w0,b0]]; let w=w0, b=b0;
    for (let i=0;i<80;i++) {
      const g = grad(w,b);
      w -= lr*g[0]; b -= lr*g[1];
      pts.push([w,b]);
      if (Math.abs(g[0])+Math.abs(g[1]) < 0.005) break;
    }
    return pts;
  }
  c.addEventListener('click', (e) => {
    const r = c.getBoundingClientRect();
    const w0 = xmin + ((e.clientX - r.left) * c.width / r.width - 40) / (W-60) * (xmax-xmin);
    const b0 = ymin + (H - 30 - (e.clientY - r.top) * c.height / r.height) / (H-50) * (ymax-ymin);
    const colors = ['#C00000','#8E44AD','#F9A825','#1B7340'];
    const pts = descend(w0, b0, +lrIn.value);
    paths.push({ points: pts, color: colors[paths.length % colors.length] });
    out.textContent = `Path ${paths.length}: η = ${(+lrIn.value).toFixed(3)}, ${pts.length} steps to converge`;
    draw();
  });
  clearBtn.onclick = () => { paths.length = 0; out.textContent = 'Click anywhere on the plot to start a path.'; draw(); };
  draw();
})();

/* ============================================================================
   §7 SGD batch-size comparison
   ============================================================================ */
(function () {
  const c = document.getElementById('sgd-canvas'); const ctx = c.getContext('2d');
  const runBtn = document.getElementById('sgd-run');
  const resetBtn = document.getElementById('sgd-reset');
  const out = document.getElementById('sgd-readout');
  let curves = [];
  function dataset() {
    const N = 1024; const out = [];
    for (let i=0;i<N;i++) {
      const x = (Math.random()*4-2);
      const y = 2*x - 1 + (Math.random()*2-1)*0.5;
      out.push([x,y]);
    }
    return out;
  }
  function run(bs, data) {
    const losses = [];
    let w=0, b=0; const lr=0.05;
    const steps = 200;
    for (let s=0;s<steps;s++) {
      // sample batch
      let gw=0, gb=0, L=0;
      for (let k=0;k<bs;k++) {
        const [x,y] = data[Math.floor(Math.random()*data.length)];
        const r = w*x + b - y;
        gw += 2*r*x; gb += 2*r; L += r*r;
      }
      gw /= bs; gb /= bs; L /= bs;
      losses.push(L);
      w -= lr*gw; b -= lr*gb;
    }
    return losses;
  }
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    if (curves.length === 0) {
      ctx.fillStyle='#888'; ctx.font='13px sans-serif';
      ctx.fillText('Press Run to compare batch sizes.', W/2-130, H/2);
      return;
    }
    const xmin=0, xmax=200, ymin=0, ymax=5;
    const px = i => 40 + i/(xmax-xmin)*(W-60);
    const py = v => H - 30 - clamp(v, ymin, ymax)/(ymax-ymin)*(H-50);
    ctx.strokeStyle = '#CFD7DF'; ctx.beginPath();
    ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(40, 20); ctx.lineTo(40, H-30); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    [0,1,2,3,4,5].forEach(v => ctx.fillText(v.toFixed(0), 18, py(v)+4));
    [0,50,100,150,200].forEach(i => ctx.fillText('step '+i, px(i)-14, H-12));
    curves.forEach(c2 => {
      ctx.strokeStyle = c2.color; ctx.lineWidth = 1.6;
      ctx.beginPath();
      c2.losses.forEach((v, i) => (i?ctx.lineTo:ctx.moveTo).call(ctx, px(i), py(v)));
      ctx.stroke();
    });
    ctx.font='bold 12px sans-serif';
    curves.forEach((c2, i) => { ctx.fillStyle = c2.color; ctx.fillText(c2.label, W-180, 28 + i*16); });
  }
  runBtn.onclick = () => {
    const data = dataset();
    curves = [
      { losses: run(1, data),   color: '#C00000', label: 'batch_size = 1 (SGD)' },
      { losses: run(16, data),  color: '#F9A825', label: 'batch_size = 16' },
      { losses: run(128, data), color: '#1B7340', label: 'batch_size = 128' },
    ];
    out.textContent = `1024-point synthetic linear regression, η = 0.05, 200 steps`;
    draw();
  };
  resetBtn.onclick = () => { curves = []; draw(); out.textContent='Press Run to compare batch sizes.'; };
  draw();
})();

/* ============================================================================
   §8 Optimizer race
   ============================================================================ */
(function () {
  const c = document.getElementById('opt-canvas'); const ctx = c.getContext('2d');
  const runBtn = document.getElementById('opt-run');
  const resetBtn = document.getElementById('opt-reset');
  const out = document.getElementById('opt-readout');
  let paths = [];
  const xmin=-3, xmax=4, ymin=-3, ymax=2;
  const W=c.width, H=c.height;
  const px = w => 40 + (w-xmin)/(xmax-xmin) * (W-60);
  const py = b => H - 30 - (b-ymin)/(ymax-ymin) * (H-50);
  function grad(w,b) { return [2*(w-1), 8*(b+1)]; }
  function sgd(w,b,lr,n) {
    const pts=[[w,b]];
    for (let i=0;i<n;i++) { const g=grad(w,b); w-=lr*g[0]; b-=lr*g[1]; pts.push([w,b]); }
    return pts;
  }
  function mom(w,b,lr,mu,n) {
    const pts=[[w,b]]; let vw=0, vb=0;
    for (let i=0;i<n;i++) { const g=grad(w,b);
      vw = mu*vw - lr*g[0]; vb = mu*vb - lr*g[1];
      w += vw; b += vb; pts.push([w,b]); }
    return pts;
  }
  function adam(w,b,lr,n) {
    const pts=[[w,b]]; let mw=0,mb=0,vw=0,vb=0; const b1=0.9,b2=0.999,e=1e-8;
    for (let i=0;i<n;i++) { const g=grad(w,b);
      mw=b1*mw+(1-b1)*g[0]; mb=b1*mb+(1-b1)*g[1];
      vw=b2*vw+(1-b2)*g[0]*g[0]; vb=b2*vb+(1-b2)*g[1]*g[1];
      const t=i+1; const mhw=mw/(1-Math.pow(b1,t)), mhb=mb/(1-Math.pow(b1,t));
      const vhw=vw/(1-Math.pow(b2,t)), vhb=vb/(1-Math.pow(b2,t));
      w -= lr*mhw/(Math.sqrt(vhw)+e); b -= lr*mhb/(Math.sqrt(vhb)+e); pts.push([w,b]); }
    return pts;
  }
  function draw() {
    ctx.clearRect(0,0,W,H);
    // contours
    for (let i=0;i<80;i++) for (let j=0;j<60;j++) {
      const w = xmin+(xmax-xmin)*(i+0.5)/80, b = ymin+(ymax-ymin)*(j+0.5)/60;
      const v = (w-1)**2 + 4*(b+1)**2; const t = clamp(v/30, 0, 1);
      ctx.fillStyle = `rgb(${Math.round(255-t*100)},${Math.round(255-t*60)},${Math.round(255-t*30)})`;
      ctx.fillRect(px(w)-(W-60)/80/2, py(b)-(H-50)/60/2, (W-60)/80+1, (H-50)/60+1);
    }
    ctx.strokeStyle = '#1F4E79'; ctx.lineWidth = 0.8;
    [1,4,9,16].forEach(level => {
      ctx.beginPath();
      for (let a=0; a<=Math.PI*2+0.05; a+=Math.PI/40) {
        const w = 1 + Math.sqrt(level)*Math.cos(a);
        const b = -1 + Math.sqrt(level/4)*Math.sin(a);
        if (a===0) ctx.moveTo(px(w), py(b)); else ctx.lineTo(px(w), py(b));
      }
      ctx.stroke();
    });
    ctx.fillStyle = '#1B7340';
    ctx.beginPath(); ctx.arc(px(1), py(-1), 6, 0, Math.PI*2); ctx.fill();
    paths.forEach(p => {
      ctx.strokeStyle = p.color; ctx.lineWidth = 2; ctx.beginPath();
      p.points.forEach((pt,i) => { (i?ctx.lineTo:ctx.moveTo).call(ctx, px(pt[0]), py(pt[1])); });
      ctx.stroke();
    });
    if (paths.length) {
      ctx.font='bold 12px sans-serif';
      paths.forEach((p,i) => { ctx.fillStyle = p.color; ctx.fillText(p.label, W-180, 28 + i*16); });
    }
  }
  runBtn.onclick = () => {
    const w0=-2, b0=1;
    paths = [
      { points: sgd(w0,b0,0.10,80), color:'#C00000', label:'SGD η=0.10' },
      { points: mom(w0,b0,0.05,0.9,80), color:'#F9A825', label:'SGD + momentum (μ=0.9)' },
      { points: adam(w0,b0,0.30,80), color:'#1F4E79', label:'Adam η=0.30' },
    ];
    out.textContent = `All start at (−2, 1); ran 80 steps each.`;
    draw();
  };
  resetBtn.onclick = () => { paths = []; draw(); out.textContent='Press Race to compare optimizers.'; };
  draw();
})();

/* ============================================================================
   §9 Autograd calculator
   ============================================================================ */
(function () {
  const out = document.getElementById('ag-out');
  const fSel = document.getElementById('ag-f');
  const xIn = document.getElementById('ag-x');
  const yIn = document.getElementById('ag-y');
  const funcs = [
    { f: (x,y) => x*x + 3*x*y + y*y, label: 'x² + 3xy + y²',
      dx: (x,y) => 2*x + 3*y, dy: (x,y) => 3*x + 2*y,
      dxs: '2x + 3y', dys: '3x + 2y' },
    { f: (x,y) => Math.sin(x*y), label: 'sin(x · y)',
      dx: (x,y) => y*Math.cos(x*y), dy: (x,y) => x*Math.cos(x*y),
      dxs: 'y · cos(x·y)', dys: 'x · cos(x·y)' },
    { f: (x,y) => Math.exp(-(x*x+y*y)), label: 'e^(−(x² + y²))',
      dx: (x,y) => -2*x*Math.exp(-(x*x+y*y)), dy: (x,y) => -2*y*Math.exp(-(x*x+y*y)),
      dxs: '−2x · e^(−(x²+y²))', dys: '−2y · e^(−(x²+y²))' },
    { f: (x,y) => x*Math.exp(-y), label: 'x · exp(−y)',
      dx: (x,y) => Math.exp(-y), dy: (x,y) => -x*Math.exp(-y),
      dxs: 'exp(−y)', dys: '−x · exp(−y)' },
  ];
  function update() {
    const f = funcs[+fSel.value]; const x = +xIn.value, y = +yIn.value;
    const v = f.f(x,y); const dx = f.dx(x,y), dy = f.dy(x,y);
    out.textContent =
`# Forward
f(x, y) = ${f.label}
f(${x}, ${y}) = ${v.toFixed(4)}

# Analytic partials
∂f/∂x = ${f.dxs}    → at (${x}, ${y}) = ${dx.toFixed(4)}
∂f/∂y = ${f.dys}    → at (${x}, ${y}) = ${dy.toFixed(4)}

# In PyTorch
x = torch.tensor(${x}, requires_grad=True)
y = torch.tensor(${y}, requires_grad=True)
f = ${f.label.replace(/·/g,'*').replace(/²/g,'**2')}
f.backward()
x.grad.item()  ≈  ${dx.toFixed(4)}
y.grad.item()  ≈  ${dy.toFixed(4)}`;
  }
  fSel.onchange = update; xIn.oninput = update; yIn.oninput = update; update();
})();

/* ============================================================================
   §10 Loss/gradient profiles
   ============================================================================ */
(function () {
  const c = document.getElementById('lp-canvas'); const ctx = c.getContext('2d');
  const sl = document.getElementById('lp-out');
  const out = document.getElementById('lp-readout');
  function mse(r){ return r*r; } function dmse(r){ return 2*r; }
  function mae(r){ return Math.abs(r); } function dmae(r){ return r>0?1:(r<0?-1:0); }
  function huber(r, d){ return Math.abs(r) <= d ? 0.5*r*r : d*(Math.abs(r)-0.5*d); }
  function dhuber(r, d){ return Math.abs(r) <= d ? r : d*Math.sign(r); }
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const outlier = +sl.value;
    // panel layout: loss left, gradient right
    function panel(ox, oy, w, ht, title, fn, ymax) {
      ctx.fillStyle = '#FFF'; ctx.strokeStyle = '#CFD7DF';
      ctx.fillRect(ox, oy, w, ht); ctx.strokeRect(ox, oy, w, ht);
      ctx.fillStyle = '#1F4E79'; ctx.font='bold 12px sans-serif';
      ctx.fillText(title, ox+10, oy+18);
      const xmin=-4, xmax=4;
      const px = x => ox + 30 + (x-xmin)/(xmax-xmin) * (w-50);
      const py = y => oy + ht - 20 - clamp(y, -ymax, ymax)/(2*ymax)*(ht-40) - (ht-40)/2;
      // axes
      ctx.strokeStyle = '#EFF2F5';
      ctx.beginPath(); ctx.moveTo(ox+30, py(0)); ctx.lineTo(ox+w-20, py(0)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px(0), oy+25); ctx.lineTo(px(0), oy+ht-20); ctx.stroke();
      // three curves
      const colors = ['#1F4E79','#C00000','#1B7340'];
      const fns = [
        (r) => fn === 'L' ? mse(r) : dmse(r),
        (r) => fn === 'L' ? mae(r) : dmae(r),
        (r) => fn === 'L' ? huber(r, 1.0) : dhuber(r, 1.0),
      ];
      fns.forEach((F, idx) => {
        ctx.strokeStyle = colors[idx]; ctx.lineWidth = 2; ctx.beginPath();
        for (let i=0;i<=200;i++) {
          const r = xmin + (xmax-xmin)*i/200;
          (i?ctx.lineTo:ctx.moveTo).call(ctx, px(r), py(F(r)));
        }
        ctx.stroke();
      });
      // outlier marker
      ctx.fillStyle = '#C00000';
      ctx.beginPath(); ctx.arc(px(outlier), py(fns[0](outlier)), 4, 0, Math.PI*2); ctx.fill();
    }
    panel(20, 20, 420, 280, 'Loss as a function of residual r', 'L', 8);
    panel(460, 20, 400, 280, 'Gradient ∂L/∂r', 'G', 4);
    // legend
    ctx.font='bold 12px sans-serif';
    ctx.fillStyle = '#1F4E79'; ctx.fillText('MSE', 50, 300);
    ctx.fillStyle = '#C00000'; ctx.fillText('MAE', 100, 300);
    ctx.fillStyle = '#1B7340'; ctx.fillText('Huber (δ=1)', 150, 300);
    out.textContent =
      `Outlier residual r = ${outlier.toFixed(2)}: MSE = ${mse(outlier).toFixed(2)} (∂=${dmse(outlier).toFixed(2)}) · `+
      `MAE = ${mae(outlier).toFixed(2)} (∂=${dmae(outlier).toFixed(2)}) · `+
      `Huber = ${huber(outlier, 1.0).toFixed(2)} (∂=${dhuber(outlier, 1.0).toFixed(2)})`;
  }
  sl.oninput = draw; draw();
})();

/* ============================================================================
   §11 Linear regression demo
   ============================================================================ */
(function () {
  const c = document.getElementById('lr-canvas'); const ctx = c.getContext('2d');
  const wIn = document.getElementById('lr-w'), bIn = document.getElementById('lr-b');
  const fitBtn = document.getElementById('lr-fit');
  const newBtn = document.getElementById('lr-newdata');
  const outlierBtn = document.getElementById('lr-outlier');
  const out = document.getElementById('lr-readout');
  let data = makeData();
  function makeData() {
    const d = [];
    for (let i=0;i<30;i++) {
      const x = -2 + i*4/29;
      const y = 2*x - 1 + (Math.random()*2-1)*0.9;
      d.push([x,y]);
    }
    return d;
  }
  function metrics(w, b) {
    let sse=0, sae=0, mu=0;
    for (const [x,y] of data) mu += y;
    mu /= data.length;
    let sst=0;
    for (const [x,y] of data) {
      const r = w*x + b - y;
      sse += r*r; sae += Math.abs(r); sst += (y - mu)**2;
    }
    return { mse: sse/data.length, mae: sae/data.length, r2: 1 - sse/sst };
  }
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const xmin=-2.5, xmax=2.5, ymin=-8, ymax=8;
    const px = x => 40 + (x-xmin)/(xmax-xmin) * (W-60);
    const py = y => H - 30 - (y-ymin)/(ymax-ymin) * (H-50);
    ctx.strokeStyle = '#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(px(0), 20); ctx.lineTo(px(0), H-30); ctx.stroke();
    ctx.fillStyle = '#1F4E79';
    for (const [x,y] of data) { ctx.beginPath(); ctx.arc(px(x), py(y), 4, 0, Math.PI*2); ctx.fill(); }
    const w = +wIn.value, b = +bIn.value;
    ctx.strokeStyle = '#C00000'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px(xmin), py(w*xmin+b)); ctx.lineTo(px(xmax), py(w*xmax+b)); ctx.stroke();
    ctx.strokeStyle = '#C00000'; ctx.lineWidth = 1; ctx.setLineDash([3,3]);
    for (const [x,y] of data) { ctx.beginPath(); ctx.moveTo(px(x), py(y));
      ctx.lineTo(px(x), py(w*x+b)); ctx.stroke(); }
    ctx.setLineDash([]);
    const m = metrics(w, b);
    out.textContent = `w=${w.toFixed(2)}, b=${b.toFixed(2)} · MSE=${m.mse.toFixed(3)} · MAE=${m.mae.toFixed(3)} · R²=${m.r2.toFixed(3)}`;
  }
  fitBtn.onclick = () => {
    let w = +wIn.value, b = +bIn.value;
    const lr = 0.05;
    for (let it=0; it<400; it++) {
      let gw=0, gb=0;
      for (const [x,y] of data) { const r = w*x + b - y; gw += 2*r*x; gb += 2*r; }
      gw /= data.length; gb /= data.length;
      w -= lr*gw; b -= lr*gb;
    }
    wIn.value = w.toFixed(2); bIn.value = b.toFixed(2); draw();
  };
  newBtn.onclick = () => { data = makeData(); draw(); };
  outlierBtn.onclick = () => { data.push([-2, 7]); draw(); };
  wIn.oninput = draw; bIn.oninput = draw; draw();
})();

/* ============================================================================
   §12 Train/val/test split visualization
   ============================================================================ */
(function () {
  const c = document.getElementById('sp-canvas'); const ctx = c.getContext('2d');
  const trainIn = document.getElementById('sp-train');
  const valIn = document.getElementById('sp-val');
  const out = document.getElementById('sp-readout');
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const train = +trainIn.value;
    const remaining = 100 - train;
    const val = remaining * (+valIn.value) / 100;
    const test = remaining - val;
    // strip
    const stripY = 60, stripH = 50;
    const trainW = (train/100)*W;
    const valW = (val/100)*W;
    const testW = (test/100)*W;
    ctx.fillStyle = '#1F4E79'; ctx.fillRect(0, stripY, trainW, stripH);
    ctx.fillStyle = '#F9A825'; ctx.fillRect(trainW, stripY, valW, stripH);
    ctx.fillStyle = '#1B7340'; ctx.fillRect(trainW+valW, stripY, testW, stripH);
    ctx.fillStyle = 'white'; ctx.font='bold 13px sans-serif';
    if (trainW > 60) ctx.fillText(`train (${train}%)`, trainW/2 - 30, stripY + 30);
    if (valW > 40) ctx.fillText(`val (${val.toFixed(0)}%)`, trainW + valW/2 - 24, stripY + 30);
    if (testW > 40) ctx.fillText(`test (${test.toFixed(0)}%)`, trainW + valW + testW/2 - 24, stripY + 30);
    // notes
    ctx.fillStyle = '#555'; ctx.font='12px sans-serif';
    ctx.fillText('fit parameters here →', 8, stripY - 6);
    ctx.fillText('← pick hyperparameters here →', trainW - 60, stripY + stripH + 18);
    ctx.fillText('← honest generalization estimate (used once)', trainW + valW - 20, stripY + stripH + 18);
    out.textContent = `train ${train}% / val ${val.toFixed(1)}% / test ${test.toFixed(1)}%  —  total = 100%`;
  }
  trainIn.oninput = draw; valIn.oninput = draw; draw();
})();

/* ============================================================================
   §14 Convergence diagnostics
   ============================================================================ */
(function () {
  const c = document.getElementById('cv-canvas'); const ctx = c.getContext('2d');
  const out = document.getElementById('cv-readout');
  let pattern = null;
  function curve(epochs, fn) { const a = []; for (let e=0;e<=epochs;e++) a.push(fn(e)); return a; }
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    if (!pattern) { ctx.fillStyle='#888'; ctx.font='13px sans-serif';
      ctx.fillText('Pick a pattern to draw the curves.', W/2-130, H/2); return; }
    const train = pattern.train, val = pattern.val;
    const E = train.length - 1;
    const px = e => 40 + e/E*(W-60);
    const py = v => H - 30 - clamp(v, 0, 1.4)/1.4*(H-50);
    ctx.strokeStyle = '#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(40, 20); ctx.lineTo(40, H-30); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    [0,0.2,0.5,1.0].forEach(v => ctx.fillText(v.toFixed(1), 18, py(v)+3));
    ctx.fillText('epoch', W-50, H-12);
    ctx.fillText('loss', 8, 20);
    // train
    ctx.strokeStyle = '#1F4E79'; ctx.lineWidth = 2; ctx.beginPath();
    train.forEach((v,i) => (i?ctx.lineTo:ctx.moveTo).call(ctx, px(i), py(v)));
    ctx.stroke();
    // val
    ctx.strokeStyle = '#C00000'; ctx.lineWidth = 2; ctx.beginPath();
    val.forEach((v,i) => (i?ctx.lineTo:ctx.moveTo).call(ctx, px(i), py(v)));
    ctx.stroke();
    ctx.fillStyle = '#1F4E79'; ctx.font='bold 12px sans-serif';
    ctx.fillText('training loss', 60, 28);
    ctx.fillStyle = '#C00000';
    ctx.fillText('validation loss', 60, 46);
    out.textContent = pattern.label;
  }
  const patterns = {
    healthy: {
      train: curve(60, e => 1.0*Math.exp(-e/12) + 0.10),
      val:   curve(60, e => 1.0*Math.exp(-e/12) + 0.13),
      label: 'Healthy: train and val both flatten near the same value; small gap; ready to ship.',
    },
    overfit: {
      train: curve(60, e => 1.0*Math.exp(-e/8) + 0.02),
      val:   curve(60, e => 1.0*Math.exp(-e/12) + 0.20 + Math.max(0, (e-20)*0.012)),
      label: 'Overfitting: train keeps dropping; val flattens then rises after ~epoch 20. Add regularization or stop earlier.',
    },
    underfit: {
      train: curve(60, e => 0.85 - 0.02*e/60 + 0.02*Math.sin(e/4)),
      val:   curve(60, e => 0.85 - 0.02*e/60 + 0.02*Math.sin(e/4 + 0.5)),
      label: 'Underfitting: both losses stay high. The model lacks capacity (or features). Make it bigger or feature-engineer.',
    },
    'lr-too-high': {
      train: curve(60, e => 0.5 + 0.4*Math.sin(e*0.7) + Math.random()*0.05),
      val:   curve(60, e => 0.6 + 0.4*Math.cos(e*0.7) + Math.random()*0.05),
      label: 'LR too high: both losses oscillate wildly without trending. Divide the learning rate by 3-10 and rerun.',
    },
  };
  document.querySelectorAll('[data-pat]').forEach(b => {
    b.onclick = () => { pattern = patterns[b.dataset.pat]; draw(); };
  });
  draw();
})();

/* ============================================================================
   §15 Architecture diagram
   ============================================================================ */
(function () {
  const c = document.getElementById('arch-canvas'); const ctx = c.getContext('2d');
  function box(x, y, w, h, fill, stroke, title, sub) {
    ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 2;
    if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(x, y, w, h, 10); ctx.fill(); ctx.stroke(); }
    else { ctx.fillRect(x,y,w,h); ctx.strokeRect(x,y,w,h); }
    ctx.fillStyle = stroke; ctx.font = 'bold 14px sans-serif';
    ctx.fillText(title, x + 14, y + 26);
    ctx.fillStyle = '#333'; ctx.font = '12px sans-serif';
    sub.forEach((s, i) => ctx.fillText(s, x + 14, y + 48 + i * 16));
  }
  function arrow(x1, y1, x2, y2, label) {
    ctx.strokeStyle = '#555'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 9*Math.cos(ang-0.35), y2 - 9*Math.sin(ang-0.35));
    ctx.lineTo(x2 - 9*Math.cos(ang+0.35), y2 - 9*Math.sin(ang+0.35));
    ctx.closePath(); ctx.fillStyle = '#555'; ctx.fill();
    if (label) { ctx.fillStyle = '#555'; ctx.font='11px sans-serif';
      ctx.fillText(label, (x1+x2)/2 - 30, (y1+y2)/2 - 8); }
  }
  ctx.clearRect(0,0,880,280);
  box(40, 80, 220, 110, '#EAF1F8', '#1F4E79', 'Streamlit Cloud',
      ['UI tier', 'anon-key reads', 'POST /predict → FastAPI']);
  box(330, 80, 220, 110, '#EAF1F8', '#1F4E79', 'Render.com',
      ['FastAPI service', 'service-role writes', '/train · /predict · /runs']);
  box(620, 80, 220, 110, '#EAF1F8', '#1F4E79', 'Supabase Postgres',
      ['data tier', 'datasets · runs · predictions', 'SQL migrations']);
  arrow(260, 135, 330, 135, 'HTTPS');
  arrow(550, 135, 620, 135, 'service-role');
  ctx.strokeStyle = '#888'; ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(150, 190); ctx.lineTo(150, 230); ctx.lineTo(730, 230); ctx.lineTo(730, 190);
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#555'; ctx.font='11px sans-serif';
  ctx.fillText('Streamlit anon-key reads (read-only)', 340, 246);
})();

/* ============================================================================
   §16 Sequence diagram
   ============================================================================ */
(function () {
  const c = document.getElementById('seq-canvas'); const ctx = c.getContext('2d');
  const nextBtn = document.getElementById('seq-next');
  const resetBtn = document.getElementById('seq-reset');
  const out = document.getElementById('seq-readout');
  const lanes = ['User', 'Streamlit Cloud', 'Render (FastAPI)', 'Supabase'];
  const messages = [
    { from: 0, to: 1, label: 'click "Train"',         note: 'User submits form' },
    { from: 1, to: 2, label: 'POST /train (Pydantic)', note: 'JSON body sent to FastAPI' },
    { from: 2, to: 3, label: 'SELECT dataset',         note: 'FastAPI reads training data' },
    { from: 3, to: 2, label: 'dataset rows',           note: 'Postgres returns rows' },
    { from: 2, to: 2, label: 'fit model (loop)',       note: 'PyTorch training loop' },
    { from: 2, to: 3, label: 'INSERT INTO runs',       note: 'Persist final metrics + weights ref' },
    { from: 2, to: 1, label: '200 OK + run_id',        note: 'Trained, returns ID' },
    { from: 1, to: 0, label: 'render chart',           note: 'Streamlit displays loss curve' },
  ];
  let stepIdx = 0;
  function draw() {
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const laneW = W / lanes.length;
    // lane headers
    ctx.fillStyle = '#1F4E79'; ctx.font='bold 13px sans-serif';
    lanes.forEach((l, i) => {
      const cx = i*laneW + laneW/2;
      ctx.fillRect(cx-60, 20, 120, 28);
      ctx.fillStyle = 'white'; ctx.fillText(l, cx-40, 38);
      ctx.fillStyle = '#1F4E79';
    });
    // lifelines
    ctx.strokeStyle = '#CFD7DF';
    lanes.forEach((l, i) => {
      const cx = i*laneW + laneW/2;
      ctx.beginPath(); ctx.moveTo(cx, 48); ctx.lineTo(cx, H-20); ctx.stroke();
    });
    // messages
    messages.forEach((m, i) => {
      const y = 80 + i*36;
      const active = i < stepIdx;
      const cur = i === stepIdx - 1;
      ctx.strokeStyle = cur ? '#C00000' : (active ? '#1F4E79' : '#D0D8E0');
      ctx.lineWidth = cur ? 2.5 : (active ? 1.6 : 1);
      const fx = m.from*laneW + laneW/2;
      const tx = m.to*laneW + laneW/2;
      if (m.from === m.to) {
        // self-loop
        ctx.beginPath();
        ctx.moveTo(fx, y); ctx.lineTo(fx + 30, y);
        ctx.lineTo(fx + 30, y + 14); ctx.lineTo(fx, y + 14);
        ctx.stroke();
        // arrowhead
        ctx.beginPath();
        ctx.moveTo(fx, y+14);
        ctx.lineTo(fx + 9, y + 14 - 4);
        ctx.lineTo(fx + 9, y + 14 + 4);
        ctx.closePath(); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
      } else {
        ctx.beginPath(); ctx.moveTo(fx, y); ctx.lineTo(tx, y); ctx.stroke();
        const ang = tx > fx ? 0 : Math.PI;
        ctx.beginPath();
        ctx.moveTo(tx, y);
        ctx.lineTo(tx - 9*Math.cos(ang-0.35), y - 9*Math.sin(ang-0.35));
        ctx.lineTo(tx - 9*Math.cos(ang+0.35), y - 9*Math.sin(ang+0.35));
        ctx.closePath(); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
      }
      ctx.fillStyle = active ? '#1A1A1A' : '#999';
      ctx.font = (cur ? 'bold ' : '') + '11px sans-serif';
      const lx = Math.min(fx, tx) + Math.abs(tx-fx)/2 - 50;
      ctx.fillText(m.label, lx, y - 4);
    });
    out.textContent = `Step ${stepIdx} / ${messages.length}` +
      (stepIdx > 0 ? ` — ${messages[stepIdx-1].note}` : ' — click Next to begin.');
  }
  nextBtn.onclick = () => { if (stepIdx < messages.length) stepIdx++; draw(); };
  resetBtn.onclick = () => { stepIdx = 0; draw(); };
  draw();
})();

/* ============================================================================
   §17 Pydantic validator (simplified)
   ============================================================================ */
(function () {
  const input = document.getElementById('pd-input');
  const out = document.getElementById('pd-out');
  const btn = document.getElementById('pd-validate');
  const badBtn = document.getElementById('pd-bad');
  const schema = {
    dataset_id: { type: 'int', required: true },
    lr:         { type: 'float', min: 0, minExclusive: true, max: 1.0, default: 0.01 },
    epochs:     { type: 'int',   min: 1, max: 1000, default: 100 },
    batch_size: { type: 'int',   min: 1, max: 4096, default: 32 },
  };
  function validate() {
    let body;
    try { body = JSON.parse(input.value); }
    catch (e) {
      out.textContent = `422 Unprocessable Entity\n  - JSON parse error: ${e.message}`;
      return;
    }
    const errors = [];
    Object.entries(schema).forEach(([k, s]) => {
      if (!(k in body)) {
        if (s.required) errors.push({ loc:[k], type:'missing', msg:'field required' });
        return;
      }
      const v = body[k];
      if (s.type === 'int' && !Number.isInteger(v))
        errors.push({ loc:[k], type:'int_parsing', msg:`expected integer, got ${typeof v}` });
      if (s.type === 'float' && typeof v !== 'number')
        errors.push({ loc:[k], type:'float_parsing', msg:`expected float, got ${typeof v}` });
      if (typeof v === 'number') {
        if (s.minExclusive && v <= s.min)
          errors.push({ loc:[k], type:'greater_than', msg:`value must be > ${s.min}` });
        else if (!s.minExclusive && s.min !== undefined && v < s.min)
          errors.push({ loc:[k], type:'greater_than_equal', msg:`value must be ≥ ${s.min}` });
        if (s.max !== undefined && v > s.max)
          errors.push({ loc:[k], type:'less_than_equal', msg:`value must be ≤ ${s.max}` });
      }
    });
    if (errors.length === 0) {
      out.textContent =
`200 OK · Validated TrainRequest:
  dataset_id  = ${body.dataset_id}
  lr          = ${body.lr ?? schema.lr.default}
  epochs      = ${body.epochs ?? schema.epochs.default}
  batch_size  = ${body.batch_size ?? schema.batch_size.default}`;
    } else {
      let s = `422 Unprocessable Entity · ${errors.length} validation error(s):\n`;
      errors.forEach(e => { s += `  - loc: body.${e.loc[0]}\n    type: ${e.type}\n    msg:  ${e.msg}\n`; });
      out.textContent = s;
    }
  }
  btn.onclick = validate;
  badBtn.onclick = () => {
    input.value = JSON.stringify({ dataset_id: "one", lr: 2.0, epochs: 0, batch_size: 32 }, null, 2);
  };
  validate();
})();
