function clamp(v,a,b){return Math.max(a,Math.min(b,v));}
function softmax(arr){const m=Math.max(...arr); const e=arr.map(v=>Math.exp(v-m)); const s=e.reduce((a,b)=>a+b,0); return e.map(v=>v/s);}

/* §1 LayerNorm */
(function(){
  const c=document.getElementById('ln-canvas'), ctx=c.getContext('2d');
  const gIn=document.getElementById('ln-gamma'), bIn=document.getElementById('ln-beta');
  const rBtn=document.getElementById('ln-resample'); const out=document.getElementById('ln-readout');
  let x=null;
  function resample(){const N=12; x=[]; for(let i=0;i<N;i++) x.push(2*Math.random()-1 + (i%3===0?2:0));}
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    if(!x) resample();
    const g=+gIn.value, b=+bIn.value;
    const mu = x.reduce((s,v)=>s+v,0)/x.length;
    const va = x.reduce((s,v)=>s+(v-mu)**2,0)/x.length;
    const eps=1e-5;
    const norm = x.map(v => g * (v - mu) / Math.sqrt(va + eps) + b);
    const bw=(W-80)/x.length;
    const maxAbs = Math.max(...x.map(Math.abs), ...norm.map(Math.abs), 1.5);
    const py = v => H/2 - v/maxAbs*(H/2-30);
    ctx.strokeStyle='#CFD7DF'; ctx.beginPath(); ctx.moveTo(40, H/2); ctx.lineTo(W-20, H/2); ctx.stroke();
    x.forEach((v,i)=>{
      const cx=40+i*bw + bw/2;
      const h=v/maxAbs*(H/2-30);
      ctx.fillStyle='#1F4E79'; ctx.globalAlpha=0.4;
      ctx.fillRect(cx-bw/3, py(0)-(h>0?h:0), bw/1.5, Math.abs(h));
      ctx.globalAlpha=1.0;
      ctx.fillStyle='#1F4E79'; ctx.font='9px monospace';
      ctx.fillText(v.toFixed(2), cx-12, py(v)-2);
    });
    norm.forEach((v,i)=>{
      const cx=40+i*bw + bw/2;
      ctx.fillStyle='#C00000';
      ctx.beginPath(); ctx.arc(cx, py(v), 4, 0, Math.PI*2); ctx.fill();
    });
    ctx.strokeStyle='#C00000'; ctx.lineWidth=2; ctx.beginPath();
    norm.forEach((v,i)=>{const cx=40+i*bw + bw/2; (i?ctx.lineTo:ctx.moveTo).call(ctx, cx, py(v));}); ctx.stroke();
    ctx.fillStyle='#1F4E79'; ctx.font='bold 12px sans-serif';
    ctx.fillText('input x (blue bars)', 50, 20);
    ctx.fillStyle='#C00000';
    ctx.fillText('LayerNorm(x) with γ, β (red dots)', 50, 38);
    out.textContent = `μ = ${mu.toFixed(3)}, σ = ${Math.sqrt(va).toFixed(3)} · output mean = ${(norm.reduce((s,v)=>s+v,0)/norm.length).toFixed(3)}, std = ${Math.sqrt(norm.reduce((s,v)=>s+(v-b)**2,0)/norm.length).toFixed(3)}`;
  }
  rBtn.onclick=()=>{resample(); draw();};
  gIn.oninput=draw; bIn.oninput=draw; draw();
})();

/* §2 Encoder block diagram */
(function(){
  const c=document.getElementById('enc-canvas'), ctx=c.getContext('2d');
  function box(x,y,w,h,fill,stroke,title,sub){
    ctx.fillStyle=fill; ctx.strokeStyle=stroke; ctx.lineWidth=2;
    if(ctx.roundRect){ctx.beginPath(); ctx.roundRect(x,y,w,h,8); ctx.fill(); ctx.stroke();}
    else{ctx.fillRect(x,y,w,h); ctx.strokeRect(x,y,w,h);}
    ctx.fillStyle=stroke; ctx.font='bold 12px sans-serif';
    ctx.fillText(title, x+12, y+20);
    ctx.fillStyle='#333'; ctx.font='10px monospace';
    if(sub) sub.forEach((s,i)=>ctx.fillText(s, x+12, y+38+i*12));
  }
  function arrow(x1,y1,x2,y2,color){
    ctx.strokeStyle=color||'#555'; ctx.lineWidth=1.6;
    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    const ang=Math.atan2(y2-y1,x2-x1);
    ctx.beginPath(); ctx.moveTo(x2,y2);
    ctx.lineTo(x2-9*Math.cos(ang-0.35), y2-9*Math.sin(ang-0.35));
    ctx.lineTo(x2-9*Math.cos(ang+0.35), y2-9*Math.sin(ang+0.35));
    ctx.closePath(); ctx.fillStyle=color||'#555'; ctx.fill();
  }
  const xc=440;
  box(xc-110, 20, 220, 36, '#EAF1F8', '#1F4E79', 'x_in', ['(B, T, d_model)']);
  arrow(xc, 56, xc, 90);
  box(xc-110, 90, 220, 36, '#FFF', '#1F4E79', 'LayerNorm');
  arrow(xc, 126, xc, 150);
  box(xc-130, 150, 260, 50, '#FFF', '#1F4E79', 'MultiHeadAttention',
       ['Q, K, V from same input', 'self-attention']);
  arrow(xc, 200, xc, 220);
  // residual sum 1
  box(xc-50, 220, 100, 28, '#FCE4EC', '#C00000', '+   (add residual)');
  // skip arrow over to right
  ctx.strokeStyle='#C00000'; ctx.lineWidth=2; ctx.setLineDash([4,3]);
  ctx.beginPath(); ctx.moveTo(xc+110, 38); ctx.bezierCurveTo(xc+220, 38, xc+220, 235, xc+50, 235); ctx.stroke();
  ctx.setLineDash([]);
  arrow(xc, 248, xc, 268);
  box(xc-110, 268, 220, 36, '#FFF', '#1F4E79', 'LayerNorm');
  arrow(xc, 304, xc, 324);
  box(xc-130, 324, 260, 50, '#FFF', '#1F4E79', 'MLP', ['Linear → GELU → Linear', '(d → 4d → d)']);
  // second residual
  ctx.strokeStyle='#C00000'; ctx.setLineDash([4,3]);
  ctx.beginPath(); ctx.moveTo(xc-110, 235); ctx.bezierCurveTo(xc-220, 235, xc-220, 400, xc-50, 400); ctx.stroke();
  ctx.setLineDash([]);
  box(xc-50, 380, 100, 28, '#FCE4EC', '#C00000', '+   (add residual)');
  // labels
  ctx.fillStyle='#C00000'; ctx.font='bold 11px sans-serif';
  ctx.fillText('residual', xc+200, 130);
  ctx.fillText('residual', xc-220, 320);
})();

/* §3 Multi-head shape calc */
(function(){
  const ids=['mh-B','mh-T','mh-D','mh-H']; const out=document.getElementById('mh-out');
  function up(){
    const B=+document.getElementById('mh-B').value;
    const T=+document.getElementById('mh-T').value;
    const D=+document.getElementById('mh-D').value;
    const H=+document.getElementById('mh-H').value;
    let warn='';
    if(D%H!==0) warn='\n# ⚠ d_model must be divisible by H. Try H ∈ {' +
      [1,2,4,8,16,32,64].filter(h=>D%h===0).join(', ') + '}.';
    const dk=D/H;
    const attnParams = 4 * D * D;     // W_Q, W_K, W_V, W_O
    out.textContent =
`# Input x:                 (${B}, ${T}, ${D})
# Project to Q, K, V:       each → (${B}, ${T}, ${D})
# Reshape for H heads:      each → (${B}, ${T}, ${H}, ${dk})
# Transpose for attention:  each → (${B}, ${H}, ${T}, ${dk})
# Attention scores:         Q @ Kᵀ → (${B}, ${H}, ${T}, ${T})
# Softmax + × V:            → (${B}, ${H}, ${T}, ${dk})
# Concat heads:             → (${B}, ${T}, ${D})
# Output projection W_O:    → (${B}, ${T}, ${D})

# Attention parameters in this layer (W_Q, W_K, W_V, W_O):
#   4 · d_model² = 4 · ${D}² = ${attnParams.toLocaleString()}${warn}`;
  }
  ids.forEach(i=>document.getElementById(i).oninput=up); up();
})();

/* §5 Sinusoidal PE */
(function(){
  const c=document.getElementById('pe-canvas'), ctx=c.getContext('2d');
  const T=50, D=64;
  function pe(pos, i){const ratio=pos/Math.pow(10000, 2*Math.floor(i/2)/D); return (i%2===0)?Math.sin(ratio):Math.cos(ratio);}
  const W=c.width, H=c.height;
  const ox=50, oy=30, cw=(W-ox-30)/D, ch=(H-oy-30)/T;
  for(let p=0;p<T;p++) for(let i=0;i<D;i++){
    const v=pe(p,i); const t=(v+1)/2;
    const r=Math.round(255-t*200), g=Math.round(255-t*100), b=Math.round(255-t*40);
    ctx.fillStyle=`rgb(${r},${g},${b})`;
    ctx.fillRect(ox+i*cw, oy+p*ch, cw+0.5, ch+0.5);
  }
  ctx.fillStyle='#1A1A1A'; ctx.font='12px sans-serif';
  ctx.fillText('dim →', ox+(D*cw)/2-16, oy-8);
  ctx.save(); ctx.translate(20, oy+(T*ch)/2+12); ctx.rotate(-Math.PI/2);
  ctx.fillText('pos →', 0, 0); ctx.restore();
})();

/* §8 Causal mask */
(function(){
  const c=document.getElementById('cm-canvas'), ctx=c.getContext('2d');
  const tIn=document.getElementById('cm-T'), out=document.getElementById('cm-readout');
  function draw(){
    const T=+tIn.value, W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const pad=50, cs=(Math.min(W,H)-pad*2)/T;
    for(let i=0;i<T;i++) for(let j=0;j<T;j++){
      const masked=j>i;
      ctx.fillStyle=masked?'#FBD9D6':'#FFF'; ctx.strokeStyle=masked?'#C00000':'#CFD7DF';
      ctx.fillRect(pad+j*cs, pad+i*cs, cs, cs); ctx.strokeRect(pad+j*cs, pad+i*cs, cs, cs);
      ctx.fillStyle=masked?'#6E1414':'#1F4E79';
      ctx.font=(cs>24?'12px':'9px')+' sans-serif';
      ctx.fillText(masked?'−∞':'·', pad+j*cs+cs/2-8, pad+i*cs+cs/2+4);
    }
    ctx.fillStyle='#555'; ctx.font='12px sans-serif';
    ctx.fillText('query →', pad+T*cs+8, pad+cs);
    out.textContent=`T = ${T} — lower-triangular (incl. diagonal) is allowed; upper is masked.`;
  }
  tIn.oninput=draw; draw();
})();

/* §11 Param count */
(function(){
  const ids=['pc-L','pc-D','pc-V'], out=document.getElementById('pc-out');
  function up(){
    const L=+document.getElementById('pc-L').value;
    const D=+document.getElementById('pc-D').value;
    const V=+document.getElementById('pc-V').value;
    const perLayer = 12*D*D;
    const layers = L*perLayer;
    const embed = V*D;
    const total = layers + embed;
    out.textContent =
`# Per-layer parameters (rough)
attention proj  : 4 · d_model² = ${(4*D*D).toLocaleString()}
MLP             : 2 · 4 · d_model² = ${(8*D*D).toLocaleString()}
                  -------------------
                  12 · d_model² = ${perLayer.toLocaleString()}

# Total
all layers      : L · 12 · d_model² = ${L} · ${perLayer.toLocaleString()} = ${layers.toLocaleString()}
embedding (in/out) : V · d_model       = ${V.toLocaleString()} · ${D} = ${embed.toLocaleString()}
                                          -------------------
total                ≈ ${total.toLocaleString()} parameters
                       (≈ ${(total/1e6).toFixed(1)}M)`;
  }
  ids.forEach(i=>document.getElementById(i).oninput=up); up();
})();

/* §14 Generation strategies */
(function(){
  const c=document.getElementById('g-canvas'), ctx=c.getContext('2d');
  const TIn=document.getElementById('g-T'), KIn=document.getElementById('g-k'), PIn=document.getElementById('g-p');
  const out=document.getElementById('g-readout');
  // Fixed set of 20 vocab items with sample logits
  const logits = [];
  const labels = [];
  for(let i=0;i<20;i++){ logits.push(2.5*Math.exp(-i*0.4) + (Math.random()-0.5)*0.3); labels.push('w'+i); }
  function strategy(){
    const T=+TIn.value;
    const ps=softmax(logits.map(z=>z/T));
    const sorted = ps.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p);
    // top-k
    const k = +KIn.value;
    const kSet = new Set(sorted.slice(0,k).map(x=>x.i));
    // top-p (nucleus)
    const pTh = +PIn.value;
    let cum=0; const pSet=new Set();
    for(const it of sorted){ if(cum >= pTh) break; pSet.add(it.i); cum += it.p; }
    return {ps, kSet, pSet};
  }
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const {ps, kSet, pSet}=strategy();
    const mx=Math.max(...ps);
    const bw=(W-60)/ps.length;
    ps.forEach((p,i)=>{
      const x=40+i*bw, h=p/mx*(H-50);
      const inK = kSet.has(i), inP = pSet.has(i);
      ctx.fillStyle = (inK && inP) ? '#1F4E79' : (inK || inP) ? '#F9A825' : '#E0E5EB';
      ctx.fillRect(x+2, H-30-h, bw-4, h);
      ctx.fillStyle='#555'; ctx.font='10px monospace';
      ctx.fillText(labels[i], x, H-12);
      ctx.fillText(p.toFixed(2), x, H-30-h-2);
    });
    ctx.fillStyle='#1F4E79'; ctx.font='bold 12px sans-serif';
    ctx.fillText('● inside BOTH top-k AND top-p', 50, 24);
    ctx.fillStyle='#F9A825'; ctx.fillText('● inside ONE of them only', 250, 24);
    ctx.fillStyle='#888'; ctx.fillText('● filtered out', 420, 24);
    out.textContent = `T = ${(+TIn.value).toFixed(2)}, k = ${+KIn.value}, p = ${(+PIn.value).toFixed(2)}  ·  ` +
      `top-k keeps ${kSet.size}, top-p keeps ${pSet.size}`;
  }
  TIn.oninput=draw; KIn.oninput=draw; PIn.oninput=draw; draw();
})();
