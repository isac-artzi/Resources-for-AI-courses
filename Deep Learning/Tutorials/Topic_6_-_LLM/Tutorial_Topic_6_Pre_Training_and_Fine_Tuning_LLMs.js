function clamp(v,a,b){return Math.max(a,Math.min(b,v));}

/* §2 Tokenizer */
(function(){
  const max=document.getElementById('tk-max'), pad=document.getElementById('tk-pad'), trunc=document.getElementById('tk-trunc');
  const out=document.getElementById('tk-out');
  const sentences = ['"This is spam!"', '"Hi mom, I made it home."', '"Click here for a prize, prize, prize, prize, prize!"'];
  function tokenize(s){
    // simulated: word-level
    const wp = s.replace(/[!"',]/g,' $& ').split(/\s+/).filter(Boolean);
    // map to fake ids
    return wp.map((w,i) => 100 + (w.charCodeAt(0) * 7 + i) % 800);
  }
  function up(){
    const T=+max.value, doPad=(pad.value==='true'), doTrunc=(trunc.value==='true');
    let rows=[];
    sentences.forEach(s=>{
      let ids=tokenize(s);
      if(doTrunc && ids.length>T) ids=ids.slice(0, T);
      const real=ids.length;
      const mask = ids.map(()=>1);
      if(doPad){ while(ids.length<T){ids.push(0); mask.push(0);} }
      rows.push({s, ids, mask, real});
    });
    let text = `# tokenizer(sentences, padding=${doPad}, truncation=${doTrunc}, max_length=${T}, return_tensors="pt")\n\n`;
    rows.forEach((r,i)=>{
      text += `[${i}] ${r.s}\n`;
      text += `    input_ids       : [${r.ids.join(', ')}]\n`;
      text += `    attention_mask  : [${r.mask.join(', ')}]\n`;
      text += `    real tokens     : ${r.real} of ${r.ids.length}\n\n`;
    });
    out.textContent = text.trimEnd();
  }
  [max,pad,trunc].forEach(e=>{e.oninput=up; e.onchange=up;}); up();
})();

/* §4 LR schedule */
(function(){
  const c=document.getElementById('sch-canvas'), ctx=c.getContext('2d');
  const lrIn=document.getElementById('sch-lr'), wIn=document.getElementById('sch-warm'), tIn=document.getElementById('sch-total');
  const out=document.getElementById('sch-readout');
  function lr(step, max, warm, total){
    if(step < warm) return max * step / warm;
    return 0.5 * max * (1 + Math.cos(Math.PI * (step - warm) / Math.max(1, total - warm)));
  }
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const m=+lrIn.value, w=+wIn.value, t=+tIn.value;
    const px=s=>40+s/t*(W-60), py=v=>H-30-v/(m*1.1)*(H-50);
    ctx.strokeStyle='#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(40, 20); ctx.lineTo(40, H-30); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    [0, 0.25, 0.5, 0.75, 1.0].forEach(f=>{const v=m*f; ctx.fillText(v.toExponential(1), 4, py(v)+3);});
    ctx.fillText('step', W-30, H-12);
    // warmup region
    ctx.fillStyle='rgba(249,168,37,0.15)';
    ctx.fillRect(40, 20, w/t*(W-60), H-50);
    ctx.fillStyle='#F9A825'; ctx.font='11px sans-serif';
    ctx.fillText('warmup', 50, 36);
    // curve
    ctx.strokeStyle='#1F4E79'; ctx.lineWidth=2.5; ctx.beginPath();
    for(let s=0;s<=t;s+=Math.max(1,Math.floor(t/200))){(s===0?ctx.moveTo:ctx.lineTo).call(ctx, px(s), py(lr(s,m,w,t)));}
    ctx.stroke();
    out.textContent = `η_max = ${m.toExponential(1)}, warmup = ${w}, total = ${t}`;
  }
  lrIn.oninput=draw; wIn.oninput=draw; tIn.oninput=draw; draw();
})();

/* §7 F1 */
(function(){
  const ids=['f1-tp','f1-fn','f1-fp','f1-tn']; const out=document.getElementById('f1-out');
  function up(){
    const [TP,FN,FP,TN]=ids.map(i=>Math.max(0,+document.getElementById(i).value||0));
    const total=TP+FN+FP+TN;
    if(total===0){out.textContent='—'; return;}
    const P=TP/Math.max(1,TP+FP), R=TP/Math.max(1,TP+FN);
    const F1=2*P*R/Math.max(1e-9,P+R);
    out.textContent =
`precision = TP / (TP + FP) = ${TP} / (${TP} + ${FP}) = ${TP} / ${TP+FP} = ${P.toFixed(4)}
recall    = TP / (TP + FN) = ${TP} / (${TP} + ${FN}) = ${TP} / ${TP+FN} = ${R.toFixed(4)}
F1        = 2 · P · R / (P + R)
          = 2 · ${P.toFixed(3)} · ${R.toFixed(3)} / (${P.toFixed(3)} + ${R.toFixed(3)})
          = ${F1.toFixed(4)}`;
  }
  ids.forEach(i=>document.getElementById(i).oninput=up); up();
})();

/* §8 ROUGE */
(function(){
  const cI=document.getElementById('r-cand'), rI=document.getElementById('r-ref'); const out=document.getElementById('r-out');
  function tokens(s){return s.toLowerCase().split(/\s+/).filter(Boolean);}
  function rouge1(c, r){
    // F1 of unigram overlap
    const cs=new Set(c), rs=new Set(r);
    let overlap=0; for(const t of c) if(rs.has(t)) overlap++;
    const P = overlap/Math.max(1,c.length), R = overlap/Math.max(1,r.length);
    const F = 2*P*R/Math.max(1e-9, P+R);
    return {P, R, F, overlap};
  }
  function lcs(a, b){
    const m=a.length, n=b.length;
    const dp=Array.from({length:m+1}, ()=>new Array(n+1).fill(0));
    for(let i=1;i<=m;i++) for(let j=1;j<=n;j++){
      if(a[i-1]===b[j-1]) dp[i][j]=dp[i-1][j-1]+1;
      else dp[i][j]=Math.max(dp[i-1][j], dp[i][j-1]);
    }
    return dp[m][n];
  }
  function rougeL(c, r){
    const L=lcs(c,r);
    const P=L/Math.max(1,c.length), R=L/Math.max(1,r.length);
    const F=2*P*R/Math.max(1e-9, P+R);
    return {P, R, F, L};
  }
  function up(){
    const c=tokens(cI.value), r=tokens(rI.value);
    const r1=rouge1(c, r), rl=rougeL(c, r);
    out.textContent =
`candidate tokens : [${c.join(', ')}] (n = ${c.length})
reference tokens : [${r.join(', ')}] (n = ${r.length})

ROUGE-1 (unigram F1):
  overlap = ${r1.overlap}
  P = ${r1.overlap} / ${c.length} = ${r1.P.toFixed(3)}
  R = ${r1.overlap} / ${r.length} = ${r1.R.toFixed(3)}
  F = ${r1.F.toFixed(3)}

ROUGE-L (LCS-based F1):
  longest common subsequence length = ${rl.L}
  P = ${rl.L} / ${c.length} = ${rl.P.toFixed(3)}
  R = ${rl.L} / ${r.length} = ${rl.R.toFixed(3)}
  F = ${rl.F.toFixed(3)}`;
  }
  cI.oninput=up; rI.oninput=up; up();
})();

/* §10 Bootstrap CI */
(function(){
  const c=document.getElementById('boot-canvas'), ctx=c.getContext('2d');
  const stepBtn=document.getElementById('boot-step'), resetBtn=document.getElementById('boot-reset');
  const out=document.getElementById('boot-readout');
  const samples=[];
  function rng(){return Math.random()*2-1;}
  function draw1(){return 0.83 + 0.04 * (rng()+rng())/2;}
  function step(){for(let i=0;i<50;i++) samples.push(draw1()); draw();}
  function reset(){samples.length=0; draw();}
  function quantile(arr, q){const s=arr.slice().sort((a,b)=>a-b); const i=q*(s.length-1);
    const lo=Math.floor(i), hi=Math.ceil(i); return s[lo]+(s[hi]-s[lo])*(i-lo);}
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const xmin=0.7, xmax=0.95;
    const px=v=>40+(v-xmin)/(xmax-xmin)*(W-60), py=h=>H-30-h;
    ctx.strokeStyle='#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    [0.70,0.75,0.80,0.85,0.90,0.95].forEach(v=>{ctx.fillText(v.toFixed(2), px(v)-12, H-10);
      ctx.beginPath(); ctx.moveTo(px(v), py(0)); ctx.lineTo(px(v), py(0)+4); ctx.strokeStyle='#888'; ctx.stroke();});
    if(samples.length===0){ctx.fillStyle='#888'; ctx.font='13px sans-serif';
      ctx.fillText('Click "Resample" to start.', W/2-80, H/2); out.textContent='—'; return;}
    const bins=40, counts=new Array(bins).fill(0);
    for(const s of samples){const b=Math.max(0, Math.min(bins-1, Math.floor((s-xmin)/(xmax-xmin)*bins))); counts[b]++;}
    const max=Math.max(...counts); const bw=(W-60)/bins;
    for(let b=0;b<bins;b++){const h=counts[b]/max*(H-60); ctx.fillStyle='#1F4E79';
      ctx.fillRect(40+b*bw, py(h), bw-1, h);}
    const lo=quantile(samples,0.025), hi=quantile(samples,0.975), med=quantile(samples,0.5);
    ctx.strokeStyle='#C00000'; ctx.lineWidth=2;
    ctx.beginPath(); ctx.moveTo(px(lo),20); ctx.lineTo(px(lo),H-30); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(px(hi),20); ctx.lineTo(px(hi),H-30); ctx.stroke();
    ctx.strokeStyle='#1B7340';
    ctx.beginPath(); ctx.moveTo(px(med),20); ctx.lineTo(px(med),H-30); ctx.stroke();
    ctx.fillStyle='#C00000'; ctx.font='bold 11px sans-serif';
    ctx.fillText('2.5%', px(lo)-14, 16); ctx.fillText('97.5%', px(hi)-14, 16);
    ctx.fillStyle='#1B7340'; ctx.fillText('median', px(med)-18, 32);
    out.textContent = `n = ${samples.length} resamples · median F1 = ${med.toFixed(3)} · 95% CI = [${lo.toFixed(3)}, ${hi.toFixed(3)}]`;
  }
  stepBtn.onclick=step; resetBtn.onclick=reset; draw();
})();

/* §12 Catastrophic forgetting */
(function(){
  const c=document.getElementById('ftcanvas'), ctx=c.getContext('2d');
  const inp=document.getElementById('ft-effort'); const out=document.getElementById('ft-readout');
  function targetMetric(e){return 0.55 + 0.4 * (1 - Math.exp(-e/2.0));}
  function generalMetric(e){return Math.max(0.5, 0.78 - Math.max(0, (e-4)) * 0.018);}
  function zeroShot(){return 0.62;}
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const xmin=0, xmax=20, ymin=0.5, ymax=1.0;
    const px=e=>50+e/(xmax-xmin)*(W-80);
    const py=m=>H-35-(m-ymin)/(ymax-ymin)*(H-60);
    ctx.strokeStyle='#CFD7DF';
    ctx.beginPath(); ctx.moveTo(50, py(ymin)); ctx.lineTo(W-20, py(ymin)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(50, 20); ctx.lineTo(50, py(ymin)); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    [0.5,0.6,0.7,0.8,0.9,1.0].forEach(y=>ctx.fillText(y.toFixed(1), 20, py(y)+3));
    [0,5,10,15,20].forEach(e=>ctx.fillText('e='+e, px(e)-12, H-12));
    ctx.strokeStyle='#888'; ctx.setLineDash([5,4]); ctx.lineWidth=1.5;
    ctx.beginPath(); ctx.moveTo(50, py(zeroShot())); ctx.lineTo(W-20, py(zeroShot())); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    ctx.fillText('zero-shot baseline ≈ '+zeroShot().toFixed(2), W-200, py(zeroShot())-6);
    ctx.strokeStyle='#1F4E79'; ctx.lineWidth=2.5; ctx.beginPath();
    for(let e=0;e<=20;e+=0.2)(e===0?ctx.moveTo:ctx.lineTo).call(ctx, px(e), py(targetMetric(e))); ctx.stroke();
    ctx.strokeStyle='#C00000'; ctx.lineWidth=2.5; ctx.beginPath();
    for(let e=0;e<=20;e+=0.2)(e===0?ctx.moveTo:ctx.lineTo).call(ctx, px(e), py(generalMetric(e))); ctx.stroke();
    const e=+inp.value;
    ctx.fillStyle='#1F4E79'; ctx.beginPath(); ctx.arc(px(e), py(targetMetric(e)), 6, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle='#C00000'; ctx.beginPath(); ctx.arc(px(e), py(generalMetric(e)), 6, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle='#1F4E79'; ctx.font='bold 12px sans-serif';
    ctx.fillText('Fine-tuned model on TARGET task', 60, 30);
    ctx.fillStyle='#C00000';
    ctx.fillText('Same model on GENERAL benchmarks (catastrophic forgetting after ~5 epochs)', 60, 48);
    out.textContent = `epoch ${e}: target = ${targetMetric(e).toFixed(3)}, general = ${generalMetric(e).toFixed(3)}, zero-shot baseline = ${zeroShot().toFixed(2)}`;
  }
  inp.oninput=draw; draw();
})();

/* §14 Cost story */
(function(){
  const c=document.getElementById('ccanvas'), ctx=c.getContext('2d');
  const ids=['c-ftcost','c-intoks','c-rendercost','c-fp95','c-dp95'];
  const out=document.getElementById('c-readout');
  function up(){
    const [costPerK, intoks, render, fp95, dp95] = ids.map(i=>+document.getElementById(i).value);
    const reqs = 1e6;
    const tokens = reqs * (intoks + 50);  // assume 50-token output
    const frontierCost = tokens / 1000 * costPerK;
    const fineTunedCost = render;          // flat free-tier cost
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    // bar chart
    function bar(x, y, w, h, color, label, value){
      ctx.fillStyle=color; ctx.fillRect(x, y, w, h);
      ctx.fillStyle='#555'; ctx.font='12px sans-serif';
      ctx.fillText(label, x, y-6); ctx.fillText(value, x, y+h+18);
    }
    const max = Math.max(frontierCost, fineTunedCost, 50);
    const scale=(H-100)/Math.log10(1+max);
    const hF = Math.log10(1+frontierCost) * scale;
    const hL = Math.log10(1+fineTunedCost) * scale;
    bar(80, H-50-hF, 120, hF, '#C00000', 'Frontier-API ($/mo)', '$' + frontierCost.toLocaleString(undefined, {maximumFractionDigits:0}));
    bar(280, H-50-hL, 120, hL, '#1F4E79', 'Fine-tuned + Render ($/mo)', '$' + fineTunedCost.toLocaleString(undefined, {maximumFractionDigits:0}));
    // latency comparison
    const hLatF = fp95 / 5;
    const hLatD = dp95 / 5;
    bar(520, H-50-hLatF, 120, hLatF, '#C00000', 'Frontier p95 (ms)', fp95+' ms');
    bar(700, H-50-hLatD, 120, hLatD, '#1F4E79', 'Fine-tuned p95 (ms)', dp95+' ms');
    ctx.fillStyle='#555'; ctx.font='11px sans-serif';
    ctx.fillText('1M predictions / month  ·  log-scale cost axis  ·  linear latency axis', 80, 20);
    out.textContent = `frontier: $${frontierCost.toFixed(0)}/mo, ${fp95}ms p95  ·  fine-tuned: $${fineTunedCost.toFixed(0)}/mo, ${dp95}ms p95`;
  }
  ids.forEach(i=>document.getElementById(i).oninput=up); up();
})();
