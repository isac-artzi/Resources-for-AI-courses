function clamp(v,a,b){return Math.max(a,Math.min(b,v));}

/* §1 RNN unrolled */
(function(){
  const c=document.getElementById('rnn-canvas'), ctx=c.getContext('2d');
  const TIn=document.getElementById('rnn-T'); const out=document.getElementById('rnn-readout');
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const T=+TIn.value;
    const ox=60, oy=100, sx=(W-2*ox)/Math.max(1,T-1);
    // boxes for cells
    for(let t=0;t<T;t++){
      const x=ox+t*sx;
      // input arrow
      ctx.strokeStyle='#555'; ctx.lineWidth=1.5;
      ctx.beginPath(); ctx.moveTo(x, oy+90); ctx.lineTo(x, oy+50); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, oy+50); ctx.lineTo(x-5, oy+58); ctx.lineTo(x+5, oy+58); ctx.closePath();
      ctx.fillStyle='#555'; ctx.fill();
      ctx.fillStyle='#555'; ctx.font='11px monospace'; ctx.fillText('x'+t, x-8, oy+106);
      // cell
      ctx.fillStyle='#EAF1F8'; ctx.strokeStyle='#1F4E79'; ctx.lineWidth=2;
      const cx=x-22, cy=oy+10, cw=44, ch=44;
      if(ctx.roundRect){ctx.beginPath(); ctx.roundRect(cx,cy,cw,ch,6); ctx.fill(); ctx.stroke();}
      else{ctx.fillRect(cx,cy,cw,ch); ctx.strokeRect(cx,cy,cw,ch);}
      ctx.fillStyle='#1F4E79'; ctx.font='bold 12px sans-serif'; ctx.fillText('RNN', cx+8, cy+18);
      ctx.fillStyle='#1A1A1A'; ctx.font='10px monospace'; ctx.fillText('h'+t, cx+14, cy+34);
      // output arrow up
      ctx.strokeStyle='#555';
      ctx.beginPath(); ctx.moveTo(x, oy+10); ctx.lineTo(x, oy-10); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, oy-10); ctx.lineTo(x-5, oy-2); ctx.lineTo(x+5, oy-2); ctx.closePath();
      ctx.fillStyle='#555'; ctx.fill();
      ctx.fillStyle='#555'; ctx.font='11px monospace'; ctx.fillText('y'+t, x-8, oy-14);
      // horizontal arrow between cells
      if(t<T-1){
        ctx.strokeStyle='#C00000'; ctx.lineWidth=2;
        const x2=ox+(t+1)*sx-22;
        ctx.beginPath(); ctx.moveTo(x+22, oy+32); ctx.lineTo(x2, oy+32); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x2, oy+32); ctx.lineTo(x2-7, oy+27); ctx.lineTo(x2-7, oy+37); ctx.closePath();
        ctx.fillStyle='#C00000'; ctx.fill();
      }
    }
    // shared weights label
    ctx.fillStyle='#C00000'; ctx.font='bold 12px sans-serif';
    ctx.fillText('same weights W_hh, W_xh reused at every step →', ox, oy+170);
    ctx.fillStyle='#555'; ctx.font='12px sans-serif';
    ctx.fillText('h_t = tanh(W_hh · h_{t−1} + W_xh · x_t + b)', ox, oy+190);
    out.textContent = `T = ${T} time steps; one cell per step, same weights at each.`;
  }
  TIn.oninput=draw; draw();
})();

/* §3 LSTM gates */
(function(){
  const c=document.getElementById('lstm-canvas'), ctx=c.getContext('2d');
  const fIn=document.getElementById('lstm-f'), iIn=document.getElementById('lstm-i');
  const out=document.getElementById('lstm-readout');
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const f=+fIn.value, ig=+iIn.value;
    const T=10;
    const cellSt=[1.0];
    // input is "important" at t=3, otherwise small
    const inputs = [0,0,0,1.2,0,0,0,0,0.4,0];
    for(let t=1;t<T;t++){
      const candidate = Math.tanh(inputs[t]);
      cellSt.push(f * cellSt[t-1] + ig * candidate);
    }
    const ox=40, oy=20, cw=(W-80)/T, ch=H-50;
    for(let t=0;t<T;t++){
      const x=ox+t*cw;
      // bar
      const v=Math.max(0, Math.min(2, cellSt[t]));
      const h=v/2*(ch-20);
      ctx.fillStyle = inputs[t] > 0 ? '#C00000' : '#1F4E79';
      ctx.fillRect(x+4, oy+ch-h-20, cw-12, h);
      // labels
      ctx.fillStyle='#555'; ctx.font='10px sans-serif';
      ctx.fillText('t='+t, x+4, H-12);
      ctx.fillStyle='#1A1A1A'; ctx.font='10px monospace';
      ctx.fillText(cellSt[t].toFixed(2), x+4, oy+ch-h-26);
      if(inputs[t]>0){ctx.fillStyle='#C00000'; ctx.font='bold 9px sans-serif'; ctx.fillText('"in!"', x+4, oy+12);}
    }
    out.textContent = `forget f = ${f.toFixed(2)}, input gate i = ${ig.toFixed(2)} · "important" inputs at t = 3 and 8 (red bars).`;
  }
  fIn.oninput=draw; iIn.oninput=draw; draw();
})();

/* §4 Cell state through time */
(function(){
  const c=document.getElementById('cs-canvas'), ctx=c.getContext('2d');
  const fIn=document.getElementById('cs-f'); const out=document.getElementById('cs-readout');
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const f=+fIn.value;
    const T=15;
    const cellSt=[0.0];
    for(let t=1;t<T;t++){
      const input = (t===3) ? 1.0 : 0.0;
      cellSt.push(f*cellSt[t-1] + 0.2*input);
    }
    const cw=(W-80)/T;
    for(let t=0;t<T;t++){
      const x=40+t*cw;
      const v=cellSt[t]; const h=Math.max(2, v*200);
      ctx.fillStyle = '#1F4E79';
      ctx.fillRect(x, H-30-h, cw-6, h);
      ctx.fillStyle='#555'; ctx.font='10px sans-serif';
      ctx.fillText('t='+t, x, H-12);
      ctx.fillStyle='#1A1A1A'; ctx.font='10px monospace';
      ctx.fillText(v.toFixed(3), x, H-32-h);
    }
    ctx.fillStyle='#C00000'; ctx.font='12px sans-serif';
    ctx.fillText('"important input" at t = 3', 40+3*cw-10, 24);
    ctx.strokeStyle='#C00000'; ctx.setLineDash([3,3]);
    ctx.beginPath(); ctx.moveTo(40+3*cw+cw/2-3, 28); ctx.lineTo(40+3*cw+cw/2-3, H-30); ctx.stroke();
    ctx.setLineDash([]);
    out.textContent = `forget gate = ${f.toFixed(3)} — surviving cell state at t = ${T-1}: ${cellSt[T-1].toFixed(4)}`;
  }
  fIn.oninput=draw; draw();
})();

/* §7 Tokenization */
(function(){
  const inp=document.getElementById('tk-input');
  const wordDiv=document.getElementById('tk-word');
  const charDiv=document.getElementById('tk-char');
  const subDiv=document.getElementById('tk-sub');
  const out=document.getElementById('tk-readout');
  function render(){
    const s=inp.value;
    const words=s.split(/\s+/);
    const chars=Array.from(s);
    // simulated BPE/WordPiece: split common suffixes/prefixes
    const subwordVocab=[
      'the','an','a','un','believ','able','transform','transformer',
      'fine','tune','tuned','itself','able',
      '##able','##ing','##ed','##s','##er','##ly',
    ];
    function subwordSplit(word){
      const lower=word.toLowerCase();
      // greedy longest prefix match
      let parts=[]; let i=0; let isPiece=false;
      while(i<lower.length){
        let found=null;
        for(let L=lower.length-i; L>=1; L--){
          const candidate = (isPiece? '##':'') + lower.substr(i, L);
          if(subwordVocab.includes(candidate) || L === 1){
            found = (isPiece? '##':'') + lower.substr(i, L);
            i += L; isPiece=true; break;
          }
        }
        if(!found) break;
        parts.push(found);
      }
      return parts;
    }
    wordDiv.innerHTML = ''; words.forEach(w=>{const d=document.createElement('div'); d.className='tok'; d.textContent=w; wordDiv.appendChild(d);});
    charDiv.innerHTML = ''; chars.forEach(ch=>{const d=document.createElement('div'); d.className='tok';
      d.textContent=(ch===' ' ? '·' : ch); charDiv.appendChild(d);});
    subDiv.innerHTML = '';
    words.forEach(w=>{
      const parts=subwordSplit(w);
      parts.forEach(p=>{const d=document.createElement('div'); d.className='tok';
        d.style.background=p.startsWith('##') ? '#FCE4EC' : 'white'; d.textContent=p; subDiv.appendChild(d);});
    });
    out.textContent = `word: ${words.length} tokens  ·  char: ${chars.length} tokens  ·  subword (simulated): ${subDiv.children.length} tokens`;
  }
  inp.oninput=render; render();
})();

/* §11 Scaling visualization */
(function(){
  const c=document.getElementById('scale-canvas'), ctx=c.getContext('2d');
  function softmax(arr){const m=Math.max(...arr); const e=arr.map(v=>Math.exp(v-m)); const s=e.reduce((a,b)=>a+b,0); return e.map(v=>v/s);}
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const dks=[4, 16, 64, 256];
    const base=[2.0, 1.4, 0.8];
    dks.forEach((dk, di)=>{
      const variance=Math.sqrt(dk/4);
      const su=base.map(s=>s*variance);
      const ss=su.map(s=>s/Math.sqrt(dk));
      const wU=softmax(su); const wS=softmax(ss);
      const colW=(W-80)/dks.length;
      const ox=40+di*colW;
      ctx.fillStyle='#555'; ctx.font='11px sans-serif';
      ctx.fillText(`dₖ = ${dk}`, ox+colW/2-18, 20);
      for(let i=0;i<3;i++){
        const x=ox+i*(colW/3.4)+8;
        const h=wU[i]*70;
        ctx.fillStyle='#C00000'; ctx.globalAlpha=0.85;
        ctx.fillRect(x, 100-h, colW/3.4-12, h);
      }
      for(let i=0;i<3;i++){
        const x=ox+i*(colW/3.4)+8;
        const h=wS[i]*70;
        ctx.fillStyle='#1F4E79';
        ctx.fillRect(x, 210-h, colW/3.4-12, h);
      }
      ctx.globalAlpha=1;
    });
    ctx.fillStyle='#C00000'; ctx.font='bold 12px sans-serif';
    ctx.fillText('unscaled (saturates as dₖ grows)', 40, 110);
    ctx.fillStyle='#1F4E79';
    ctx.fillText('scaled by √dₖ', 40, 220);
  }
  draw();
})();

/* §13 Combined masks */
(function(){
  const c=document.getElementById('mask-canvas'), ctx=c.getContext('2d');
  const TIn=document.getElementById('mask-T'), VIn=document.getElementById('mask-valid'), CIn=document.getElementById('mask-causal');
  const out=document.getElementById('mask-readout');
  function draw(){
    const T=+TIn.value, V=Math.min(+VIn.value, T), causal=CIn.checked;
    VIn.max = T;
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const pad=50, cs=(Math.min(W,H)-pad*2)/T;
    for(let i=0;i<T;i++) for(let j=0;j<T;j++){
      const padding = j >= V;
      const future = causal && j > i;
      const masked = padding || future;
      let bg='#FFF', stroke='#CFD7DF', sym='·';
      if(padding && future){ bg='#F8D7DA'; stroke='#C00000'; sym='−∞'; }
      else if(padding){ bg='#FCE4EC'; stroke='#C00000'; sym='pad'; }
      else if(future){ bg='#FFF8E1'; stroke='#F9A825'; sym='fut'; }
      ctx.fillStyle=bg; ctx.strokeStyle=stroke;
      ctx.fillRect(pad+j*cs, pad+i*cs, cs, cs); ctx.strokeRect(pad+j*cs, pad+i*cs, cs, cs);
      ctx.fillStyle = masked ? '#6E1414' : '#1F4E79';
      ctx.font = (cs > 28 ? '10px' : '8px') + ' monospace';
      ctx.fillText(sym, pad+j*cs+cs/2-8, pad+i*cs+cs/2+3);
    }
    ctx.fillStyle='#555'; ctx.font='12px sans-serif';
    ctx.fillText('query (i) →', 8, pad+cs);
    ctx.fillText('key (j) ↓', pad+10, pad-12);
    out.textContent = `T = ${T}, valid length = ${V}, causal = ${causal}. Masked cells get −∞ before softmax.`;
  }
  TIn.oninput=draw; VIn.oninput=draw; CIn.onchange=draw; draw();
})();

/* §15 LSTM vs attention compute */
(function(){
  const c=document.getElementById('cmp-canvas'), ctx=c.getContext('2d');
  const dIn=document.getElementById('cmp-d'); const out=document.getElementById('cmp-readout');
  function draw(){
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const d=+dIn.value;
    const ns=[]; for(let n=8; n<=2048; n*=Math.SQRT2) ns.push(Math.round(n));
    const lstmCost=ns.map(n=>n*d*d);
    const attnCost=ns.map(n=>n*n*d);
    const max=Math.max(...lstmCost,...attnCost);
    const px=i=>40+i*(W-80)/(ns.length-1);
    const py=v=>H-40-Math.log10(1+v)/Math.log10(1+max)*(H-60);
    ctx.strokeStyle='#CFD7DF';
    ctx.beginPath(); ctx.moveTo(40, py(0)); ctx.lineTo(W-20, py(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(40, 20); ctx.lineTo(40, H-30); ctx.stroke();
    ctx.strokeStyle='#1B7340'; ctx.lineWidth=2.5; ctx.beginPath();
    lstmCost.forEach((v,i)=>(i?ctx.lineTo:ctx.moveTo).call(ctx, px(i), py(v))); ctx.stroke();
    ctx.strokeStyle='#C00000'; ctx.lineWidth=2.5; ctx.beginPath();
    attnCost.forEach((v,i)=>(i?ctx.lineTo:ctx.moveTo).call(ctx, px(i), py(v))); ctx.stroke();
    ctx.fillStyle='#555'; ctx.font='12px sans-serif';
    ns.forEach((n,i)=>{if(i%2===0) ctx.fillText('n='+n, px(i)-14, H-12);});
    ctx.fillStyle='#1B7340'; ctx.font='bold 12px sans-serif';
    ctx.fillText('LSTM ~ O(n · d²)', W-180, 36);
    ctx.fillStyle='#C00000'; ctx.fillText('Attention ~ O(n² · d)', W-180, 54);
    let cross=null; for(let i=0;i<ns.length;i++){if(attnCost[i]>lstmCost[i] && !cross) cross=ns[i];}
    out.textContent = cross ? `d = ${d}: attention exceeds LSTM cost at n ≈ ${cross}` : `d = ${d}: LSTM stays cheaper across the range shown`;
  }
  dIn.oninput=draw; draw();
})();
