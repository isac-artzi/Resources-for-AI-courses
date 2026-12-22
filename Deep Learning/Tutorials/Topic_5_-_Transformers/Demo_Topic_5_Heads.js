/* §4 Heads */
(function(){
  const c=document.getElementById('hd-canvas'), ctx=c.getContext('2d');
  const sel=document.getElementById('hd-pattern');
  const tokens=['<bos>','the','cat','that','sat','on','the','mat','meowed'];
  function pattern(p, T){
    const m=[]; for(let i=0;i<T;i++){const row=[]; for(let j=0;j<T;j++){
      let v=0;
      if(p==='prev') v = (j===i-1) ? 1.0 : (j===i ? 0.1 : 0.02);
      else if(p==='diag') v = (j===i) ? 1.0 : 0.05;
      else if(p==='syntax') v = (i===8 && j===2) ? 1.0 : (i===8 && j===4) ? 0.5 : (j===i ? 0.1 : 0.03);
      else if(p==='uniform') v = 1.0/T;
      else if(p==='bos') v = (j===0) ? 0.6 : (j===i ? 0.3 : 0.05);
      row.push(v);
    } // normalize row
      const s=row.reduce((a,b)=>a+b,0);
      m.push(row.map(v=>v/Math.max(1e-6, s)));
    }
    return m;
  }
  function draw(){
    const T=tokens.length;
    const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
    const padX=120, padY=40;
    const cs=Math.min((W-padX-30)/T, (H-padY-30)/T);
    const m=pattern(sel.value, T);
    for(let i=0;i<T;i++) for(let j=0;j<T;j++){
      const w=m[i][j];
      const t=Math.min(1, w*1.5);
      const r=Math.round(255-t*180), g=Math.round(255-t*100), b=Math.round(255-t*60);
      ctx.fillStyle=`rgb(${r},${g},${b})`;
      ctx.fillRect(padX+j*cs, padY+i*cs, cs, cs);
      ctx.strokeStyle='#FFF'; ctx.strokeRect(padX+j*cs, padY+i*cs, cs, cs);
    }
    // labels
    ctx.fillStyle='#555'; ctx.font='10px monospace';
    tokens.forEach((t,i)=>{
      ctx.fillText(t, 10, padY+i*cs+cs/2+3);
      ctx.save(); ctx.translate(padX+i*cs+cs/2-10, padY-6); ctx.rotate(-Math.PI/3);
      ctx.fillText(t, 0, 0); ctx.restore();
    });
  }
  sel.onchange=draw; draw();
})();
