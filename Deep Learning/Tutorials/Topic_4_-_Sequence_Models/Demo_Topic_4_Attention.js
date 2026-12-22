/* §10 Attention on toy tokens */
(function(){
  const dkIn=document.getElementById('att-dk');
  const scaleIn=document.getElementById('att-scale');
  const readout=document.getElementById('att-readout');
  const grid=document.getElementById('att-grid');
  const tokens=['the','cat','sat','on'];
  const Q=[[0.6,0.1,0.3],[0.2,0.7,0.1],[0.1,0.8,0.1],[0.3,0.4,0.3]];
  const K=[[0.5,0.2,0.3],[0.1,0.7,0.2],[0.2,0.6,0.2],[0.4,0.3,0.3]];
  function dot(a,b){let s=0; for(let i=0;i<a.length;i++) s+=a[i]*b[i]; return s;}
  function softmax(arr){const m=Math.max(...arr); const e=arr.map(v=>Math.exp(v-m)); const s=e.reduce((a,b)=>a+b,0); return e.map(v=>v/s);}
  function color(w){const t=Math.max(0, Math.min(1, w));
    return `rgb(${Math.round(255-t*128)},${Math.round(255-t*64)},${Math.round(255-t*40)})`;}
  function draw(){
    const dk=+dkIn.value; const useScale=scaleIn.checked;
    const rawScale=Math.sqrt(dk/3);
    const scores=Q.map(q=>K.map(k=>dot(q,k)*rawScale));
    const div=useScale?Math.sqrt(dk):1.0;
    const weights=scores.map(row=>softmax(row.map(s=>s/div)));
    let html='<div class="heatrow"><div class="heatlabel"></div>';
    tokens.forEach(t=>html+=`<div class="heatcell" style="background:transparent; color:#555;">${t}</div>`); html+='</div>';
    for(let i=0;i<tokens.length;i++){
      html+=`<div class="heatrow"><div class="heatlabel">${tokens[i]} →</div>`;
      for(let j=0;j<tokens.length;j++){const w=weights[i][j];
        html+=`<div class="heatcell" style="background:${color(w)};">${w.toFixed(2)}</div>`;}
      html+='</div>';
    }
    grid.innerHTML=html;
    readout.textContent = useScale ? `dₖ = ${dk}, divisor = √${dk} = ${Math.sqrt(dk).toFixed(2)}`
                                   : `dₖ = ${dk}, NO scaling — watch what happens to large dₖ`;
  }
  dkIn.oninput=draw; scaleIn.onchange=draw; draw();
})();
