/* §1 Pre-training objectives */
(function(){
  const tokens=['The','quick','brown','fox','jumps','over','the','lazy','dog'];
  const input=document.getElementById('m-input');
  const target=document.getElementById('m-target');
  const explain=document.getElementById('m-explain');
  const btns=document.querySelectorAll('[data-method]');
  function setActive(method){btns.forEach(b=>b.classList.toggle('secondary', b.dataset.method!==method));}
  function render(method){
    setActive(method);
    input.innerHTML=''; target.innerHTML='';
    if(method==='mlm'){
      explain.innerHTML='<strong>MLM (BERT)</strong> — randomly mask ~15% of tokens; predict the masked tokens given the full bidirectional context. The loss is cross-entropy on masked positions <em>only</em>.';
      tokens.forEach((t,i)=>{const div=document.createElement('div'); const mask=(i===2||i===7);
        div.className=mask?'tok masked':'tok'; div.textContent=mask?'[MASK]':t; input.appendChild(div);});
      const lab=document.createElement('div'); lab.style.color='#555'; lab.style.fontSize='0.85em';
      lab.textContent='Targets (at masked positions only): brown, lazy'; target.appendChild(lab);
    } else if(method==='clm'){
      explain.innerHTML='<strong>CLM (GPT)</strong> — autoregressive next-token prediction with causal attention. Loss is cross-entropy on every position predicting the next token.';
      tokens.forEach((t,i)=>{const div=document.createElement('div'); div.className=(i<4)?'tok':'tok masked'; div.textContent=t; input.appendChild(div);});
      const lab=document.createElement('div'); lab.style.color='#555'; lab.style.fontSize='0.85em';
      lab.textContent='At each position, predict the NEXT token; loss summed across positions.'; target.appendChild(lab);
    } else if(method==='span'){
      explain.innerHTML='<strong>Span corruption (T5)</strong> — replace consecutive token spans with sentinel tokens; the encoder–decoder reconstructs the corrupted spans in a single output sequence.';
      tokens.forEach((t,i)=>{const div=document.createElement('div');
        if(i===2){div.className='tok sentinel'; div.textContent='<extra_id_0>'; input.appendChild(div); return;}
        if(i===3) return;
        if(i===6){div.className='tok sentinel'; div.textContent='<extra_id_1>'; input.appendChild(div); return;}
        if(i===7) return;
        div.className='tok'; div.textContent=t; input.appendChild(div);});
      const lab=document.createElement('div'); lab.style.color='#555'; lab.style.fontSize='0.85em';
      lab.innerHTML='Target: <code>&lt;extra_id_0&gt; brown fox &lt;extra_id_1&gt; the lazy &lt;extra_id_2&gt;</code>'; target.appendChild(lab);
    } else if(method==='contrastive'){
      explain.innerHTML='<strong>Contrastive (SimCSE)</strong> — apply two independent dropout masks to the same sentence; train so the two views\' embeddings are close, while embeddings of unrelated sentences are far.';
      tokens.forEach(t=>{const div=document.createElement('div'); div.className='tok'; div.textContent=t; input.appendChild(div);});
      const lab=document.createElement('div'); lab.style.color='#555'; lab.style.fontSize='0.85em';
      lab.innerHTML='+ view A (dropout mask 1) and + view B (dropout mask 2) are PULLED together; embeddings of OTHER sentences in the batch are PUSHED away.';
      target.appendChild(lab);
    }
  }
  btns.forEach(b=>b.onclick=()=>render(b.dataset.method));
  render('mlm');
})();
