/* §15 HF picker */
(function(){
  const sel=document.getElementById('hf-task'); const out=document.getElementById('hf-out');
  const map={
    'fill-mask': {arch:'encoder-only (BERT family)', cls:'AutoModelForMaskedLM', ckpt:'bert-base-uncased',
                  pipe:'pipeline("fill-mask", model="bert-base-uncased")'},
    'text-generation': {arch:'decoder-only (GPT family)', cls:'AutoModelForCausalLM', ckpt:'gpt2',
                       pipe:'pipeline("text-generation", model="gpt2")'},
    'summarization': {arch:'encoder–decoder (T5 / BART)', cls:'AutoModelForSeq2SeqLM', ckpt:'t5-small',
                     pipe:'pipeline("summarization", model="t5-small")'},
    'text-classification': {arch:'encoder-only with a classification head', cls:'AutoModelForSequenceClassification',
                           ckpt:'distilbert-base-uncased-finetuned-sst-2-english',
                           pipe:'pipeline("sentiment-analysis")'},
    'token-classification': {arch:'encoder-only with a per-token head', cls:'AutoModelForTokenClassification',
                            ckpt:'dslim/bert-base-NER', pipe:'pipeline("ner")'},
    'translation': {arch:'encoder–decoder', cls:'AutoModelForSeq2SeqLM', ckpt:'t5-small',
                   pipe:'pipeline("translation", model="t5-small")'},
  };
  function up(){
    const v=map[sel.value];
    out.textContent = `# Task:        ${sel.value}\n# Archetype:   ${v.arch}\n# HF class:    ${v.cls}\n# Checkpoint:  ${v.ckpt}\n\nfrom transformers import pipeline\np = ${v.pipe}`;
  }
  sel.onchange=up; up();
})();
