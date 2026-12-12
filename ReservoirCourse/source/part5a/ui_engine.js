/* ============ CHECK / WORKED / DERIVATION ENGINE ============ */
const MCQ=(mod,tag,q,opts,ans,why)=>({mod,tag,type:'mcq',q,opts,ans,why});
const MS=(mod,q,opts,why)=>({mod,tag:'Select all',type:'multi',q,opts,why});
const NUM=(mod,q,unit,ans,tol,hint,why)=>({mod,tag:'Check',type:'num',q,unit,ans,tol,hint,why});
const CK={},WK={},DER={};
const ALLIDS=()=>[...Object.keys(CK),...Object.keys(WK)];
const modOf=id=>(CK[id]||WK[id]).mod;
function shuffle(a){const r=[...a];for(let i=r.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[r[i],r[j]]=[r[j],r[i]]}return r}
function markDone(id,first){const r=ST.d.ck[id]||(ST.d.ck[id]={tries:0});if(!r.done){r.done=true;r.first=first}ST.save();refreshProgress()}
const noCorrect=s=>String(s).replace(/^Correct\.\s*/,'');
const LET='ABCDE';
const plain=s=>String(s).replace(/<[^>]+>/g,'');
function renderCheck(id,box){
  const c=CK[id],card=h('div',{class:'ck'+(ST.d.ck[id]&&ST.d.ck[id].done?' ok':''),id:'ck-'+id});
  card.append(h('div',{class:'ck-h'},h('span',{class:'tag p'},c.tag),c.type==='multi'?h('span',{class:'note',style:'margin:0'},'Choose every correct statement.'):null));
  card.append(h('p',{class:'ck-q',html:c.q}));
  const fb=h('div',{class:'fb','aria-live':'polite'}),rec=()=>ST.d.ck[id]||(ST.d.ck[id]={tries:0});
  if(c.type==='mcq'){
    const items=shuffle(c.opts.map((o,i)=>({t:o[0],e:o[1],ok:i===c.ans})));
    const labs=items.map((o,i)=>{const l=h('label',{class:'o'},h('input',{type:'radio',name:id,value:i}),h('span',{},h('b',{class:'ol'},LET[i]+'. '),h('span',{html:o.t})));card.append(l);return l});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const sel=card.querySelector('input:checked');if(!sel){fb.className='fb';fb.textContent='Pick an answer first.';return}
      const i=+sel.value,r=rec();r.tries++;ST.save();labs.forEach(l=>l.classList.remove('bad'));
      if(items[i].ok){
        fb.className='fb good';
        const why=items.map((o,k)=>o.ok?null:'<li><b>'+LET[k]+'.</b> '+o.e+'</li>').filter(Boolean).join('');
        fb.innerHTML='<b>Correct.</b> <span>'+noCorrect(items[i].e)+' '+c.why+'</span><details class="why"><summary>Why the other options are wrong</summary><ul>'+why+'</ul></details>';
        labs[i].classList.add('good');card.classList.add('ok');markDone(id,r.tries===1)}
      else{labs[i].classList.add('bad');fb.className='fb bad';fb.innerHTML='<b>Not quite.</b> <span>'+items[i].e+'</span>'}}},'Check answer');
    card.append(h('div',{class:'row'},btn));
  }else if(c.type==='multi'){
    const items=shuffle(c.opts.map(o=>({t:o[0],ok:!!o[1],e:o[2]})));
    const labs=items.map((o,i)=>{const l=h('label',{class:'o'},h('input',{type:'checkbox',value:i}),h('span',{html:o.t}));card.append(l);return l});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const picks=items.map((o,i)=>card.querySelectorAll('input')[i].checked);
      if(!picks.some(Boolean)){fb.className='fb';fb.textContent='Select at least one statement.';return}
      const r=rec();r.tries++;ST.save();
      const wrongPick=items.filter((o,i)=>picks[i]&&!o.ok),missed=items.filter((o,i)=>!picks[i]&&o.ok);
      labs.forEach(l=>l.classList.remove('bad','good'));
      if(!wrongPick.length&&!missed.length){
        fb.className='fb good';
        fb.innerHTML='<b>Correct.</b> <span>'+c.why+'</span><details class="why" open><summary>Why each statement is true or false</summary><ul>'+items.map(o=>'<li><b>'+(o.ok?'True':'False')+'.</b> '+o.t+' '+o.e+'</li>').join('')+'</ul></details>';
        labs.forEach((l,i)=>{if(items[i].ok)l.classList.add('good')});card.classList.add('ok');markDone(id,r.tries===1)}
      else{
        labs.forEach((l,i)=>{if(picks[i]&&!items[i].ok)l.classList.add('bad')});
        fb.className='fb bad';
        fb.innerHTML='<b>Not yet.</b> <span>'+(wrongPick.length?'You selected '+wrongPick.length+' statement'+(wrongPick.length>1?'s':'')+' that '+(wrongPick.length>1?'are':'is')+' false. '+wrongPick.map(o=>o.e).join(' '):'')+(missed.length?' You also missed '+missed.length+' true statement'+(missed.length>1?'s':'')+'.':'')+(r.tries>=3?' True statements: '+items.filter(o=>o.ok).map(o=>'“'+o.t+'”').join('; ')+'.':'')+'</span>'}
    }},'Check answers');
    card.append(h('div',{class:'row'},btn));
  }else{
    const inp=h('input',{type:'text',inputmode:'decimal',size:12,'aria-label':'Your answer'});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const v=Number(String(inp.value).replace(/[, ]/g,'').replace('×','e').replace(/^\s*$/,'NaN')),r=rec();
      if(!isFinite(v)){fb.className='fb';fb.textContent='Enter a number (for example 0.25 or 1e5).';return}
      r.tries++;ST.save();
      if(Math.abs(v-c.ans)<=c.tol*Math.abs(c.ans)){fb.className='fb good';fb.innerHTML='<b>Correct.</b> <span>'+c.why+'</span>';card.classList.add('ok');markDone(id,r.tries===1)}
      else{fb.className='fb bad';fb.innerHTML='<b>Not yet.</b> <span>'+c.hint+(r.tries>=3?' The answer is about '+sci(c.ans,3)+' '+c.unit+'.':'')+'</span>'}}},'Check answer');
    card.append(h('div',{class:'row'},inp,h('span',{class:'note',style:'margin:0',html:c.unit}),btn));
  }
  card.append(fb);
  if(ST.d.ck[id]&&ST.d.ck[id].done){fb.className='fb good';fb.innerHTML='<b>Completed earlier.</b> You can try again any time.'}
  box.append(card);
}
function renderWorked(id,box){
  const w=WK[id],card=h('div',{class:'worked',id:'ck-'+id});
  card.append(h('span',{class:'tag p'},'Worked example'),h('b',{style:'font:600 18px var(--f-head)'},w.title));
  card.append(h('div',{style:'margin:8px 0',html:w.given}));
  card.append(h('div',{class:'eq',style:'max-width:none'},h('span',{class:'cap'},'Relations to use'),h('div',{style:'font:14px/1.6 var(--f-body)',html:w.formula})));
  const ins=w.inputs.map(i=>h('input',{type:'text',inputmode:'decimal',size:10,'aria-label':plain(i.l)}));
  const rows=h('div',{style:'display:grid;gap:8px;margin:8px 0'});
  w.inputs.forEach((i,k)=>rows.append(h('label',{style:'display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:14px'},ins[k],h('span',{html:i.l}))));
  card.append(rows);
  const fb=h('div',{class:'fb','aria-live':'polite'}),hints=w.steps.map(s=>h('div',{class:'step',html:s})),sol=h('div',{class:'step sol'},h('b',{},'Worked solution. '),h('span',{html:w.sol}));
  let shown=0,bad=0;
  const solBtn=h('button',{class:'btn',type:'button',disabled:'',onclick:()=>{sol.classList.add('on');solBtn.disabled=true}},'Show worked solution');
  const unlock=()=>{if(bad>=2||shown>=hints.length)solBtn.disabled=false};
  const rev=h('button',{class:'btn',type:'button',onclick:()=>{if(shown<hints.length){hints[shown++].classList.add('on');if(shown===hints.length)rev.disabled=true;unlock()}}},'Reveal next hint');
  const check=h('button',{class:'btn pri',type:'button',onclick:()=>{
    const res=w.inputs.map((i,k)=>{const v=Number(String(ins[k].value).replace(/[, ]/g,''));return isFinite(v)&&ins[k].value!==''&&Math.abs(v-i.ans)<=i.tol*Math.abs(i.ans)});
    const r=ST.d.ck[id]||(ST.d.ck[id]={tries:0});r.tries++;ST.save();
    if(res.every(Boolean)){fb.className='fb good';fb.innerHTML='<b>'+(res.length>1?'All correct.':'Correct.')+'</b> <span>'+w.tip+'</span>';markDone(id,r.tries===1);hints.forEach(s=>s.classList.add('on'));sol.classList.add('on');solBtn.disabled=true;rev.disabled=true}
    else{bad++;unlock();fb.className='fb bad';fb.innerHTML='<b>'+res.map((x,k)=>'Part '+(k+1)+': '+(x?'correct':'check again')).join(' · ')+'</b> <span>Reveal a hint if you are stuck. The full solution unlocks after two tries or all hints.</span>'}}},'Check my answers');
  card.append(h('div',{class:'row',style:'display:flex;gap:8px;flex-wrap:wrap'},check,rev,solBtn),fb,...hints,sol);
  box.append(card);
}
function renderDeriv(id,box){
  const d=DER[id],card=h('div',{class:'deriv'});card.append(h('p',{class:'dt'},d.title));
  const st=d.steps.map(s=>h('div',{class:'dstep',html:s[0]+(s[1]?'<span class="why">'+s[1]+'</span>':'')}));let n=0;
  const nx=h('button',{class:'btn pri',type:'button',onclick:()=>{if(n<st.length){st[n++].classList.add('on');upd()}}},'Next step'),
        all=h('button',{class:'btn',type:'button',onclick:()=>{st.forEach(s=>s.classList.add('on'));n=st.length;upd()}},'Show all'),
        rs=h('button',{class:'btn',type:'button',onclick:()=>{st.forEach(s=>s.classList.remove('on'));n=0;upd()}},'Hide');
  const lab=h('span',{class:'note',style:'margin:0'}),upd=()=>{nx.disabled=n>=st.length;lab.textContent=n+' of '+st.length+' steps'};
  card.append(...st,h('div',{style:'display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px'},nx,all,rs,lab));upd();
  if(d.predict)card.insertBefore(h('p',{class:'note',html:'<b>Try first:</b> '+d.predict}),st[0]);
  box.append(card);
}

function renderReview(mod,box){
  const ids=ALLIDS().filter(i=>modOf(i)===mod),rs=ids.map(i=>ST.d.ck[i]||{}),done=rs.filter(r=>r.done).length,first=rs.filter(r=>r.done&&r.first).length;
  const redo=ids.filter(i=>!(ST.d.ck[i]&&ST.d.ck[i].done&&ST.d.ck[i].first));
  box.className='review';box.innerHTML='';
  box.append(h('div',{class:'rv-h'},h('b',{},mod==='rev'?'Cumulative review':'Module review')));
  if(ids.length){
    box.append(h('p',{class:'rv-s'},`Checkpoints complete: ${done} of ${ids.length}. Correct on the first try: ${first}.`));
    if(done===ids.length&&!redo.length)box.append(h('p',{class:'rv-s'},'Everything first time. Take the key points below and move on.'));
    else if(redo.length)box.append(h('p',{class:'rv-s',html:'To revisit: '+redo.map(i=>`<a href="#ck-${i}" data-ck="${i}">${plain((CK[i]||WK[i]).tag||'Worked')} ${ids.indexOf(i)+1}</a>`).join(', ')}));
  }
  box.append(h('p',{class:'rv-t'},'Key points'),h('ul',{},(MODSUM[mod]||[]).map(t=>h('li',{html:t}))));
}
function initChecks(){
  $$('[data-check]').forEach(b=>{b.dataset.check.split(/\s+/).forEach(id=>CK[id]?renderCheck(id,b):console.error('missing check',id))});
  $$('[data-worked]').forEach(b=>WK[b.dataset.worked]?renderWorked(b.dataset.worked,b):console.error('missing worked',b.dataset.worked));
  $$('[data-deriv]').forEach(b=>DER[b.dataset.deriv]?renderDeriv(b.dataset.deriv,b):console.error('missing deriv',b.dataset.deriv));
}
function refreshProgress(){
  const ids=ALLIDS(),done=ids.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length,tot=ids.length;
  $('#pbar').style.width=(100*done/tot)+'%';$('#plabel').textContent=done+' / '+tot+' checkpoints';$('#ppct').textContent=Math.round(100*done/tot)+'%';
  $('.bar').setAttribute('aria-valuenow',Math.round(100*done/tot));
  $$('#nav a[data-mod]').forEach(a=>{const m=a.dataset.mod,mi=ids.filter(i=>modOf(i)===m),d=mi.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length;
    a.querySelector('.cnt').textContent=mi.length?d+'/'+mi.length:'';a.classList.toggle('done',mi.length>0&&d===mi.length)});
  $$('[data-review]').forEach(b=>renderReview(b.dataset.review,b));
  if(window.refreshStep)window.refreshStep();
}
/* ---- page wiring ---- */
function initNav(){
  const nav=$('#nav');
  $$('[data-nav]').forEach(s=>{nav.append(h('li',{},h('a',{href:'#'+s.id,'data-mod':s.id},h('span',{class:'node'}),h('span',{},s.dataset.nav),h('span',{class:'cnt'}))))});
  const secs=$$('[data-nav]'),links=$$('#nav a');
  const upd=()=>{let cur=secs[0];secs.forEach(s=>{if(s.getBoundingClientRect().top<=140)cur=s});links.forEach(a=>a.classList.toggle('cur',a.dataset.mod===cur.id))};
  let tk=false;window.addEventListener('scroll',()=>{if(!tk){tk=true;requestAnimationFrame(()=>{tk=false;upd()})}},{passive:true});upd();
}
function initDrawer(){
  const dr=$('#drawer'),sh=$('#sheet');
  $$('.eq[data-sheet]').forEach(e=>{const m=e.querySelector('math');if(m)sh.append(h('div',{class:'eq',style:'max-width:none'},h('span',{class:'cap'},e.dataset.sheet),m.cloneNode(true)))});
  const gl=$('#gloss');GLOSS.forEach(g=>gl.append(h('dt',{},g[0]),h('dd',{html:g[1]})));
  $('#gq').addEventListener('input',e=>{const q=e.target.value.toLowerCase();$$('dt',gl).forEach(dt=>{const dd=dt.nextElementSibling,ok=!q||(dt.textContent+dd.textContent).toLowerCase().includes(q);dt.hidden=dd.hidden=!ok})});
  $('#bSheet').addEventListener('click',()=>{dr.hidden=false;$('#exportBox').hidden=true});
  $('#dClose').addEventListener('click',()=>dr.hidden=true);
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){dr.hidden=true;$('#exportBox').hidden=true}});
}
function initRating(){
  const box=$('#rating');
  OUTCOMES.forEach((o,i)=>{const id='rt'+i,s=h('select',{id,'aria-label':o});[['','Not rated'],['1','1 · Not yet'],['2','2'],['3','3 · Getting there'],['4','4'],['5','5 · Could teach it']].forEach(x=>s.append(h('option',{value:x[0]},x[1])));
    s.value=ST.d.rate[i]||'';s.addEventListener('change',()=>{ST.d.rate[i]=s.value;ST.save()});box.append(h('label',{for:id},o),s)});
}
function exportText(){
  const ids=ALLIDS(),lines=['FORECASTING PRIMARY RECOVERY LAB (Part 5A): study record','Date: '+new Date().toISOString().slice(0,10),''];
  const done=ids.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done),first=done.filter(i=>ST.d.ck[i].first);
  lines.push(`Checkpoints complete: ${done.length} of ${ids.length}; correct on first try: ${first.length}`);
  $$('#nav a[data-mod]').forEach(a=>{const m=a.dataset.mod,mi=ids.filter(i=>modOf(i)===m);if(mi.length)lines.push(`  ${a.textContent.replace(/\d+\/\d+$/,'').trim()}: ${mi.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length}/${mi.length}`)});
  lines.push('','Self-assessment (1 to 5):');OUTCOMES.forEach((o,i)=>lines.push(`  ${o}: ${ST.d.rate[i]||'not rated'}`));
  const fb=($('#fbText')||{}).value;if(fb)lines.push('','Suggestions for improvement:',fb);
  return lines.join('\n');
}
function initExport(){
  const box=$('#exportBox'),ta=$('#expText');
  $('#bExport').addEventListener('click',()=>{ta.value=exportText();box.hidden=false;$('#drawer').hidden=true;$('#eMsg').textContent=''});
  $('#eClose').addEventListener('click',()=>box.hidden=true);
  $('#eCopy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(ta.value);$('#eMsg').textContent='Copied.'}catch(e){ta.select();$('#eMsg').textContent='Press Ctrl+C or Cmd+C to copy the selected text.'}});
}
function svgEl(w,h_,inner,cls='sch'){return `<svg class="${cls}" viewBox="0 0 ${w} ${h_}" role="img" aria-hidden="true">${inner}</svg>`}
