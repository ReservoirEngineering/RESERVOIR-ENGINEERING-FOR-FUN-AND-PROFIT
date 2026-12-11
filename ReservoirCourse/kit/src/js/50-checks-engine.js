const ALLIDS=[...Object.keys(CK),...Object.keys(WK)];
const modOf=id=>(CK[id]||WK[id]).mod;

function shuffle(a){const r=[...a];for(let i=r.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[r[i],r[j]]=[r[j],r[i]]}return r}
function markDone(id,first){
  const r=ST.d.ck[id]||(ST.d.ck[id]={tries:0});
  if(!r.done){r.done=true;r.first=first}
  ST.save();refreshProgress();
}
const LET='ABCDE';
function renderCheck(id,box){
  const c=CK[id],card=h('div',{class:'ck'+(ST.d.ck[id]&&ST.d.ck[id].done?' ok':''),id:'ck-'+id});
  card.append(h('div',{class:'ck-h'},h('span',{class:'tag p'},c.tag),c.type==='multi'?h('span',{class:'note',style:'margin:0'},'Choose every correct statement.'):null));
  card.append(h('p',{class:'ck-q'},c.q));
  const fb=h('div',{class:'fb','aria-live':'polite'});
  const rec=()=>ST.d.ck[id]||(ST.d.ck[id]={tries:0});
  if(c.type==='mcq'){
    const items=shuffle(c.opts.map((o,i)=>({t:o[0],e:o[1],ok:i===c.ans})));
    const labs=items.map((o,i)=>{const l=h('label',{class:'o'},h('input',{type:'radio',name:id,value:i}),h('span',{},h('b',{class:'ol'},LET[i]+'. '),o.t));card.append(l);return l});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const sel=card.querySelector('input:checked');if(!sel){fb.className='fb';fb.textContent='Pick an answer first.';return}
      const i=+sel.value,r=rec();r.tries++;ST.save();labs.forEach(l=>l.classList.remove('bad'));
      if(items[i].ok){
        fb.className='fb good';
        const why=items.map((o,k)=>o.ok?null:'<li><b>'+LET[k]+'.</b> '+esc(o.e)+'</li>').filter(Boolean).join('');
        fb.innerHTML='<b>Correct.</b> <span>'+esc(items[i].e.replace(/^Correct\.\s*/,''))+' '+esc(c.why)+'</span><details class="why"><summary>Why the other options are wrong</summary><ul>'+why+'</ul></details>';
        labs[i].classList.add('good');card.classList.add('ok');markDone(id,r.tries===1)}
      else{labs[i].classList.add('bad');fb.className='fb bad';fb.innerHTML='<b>Not quite.</b> <span>'+esc(items[i].e)+'</span>'}}},'Check answer');
    card.append(h('div',{class:'row'},btn));
  }else if(c.type==='multi'){
    const items=shuffle(c.opts.map(o=>({t:o[0],ok:!!o[1],e:o[2]})));
    const labs=items.map((o,i)=>{const l=h('label',{class:'o'},h('input',{type:'checkbox',value:i}),h('span',{},o.t));card.append(l);return l});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const picks=items.map((o,i)=>card.querySelectorAll('input')[i].checked);
      if(!picks.some(Boolean)){fb.className='fb';fb.textContent='Select at least one statement.';return}
      const r=rec();r.tries++;ST.save();
      const wrongPick=items.filter((o,i)=>picks[i]&&!o.ok),missed=items.filter((o,i)=>!picks[i]&&o.ok);
      labs.forEach(l=>l.classList.remove('bad','good'));
      if(!wrongPick.length&&!missed.length){
        fb.className='fb good';
        fb.innerHTML='<b>Correct.</b> <span>'+esc(c.why)+'</span><details class="why" open><summary>Why each statement is true or false</summary><ul>'+items.map(o=>'<li><b>'+(o.ok?'True':'False')+'.</b> '+esc(o.t)+' '+esc(o.e)+'</li>').join('')+'</ul></details>';
        labs.forEach((l,i)=>{if(items[i].ok)l.classList.add('good')});card.classList.add('ok');markDone(id,r.tries===1)}
      else{
        labs.forEach((l,i)=>{if(picks[i]&&!items[i].ok)l.classList.add('bad')});
        fb.className='fb bad';
        fb.innerHTML='<b>Not yet.</b> <span>'+(wrongPick.length?'You selected '+wrongPick.length+' statement'+(wrongPick.length>1?'s':'')+' that '+(wrongPick.length>1?'are':'is')+' false. '+wrongPick.map(o=>esc(o.e)).join(' '):'')+(missed.length?' You also missed '+missed.length+' true statement'+(missed.length>1?'s':'')+'.':'')+(r.tries>=3?' True statements: '+items.filter(o=>o.ok).map(o=>'“'+esc(o.t)+'”').join('; ')+'.':'')+'</span>'}
    }},'Check answers');
    card.append(h('div',{class:'row'},btn));
  }else{
    const inp=h('input',{type:'text',inputmode:'decimal',size:12,'aria-label':'Your answer'});
    const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
      const v=Number(String(inp.value).replace(/[, ]/g,'').replace('×','e').replace(/^\s*$/,'NaN')),r=rec();
      if(!isFinite(v)){fb.className='fb';fb.textContent='Enter a number (for example 0.25 or 1e5).';return}
      r.tries++;ST.save();
      const ok=Math.abs(v-c.ans)<=c.tol*Math.abs(c.ans);
      if(ok){fb.className='fb good';fb.innerHTML='<b>Correct.</b> <span>'+esc(c.why)+'</span>';card.classList.add('ok');markDone(id,r.tries===1)}
      else{fb.className='fb bad';fb.innerHTML='<b>Not yet.</b> <span>'+esc(c.hint)+(r.tries>=3?' The answer is about '+esc(sci(c.ans,3))+' '+esc(c.unit)+'.':'')+'</span>'}}},'Check answer');
    card.append(h('div',{class:'row'},inp,h('span',{class:'note',style:'margin:0'},c.unit),btn));
  }
  card.append(fb);
  if(ST.d.ck[id]&&ST.d.ck[id].done){fb.className='fb good';fb.innerHTML='<b>Completed earlier.</b> You can try again any time.'}
  box.append(card);
}
function renderWorked(id,box){
  const w=WK[id],card=h('div',{class:'worked',id:'ck-'+id});
  card.append(h('span',{class:'tag p'},'Worked'),h('b',{style:'font:600 18px var(--f-head)'},w.title));
  card.append(h('p',{style:'margin:8px 0'},w.given));
  card.append(h('div',{class:'eq',style:'max-width:none'},h('span',{class:'cap'},'Relations to use'),h('div',{style:'font:14px/1.6 var(--f-mono)'},w.formula)));
  const ins=w.inputs.map(i=>h('input',{type:'text',inputmode:'decimal',size:10,'aria-label':i.l}));
  const rows=h('div',{style:'display:grid;gap:8px;margin:8px 0'});
  w.inputs.forEach((i,k)=>rows.append(h('label',{style:'display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:14px'},ins[k],h('span',{},i.l))));
  card.append(rows);
  const fb=h('div',{class:'fb','aria-live':'polite'}),hints=w.steps.map(s=>h('div',{class:'step'},s)),sol=h('div',{class:'step sol'},h('b',{},'Worked solution. '),w.sol);
  let shown=0,bad=0;
  const solBtn=h('button',{class:'btn',type:'button',disabled:'',onclick:()=>{sol.classList.add('on');solBtn.disabled=true}},'Show worked solution');
  const unlock=()=>{if(bad>=2||shown>=hints.length)solBtn.disabled=false};
  const check=h('button',{class:'btn pri',type:'button',onclick:()=>{
    const res=w.inputs.map((i,k)=>{const v=Number(String(ins[k].value).replace(/[, ]/g,''));return isFinite(v)&&ins[k].value!==''&&Math.abs(v-i.ans)<=i.tol*Math.abs(i.ans)});
    const r=ST.d.ck[id]||(ST.d.ck[id]={tries:0});r.tries++;ST.save();
    if(res.every(Boolean)){fb.className='fb good';fb.innerHTML='<b>Both correct.</b> <span>'+esc(w.tip)+'</span>';markDone(id,r.tries===1);hints.forEach(s=>s.classList.add('on'));sol.classList.add('on');solBtn.disabled=true}
    else{bad++;unlock();fb.className='fb bad';fb.innerHTML='<b>'+res.map((x,k)=>'Part '+(k+1)+': '+(x?'correct':'check again')).join(' · ')+'</b> <span>Reveal a hint if you are stuck. The full solution unlocks after two tries or all hints.</span>'}}},'Check my answers');
  const rev=h('button',{class:'btn',type:'button',onclick:()=>{if(shown<hints.length){hints[shown++].classList.add('on');if(shown===hints.length)rev.disabled=true;unlock()}}},'Reveal next hint');
  card.append(h('div',{class:'row',style:'display:flex;gap:8px;flex-wrap:wrap'},check,rev,solBtn),fb,...hints,sol);
  box.append(card);
}
const MODSUM={
 m1:['Time scales stretch as 1/k: 100 nD rock is about 100,000 times slower than 10 mD rock.','Linear flow normal to the fractures dominates the first months to years, so boundaries stay hidden.','Fracturing raised contact area. The matrix itself is still nanodarcy.'],
 m2:['Mass conservation holds. What changes is that k, ϕ, μ and c_t depend on pressure and stress.','Real-gas pseudopressure absorbs μ(p) and z(p), and only differences matter.','The p² and pressure forms are limited-range shortcuts. A wide window needs the full integral.'],
 m3:['Gas in place is free plus adsorbed. Langmuir: V = V_L p/(p_L + p).','The adsorbed share of what remains rises as pressure falls.','Convert the laboratory basis to in-situ first, and expect competition in gas mixtures.'],
 m4:['Kn = λ/d_p sets the regime: continuum below 0.01, slip to 0.1, transition to 10, free molecular beyond.','Slip raises apparent permeability as pressure falls: k_app = k_∞(1 + b_K/p).','Measure k_∞ at high mean pressure, and expect rate-dependent inertia in propped fractures.'],
 m5:['Compaction lowers permeability as pressure falls and slip raises it, so k_eff has a minimum at p* = [−b + √(b² + 4b/γ)]/2.','If p* lies above the starting pressure, slip wins from the start.','Lumped apparent properties match data without identifying mechanisms.'],
 m6:['In fracture linear flow Δp/q is a straight line against √t.','The slope fixes k·x_mf² only, never k and x_mf separately.','An independent constraint on fracture size is needed to split them.'],
 m7:['A good fit to the history does not constrain the forecast.','Hyperbolic b above 1 reflects transient flow and overstates EUR without a terminal decline.','Use diagnostics, several defensible models, and report a range.'],
 m8:['Operating changes look like reservoir changes on a rate-versus-time plot.','Normalizing by drawdown and plotting against material-balance time separates them.','A step in rate can make t_mb non-monotonic, so analyze the segments separately.'],
 rev:['Multi-step problems chain the same relations: time scale, regime, storage, stress, and diagnostics.','A percentile names the chance of being exceeded, so P90 is the low case.','Defensible forecasts come from diagnostics, a terminal decline and a back-tested range.'],
 m9:['A P90 to P10 range is judged by how often the truth falls inside it. The target is four in five.','Ranges that are too narrow miss the truth. Ranges that are too wide are not useful.','Calibration improves when ranges come from several models and an honest read of the diagnostics.']
};
function renderReview(mod,box){
  const ids=ALLIDS.filter(i=>modOf(i)===mod),rs=ids.map(i=>ST.d.ck[i]||{}),done=rs.filter(r=>r.done).length,first=rs.filter(r=>r.done&&r.first).length;
  const redo=ids.filter(i=>!(ST.d.ck[i]&&ST.d.ck[i].done&&ST.d.ck[i].first));
  box.className='review';box.innerHTML='';
  box.append(h('div',{class:'rv-h'},h('b',{},'Module review')));
  if(ids.length){
    box.append(h('p',{class:'rv-s'},`Checkpoints complete: ${done} of ${ids.length}. Correct on the first try: ${first}.`));
    if(done===ids.length&&!redo.length)box.append(h('p',{class:'rv-s'},'Everything first time. Take the key points below and move on.'));
    else if(redo.length)box.append(h('p',{class:'rv-s',html:'To revisit: '+redo.map(i=>`<a href="#ck-${i}" data-ck="${i}">${(CK[i]||WK[i]).tag?esc((CK[i]||WK[i]).tag)+' ':'Worked '}${ids.indexOf(i)+1}</a>`).join(', ')}));
  }
  box.append(h('p',{class:'rv-t'},'Key points'),h('ul',{},(MODSUM[mod]||[]).map(t=>h('li',{},t))));
}
function initChecks(){
  $$('[data-check]').forEach(b=>{b.dataset.check.split(/\s+/).forEach(id=>CK[id]&&renderCheck(id,b))});
  $$('[data-worked]').forEach(b=>renderWorked(b.dataset.worked,b));
}
function gameDone(){return ST.d.game.filter(Boolean).length>=5}
function refreshProgress(){
  const done=ALLIDS.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length,tot=ALLIDS.length;
  $('#pbar').style.width=(100*done/tot)+'%';$('#plabel').textContent=done+' / '+tot+' checkpoints';$('#ppct').textContent=Math.round(100*done/tot)+'%';
  $('.bar').setAttribute('aria-valuenow',Math.round(100*done/tot));
  $$('#nav a[data-mod]').forEach(a=>{const m=a.dataset.mod,ids=ALLIDS.filter(i=>modOf(i)===m),d=ids.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length;
    let cnt=ids.length?d+'/'+ids.length:'',fin=ids.length>0&&d===ids.length;
    if(m==='start'){fin=ST.d.hook!=null;cnt=fin?'locked':''}
    if(m==='m9'){const g=ST.d.game.filter(Boolean).length;fin=g>=5;cnt=g+'/5 wells'}
    a.querySelector('.cnt').textContent=cnt;a.classList.toggle('done',fin)});
  $$('[data-review]').forEach(b=>renderReview(b.dataset.review,b));
  if(window.refreshStep)window.refreshStep();
}
