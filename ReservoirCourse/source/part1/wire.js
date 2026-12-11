/* ============ PAGE WIRING ============ */
function warmText(v){
  if(v==null)return'<p>Lock a prediction at the top of the page first, then come back to compare.</p>';
  const ok=v===2;
  return `<p>Cubic packing gives ⟦\\phi=1-\\pi/6=0.476⟧ and ideal close packing gives ⟦\\phi=1-\\pi/(3\\sqrt2)=0.2595⟧, a drop of <b>about 22 percentage points</b>. The size of the marbles does not matter, only the arrangement.</p><p>${ok?'You had it.':(v===0?'Not quite: porosity depends strongly on the packing, though not on the grain size.':'Not quite. The drop is about 22 points, from 47.6% to 26%.')}</p>`;
}
function initWarm(){
  const sel=$('#warm'),btn=$('#warmBtn'),msg=$('#warmMsg'),rev=$('#warmRevisit');if(!sel)return;
  const show=()=>{const v=ST.d.warm;rev.innerHTML=warmText(v==null?null:v)};
  if(ST.d.warm!=null){sel.value=String(ST.d.warm);msg.textContent='Locked. Module 2 will settle it.'}
  btn.addEventListener('click',()=>{if(!sel.value){msg.textContent='Choose an answer first.';return}ST.d.warm=+sel.value;ST.save();msg.textContent='Locked. Module 2 will settle it.';show()});
  show();
}
function boot(){
  initNav();initChecks();
  const labs={lab1,lab2,lab3,lab4,lab5,lab6,lab7,lab8,lab9,lab10,lab11,lab12,lab13,lab14,lab15,lab16,lab17,lab18,lab19};
  for(const[id,fn]of Object.entries(labs)){const el=document.getElementById(id);if(el){try{fn(el)}catch(err){console.error(id,err);el.append(h('p',{class:'note'},'This lab could not start: '+err.message))}}}
  initWarm();initRating();initDrawer();initExport();initStepper();
  $('#nChecks').textContent=ALLIDS().length+' checkpoints';
  refreshProgress();
}
boot();
