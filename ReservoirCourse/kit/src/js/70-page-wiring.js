/* ============ PAGE WIRING ============ */
const GLOSS=[
 ['Adsorbed gas','Gas held on internal surfaces of organic matter or coal micropores, as opposed to free gas in pore space.'],
 ['Apparent permeability','Effective gas permeability that includes slip and other non-continuum effects, k_app. It depends on pressure and gas, so it is not a rock constant.'],
 ['Bilinear flow','Simultaneous linear flow in the fracture and from the formation into the fracture, seen as a quarter-slope early on a log-log diagnostic.'],
 ['Boundary-dominated flow','Flow regime after pressure disturbances reach the drainage boundaries. The Arps relations assume it.'],
 ['Bourdet derivative','A smoothed log-derivative that reduces noise by using points a set distance apart.'],
 ['Critical desorption pressure','Pressure at which a coal begins to release gas as dewatering lowers pressure below it.'],
 ['DFIT','Diagnostic fracture injection test. A small injection and falloff used to estimate closure stress, leakoff and transmissibility.'],
 ['Discrete fracture network (DFN)','Model that represents individual fractures explicitly.'],
 ['Effective stress','Total stress minus pore pressure. It rises during production and closes unpropped fractures.'],
 ['EUR','Estimated ultimate recovery. In decline forecasts it depends on the model and on the economic limit or time horizon chosen.'],
 ['Forchheimer correction','Inertial term added to Darcy\'s law that scales with velocity squared and density.'],
 ['Free gas','Compressed gas in pores and fractures.'],
 ['Knudsen number','Ratio of the gas mean free path to the pore size. It sorts flow into continuum, slip, transition and free-molecular regimes.'],
 ['Langmuir isotherm','Single-site adsorption model with capacity V_L and half-capacity pressure p_L.'],
 ['Linear flow','Flow normal to fracture faces, giving a straight line against the square root of time.'],
 ['Material-balance time','Cumulative production divided by current rate. Used as the time axis in Blasingame plots.'],
 ['Mean free path','Average distance a gas molecule travels between collisions.'],
 ['Power-law exponential','Empirical decline relation with a stretched early term and an exponential tail.'],
 ['Pseudopressure','Integral transform that handles pressure-dependent gas viscosity and z-factor in the diffusion equation.'],
 ['Pseudotime','Time transform that handles pressure-dependent viscosity and total compressibility.'],
 ['RTA','Rate-transient analysis. Production-data diagnostics based on flow physics.'],
 ['SRV','Stimulated reservoir volume. A conceptual region of enhanced conductivity and storage around the fractures.'],
 ['Stretched exponential','Kohlrausch-type decline, q = q₀ exp[−(t/τ)^n].'],
 ['TOC','Total organic carbon. A first-order indicator of organic richness and adsorption potential.']
];
function initNav(){
  const nav=$('#nav');
  $$('[data-nav]').forEach(s=>{const id=s.id;nav.append(h('li',{},h('a',{href:'#'+id,'data-mod':id},h('span',{class:'node'}),h('span',{},s.dataset.nav),h('span',{class:'cnt'}))))});
  const secs=$$('[data-nav]'),links=$$('#nav a');
  const upd=()=>{if(document.body.classList.contains('stepping'))return;let cur=secs[0];secs.forEach(s=>{if(s.getBoundingClientRect().top<=140)cur=s});links.forEach(a=>a.classList.toggle('cur',a.dataset.mod===cur.id))};
  let tk=false;window.addEventListener('scroll',()=>{if(!tk){tk=true;requestAnimationFrame(()=>{tk=false;upd()})}},{passive:true});upd();
}
function initDrawer(){
  const dr=$('#drawer'),sh=$('#sheet');
  $$('.eq[data-sheet]').forEach(e=>{const m=e.querySelector('math');if(m)sh.append(h('div',{class:'eq',style:'max-width:none'},h('span',{class:'cap'},e.dataset.sheet),m.cloneNode(true)))});
  const gl=$('#gloss');GLOSS.forEach(g=>gl.append(h('dt',{},g[0]),h('dd',{},g[1])));
  $('#gq').addEventListener('input',e=>{const q=e.target.value.toLowerCase();const dts=$$('dt',gl);dts.forEach(dt=>{const dd=dt.nextElementSibling,ok=!q||(dt.textContent+dd.textContent).toLowerCase().includes(q);dt.hidden=dd.hidden=!ok})});
  $('#bSheet').addEventListener('click',()=>{dr.hidden=false;$('#exportBox').hidden=true});
  $('#dClose').addEventListener('click',()=>dr.hidden=true);
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){dr.hidden=true;$('#exportBox').hidden=true}});
}
const HOOK_RATIO=()=>duongQ({q1:1,a:1.2,m:1.15},365)/duongQ({q1:1,a:1.2,m:1.15},30)*100;
function updateHookRevisit(){
  const box=$('#hookRevisit');if(!box)return;const p=ST.d.hook,r=HOOK_RATIO();
  box.innerHTML=p==null?'<p>Lock a prediction at the top of the page first, then come back to compare.</p>':`<p>You predicted <b>${p}%</b>. The representative fracture-dominated Duong well in Module 7 (a = 1.2, m = 1.15) keeps <b>${r.toFixed(0)}%</b> of its day-30 rate at day 365.</p><p>${Math.abs(p-r)<=8?'You were close.':p>r?'Most people expect a gentler fall. The steep early decline reflects transient linear flow that slows as the fracture faces deplete.':'You expected a steeper fall than this example.'} Real plays vary, so use the range, not the single number. What matters for EUR is how you extrapolate the long tail.</p>`;
}
function initHook(){
  const inp=$('#hookIn'),val=$('#hookVal'),btn=$('#hookBtn'),msg=$('#hookMsg');
  if(ST.d.hook!=null){inp.value=ST.d.hook;val.textContent=ST.d.hook+'%';msg.textContent='Locked at '+ST.d.hook+'%. Module 7 will test it.';btn.textContent='Update my prediction'}
  inp.addEventListener('input',()=>val.textContent=inp.value+'%');
  btn.addEventListener('click',()=>{ST.d.hook=+inp.value;ST.save();refreshProgress();msg.textContent='Locked at '+inp.value+'%. Module 7 will test it.';btn.textContent='Update my prediction';updateHookRevisit();const l=$('#lab7a');if(l&&l._redraw)l._redraw()});
  updateHookRevisit();
}
const OUTCOMES=['Explain why ultralow mobility stretches time scales','Classify gas transport from the Knudsen number','Compute adsorbed and desorbed gas with Langmuir','Predict the stress versus slip competition','Use the √t diagnostic and state its limits','Judge decline models by physics, not R²','Read Blasingame diagnostics and choose a forecast model'];
function initRating(){
  const box=$('#rating');
  OUTCOMES.forEach((o,i)=>{const id='rt'+i,s=h('select',{id,'aria-label':o});[['','Not rated'],['1','1 · Not yet'],['2','2'],['3','3 · Getting there'],['4','4'],['5','5 · Could teach it']].forEach(x=>s.append(h('option',{value:x[0]},x[1])));
    s.value=ST.d.rate[i]||'';s.addEventListener('change',()=>{ST.d.rate[i]=s.value;ST.save()});box.append(h('label',{for:id},o),s)});
}
function exportText(){
  const lines=['UNCONVENTIONAL RESERVOIR LAB: study record','Date: '+new Date().toISOString().slice(0,10),''];
  const done=ALLIDS.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done),first=done.filter(i=>ST.d.ck[i].first);
  lines.push(`Checkpoints complete: ${done.length} of ${ALLIDS.length}; correct on first try: ${first.length}`);
  $$('#nav a[data-mod]').forEach(a=>{const m=a.dataset.mod,ids=ALLIDS.filter(i=>modOf(i)===m);if(ids.length)lines.push(`  ${a.textContent.replace(/\d+\/\d+$/,'').trim()}: ${ids.filter(i=>ST.d.ck[i]&&ST.d.ck[i].done).length}/${ids.length}`)});
  lines.push('',`Opening prediction (month-12 rate as % of month-1): ${ST.d.hook!=null?ST.d.hook+'%':'not locked'}; representative Duong example: ${HOOK_RATIO().toFixed(0)}%`);
  const gm=ST.d.game;lines.push('',`Calibration game: ${gm.filter(r=>r&&r.hit).length} of ${gm.filter(Boolean).length} ranges contained the truth`);
  gm.forEach((r,i)=>{if(r)lines.push(`  Well ${i+1}: range ${r.lo.toFixed(2)} to ${r.hi.toFixed(2)} Bcf, truth ${r.eur} Bcf, ${r.hit?'inside':r.wide?'wider than 10×, not counted':'outside'}`)});
  lines.push('','Self-assessment (1 to 5):');OUTCOMES.forEach((o,i)=>lines.push(`  ${o}: ${ST.d.rate[i]||'not rated'}`));
  return lines.join('\n');
}
function initExport(){
  const box=$('#exportBox'),ta=$('#expText');
  $('#bExport').addEventListener('click',()=>{ta.value=exportText();box.hidden=false;$('#drawer').hidden=true;$('#eMsg').textContent=''});
  $('#eClose').addEventListener('click',()=>box.hidden=true);
  $('#eCopy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(ta.value);$('#eMsg').textContent='Copied.'}catch(e){ta.select();$('#eMsg').textContent='Press Ctrl+C or Cmd+C to copy the selected text.'}});
}
