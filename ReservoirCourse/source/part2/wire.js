/* ============ PAGE WIRING ============ */
function initGeo(){
  const box=document.getElementById('geoSketches');if(!box)return;
  const arrows=(pts)=>pts.map(p=>`<path class="s2" d="M${p[0]} ${p[1]} L${p[2]} ${p[3]}" marker-end="url(#ga)"/>`).join('');
  const defs='<defs><marker id="ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="var(--accent)"/></marker></defs>';
  const lin=svgEl(260,170,defs+'<rect class="f1" x="40" y="45" width="180" height="60"/><rect class="f2" x="40" y="45" width="14" height="60"/>'+arrows([[20,60,70,60],[20,75,70,75],[20,90,70,90],[150,60,205,60],[150,75,205,75],[150,90,205,90]])+'<text x="40" y="125">constant area A</text><text x="40" y="145">gradient uniform</text><text x="130" y="30">Linear</text>');
  let rad='';for(let i=1;i<=4;i++)rad+=`<circle class="s1" cx="130" cy="85" r="${i*18}" style="opacity:${1-i*0.15}"/>`;
  const ra=[];for(let a=0;a<360;a+=45){const c=Math.cos(a*Math.PI/180),s=Math.sin(a*Math.PI/180);ra.push([130+c*78,85+s*78,130+c*28,85+s*28])}
  const radial=svgEl(260,170,defs+rad+'<circle class="f2" cx="130" cy="85" r="7" style="opacity:1"/>'+arrows(ra)+'<text x="105" y="165">A = 2πrh</text><text x="108" y="14">Radial</text>');
  const sa=[];for(let a=0;a<360;a+=60){const c=Math.cos(a*Math.PI/180),s=Math.sin(a*Math.PI/180);sa.push([130+c*76,85+s*58,130+c*30,85+s*24])}
  let sph='';for(let i=1;i<=3;i++)sph+=`<ellipse class="s1" cx="130" cy="85" rx="${i*26}" ry="${i*20}" style="opacity:${1-i*0.2}"/>`;
  const spherical=svgEl(260,170,defs+sph+'<circle class="f2" cx="130" cy="85" r="6" style="opacity:1"/>'+arrows(sa)+'<text x="106" y="165">A = 4πr²</text><text x="100" y="14">Spherical</text>');
  [lin,radial,spherical].forEach(s=>{const d=h('div',{style:'flex:1 1 200px;max-width:260px'});d.innerHTML=s;box.append(d)});
}
function warmText(v){
  if(v==null)return'<p>Lock a prediction at the top of the page first, then come back to compare.</p>';
  const ok=v===100;
  return `<p>You predicted a factor of <b>${v}</b>. The entry pressure scales as <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>c</mi></msub><mo>=</mo><mn>2</mn><mi>σ</mi><mi>cos</mi><mo>⁡</mo><mi>θ</mi><mi mathvariant="normal">/</mi><mi>r</mi></mrow></math></span>, so 100 times smaller pores give <b>100 times</b> higher capillary pressure: For air–water (σ ≈ 72 mN/m, θ ≈ 0) a 1 µm radius gives about 1.4 bar, and 10 nm gives about 144 bar.</p><p>${ok?'You had it.':'Not quite. The relation is inverse to radius, not to its square or fourth power. Those higher powers belong to flow rate and permeability (Module 7).'}</p>`;
}
function initWarm(){
  const sel=$('#warm'),btn=$('#warmBtn'),msg=$('#warmMsg'),rev=$('#warmRevisit');if(!sel)return;
  const show=()=>{const v=ST.d.warm;rev.innerHTML=warmText(v==null?null:v)};
  if(ST.d.warm!=null){sel.value=String(ST.d.warm);msg.textContent='Locked. Module 1 will settle it.'}
  btn.addEventListener('click',()=>{if(!sel.value){msg.textContent='Choose an answer first.';return}ST.d.warm=+sel.value;ST.save();msg.textContent='Locked. Module 1 will settle it.';show()});
  show();
}
function boot(){
  initNav();initChecks();
  const labs={lab1,lab2,lab3,lab4,lab5,lab6,lab7,lab8,lab9a,lab9b,lab9c,lab10,lab11a,lab11b,lab12a,lab12b,lab12c,lab12d};
  for(const[id,fn]of Object.entries(labs)){const el=document.getElementById(id);if(el){try{fn(el)}catch(err){console.error(id,err);el.append(h('p',{class:'note'},'This lab could not start: '+err.message))}}}
  try{initGeo()}catch(e){console.error('geo',e)}
  initWarm();initRating();initDrawer();initExport();initStepper();
  $('#nChecks').textContent=ALLIDS().length+' checkpoints';
  refreshProgress();
}
boot();

