const fs=require('fs');
const SP='/tmp/claude-0/-home-claude/e3b6c9f9-d52f-53f4-a24f-58a63d92b760/scratchpad/';
const BOOK='Integrated Reservoir Engineering: From Fundamentals to Field Development';
const PARTS=[
 {id:'units',num:'0',file:'units-constants.html',title:'Units and Constants',kind:'ref',status:'soon',
  blurb:'Quick reference for field units, conversions, constants, fluid-property conventions and notation. A reference, not a lab.',
  mods:[['Field units and SI conversions'],['Physical constants'],['Gas and fluid property definitions'],['Notation list']]},
 {id:'p1',num:'1',file:'part1-fundamentals.html',title:'Fundamentals',status:'ready',key:'ucrl-p3-v1',total:81,labs:17,
  blurb:'Rock properties, reservoir pressure and contacts, phase behavior, PVT correlations and laboratory PVT tests.',
  src:'p3/index.html',
  mods:['Units and tools of the trade','Porosity','Permeability and its corrections','Permeability anisotropy','Rock compressibility and stress','Normal pressure and fluid contacts','Over- and underpressure','Fluid types and phase behavior','Natural gas PVT properties','Heating values, wet gas, gas and liquids','Oil and water properties','PVT laboratory measurements'].map((t,i)=>[t,'m'+(i+1)])},
 {id:'p2',num:'2',file:'part2-fluid-flow.html',title:'Reservoir Fluid Flow',status:'ready',key:'ucrl-p2-v1',total:74,labs:18,
  blurb:'Capillary pressure, wettability, Darcy flow in porous media, radial flow and skin, gas pseudopressure and relative permeability.',
  src:'p2/index.html',
  mods:['Capillary pressure physics','Drainage, imbibition and hysteresis','Wettability','Capillary pressure models','Leverett J-function scaling','From Navier–Stokes to Darcy',"Darcy's law and pore models",'Radial flow, units and skin','Geometries, fluids and regimes','Gas flow and pseudopressure','Relative permeability models','Three phases, hysteresis, wettability, layering'].map((t,i)=>[t,'m'+(i+1)])},
 {id:'p3',num:'3',file:'part3-material-balance.html',title:'Material Balance',status:'soon',blurb:'Volumetrics and material balance for oil and gas reservoirs, drive mechanisms and aquifer influx.',mods:[['Chapter list to come']]},
 {id:'p4',num:'4',file:'part4-transient-well-testing.html',title:'Transient Flow and Well Testing',status:'soon',blurb:'Diffusivity, transient solutions, drawdown and buildup analysis, and type curves.',mods:[['Chapter list to come']]},
 {id:'p5',num:'5',file:'part5-recovery-optimization.html',title:'Recovery and Optimization',status:'soon',blurb:'Waterflooding, enhanced recovery, unconventional reservoirs and field optimization. Many chapters, each as its own page.',mods:[['Unconventional reservoirs (existing module, to be folded in)','part5-recovery-optimization.html'],['Further chapters to come']]},
 {id:'p6',num:'6',file:'part6-economics-ethics.html',title:'Economics and Ethics',status:'soon',blurb:'Project economics, decision making under uncertainty, and professional ethics.',mods:[['Chapter list to come']]}
];
const CSS=`:root{--bg:#eceff2;--surface:#f8fafb;--ink:#111c26;--ink2:#4b5b69;--line:#cfd8df;--tint:#e0e9ee;--accent:#0e6a8c;--on:#fff;--ok:#23764a;--warn:#9a6a10;
--fh:'IBM Plex Sans Condensed','Arial Narrow',system-ui,sans-serif;--fb:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;--fm:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0c1319;--surface:#121b23;--ink:#e5edf3;--ink2:#9db0be;--line:#263644;--tint:#182731;--accent:#4fb4d6;--on:#06202b;--ok:#5cc48a;--warn:#e5a244;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0c1319;--surface:#121b23;--ink:#e5edf3;--ink2:#9db0be;--line:#263644;--tint:#182731;--accent:#4fb4d6;--on:#06202b;--ok:#5cc48a;--warn:#e5a244;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.6 var(--fb)}a{color:var(--accent)}
.wrap{max-width:1040px;margin:0 auto;padding:28px max(16px,env(safe-area-inset-right,0px)) 60px max(16px,env(safe-area-inset-left,0px))}
h1{font:700 clamp(28px,5vw,42px)/1.1 var(--fh);margin:0 0 6px;text-wrap:balance}h2{font:700 24px/1.2 var(--fh);margin:34px 0 10px}h3{font:600 19px/1.25 var(--fh);margin:0}
.eyebrow{font:12px var(--fm);letter-spacing:.08em;text-transform:uppercase;color:var(--ink2)}
.sub{color:var(--ink2);margin:4px 0 0;max-width:62ch}
.hero{border-bottom:2px solid var(--line);padding-bottom:22px;margin-bottom:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:14px}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px}
.how div,.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
.how b{display:block;font:600 15px var(--fh);margin-bottom:2px}.how span{font-size:14px;color:var(--ink2)}
.card{display:flex;flex-direction:column;gap:8px;border-left:5px solid var(--accent)}.card.soon{border-left-color:var(--line)}.card.ref{border-left-color:var(--warn)}
.num{font:600 12px var(--fm);color:var(--ink2)}.badge{font:11px var(--fm);padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--ink2);margin-left:auto}
.badge.ready{color:var(--ok);border-color:var(--ok)}.head{display:flex;align-items:center;gap:8px}
.card p{margin:0;font-size:14.5px;color:var(--ink2)}.meta{font:12px var(--fm);color:var(--ink2)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden}.bar>i{display:block;height:100%;width:0;background:var(--accent);transition:width .4s}
.go{display:inline-block;background:var(--accent);color:var(--on);text-decoration:none;padding:8px 14px;border-radius:6px;font-weight:500;font-size:14px;align-self:flex-start}
.go.off{background:transparent;color:var(--ink2);border:1px solid var(--line)}
details{font-size:14px}summary{cursor:pointer;color:var(--accent);padding:2px 0}details ol{margin:6px 0 0;padding-left:0;list-style:none;display:grid;gap:2px}
details li a{display:block;padding:3px 6px;border-radius:5px;text-decoration:none;color:var(--ink)}details li a:hover{background:var(--tint)}details li span{font:11px var(--fm);color:var(--ink2);margin-right:6px}
.cite{margin-top:34px;padding-top:16px;border-top:1px solid var(--line);font-size:14px;color:var(--ink2)}
.note{background:var(--tint);border-radius:8px;padding:12px 14px;font-size:14.5px}
.back{font:13px var(--fm);text-decoration:none}
input[type=search]{width:100%;max-width:420px;padding:9px 12px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);font:inherit}
@media(max-width:600px){body{font-size:15.5px}}`;
const HEAD=t=>`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>${t}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono&display=swap" rel="stylesheet"><style>${CSS}</style></head>`;
// ---- dummy pages
for(const p of PARTS.filter(p=>p.status==='soon')){
 const mods=p.mods.map(m=>`<li>${m[0]}</li>`).join('');
 fs.writeFileSync(SP+'site/'+p.file,HEAD(`${p.title} · Integrated Reservoir Engineering`)+`<body><div class="wrap"><a class="back" href="index.html">← All parts</a>
<div class="hero" style="margin-top:14px"><div class="eyebrow">${p.kind==='ref'?'Reference':'Part '+p.num}</div><h1>${p.title}</h1><p class="sub">${p.blurb}</p></div>
<div class="note" style="margin-top:20px"><b>Under construction.</b> This is a placeholder page. Replace this file with the exported module and keep the file name <code>${p.file}</code>, and the hub link will work with no other change.</div>
<h2>Planned contents</h2><ul>${mods}</ul><p class="cite">Companion to <i>${BOOK}</i> by D. Nathan Meehan.</p></div></body></html>`);
}
// ---- real parts copied
for(const p of PARTS.filter(p=>p.src)) fs.copyFileSync(SP+p.src,SP+'site/'+p.file);
// ---- hub
const card=p=>{const ready=p.status==='ready';
 const lis=p.mods.map((m,i)=>`<li><a href="${m[1]&&m[1].endsWith('.html')?m[1]:p.file+(m[1]?'#'+m[1]:'')}"><span>${p.kind==='ref'?'':(p.num+'.'+(i+1))}</span>${m[0]}</a></li>`).join('');
 return `<article class="card ${p.kind==='ref'?'ref':ready?'':'soon'}" data-key="${p.key||''}" data-total="${p.total||0}"><div class="head"><span class="num">${p.kind==='ref'?'REF':'PART '+p.num}</span><span class="badge ${ready?'ready':''}">${ready?'Available':'Coming soon'}</span></div>
<h3>${p.title}</h3><p>${p.blurb}</p>${ready?`<div class="meta">${p.mods.length} modules · ${p.labs} live labs · ${p.total} checkpoints</div><div class="bar" aria-hidden="true"><i></i></div><div class="meta prog">Not started</div>`:''}
<details><summary>${p.kind==='ref'?'Sections':'Modules'}</summary><ol>${lis}</ol></details>
<a class="go ${ready?'':'off'}" href="${p.file}">${ready?'Open '+(p.kind==='ref'?'':'Part '+p.num):'Preview page'}</a></article>`};
const ref=PARTS.find(p=>p.kind==='ref'),main=PARTS.filter(p=>p.kind!=='ref');
fs.writeFileSync(SP+'site/index.html',HEAD('Integrated Reservoir Engineering Labs')+`<body><div class="wrap">
<header class="hero"><div class="eyebrow">Interactive companion site</div><h1>${BOOK}</h1>
<p class="sub">By D. Nathan Meehan, Ph.D., P.E. Foreword by W. John Lee, Ph.D., P.E. Each part of the book has a companion module with live calculators, worked examples and self-checks, all in field units.</p></header>
<h2>How to use these modules</h2>
<div class="how"><div><b>Read</b><span>Each module explains one idea in depth, with the equation, the units and the reasoning.</span></div><div><b>Play</b><span>Live labs let you change one input and watch the result. Use them to build intuition for sensitivities.</span></div><div><b>Check</b><span>Checkpoints and worked examples give instant feedback. Your progress is saved in this browser.</span></div><div><b>Look up</b><span>Units and Constants is a quick reference you can keep open in another tab.</span></div></div>
<div class="note" style="margin-top:14px"><b>Coming from another discipline?</b> Start with the Units and Constants reference, then take Part 1 in order. Its first module covers barrels, API gravity and gas gravity, which trip up most newcomers.</div>
<h2>The parts</h2><div class="grid">${main.map(card).join('')}</div>
<h2>Reference</h2><div class="grid">${card(ref)}</div>
<h2>Find a topic</h2><input type="search" id="q" placeholder="Search modules, e.g. skin, Bo, porosity" aria-label="Search modules"><ul id="hits" style="list-style:none;padding:0;margin:10px 0 0"></ul>
<p class="cite">Companion site to <i>${BOOK}</i>, D. Nathan Meehan. Progress is stored only in your browser and is never sent anywhere.</p></div>
<script>
const INDEX=${JSON.stringify(PARTS.flatMap(p=>p.mods.filter(m=>m[1]||p.status==='ready'||p.kind==='ref').map((m,i)=>({t:m[0],p:(p.kind==='ref'?'Reference':'Part '+p.num+' · '+p.title),u:p.file+(m[1]?'#'+m[1]:'')}))))};
document.querySelectorAll('.card[data-key]').forEach(c=>{const k=c.dataset.key;if(!k)return;let d={};try{d=JSON.parse(localStorage.getItem(k)||'{}')||{}}catch(e){}
 const n=Object.values(d.ck||{}).filter(r=>r&&r.done).length,t=+c.dataset.total;if(n){c.querySelector('.bar i').style.width=Math.min(100,100*n/t)+'%';c.querySelector('.prog').textContent=n+' of '+t+' checkpoints done'}});
const q=document.getElementById('q'),hits=document.getElementById('hits');
q.addEventListener('input',()=>{const s=q.value.trim().toLowerCase();hits.innerHTML='';if(s.length<2)return;
 const r=INDEX.filter(x=>x.t.toLowerCase().includes(s)).slice(0,12);
 hits.innerHTML=r.length?r.map(x=>'<li style="padding:4px 0"><a href="'+x.u+'">'+x.t+'</a> <span class="meta">'+x.p+'</span></li>').join(''):'<li class="meta">No match yet. The full glossary search will cover all parts once they are added.</li>'});
</script></body></html>`);
