/* ============ LABS: crude oil composition and classification (module mco) ============
   lab18 is shown as "Lab 14" and lab19 as "Lab 15" (the module sits between modules 10 and 12). */
const AW={C:12.011,H:1.008,O:15.999},M_CO2=AW.C+2*AW.O;
const HCFAM={
  alkane:{name:'Alkane (paraffin)',formula:'CₙH₂ₙ₊₂',H:(n)=>2*n+2,nmin:1,c:'accent'},
  alkene:{name:'Alkene (olefin), one double bond',formula:'CₙH₂ₙ',H:(n)=>2*n,nmin:2,c:'gas'},
  cyclo:{name:'Cycloalkane (naphthene)',formula:'CₙH₂₍ₙ₊₁₋ᵣ₎',H:(n,r)=>2*(n+1-r),nmin:3,c:'wat'},
  arom:{name:'Aromatic (alkylbenzene)',formula:'CₙH₂ₙ₋₆',H:(n)=>2*n-6,nmin:6,c:'oil'}
};
function hcMin(fam,r){return fam==='cyclo'?r+2:HCFAM[fam].nmin}
function hcProps(fam,n,r=1){
  const m=HCFAM[fam].H(n,r),MW=n*AW.C+m*AW.H;
  return{n,m,MW,HC:m/n,O2:n+m/4,H2O:m/2,co2kg:n*M_CO2/MW,wC:n*AW.C/MW};
}
const sub=s=>String(s).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]);
function hcName(fam,n,r){
  const AL=['methane','ethane','propane','butane','pentane','hexane','heptane','octane','nonane','decane'];
  if(fam==='alkane'){if(n<=10)return AL[n-1];if(n===16)return'hexadecane';return''}
  if(fam==='alkene'){const E={2:'ethene (ethylene)',3:'propene',4:'butene (three isomers)',5:'pentene',6:'hexene'};return E[n]||''}
  if(fam==='cyclo'){if(r===1){const C={3:'cyclopropane',4:'cyclobutane',5:'cyclopentane',6:'cyclohexane'};return C[n]||''}if(r===2&&n===10)return'decalin';return''}
  if(fam==='arom'){const A={6:'benzene',7:'toluene',8:'xylenes or ethylbenzene'};return A[n]||''}
  return'';
}
function hcState(fam,n){
  if(fam==='alkane')return n<=4?'gas at ambient conditions':n<=16?'liquid at ambient conditions':'may be solid (wax) at ambient conditions';
  if(fam==='alkene')return n<=4?'gas at ambient conditions':'liquid at ambient conditions';
  return'';
}
function lab18(root){
  const{ctl,plots}=shell(root,'Lab 14','Hydrocarbon families: formula, hydrogen-to-carbon ratio and CO₂ from combustion');plots.classList.add('two');
  const S={fam:'alkane',n:8,r:1};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'CO₂ from complete combustion',xmin:0,xmax:40,ymin:2.6,ymax:3.6,xl:'carbon atoms per molecule, n',yl:'kg CO₂ per kg of fuel'});
  const pB=new Plot(plots,{title:'Hydrogen-to-carbon atomic ratio',xmin:0,xmax:40,ymin:0.5,ymax:4.2,xl:'carbon atoms per molecule, n',yl:'H/C (atoms per atom)'});
  const limit=M_CO2/(AW.C+2*AW.H);
  function curve(fam,key){const r=fam==='cyclo'?S.r:1,pts=[];for(let n=hcMin(fam,r);n<=40;n++){const p=hcProps(fam,n,r);pts.push([n,p[key]])}return pts}
  let nsl,rsl,rwrap;
  function upd(){
    const r=S.r,nmin=hcMin(S.fam,r);
    if(S.n<nmin){S.n=nmin;nsl.set(nmin)}
    rwrap.hidden=S.fam!=='cyclo';
    const P=hcProps(S.fam,S.n,r),f=HCFAM[S.fam],nm=hcName(S.fam,S.n,r),st=hcState(S.fam,S.n);
    pA.reset();pB.reset();
    pA.hline(limit,{c:'ink2',op:.7,label:'CₙH₂ₙ: '+limit.toFixed(3)+' at every n',anchor:'end'});
    for(const k of Object.keys(HCFAM)){const cur=k===S.fam;pA.line(curve(k,'co2kg'),{c:HCFAM[k].c,w:cur?3:1.6,op:cur?1:.55});pB.line(curve(k,'HC'),{c:HCFAM[k].c,w:cur?3:1.6,op:cur?1:.55})}
    pA.dots([[S.n,P.co2kg]],{c:f.c,r:6,noPin:true});pB.dots([[S.n,P.HC]],{c:f.c,r:6,noPin:true});
    const lg=Object.keys(HCFAM).map(k=>({c:HCFAM[k].c,l:HCFAM[k].name.split(' (')[0]+(k==='cyclo'?' ('+r+' ring'+(r>1?'s':'')+')':'')}));
    pA.legend(lg).draw();pB.draw();
    const fml='C'+sub(S.n)+'H'+sub(P.m);
    out.innerHTML=`<p style="margin:0 0 6px"><b style="font-size:1.15em">${fml}</b>${nm?' · '+nm:''}${st?' · '+st:''}</p>`+
      `<table class="t"><tbody>`+
      `<tr><td>Family and general formula</td><td>${f.name}: <b>${f.formula}</b></td></tr>`+
      `<tr><td>Molar mass</td><td><b>${P.MW.toFixed(2)}</b> g/mol (lbm/lbmol)</td></tr>`+
      `<tr><td>Hydrogen-to-carbon ratio (atoms)</td><td><b>${P.HC.toFixed(3)}</b></td></tr>`+
      `<tr><td>Carbon by mass</td><td><b>${(100*P.wC).toFixed(1)}%</b></td></tr>`+
      `<tr><td>Complete combustion</td><td>${fml} + <b>${+P.O2.toFixed(2)}</b> O₂ → <b>${S.n}</b> CO₂ + <b>${+P.H2O.toFixed(1)}</b> H₂O</td></tr>`+
      `<tr><td>CO₂ per mass of fuel</td><td><b>${P.co2kg.toFixed(3)}</b> kg/kg (the same in lbm/lbm)</td></tr>`+
      `</tbody></table>`;
  }
  addSelect(ctl,'s-lab18-fam','Hydrocarbon family',Object.keys(HCFAM).map(k=>[k,HCFAM[k].name]),S.fam,v=>{S.fam=v;upd();fillCalc(root)});
  nsl=addSlider(ctl,S,'n',{label:'Carbon atoms, n',min:1,max:40,step:1,fmt:v=>v.toFixed(0)+' atoms'},upd);
  const tmp=h('div',{id:'lab18-ctl-r'});ctl.append(tmp);rsl=addSlider(tmp,S,'r',{label:'Rings, r (cycloalkanes only)',min:1,max:3,step:1,fmt:v=>v.toFixed(0)+' rings'},upd);rwrap=tmp;
  addPresets(ctl,[{name:'Methane',o:{fam:'alkane',n:1,r:1}},{name:'Octane',o:{fam:'alkane',n:8,r:1}},{name:'Hexadecane',o:{fam:'alkane',n:16,r:1}},{name:'1-Butene',o:{fam:'alkene',n:4,r:1}},{name:'Cyclohexane',o:{fam:'cyclo',n:6,r:1}},{name:'Benzene',o:{fam:'arom',n:6,r:1}}],
    p=>{S.fam=p.o.fam;$('#s-lab18-fam').value=p.o.fam;S.r=p.o.r;rsl.set(p.o.r);S.n=p.o.n;nsl.set(p.o.n);upd()});
  ctl.append(out,h('p',{class:'note'},'All four families are drawn; the selected one is bold. The cycloalkane curves use the ring count set above. Aromatics start at benzene (n = 6). States at ambient conditions are given for alkanes and alkenes only.'));
  upd();
}

/* ---------- crude classification by API gravity and sulfur ---------- */
function crudeClass(api){return api<10?'Extra-heavy':api<22.3?'Heavy':api<=31.1?'Medium':'Light'}
function crudeSweet(s){return s<0.5?'Sweet':'Sour'}
function lab19(root){
  const{ctl,plots}=shell(root,'Lab 15','Classify a crude by API gravity and sulfur',{nopin:true});
  const S={api:35,sg:141.5/(131.5+35),s:0.3};const out=h('div',{class:'out'});
  const p=new Plot(plots,{title:'Gravity and sulfur classes',xmin:0,xmax:70,ymin:0.05,ymax:6,ylog:1,xl:'API gravity (°API)',yl:'sulfur (wt%)',yf:v=>String(+v.toPrecision(2))});
  let asl,gsl;
  function upd(){
    const cls=crudeClass(S.api),sw=crudeSweet(S.s),rho=S.sg*62.4;
    p.reset();
    [[0,10,'warn',.14,'Extra-heavy',0.6,1.3,'start'],[10,22.3,'oil',.14,'Heavy',16.15,2.6,'middle'],[22.3,31.1,'gas',.12,'Medium',26.7,4.4,'middle'],[31.1,70,'wat',.10,'Light',50,4.4,'middle']].forEach(([a,b,c,o,l,x,y,an])=>{p.band(a,b,null,null,{c,op:o});p.text(x,y,l,{anchor:an,c:'ink2',size:11})});
    p.hline(0.5,{c:'ink2',op:.8,label:'0.5 wt%: sour above, sweet below',anchor:'end'});
    p.vline(40,{c:'ink2',op:.7,label:'WTI 40 °API',bottom:true});
    p.dots([[S.api,S.s]],{c:'accent',r:7});
    p.draw();
    const floats=S.sg<1?'floats on fresh water':S.sg>1?'sinks in fresh water':'has the density of fresh water';
    const refine=cls==='Light'&&sw==='Sweet'?'Needs the least processing and yields the most gasoline, diesel and jet fuel, so it usually earns a premium.':
      cls==='Light'||cls==='Medium'?(sw==='Sour'?'Sulfur must be removed (hydrotreating, desulfurization), which costs money and lowers the price.':'A good refinery feed with a moderate share of heavy residue.'):
      'Yields more residual fuel oil and asphalt; needs upgrading units such as cokers and hydrocrackers'+(sw==='Sour'?', plus desulfurization.':'.');
    out.innerHTML=`<p style="margin:0 0 6px"><b style="font-size:1.15em">${cls}, ${sw.toLowerCase()} crude</b></p><table class="t"><tbody>`+
      `<tr><td>Specific gravity γ<sub>o</sub> (60 °F)</td><td><b>${S.sg.toFixed(4)}</b>, ${floats}</td></tr>`+
      `<tr><td>Density</td><td><b>${rho.toFixed(1)}</b> lbm/ft³ · <b>${(rho*5.615).toFixed(0)}</b> lbm per barrel</td></tr>`+
      `<tr><td>Gravity class</td><td>${cls} (light &gt; 31.1, medium 22.3 to 31.1, heavy &lt; 22.3, extra-heavy &lt; 10 °API)</td></tr>`+
      `<tr><td>Sulfur class</td><td>${sw} (${S.s.toFixed(2)} wt%)</td></tr>`+
      `<tr><td>Refining</td><td>${refine}</td></tr></tbody></table>`;
  }
  asl=addSlider(ctl,S,'api',{label:'API gravity',min:5,max:70,step:0.1,fmt:v=>v.toFixed(1)+' °API'},()=>{S.sg=141.5/(131.5+S.api);gsl.set(S.sg);upd()});
  gsl=addSlider(ctl,S,'sg',{label:'or specific gravity γ_o',min:0.7022,max:1.0366,step:0.0001,fmt:v=>v.toFixed(4)},()=>{S.api=141.5/S.sg-131.5;asl.set(S.api);upd()});
  const ssl=addSlider(ctl,S,'s',{label:'Sulfur',min:0.05,max:6,step:0.01,fmt:v=>v.toFixed(2)+' wt%'},upd);
  addPresets(ctl,[{name:'Example: light sweet',o:{api:40,s:0.3}},{name:'Example: medium sour',o:{api:28,s:1.8}},{name:'Example: heavy sour',o:{api:15,s:3.5}},{name:'Example: extra-heavy',o:{api:8,s:4.5}}],
    q=>{S.api=q.o.api;S.sg=141.5/(131.5+S.api);S.s=q.o.s;asl.set(S.api);gsl.set(S.sg);ssl.set(S.s);upd()});
  ctl.append(out,h('p',{class:'note'},'The presets are illustrative examples, not named crudes. Type a gravity or a specific gravity; the other updates. Sulfur is on a log scale because most crudes fall between 0.05 and 6 wt%.'));
  upd();
}
