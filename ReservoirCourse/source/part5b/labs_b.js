/* ============ LABS 5-9 ============ */
const Phi=z=>{const t=1/(1+0.2316419*Math.abs(z)),d=0.3989423*Math.exp(-z*z/2),p=d*t*(0.3193815+t*(-0.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));return z>0?1-p:p};
/* ---- Lab 5: areal sweep after breakthrough ---- */
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Areal sweep after breakthrough (five-spot)');plots.classList.add('two');
  const S={EAbt:0.6,r:2};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Areal sweep against water injected',xmin:1,xmax:10,ymin:0,ymax:1.05,xl:'W_i / W_i,bt',yl:'E_A'});
  const pB=new Plot(plots,{title:'Same curve with a log axis',xmin:1,xmax:10,xlog:1,ymin:0,ymax:1.05,xl:'W_i / W_i,bt (log scale)',yl:'E_A'});
  function upd(){
    const rr=lgs(1,10,60),cur=EAafter(S.EAbt,S.r),r1=Math.exp((1-S.EAbt)/0.2749),r95=Math.exp((0.95-S.EAbt)/0.2749);
    const ln=rr.map(r=>[r,EAafter(S.EAbt,r)]);
    pA.reset().line(ln,{c:'accent',w:2.6}).hline(1,{c:'ink2',dash:'3 3',w:1}).dots([[S.r,cur]],{c:'warn',r:5.5}).draw();
    pB.reset().line(ln,{c:'accent',w:2.6}).hline(1,{c:'ink2',dash:'3 3',w:1}).dots([[S.r,cur]],{c:'warn',r:5.5}).vline(Math.min(10,r95),{c:'ink2',dash:'4 3',w:1,label:'E_A 0.95',anchor:'end'}).draw();
    out.innerHTML=`At ⟦W_i/W_{i,bt}=${f2(S.r)}⟧: ⟦E_A=${f3(S.EAbt)}+0.2749\\ln ${f2(S.r)}=${f3(cur)}⟧${S.EAbt+0.2749*Math.log(S.r)>1?' (capped at 1)':''}. Reaching ⟦E_A=0.95⟧ takes ⟦${r95<=1?'no more than the breakthrough volume':f2(r95)+'\\times'}⟧ the breakthrough volume, and ⟦E_A=1⟧ takes ${r1<=1?'none':f2(r1)+'×'}. Each doubling of the water injected adds ⟦${f3(0.2749*Math.log(2))}⟧ to ⟦E_A⟧.`;
  }
  addSlider(ctl,S,'EAbt',{label:'Areal sweep at breakthrough E_A,bt',min:0.3,max:0.9,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'r',{label:'Water injected relative to breakthrough W_i / W_i,bt',min:1,max:10,step:0.05,fmt:v=>f2(v)},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 5S: streamlines between an injector and a producer (book Example 13.0) ---- */
function lab5s(root){
  const{ctl,plots}=shell(root,'Lab 5S','Streamlines and fronts between an injector and a producer');plots.classList.add('two');
  const S={walls:'corner',q:1000,t:182,n:36};const out=h('div',{class:'out'});let R=null,key='';
  const pA=new Plot(plots,{title:'Streamlines and the front at the chosen time',w:460,h:460,l:52,xmin:-50,xmax:750,ymin:-50,ymax:750,xl:'x, ft',yl:'y, ft'});
  const pB=new Plot(plots,{title:'Particles captured by the producer',xmin:0,xmax:2000,ymin:0,ymax:100,xl:'time, days',yl:'percent captured'});
  const INJ=[467,125],PRD=[125,467];
  function run(){const k=S.walls+'|'+S.q+'|'+S.n;if(k===key)return;key=k;
    R=slTrace({inj:[[INJ[0],INJ[1],S.q]],prod:[[PRD[0],PRD[1],S.q]],walls:S.walls,h:25,phi:0.2,n:Math.round(S.n),tmax:2000*1000/S.q,r0:1,rc:2,dtmax:1000/S.q,rec:2*1000/S.q});
    R.sorted=R.cap.filter(x=>x!==null).sort((a,b)=>a-b);}
  function upd(){
    run();const n=R.paths.length,tm=2000*1000/S.q,t=Math.min(S.t,tm),walled=S.walls!=='none';
    const lo=walled?-50:-350,hi=walled?750:1050;
    pA.set({xmin:S.walls==='vertical'||S.walls==='corner'?-50:lo,ymin:S.walls==='horizontal'||S.walls==='corner'?-50:lo,xmax:hi,ymax:hi}).reset();
    if(S.walls==='vertical'||S.walls==='corner')pA.band(-50,0,pA.o.ymin,hi,{c:'ink2',op:.12});
    if(S.walls==='horizontal'||S.walls==='corner')pA.band(pA.o.xmin,hi,-50,0,{c:'ink2',op:.12});
    R.paths.forEach(P=>pA.line(P.map(p=>[p[1],p[2]]),{c:'accent',w:1,op:.45,noPin:1}));
    const pos=R.paths.map((P,i)=>{const p=slAt(P,t);return p?p:(R.cap[i]!==null&&R.cap[i]<=t?[PRD[0],PRD[1]]:[P[P.length-1][1],P[P.length-1][2]])});
    const cx=pos.reduce((a,p)=>a+p[0],0)/n,cy=pos.reduce((a,p)=>a+p[1],0)/n;
    const ring=pos.map(p=>[p[0],p[1],Math.atan2(p[1]-cy,p[0]-cx)]).sort((a,b)=>a[2]-b[2]).map(p=>[p[0],p[1]]);ring.push(ring[0]);
    pA.line(ring,{c:'warn',w:2.4}).dots(pos,{c:'warn',r:2.6}).dots([INJ],{c:'ok',r:6}).dots([PRD],{c:'oil',r:6})
      .text(INJ[0]+18,INJ[1]-30,'injector').text(PRD[0]+18,PRD[1]+22,'producer').draw();
    const cs=R.sorted,curve=[[0,0]];cs.forEach((c,i)=>{curve.push([c,100*i/n],[c,100*(i+1)/n])});curve.push([tm,100*cs.length/n]);
    const bt=cs.length?cs[0]:null,i30=Math.ceil(n*30/36)-1,t30=cs.length>i30?cs[i30]:null,now=cs.filter(c=>c<=t).length;
    pB.set({xmax:tm}).reset().line(curve,{c:'accent',w:2.4}).vline(t,{c:'warn',dash:'4 3',w:1.4});
    if(bt!==null)pB.dots([[bt,100/n]],{c:'ink',r:4.5});pB.hline(100*30/36,{c:'ink2',dash:'2 3',w:1}).draw();
    const wl={none:'no walls',vertical:'a vertical no-flow wall at x = 0',horizontal:'a horizontal no-flow wall at y = 0',corner:'no-flow walls along x = 0 and y = 0 (the book case)'}[S.walls];
    out.innerHTML=`Injector at (467, 125) ft and producer at (125, 467) ft, ${f0(S.q)} bbl/day each, ⟦h=25⟧ ft, ⟦\\phi=0.20⟧, with ${wl}. `+
      (bt!==null?`Breakthrough at <b>${f1(bt)}</b> days. `:'No breakthrough in this run. ')+
      (t30!==null?`${Math.round(n*30/36)} of ${n} particles (83%) are captured by <b>${f0(t30)}</b> days. `:'')+
      `At ${f0(t)} days, ${now} of ${n} particles (${f0(100*now/n)}%) have arrived. The book's Example 13.0 (corner walls, 1,000 bbl/day) gives 180.9 and 1,589 days.`;
  }
  addPresets(ctl,[{name:'Book Example 13.0',o:{walls:'corner',q:1000,t:182,n:36}},{name:'Same wells, no walls',o:{walls:'none',q:1000,t:220,n:36}},{name:'Double the rate',o:{walls:'corner',q:2000,t:91,n:36}}],p=>{Object.assign(S,p.o);sel.value=S.walls;Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  const hs={};
  const sel=addSelect(ctl,'lab5s-walls','No-flow walls (made with image wells)',[['corner','x = 0 and y = 0 (corner)'],['vertical','vertical wall x = 0'],['horizontal','horizontal wall y = 0'],['none','none']],S.walls,v=>{S.walls=v;upd()});
  hs.t=addSlider(ctl,S,'t',{label:'Time shown, days',min:0,max:2000,step:1,fmt:v=>f0(v)},upd);
  hs.q=addSlider(ctl,S,'q',{label:'Injection = production rate, bbl/day',min:250,max:4000,step:50,fmt:v=>f0(v)},upd);
  hs.n=addSlider(ctl,S,'n',{label:'Particles around the injector',min:12,max:72,step:4,fmt:v=>f0(v)},upd);
  ctl.append(out,h('p',{class:'note'},'Each well is a line source or sink in a uniform reservoir with incompressible single-phase flow (Eq. 13.144). Particles start on a 1-ft circle around the injector and count as captured inside 2 ft of the producer. "Captured" is a fraction of particles, not oil recovery. The Python version, stream.py, also handles several injectors and producers.'));
  upd();root._u=upd;root._S=S;
}
/* ---- Lab 6: Dykstra-Parsons and Lorenz from the core permeabilities ---- */
function dpLayers(k,n){const s=[...k].sort((a,b)=>b-a),N=s.length,o=[];for(let i=0;i<n;i++){const a=Math.floor(i*N/n),b=Math.floor((i+1)*N/n),g=s.slice(a,b);o.push(g.reduce((x,y)=>x+y,0)/g.length)}return o}
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Dykstra–Parsons and Lorenz from core permeabilities');plots.classList.add('two');
  const S={n:20};const out=h('div',{class:'out'});const D=dpStats(PERMS);
  const zs=D.pg.map(p=>normInv(Math.min(0.9995,Math.max(0.0005,p/100))));
  const pA=new Plot(plots,{title:'Permeability against percent of samples greater (core data, 284 samples)',xmin:-3.3,xmax:3.3,ymin:0.01,ymax:20,ylog:1,xl:'percent of samples with higher permeability',yl:'k, md',xf:v=>{const p=100*Phi(v);return p<1?f1(p):f0(p)}});
  const pB=new Plot(plots,{title:'Lorenz plot of the layered column',xmin:0,xmax:1,ymin:0,ymax:1,xl:'cumulative pore volume',yl:'cumulative flow capacity'});
  function upd(){
    const lay=dpLayers(PERMS,Math.round(S.n)),Lr=lorenz(lay),z=linspace(-3,3,30);
    const fit=z.map(v=>[v,Math.pow(10,D.mu-D.sd*v)]);
    pA.reset().dots(D.s.map((k,i)=>[zs[i],k]).filter((p,i)=>i%2===0),{c:'accent',r:2.2}).line(fit,{c:'warn',w:2}).hline(D.k50,{c:'ink2',dash:'3 3',w:1}).vline(0,{c:'ink2',dash:'3 3',w:1})
      .dots([[0,D.k50],[normInv(0.841),D.k841]],{c:'warn',r:5}).draw();
    pB.reset().line([[0,0],[1,1]],{c:'ink2',dash:'4 3',w:1.2}).line(Lr.X.map((x,i)=>[x,Lr.Y[i]]),{c:'accent',w:2.6}).draw();
    out.innerHTML=`Median ⟦k_{50}=${f2(D.k50)}⟧ md and ⟦k_{84.1}=${f2(D.k841)}⟧ md give ⟦V_{DP}=(${f2(D.k50)}-${f2(D.k841)})/${f2(D.k50)}=${f3(D.V)}⟧. A straight line fitted through all points gives ⟦V=${f3(D.Vfit)}⟧. Grouped into ${Math.round(S.n)} equal layers, the Lorenz coefficient is ⟦L_c=${f3(Lr.L)}⟧.`;
  }
  addSlider(ctl,S,'n',{label:'Number of equal-thickness layers',min:2,max:284,step:1,fmt:v=>f0(v)},upd);
  ctl.append(out,h('p',{class:'note'},'Data: core permeability values supplied with the course (284 samples).'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 7: Stiles ---- */
function stilesAt(st,wor){ /* recovery of displaceable oil at a given WOR, interpolated in log WOR; beyond the last finite step it rises to 1 by WOR 1000 */
  const pts=st.filter(x=>isFinite(x.wor));if(!pts.length)return 0;if(wor<=pts[0].wor)return pts[0].RF*wor/pts[0].wor;
  for(let i=1;i<pts.length;i++)if(wor<=pts[i].wor){const f=(Math.log(wor)-Math.log(pts[i-1].wor))/(Math.log(pts[i].wor)-Math.log(pts[i-1].wor));return pts[i-1].RF+f*(pts[i].RF-pts[i-1].RF)}
  const l=pts[pts.length-1];return Math.min(1,l.RF+(1-l.RF)*Math.log(wor/l.wor)/Math.log(1000/l.wor))}
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Stiles method on synthetic layers');plots.classList.add('two');
  const S={V:0.5,n:10,M:1};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Layer permeability, highest first (synthetic layers)',xmin:0,xmax:20,ymin:0.1,ymax:100,ylog:1,xl:'layer number',yl:'k, md',xf:v=>f0(v)});
  const pB=new Plot(plots,{title:'Oil recovered against water–oil ratio',xmin:0.1,xmax:100,xlog:1,ymin:0,ymax:1,xl:'WOR at layer breakthrough',yl:'fraction of displaceable oil'});
  function upd(){
    const n=Math.round(S.n),L=layersFromV(S.V,n,10,0.2).sort((a,b)=>b.k-a.k),st=stiles(L,S.M),fin=st.filter(x=>isFinite(x.wor));
    pA.set({xmax:n+1}).reset().dots(L.map((l,i)=>[i+1,l.k]),{c:'accent',r:4}).draw();
    pB.reset().line(fin.map(x=>[x.wor,x.RF]),{c:'accent',w:2.6}).dots(fin.map(x=>[x.wor,x.RF]),{c:'accent',r:2.8}).vline(5,{c:'warn',dash:'4 3',w:1,label:'WOR 5',anchor:'end'}).draw();
    out.innerHTML=`${n} layers with ⟦k_{50}=10⟧ md and ⟦V_{DP}=${f2(S.V)}⟧ (synthetic). Layer 1 holds ⟦C_1=${f3(st[0].C)}⟧ of the flow capacity and breaks through at ⟦\\mathrm{WOR}=${f2(st[0].wor)}⟧ with ${pc0(st[0].RF)} of the displaceable oil recovered. At ⟦\\mathrm{WOR}=5⟧ about <b>${pc0(stilesAt(st,5))}</b> is recovered (mobility ratio ⟦M=${f2(S.M)}⟧ scales the WOR).`;
  }
  addSlider(ctl,S,'V',{label:'Dykstra–Parsons coefficient V',min:0.05,max:0.9,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'n',{label:'Number of layers',min:4,max:20,step:1,fmt:v=>f0(v)},upd);
  addSlider(ctl,S,'M',{label:'Mobility ratio M (scales the WOR)',min:0.5,max:5,step:0.05,fmt:v=>f2(v)},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 8: injectivity, step rate and fill-up ---- */
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Injectivity, pressure limit and fill-up');plots.classList.add('two');
  const S={k:100,h:20,muw:0.5,re:660,sk:0,pr:2500,pf:4000,Sgi:0.2,Sgf:0.05,ac:40,iw:1000};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Bottomhole pressure against injection rate',xmin:0,xmax:10000,ymin:0,ymax:6000,xl:'injection rate, BWPD (k = thousand)',yl:'p_wf, psi',xf:v=>v>=1000?f0(v/1000)+'k':f0(v)});
  const pB=new Plot(plots,{title:'Fill-up time against injection rate',xmin:100,xmax:10000,xlog:1,ymin:0,ymax:5,xl:'injection rate, STB/D (k = thousand)',yl:'fill-up time, years',xf:v=>v>=1000?f0(v/1000)+'k':f0(v)});
  function upd(){
    const Bw=1.02,rw=0.35,II=IIradial(S.k,S.h,S.muw,Bw,S.re,rw,S.sk),imax=II*Math.max(0,S.pf-S.pr),As=S.ac*43560,Wif=fillUp(0.2,S.h,As,S.Sgi,S.Sgf,Bw),iuse=Math.min(S.iw,imax),tf=Wif/(365.25*Math.max(iuse,1));
    const ymax=Math.max(1000,Math.ceil(1.2*Math.max(S.pf,S.pr)/1000)*1000),xm=Math.max(1000,Math.ceil(1.3*imax/1000)*1000);
    pA.set({xmax:xm,ymax}).reset().line([[0,S.pr],[xm,S.pr+xm/II]],{c:'accent',w:2.6}).hline(S.pf,{c:'warn',dash:'5 4',w:1.6,label:'parting pressure',anchor:'end'}).hline(S.pr,{c:'ink2',dash:'3 3',w:1}).dots([[Math.min(imax,xm),S.pf]],{c:'warn',r:5.5}).draw();
    const rr=lgs(100,10000,50),tmax=Math.max(1,Math.ceil(Wif/(365.25*100)));
    pB.set({ymax:Math.min(50,Math.max(1,Math.ceil(Wif/(365.25*100)/2)*2))}).reset().line(rr.map(r=>[r,Wif/(365.25*r)]),{c:'accent',w:2.6}).hline(5,{c:'ink2',dash:'3 3',w:1,label:'5-year limit',anchor:'end'}).dots([[clamp(iuse,100,10000),Math.min(tf,50)]],{c:'warn',r:5.5}).draw();
    out.innerHTML=`⟦II=${f2(II)}⟧ BWPD/psi. The most the well can take below the parting pressure is ⟦i_{w,max}=${f2(II)}\\times${f0(S.pf-S.pr)}=${f0(imax)}⟧ BWPD. Fill-up needs ⟦W_{if}=${f0(Wif)}⟧ STB, which at ${f0(iuse)} STB/D takes ⟦t_f=${f2(tf)}⟧ years${tf>5?' (longer than a 5-year project limit)':''}.`;
  }
  addSlider(ctl,S,'k',{label:'Permeability k',min:1,max:1000,log:1,fmt:v=>f1(v)+' md'},upd);
  addSlider(ctl,S,'h',{label:'Net thickness h',min:5,max:100,step:1,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'muw',{label:'Water viscosity μ_w',min:0.3,max:1.2,step:0.01,fmt:v=>f2(v)+' cp'},upd);
  addSlider(ctl,S,'re',{label:'Drainage radius r_e',min:330,max:1320,step:10,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'sk',{label:'Skin S',min:-3,max:20,step:0.5,fmt:v=>f1(v)},upd);
  addSlider(ctl,S,'pr',{label:'Reservoir pressure p_r',min:500,max:4000,step:50,fmt:v=>f0(v)+' psi'},upd);
  addSlider(ctl,S,'pf',{label:'Parting pressure p_frac',min:1000,max:6000,step:50,fmt:v=>f0(v)+' psi'},upd);
  addSlider(ctl,S,'Sgi',{label:'Initial gas saturation S_gi',min:0.05,max:0.35,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'Sgf',{label:'Target gas saturation S_gf',min:0,max:0.15,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'ac',{label:'Region to fill A_s',min:10,max:160,step:5,fmt:v=>f0(v)+' acres'},upd);
  addSlider(ctl,S,'iw',{label:'Planned injection rate',min:100,max:10000,log:1,fmt:v=>f0(v)+' STB/D'},upd);
  ctl.append(out,h('p',{class:'note'},'Porosity 0.20, B_w 1.02 and r_w 0.35 ft are fixed. Pressure and rate inputs are illustrative.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 9: capillary number, desaturation and mobility ---- */
const CAP={Sref:0.30,Smin:0.03,Cs:2e-5,m:1.5};
function lab9(root){
  const{ctl,plots}=shell(root,'Lab 9','Capillary number, residual oil and mobility ratio');plots.classList.add('two');
  const S={...WF0,...WFPRE.table.v,muw:1,sig:30,u:1,Sor:0.3};const out=h('div',{class:'out'});S.muweff=1;
  const pA=new Plot(plots,{title:'Capillary desaturation curve (illustrative parameters)',xmin:1e-8,xmax:1e-1,xlog:1,ymin:0,ymax:0.35,xl:'capillary number C_a',yl:'S_or'});
  const pB=new Plot(plots,{title:'Oil recovery against water injected',xmin:0,xmax:3,ymin:0,ymax:1,xl:'pore volumes injected',yl:'fraction of oil in place'});
  function upd(){
    const Ca=CaNum(S.muweff,S.u,S.sig),Sor=SorCa(Ca,CAP.Sref,CAP.Smin,CAP.Cs,CAP.m),P={...WF0,...WFPRE.table.v,muo:S.muo,muw:S.muweff,Sor},P0={...WF0,...WFPRE.table.v,muo:S.muo,Sor:CAP.Sref};
    const cs=lgs(1e-8,1e-1,80),w=welge(P),w0=welge(P0),fc=floodCurve(P),fc0=floodCurve(P0),M=Mend(P),Edm=(1-Sor-P.Swi)/(1-P.Swi);
    pA.reset().line(cs.map(c=>[c,SorCa(c,CAP.Sref,CAP.Smin,CAP.Cs,CAP.m)]),{c:'accent',w:2.6}).dots([[clamp(Ca,1e-8,1e-1),Sor]],{c:'warn',r:5.5}).draw();
    const n=pts=>[[0,0],...pts.filter(p=>p.WiD<=3).map(p=>[p.WiD,p.RF])];
    pB.reset().line(n(fc0.pts),{c:'ink2',w:1.8,dash:'5 4',noPin:1}).line(n(fc.pts),{c:'accent',w:2.6}).legend([{c:'ink2',l:'baseline waterflood',dash:'5 4'},{c:'accent',l:'this design'}]).draw();
    const np1=npdAt(P,1,fc),np0=npdAt(P0,1,fc0);
    out.innerHTML=`⟦C_a=3.528\\times10^{-6}\\times${f2(S.muweff)}\\times${f2(S.u)}/${f3(S.sig)}=${Ca.toExponential(2)}⟧, so ⟦S_{or}=${f3(Sor)}⟧ and ⟦E_{d,max}=${f3(Edm)}⟧. End-point mobility ratio ⟦M=${f2(M)}⟧. Breakthrough after ⟦${f3(w.tDbt)}⟧ pore volumes (baseline ${f3(w0.tDbt)}). Oil recovered at 1 pore volume: ${pc1(np1/(1-P.Swi))} (baseline ${pc1(np0/(1-P.Swi))}).`;
  }
  S.muweff=1;
  addSlider(ctl,S,'muweff',{label:'Aqueous viscosity μ_w (polymer raises it)',min:0.5,max:50,log:1,fmt:v=>f2(v)+' cp'},upd);
  addSlider(ctl,S,'sig',{label:'Interfacial tension σ (surfactant lowers it)',min:0.001,max:30,log:1,fmt:v=>(v<0.1?v.toFixed(4):f2(v))+' dyn/cm'},upd);
  addSlider(ctl,S,'u',{label:'Darcy velocity u',min:0.1,max:5,log:1,fmt:v=>f2(v)+' ft/D'},upd);
  addSlider(ctl,S,'muo',{label:'Oil viscosity μ_o',min:1,max:100,log:1,fmt:v=>f2(v)+' cp'},upd);
  ctl.append(out,h('p',{class:'note'},'Desaturation parameters are illustrative: S_or,ref 0.30, S_or,min 0.03, C_a* 2×10⁻⁵, m 1.5. Relative permeability is the table case.'));upd();root._u=upd;root._S=S;
}
