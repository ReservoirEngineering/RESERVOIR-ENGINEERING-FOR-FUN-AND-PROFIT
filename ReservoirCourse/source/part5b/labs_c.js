/* ============ LABS 10-14 ============ */
/* ---- Lab 10: polymer mobility control and transport ---- */
const POLY={rb:2.0,phi:0.22,Sor:0.2};
function lab10(root){
  const{ctl,plots}=shell(root,'Lab 10','Polymer flood: mobility control and front speed');plots.classList.add('two');
  const S={...WF0,...WFPRE.table.v,mup:1,c:1000,Gm:20,KL:0.01,th:0.1};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Fractional flow: water and polymer solution',xmin:0.2,xmax:0.8,ymin:0,ymax:1.05,xl:'water saturation S_w',yl:'f_w'});
  const pB=new Plot(plots,{title:'Polymer concentration at the producer',xmin:0,xmax:4,ymin:0,ymax:1.15,xl:'pore volumes injected',yl:'c / c_injected'});
  const pC=new Plot(plots,{title:'Adsorption isotherm: chord and tangent',xmin:0,xmax:3000,ymin:0,ymax:60,xl:'polymer concentration, mg/L',yl:'adsorbed Γ, μg/g'});
  function upd(){
    const P0={...WF0,...WFPRE.table.v,muw:1},P1={...P0,muw:S.mup},w0=welge(P0),w1=welge(P1),Sw=1-POLY.Sor;
    const R=polyR(S.c,S.th,POLY.rb,POLY.phi,Sw,S.Gm,S.KL),tDc=Sw*R,fc0=floodCurve(P0),fc1=floodCurve(P1);
    const T=linspace(P0.Swi,1-P0.Sor,80);
    pA.reset().line(T.map(s=>[s,fw(s,P0)]),{c:'ink2',w:1.8,dash:'5 4',noPin:1}).line(T.map(s=>[s,fw(s,P1)]),{c:'accent',w:2.6})
      .dots([[w0.Sf,w0.fwf]],{c:'ink2',r:4.5}).dots([[w1.Sf,w1.fwf]],{c:'warn',r:5.5})
      .text(0.62,0.78,'water',{c:'ink2',size:12}).text(0.40,0.9,'polymer',{c:'accent',size:12}).draw();
    pB.reset().line([[0,0],[tDc,0],[tDc,1],[4,1]],{c:'accent',w:2.6}).vline(w1.tDbt,{c:'ink2',dash:'4 3'}).text(Math.min(2.6,Math.max(w1.tDbt,tDc)+0.12),0.5,'oil breakthrough',{c:'ink2',size:11}).draw();
    {const cs=linspace(0,3000,80),G=langmuir(S.c,S.Gm,S.KL),sl=dLang(S.c,S.Gm,S.KL);pC.set({ymax:Math.ceil(S.Gm*1.1/5)*5});
     const ym=S.Gm*1.1,sc=G/S.c,xe=Math.min(3000,ym/sc),x1=sl>0?Math.min(3000,S.c+(ym-G)/sl):3000;
     pC.reset().line(cs.map(x=>[x,langmuir(x,S.Gm,S.KL)]),{c:'accent',w:2.6}).line([[0,0],[xe,sc*xe]],{c:'warn',w:1.8,dash:'5 4'})
      .line([[0,G-sl*S.c],[x1,G+sl*(x1-S.c)]],{c:'ink2',w:1.6,dash:'2 3',noPin:1}).dots([[S.c,G]],{c:'warn',r:5.5})
      .text(2950,S.Gm*0.5,'isotherm',{c:'accent',size:11,anchor:'end'}).draw();}
    const np=(P,fc)=>npdAt(P,1,fc)/(1-P.Swi);
    out.innerHTML=`Mobility ratio ⟦M=${f2(Mend(P1))}⟧ (water: ${f2(Mend(P0))}). Oil breakthrough at ⟦t_D=${f3(w1.tDbt)}⟧ (water: ${f3(w0.tDbt)}). Oil recovered at 1 pore volume: <b>${pc1(np(P1,fc1))}</b> (water: ${pc1(np(P0,fc0))}).<br>⟦R=${f2(1-S.th)}+${f2(POLY.rb/(POLY.phi*Sw))}\\times${f4(langmuir(S.c,S.Gm,S.KL)/S.c)}=${f3(R)}⟧, so the polymer front reaches the producer after ⟦S_wR=${f3(tDc)}⟧ pore volumes${tDc<w1.tDbt?', ahead of':', behind'} the oil bank.`;
  }
  addSlider(ctl,S,'mup',{label:'Polymer solution viscosity μ_w',min:1,max:40,log:1,fmt:v=>f2(v)+' cp'},upd);
  addSlider(ctl,S,'c',{label:'Polymer concentration c',min:50,max:3000,log:1,fmt:v=>f0(v)+' mg/L'},upd);
  addSlider(ctl,S,'Gm',{label:'Maximum adsorption Γ_max',min:2,max:60,step:1,fmt:v=>f0(v)+' μg/g'},upd);
  addSlider(ctl,S,'KL',{label:'Langmuir constant K_L',min:0.001,max:0.1,log:1,fmt:v=>v.toFixed(4)+' L/mg'},upd);
  addSlider(ctl,S,'th',{label:'Inaccessible pore volume θ',min:0,max:0.3,step:0.01,fmt:v=>f2(v)},upd);
  ctl.append(out,h('p',{class:'note'},'Rock and polymer parameters are illustrative. Bulk density 2.0 g/cm³, porosity 0.22, S_or 0.20. Relative permeability is the table case.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 11: slimtube minimum miscibility pressure (synthetic data) ---- */
const SLIM=(()=>{const P=[1800,2100,2400,2700,3000,3300,3600],e=[0.010,-0.012,0.008,-0.006,0.004,-0.003,0.005];
  return P.map((p,i)=>[p,(p<=3000?0.30+0.00032*(p-1000):0.94)+e[i]])})();
function slimFit(n){ /* n points on the rising line, the rest on the plateau */
  const a=SLIM.slice(0,n),b=SLIM.slice(n),lf=linfit(a.map(p=>p[0]),a.map(p=>p[1])),pl=b.reduce((s,p)=>s+p[1],0)/b.length;
  let sse=0;a.forEach(p=>sse+=Math.pow(p[1]-(lf.a+lf.b*p[0]),2));b.forEach(p=>sse+=Math.pow(p[1]-pl,2));
  return{a:lf.a,b:lf.b,pl,sse,mmp:(pl-lf.a)/lf.b,n}}
function lab11(root){
  const{ctl,plots}=shell(root,'Lab 11','Slimtube test and minimum miscibility pressure (synthetic data)');plots.classList.add('two');
  const S={n:4};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Recovery at 1.2 PV against pressure (synthetic)',xmin:1500,xmax:3900,ymin:0.4,ymax:1.05,xl:'test pressure, psia',yl:'oil recovery, fraction'});
  const pB=new Plot(plots,{title:'Misfit of the two-line model',xmin:2,xmax:6,ymin:0,ymax:0.02,xl:'points on the rising line',yl:'sum of squared errors'});
  function upd(){
    const n=Math.round(S.n),f=slimFit(n),all=[2,3,4,5,6].map(k=>[k,slimFit(k).sse]);
    pA.reset().line([[1500,f.a+f.b*1500],[Math.min(3900,f.mmp),f.pl]],{c:'accent',w:2.2}).line([[f.mmp,f.pl],[3900,f.pl]],{c:'oil',w:2.2})
      .dots(SLIM.slice(0,n),{c:'accent',r:5}).dots(SLIM.slice(n),{c:'oil',r:5}).vline(f.mmp,{c:'warn',dash:'4 3',label:'MMP '+f0(f.mmp),anchor:'end'}).draw();
    pB.reset().line(all,{c:'ink2',w:1.6,noPin:1}).dots(all,{c:'ink2',r:3.5}).dots([[n,f.sse]],{c:'warn',r:6}).draw();
    const best=all.reduce((a,b)=>b[1]<a[1]?b:a);
    out.innerHTML=`With ⟦${n}⟧ points on the rising line, the line is ⟦RF=${f3(f.a)}+${f.b.toExponential(2)}\\,p⟧ and the plateau is ⟦${f3(f.pl)}⟧. The lines cross at ⟦p=${f0(f.mmp)}⟧ psia. Misfit ⟦${f.sse.toExponential(2)}⟧. The smallest misfit is with <b>${best[0]}</b> points.`;
  }
  addSlider(ctl,S,'n',{label:'Points on the rising line',min:2,max:6,step:1,fmt:v=>f0(v)+' of 7'},upd);
  ctl.append(out,h('p',{class:'note'},'These seven recoveries are synthetic, made for this lab with a fixed pattern of small scatter. They are not from a real slimtube.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 12: thermal conduction length and viscosity (illustrative) ---- */
function lab12(root){
  const{ctl,plots}=shell(root,'Lab 12','Heat and viscosity: conduction length and Andrade law');plots.classList.add('two');
  const S={mu:2000,B:5500,T:400,al:0.8,t:1};const out=h('div',{class:'out'});const Tr=100;
  const pA=new Plot(plots,{title:'Oil viscosity against temperature (illustrative)',xmin:100,xmax:600,ymin:1,ymax:1e4,ylog:1,xl:'temperature, °F',yl:'viscosity, cp'});
  const pB=new Plot(plots,{title:'Conduction length against time',xmin:0,xmax:10,ymin:0,ymax:40,xl:'time, years',yl:'δ_T, ft'});
  function upd(){
    const Ts=linspace(100,600,60),muT=andrade(S.T,Tr,S.mu,S.B),ts=linspace(0,10,60);
    const mv=Ts.map(T=>andrade(T,Tr,S.mu,S.B));pA.set({ymin:Math.pow(10,Math.floor(Math.log10(Math.min(...mv)))),ymax:Math.pow(10,Math.ceil(Math.log10(Math.max(...mv))))});
    pA.reset().line(Ts.map((T,i)=>[T,mv[i]]),{c:'accent',w:2.6}).dots([[S.T,muT]],{c:'warn',r:5.5}).draw();
    pB.set({ymax:Math.ceil(marx(S.al,3652.5)/10)*10});
    pB.reset().line(ts.map(t=>[t,marx(S.al,t*365.25)]),{c:'accent',w:2.6}).dots([[S.t,marx(S.al,S.t*365.25)]],{c:'warn',r:5.5}).draw();
    const d=marx(S.al,S.t*365.25),Mr=Math.max(1,S.mu)/Math.max(1e-9,muT);
    const xx=S.B*(1/(S.T+459.67)-1/(Tr+459.67));
    out.innerHTML=`⟦x=${f0(S.B)}\\left(\\dfrac1{${f1(S.T+459.67)}}-\\dfrac1{${f1(Tr+459.67)}}\\right)=${f2(xx)}⟧, so ⟦\\mu=${f2(S.mu)}\\,e^{x}=${muT<100?f1(muT):f0(muT)}⟧ cp, a drop by a factor of <b>${f1(S.mu/muT)}</b>. After ⟦${f2(S.t)}⟧ years the conduction length is ⟦\\delta_T=\\sqrt{4\\times${f2(S.al)}\\times${f0(S.t*365.25)}}=${f1(d)}⟧ ft.`;
  }
  addSlider(ctl,S,'mu',{label:'Viscosity at 100 °F',min:20,max:20000,log:1,fmt:v=>f0(v)+' cp'},upd);
  addSlider(ctl,S,'B',{label:'Andrade constant B',min:3000,max:9000,step:100,fmt:v=>f0(v)+' °R'},upd);
  addSlider(ctl,S,'T',{label:'Heated-zone temperature',min:100,max:600,step:5,fmt:v=>f0(v)+' °F'},upd);
  addSlider(ctl,S,'al',{label:'Thermal diffusivity α',min:0.2,max:1.5,step:0.05,fmt:v=>f2(v)+' ft²/D'},upd);
  addSlider(ctl,S,'t',{label:'Time',min:0.1,max:10,step:0.1,fmt:v=>f1(v)+' years'},upd);
  ctl.append(out,h('p',{class:'note'},'All inputs are illustrative. The constants B and α depend on the oil and the rock and have to be measured.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 13: EOR economics (illustrative) ---- */
const EORS={ooip:20,shape:[0.05,0.15,0.20,0.20,0.15,0.10,0.08,0.07],fail:0};
function eorCF(S,price,succ){
  const inc=EORS.ooip*S.dr/100*(succ?1:EORS.fail),cf=[-S.cx];
  EORS.shape.forEach(f=>cf.push(f*inc*(price-S.cb)));return cf}
function eorEMV(S,price){const ns=npv(eorCF(S,price,true),S.r/100),nf=npv(eorCF(S,price,false),S.r/100);return{ns,nf,emv:S.p*ns+(1-S.p)*nf}}
function lab13(root){
  const{ctl,plots}=shell(root,'Lab 13','Screening economics: NPV, expected value and cost per barrel (illustrative)');plots.classList.add('two');
  const S={dr:4,cx:6,cb:15,pr:70,r:10,p:0.6};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Cumulative discounted cash flow',xmin:0,xmax:8,ymin:-30,ymax:60,xl:'year',yl:'$ million'});
  const pB=new Plot(plots,{title:'Expected value against oil price',xmin:30,xmax:120,ymin:-30,ymax:60,xl:'oil price, $/bbl',yl:'EMV, $ million'});
  function cum(cf){let s=0;return cf.map((c,t)=>{s+=c/Math.pow(1+S.r/100,t);return[t,s]})}
  function upd(){
    const e=eorEMV(S,S.pr),cs=cum(eorCF(S,S.pr,true)),cfl=cum(eorCF(S,S.pr,false)),pr=linspace(30,120,50);
    const g=p=>eorEMV(S,p).emv;let lo=0,hi=400;for(let i=0;i<60;i++){const m=(lo+hi)/2;if(g(m)>0)hi=m;else lo=m}
    const be=(lo+hi)/2,inc=EORS.ooip*S.dr/100,cpb=S.cx/inc+S.cb;
    const ymax=Math.max(60,Math.ceil(Math.max(cs[8][1],g(120))/10)*10),ymin=Math.min(-30,Math.floor(Math.min(...cfl.map(p=>p[1]),g(30))/10)*10);
    pA.set({ymax,ymin});pB.set({ymax,ymin});
    pA.reset().line(cs,{c:'ok',w:2.6}).line(cfl,{c:'warn',w:2.2}).line(cs.map((p,i)=>[p[0],S.p*p[1]+(1-S.p)*cfl[i][1]]),{c:'accent',w:2.6,dash:'5 4'}).hline(0,{c:'ink2',dash:'3 3',w:1})
      .text(7.8,cs[8][1]+(ymax-ymin)*0.06,'success',{anchor:'end',c:'ok',size:12}).text(7.8,cfl[8][1]-(ymax-ymin)*0.07,'failure',{anchor:'end',c:'warn',size:12}).draw();
    pB.reset().line(pr.map(p=>[p,g(p)]),{c:'accent',w:2.6}).hline(0,{c:'ink2',dash:'3 3',w:1}).dots([[S.pr,e.emv]],{c:'warn',r:5.5}).vline(be,{c:'ink2',dash:'4 3'}).text(be>85?be-2:be+2,ymax-(ymax-ymin)*0.08,'break-even $'+f0(be),{anchor:be>85?'end':'start',c:'ink2',size:11}).draw();
    out.innerHTML=`Incremental oil if it works: ⟦${f2(inc)}⟧ million STB. Cost per incremental barrel: ⟦${f2(S.cx)}/${f2(inc)}+${f2(S.cb)}=${f2(cpb)}⟧ $/bbl. ⟦NPV_{success}=${f1(e.ns)}⟧ and ⟦NPV_{failure}=${f1(e.nf)}⟧ million dollars, so ⟦EMV=${f2(S.p)}\\times${f1(e.ns)}+${f2(1-S.p)}\\times(${f1(e.nf)})=${f1(e.emv)}⟧ million dollars. EMV is zero at an oil price of about <b>$${f0(be)}</b> per barrel.`;
  }
  addSlider(ctl,S,'dr',{label:'Incremental recovery (% of oil in place)',min:1,max:10,step:0.5,fmt:v=>f1(v)+' %'},upd);
  addSlider(ctl,S,'cx',{label:'Up-front capital',min:1,max:20,step:0.5,fmt:v=>f1(v)+' $MM'},upd);
  addSlider(ctl,S,'cb',{label:'Operating and chemical cost',min:5,max:40,step:0.5,fmt:v=>f1(v)+' $/bbl'},upd);
  addSlider(ctl,S,'pr',{label:'Oil price',min:30,max:120,step:1,fmt:v=>f0(v)+' $/bbl'},upd);
  addSlider(ctl,S,'r',{label:'Discount rate',min:0,max:25,step:0.5,fmt:v=>f1(v)+' %'},upd);
  addSlider(ctl,S,'p',{label:'Probability of technical success',min:0.1,max:1,step:0.05,fmt:v=>f2(v)},upd);
  ctl.append(out,h('p',{class:'note'},'Oil in place 20 million STB. The incremental barrels arrive over eight years in a fixed pattern (5, 15, 20, 20, 15, 10, 8 and 7 percent). A failed project makes no incremental oil, so its cash flow is the capital alone. All values are illustrative.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 14: one-dimensional simulator against the analytic solution ---- */
function lab14(root){
  const{ctl,plots}=shell(root,'Lab 14','A one-dimensional simulator against the Buckley–Leverett solution');plots.classList.add('two');
  const S={N:50,tD:0.3,cfl:0.5,dt:0.05,imp:0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Saturation profile at the chosen time',xmin:0,xmax:1,ymin:0.1,ymax:0.85,lgb:1,xl:'distance fraction x/L',yl:'water saturation'});
  const pB=new Plot(plots,{title:'Oil produced against water injected',xmin:0,xmax:1.5,ymin:0,ymax:0.7,xl:'pore volumes injected',yl:'oil produced, pore volumes'});
  function upd(){
    const P={...WF0,...WFPRE.table.v},fc=floodCurve(P),w=fc.w,an=profile(P,S.tD),N=Math.round(S.N);
    const ex=sim1d(P,N,S.tD,{cfl:S.cfl}),im=sim1d(P,N,S.tD,{implicit:true,dt:S.dt});
    const stair=r=>{const o=[];r.S.forEach((s,i)=>{o.push([i/N,s],[(i+1)/N,s])});return o};
    pA.reset().line(an.pts,{c:'ink2',w:2,dash:'5 4',noPin:1}).line(stair(ex),{c:'accent',w:2.4}).line(stair(im),{c:'oil',w:2.4})
      .legend([{c:'ink2',l:'analytic',dash:'5 4'},{c:'accent',l:'explicit'},{c:'oil',l:'implicit'}]).draw();
    const tt=[0,0.25,0.5,0.75,1,1.25,1.5],ee=tt.map(t=>[t,sim1d(P,N,t,{cfl:S.cfl}).Nout]),ii=tt.map(t=>[t,sim1d(P,N,t,{implicit:true,dt:S.dt}).Nout]);
    const ana=linspace(0,1.5,60).map(t=>[t,npdAt(P,t,fc)]);
    pB.reset().line(ana,{c:'ink2',w:2,dash:'5 4',noPin:1}).line(ee,{c:'accent',w:2.4}).line(ii,{c:'oil',w:2.4}).vline(S.tD,{c:'warn',dash:'2 3',w:1.2}).draw();
    const A=npdAt(P,S.tD,fc),wid=r=>{const lo=P.Swi+0.02,hi=w.Sf-0.02;return r.S.filter(s=>s>lo&&s<hi).length/N};
    out.innerHTML=`At ⟦t_D=${f2(S.tD)}⟧ the analytic oil produced is ⟦${f3(A)}⟧ pore volumes. Explicit (${f0(ex.steps)} steps): ⟦${f3(ex.Nout)}⟧. Implicit (${f0(im.steps)} steps): ⟦${f3(im.Nout)}⟧. The front is smeared over ${pc0(wid(ex))} of the length in the explicit run and ${pc0(wid(im))} in the implicit run, while the analytic front has no width.`;
  }
  addSlider(ctl,S,'N',{label:'Grid cells',min:10,max:300,step:5,fmt:v=>f0(v)+' cells'},upd);
  addSlider(ctl,S,'tD',{label:'Time (pore volumes injected)',min:0.1,max:1.3,step:0.05,fmt:v=>f2(v)+' PV'},upd);
  addSlider(ctl,S,'cfl',{label:'Explicit step, fraction of the stability limit',min:0.1,max:1.4,step:0.05,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'dt',{label:'Implicit time step',min:0.01,max:0.3,step:0.01,fmt:v=>f2(v)+' PV'},upd);
  ctl.append(out,h('p',{class:'note'},'Both schemes use upstream weighting of the flux. Relative permeability and viscosity are the table case. The analytic curve is the Buckley–Leverett solution.'));upd();root._u=upd;root._S=S;
}
