/* ============ LABS 5-8: single well, spacing, facilities, cost of capital and production sharing ============ */
/* ---- Lab 5: single well ---- */
const L5D={...WELL0};
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Single-well economics: decline, cash flow, NPV and IRR');plots.classList.add('two');
  const S={...L5D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil rate against time',xmin:0,xmax:25,ymin:1,ymax:1000,ylog:1,xl:'time, years',yl:'oil rate, STB/D'});
  const pB=new Plot(plots,{title:'Cumulative cash flow',xmin:0,xmax:25,ymin:-12,ymax:12,xl:'time, years',yl:'cumulative cash flow, $ million'});
  const pC=new Plot(plots,{title:'NPV profile',xmin:0,xmax:60,ymin:-2,ymax:10,xl:'discount rate, %',yl:'NPV, $ million'});
  function upd(){
    const w=wellEcon(S),T=Math.max(3,Math.ceil(w.last/12*1.05)),dec=Math.pow(10,Math.ceil(Math.log10(S.qi*1.2)));
    const mths=linspace(0,w.last,Math.min(160,w.last+1)).map(Math.round);
    pA.set({xmax:T,ymin:Math.pow(10,Math.floor(Math.log10(Math.max(0.5,w.q[Math.max(1,w.last)]*0.6)))),ymax:dec});
    pA.reset().line(mths.map(m=>[m/12,w.q[m]]),{c:'accent',w:2.6}).vline(w.sw/12,{c:'warn',dash:'4 3'}).text(w.sw/12+(w.sw/12<T*0.45?1:-1)*T*0.015,S.qi*0.4,'switch to exponential',{c:'warn',size:11,anchor:w.sw/12<T*0.45?'start':'end'}).draw();
    const cc=mths.map(m=>[m/12,w.cum[m]/1e6]),dc=(()=>{let c=0;return w.cf.map((x,k)=>(c+=x*dfm(S.disc,k,'C')))})(),dd=mths.map(m=>[m/12,dc[m]/1e6]),av=cc.concat(dd).map(p=>p[1]);
    pB.set({xmax:T,ymin:Math.floor(Math.min(...av)-1),ymax:Math.ceil(Math.max(...av)+1)});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).line(cc,{c:'accent',w:2.6}).line(dd,{c:'ink2',w:1.8,dash:'5 4',noPin:1});
    if(w.payout!==null)pB.vline(w.payout/12,{c:'warn',dash:'4 3'});pB.draw();
    const R=linspace(0,0.6,40),pr=R.map(r=>[100*r,w.npv(r)/1e6]);pC.set({ymin:Math.floor(Math.min(0,...pr.map(p=>p[1]))-1),ymax:Math.ceil(Math.max(...pr.map(p=>p[1]))+1)});
    pC.reset().hline(0,{c:'ink2',dash:'4 3'}).line(pr,{c:'accent',w:2.6}).vline(100*S.disc,{c:'warn',dash:'4 3'});if(w.irr.length)pC.dots([[100*w.irr[0],0]],{c:'warn',r:5}).text(100*w.irr[0]+(w.irr[0]<0.15?1:-1),pC.o.ymax*0.12,'IRR '+pc1(w.irr[0]),{c:'warn',size:11,anchor:w.irr[0]<0.15?'start':'end'});pC.draw();
    out.innerHTML=`Investment ${usd(w.inv)}. Production switches from hyperbolic to exponential decline at month ${w.sw} (${f1(w.sw/12)} years) at ${f2(w.qsw)} STB/D, and the last producing month is ${w.last}${w.limit?' (the first loss-making month is '+w.limit+')':''}. Cumulative oil ${f0(w.cumOil)} STB and gas ${f0(w.cumGas)} Mscf. Undiscounted net cash flow ${usd(w.net)}, NTIR ${f2(w.ntir)}. <b>NPV${f0(100*S.disc)} = ${usd(w.npv(S.disc))}</b>, IRR <b>${w.irr.length?pc1(w.irr[0]):'none'}</b>, payout ${w.payout===null?'never':f1(w.payout)+' months'}, discounted payout ${w.dpay===null?'never':f1(w.dpay)+' months'}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.oilP=sl('oilP',{label:'Oil price',min:20,max:120,step:1,fmt:v=>'$'+f0(v)+'/bbl'});
  hs.gasP=sl('gasP',{label:'Gas price',min:1,max:8,step:0.1,fmt:v=>'$'+f1(v)+'/MMBtu'});
  hs.qi=sl('qi',{label:'Initial rate q_i',min:100,max:2500,step:10,fmt:v=>f0(v)+' STB/D'});
  hs.Di=sl('Di',{label:'Initial decline D_i',min:0.3,max:4,step:0.05,fmt:v=>f2(v)+' per yr'});
  hs.b=sl('b',{label:'Decline exponent b',min:0.2,max:1.4,step:0.01,fmt:v=>f2(v)});
  hs.aMin=sl('aMin',{label:'Minimum effective decline',min:0.02,max:0.2,step:0.005,fmt:v=>f1(100*v)+' %/yr'});
  hs.drill=sl('drill',{label:'Drilling and completion cost',min:3e6,max:15e6,step:1e5,fmt:v=>'$'+f0(v)});
  hs.opexMo=sl('opexMo',{label:'Fixed operating cost',min:2000,max:30000,step:100,fmt:v=>'$'+f0(v)+'/month'});
  hs.disc=sl('disc',{label:'Discount rate',min:0,max:0.4,step:0.005,fmt:v=>f1(100*v)+' %'});
  addPresets(ctl,[{name:'Base case',v:{...L5D}},{name:'Oil at $35',v:{oilP:35}},{name:'Drilling cost $12 million',v:{drill:12e6}},{name:'Minimum decline 4%',v:{aMin:0.04}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 6: well spacing ---- */
const L6D={...SP0};
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Well spacing and the discount rate (per-well rates from a simulation)');plots.classList.add('two');
  const S={...L6D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'NPV per 640-acre section against spacing',xmin:30,xmax:800,xlog:1,xticks:[40,80,160,320,640],ymin:-1,ymax:1,xl:'well spacing, acres per well',yl:'NPV, $ million'});
  const pB=new Plot(plots,{title:'Present value ratio (NPV per dollar invested)',xmin:30,xmax:800,xlog:1,xticks:[40,80,160,320,640],ymin:-1,ymax:1,xl:'well spacing, acres per well',yl:'PVR'});
  function upd(){
    const rs=SPAC.map((a,j)=>spacingEcon(S,j,RATESV)),pts=rs.map((r,j)=>[SPAC[j],r.npv/1e6]),best=pts.reduce((b,p,j)=>p[1]>pts[b][1]?j:b,0);
    const fam=[0,0.05,0.10,0.15,0.20,0.25].map(d=>[d,SPAC.map((a,j)=>[a,spacingEcon({...S,disc:d},j,RATESV).npv/1e6])]),all=[].concat(...fam.map(f=>f[1].map(p=>p[1])));
    pA.set({ymin:Math.floor(Math.min(...all)/2)*2,ymax:Math.ceil(Math.max(...all)/2)*2});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'});fam.forEach(([d,l])=>{if(Math.abs(d-S.disc)>0.0001)pA.line(l,{c:'ink2',w:1,op:0.45,noPin:1})});
    pA.line(pts,{c:'accent',w:2.8}).dots(pts,{c:'accent',r:4}).dots([pts[best]],{c:'warn',r:7}).text(pts[best][0]*1.08,pts[best][1],'best: '+SPAC[best]+' acres',{c:'warn',size:11}).draw();
    const pv=rs.map((r,j)=>[SPAC[j],r.pvr]);pB.set({ymin:Math.min(-0.2,Math.floor(Math.min(...pv.map(p=>p[1]))*5)/5),ymax:Math.max(0.5,Math.ceil(Math.max(...pv.map(p=>p[1]))*5)/5)});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).line(pv,{c:'accent',w:2.6}).dots(pv,{c:'accent',r:4}).draw();
    out.innerHTML='<table class="cmp"><tr><td>Spacing</td><td>Wells</td><td>Gas, Bcf</td><td>NPV</td><td>PVR</td><td>IRR</td><td>Life, yr</td></tr>'+rs.map((r,j)=>`<tr${j===best?' style="font-weight:700"':''}><td>${SPAC[j]} acres</td><td>${r.w}</td><td>${f1(r.gas/1e6)}</td><td>${usd(r.npv)}</td><td>${f2(r.pvr)}</td><td>${r.irr.length?pc1(r.irr[0]):'none'}</td><td>${f1(r.life/12)}</td></tr>`).join('')+`</table>At ${pc0(S.disc)} the highest NPV per section is at <b>${SPAC[best]} acres</b>. All wells are drilled and paid for at time zero, with identical completions.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.disc=sl('disc',{label:'Discount rate',min:0,max:0.3,step:0.005,fmt:v=>f1(100*v)+' %'});
  hs.cost=sl('cost',{label:'Cost per well',min:5e5,max:2.5e6,step:25000,fmt:v=>'$'+f0(v)});
  hs.price=sl('price',{label:'Gas price',min:1,max:6,step:0.05,fmt:v=>'$'+f2(v)+'/Mscf'});
  hs.opexF=sl('opexF',{label:'Fixed operating cost per well',min:500,max:8000,step:100,fmt:v=>'$'+f0(v)+'/month'});
  addPresets(ctl,[{name:'Base case',v:{...L6D}},{name:'High rate, 20%',v:{disc:0.2}},{name:'Low rate, 0%',v:{disc:0}},{name:'Cheap wells, $750,000',v:{cost:75e4}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 7: facilities optimisation, 12th Man Field ---- */
const L7D={price:3.5,disc:0.10,dG:0,Q:25000};
const L7CACHE={};
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Facilities size for a gas field (12th Man, illustrative inputs)');plots.classList.add('two');
  const S={...L7D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'NPV against design rate',xmin:0,xmax:50000,ymin:0,ymax:100,xl:'maximum design rate, Mscf/D',yl:'NPV, $ million'});
  const pB=new Plot(plots,{title:'Each measure as a fraction of its own best value',xmin:0,xmax:50000,ymin:0,ymax:4,xl:'maximum design rate, Mscf/D',yl:'fraction of best'});
  const pC=new Plot(plots,{title:'Gas rate against time for the chosen design',xmin:0,xmax:30,ymin:0,ymax:60000,xl:'time, years',yl:'rate, Mscf/D'});
  function upd(){
    const P={...FAC0,price:S.price,disc:S.disc,dG:S.dG},St=facSetup(P),Qs=linspace(5000,St.qmax,16).map(q=>Math.round(q/250)*250),runs=Qs.map(q=>facRun(P,q,St)),r0=facRun(P,S.Q,St);
    const bi=runs.reduce((b,r,j)=>r.npv>runs[b].npv?j:b,0),bp=runs.reduce((b,r,j)=>r.pvr>runs[b].pvr?j:b,0);
    pA.set({xmax:Math.ceil(St.qmax/5000)*5000,ymin:Math.min(0,Math.floor(Math.min(...runs.map(r=>r.npv))/1e7)*10),ymax:Math.max(10,Math.ceil(Math.max(...runs.map(r=>r.npv))/1e7)*10)});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'}).line(runs.map(r=>[r.Q,r.npv/1e6]),{c:'accent',w:2.8}).dots([[runs[bi].Q,runs[bi].npv/1e6]],{c:'warn',r:7}).vline(S.Q,{c:'ink2',dash:'3 3'}).text(runs[bi].Q*1.04,runs[bi].npv/1e6*0.9,'best NPV',{c:'warn',size:11}).draw();
    const mx=(f)=>Math.max(...runs.map(f)),nN=mx(r=>r.npv),nP=mx(r=>r.pvr),nI=mx(r=>r.irr[0]||0);
    pB.set({xmax:pA.o.xmax,ymin:0,ymax:1.05});
    pB.reset().line(runs.map(r=>[r.Q,Math.max(0,r.npv)/nN]),{c:'accent',w:2.8}).line(runs.map(r=>[r.Q,Math.max(0,r.pvr)/nP]),{c:'warn',w:2,noPin:1}).line(runs.map(r=>[r.Q,(r.irr[0]||0)/nI]),{c:'ink2',w:1.8,dash:'5 4',noPin:1}).vline(S.Q,{c:'ink2',dash:'3 3'})
      .text(pA.o.xmax*0.98,0.22,'NPV (solid, accent)',{c:'accent',size:11,anchor:'end'}).text(pA.o.xmax*0.98,0.12,'PVR (solid, orange)',{c:'warn',size:11,anchor:'end'}).text(pA.o.xmax*0.98,0.02,'IRR (dashed)',{c:'ink2',size:11,anchor:'end'}).draw();
    const years=r0.rate.map((q,k)=>[(k+1+r0.delay)/12,q]);
    pC.set({xmax:30,ymax:Math.ceil(St.qmax/10000)*10000});
    pC.reset().line([[0,0],[r0.delay/12,0]].concat(years.length?[[r0.delay/12,years[0][1]]]:[]).concat(years),{c:'accent',w:2.6}).hline(S.Q,{c:'warn',dash:'4 3',label:'design rate',anchor:'end'}).draw();
    out.innerHTML=`Gas in place ${f1(St.G/1e6)} Bscf (initial z ${f3(St.zi)}, B<sub>g</sub> ${f5v(St.Bgi)} ft³/scf). Unconstrained initial rate ${f0(St.qmax)} Mscf/D. For the design rate of <b>${f0(S.Q)} Mscf/D</b>: facilities cost ${usdM(r0.cap)}, construction delay ${f1(r0.delay/12)} years, ${f1(r0.life/12)} years of production, ${f1(r0.Gp/1e6)} Bscf produced, NPV${f0(100*S.disc)} <b>${usdM(r0.npv)}</b>, IRR ${r0.irr.length?pc1(r0.irr[0]):'none'}, PVR ${f2(r0.pvr)}. Across the sweep the highest NPV is at about <b>${f0(runs[bi].Q)}</b> Mscf/D (${usdM(runs[bi].npv)}), and the highest PVR is at ${f0(runs[bp].Q)} Mscf/D.`;
  }
  const f5v=v=>Number(v).toFixed(5);
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.Q=sl('Q',{label:'Design rate for the right-hand plot',min:5000,max:50000,step:250,fmt:v=>f0(v)+' Mscf/D'});
  hs.price=sl('price',{label:'Gas price',min:2,max:5,step:0.05,fmt:v=>'$'+f2(v)+'/MMBtu'});
  hs.disc=sl('disc',{label:'Discount rate',min:0.05,max:0.3,step:0.005,fmt:v=>f1(100*v)+' %'});
  hs.dG=sl('dG',{label:'Change in gas in place',min:-0.25,max:0.25,step:0.01,fmt:v=>(v>=0?'+':'−')+f0(100*Math.abs(v))+' %'});
  addPresets(ctl,[{name:'Base case',v:{...L7D}},{name:'Gas at $2',v:{price:2}},{name:'Gas at $5',v:{price:5}},{name:'Discount rate 25%',v:{disc:0.25}},{name:'25% less gas',v:{dG:-0.25}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 8: cost of capital and a production-sharing year ---- */
const L8D={...WACC0,gross:100,roy:0.10,cap:0.60,costs:80,carry:0,cSplit:0.40,bl:1.5,de:0.5};
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Cost of capital (illustrative inputs) and one year of a production-sharing contract');plots.classList.add('two');
  const S={...L8D};const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Weighted average cost of capital against debt share',xmin:0,xmax:0.8,ymin:0.05,ymax:0.15,xl:'debt share D/V',yl:'WACC, %'});
  const pB=new Plot(plots,{title:'Who gets the revenue, against recoverable costs',xmin:0,xmax:120,ymin:0,ymax:100,xl:'recoverable costs in the year, $ million',yl:'$ million'});
  function upd(){
    const w=waccCalc(S),D=linspace(0,0.8,41),curve=D.map(d=>[d,100*waccCalc({...S,dv:d}).w]),ys=curve.map(p=>p[1]);
    pA.set({ymin:Math.floor(Math.min(...ys)-0.5),ymax:Math.ceil(Math.max(...ys)+0.5)});
    pA.reset().line(curve,{c:'accent',w:2.6}).dots([[S.dv,100*w.w]],{c:'warn',r:6}).draw();
    const C=linspace(0,120,41),pc=C.map(c=>pscCalc({...S,costs:c,carry:0}));
    pB.reset().line(C.map((c,k)=>[c,pc[k].contr]),{c:'accent',w:2.6}).line(C.map((c,k)=>[c,pc[k].gov]),{c:'warn',w:2.2}).line(C.map((c,k)=>[c,Math.min(c,pc[k].limit)]),{c:'ink2',w:1.4,dash:'5 4',noPin:1}).vline(S.costs,{c:'ink2',dash:'3 3'})
      .text(118,pc[40].contr+3,'contractor',{c:'accent',size:11,anchor:'end'}).text(118,pc[40].gov-6,'government',{c:'warn',size:11,anchor:'end'}).text(118,Math.min(120,pc[40].limit)-7,'cost oil',{c:'ink2',size:10.5,anchor:'end'}).draw();
    const p=pscCalc(S),bu=S.bu,rawRe=S.rf+w.bl*S.mrp+S.lam*S.crp;
    out.innerHTML=`Unlevered beta ⟦${f3(bu)}⟧ relevered at D/E = ${f3(w.de)} gives ⟦\\beta_L=${f3(w.bl)}⟧. Cost of equity ⟦r_e=${pc2(S.rf)}+${f3(w.bl)}\\times${pc2(S.mrp)}\\,${S.lam*S.crp?'+ '+f2(S.lam)+' × '+pc2(S.crp):''}=${pc2(w.re)}⟧. After-tax debt cost ⟦${pc2(S.rd)}(1-${f2(S.phi*S.Tc)})=${pc2(w.rdAT)}⟧. <b>WACC = ${pc2(w.w)}</b>.`;
    out2.innerHTML=`<b>Production-sharing year ($ million).</b> Revenue after royalty ${f1(p.afterRoy)}; cost-oil limit ${f1(p.limit)}; cost oil recovered ${f1(p.costOil)}; unrecovered costs carried forward ${f1(p.carryOut)}; profit oil ${f1(p.profit)} (contractor ${f1(p.cProfit)}, government ${f1(p.gProfit)}). Contractor entitlement <b>${f1(p.contr)}</b>, government take <b>${f1(p.gov)}</b> (${pc1(p.govShare)} of gross revenue). Contractor net cash flow after spending ${f1(S.costs)}: ${f1(p.net)}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  ctl.append(h('p',{class:'note',style:'margin:2px 0'},h('b',{},'Cost of capital')));
  hs.dv=sl('dv',{label:'Debt share D/V',min:0,max:0.8,step:0.01,fmt:v=>f0(100*v)+' %'});
  hs.bu=sl('bu',{label:'Unlevered (asset) beta',min:0.3,max:1.5,step:0.01,fmt:v=>f2(v)});
  hs.rf=sl('rf',{label:'Risk-free rate',min:0.01,max:0.08,step:0.0025,fmt:v=>f2(100*v)+' %'});
  hs.mrp=sl('mrp',{label:'Market risk premium',min:0.03,max:0.09,step:0.0025,fmt:v=>f2(100*v)+' %'});
  hs.Tc=sl('Tc',{label:'Tax rate',min:0,max:0.5,step:0.01,fmt:v=>f0(100*v)+' %'});
  hs.phi=sl('phi',{label:'Share of the interest tax shield used',min:0,max:1,step:0.05,fmt:v=>f2(v)});
  hs.rd=sl('rd',{label:'Pre-tax cost of debt',min:0.03,max:0.12,step:0.0025,fmt:v=>f2(100*v)+' %'});
  hs.crp=sl('crp',{label:'Country risk premium',min:0,max:0.08,step:0.0025,fmt:v=>f2(100*v)+' %'});
  hs.lam=sl('lam',{label:'Share of country risk carried (λ)',min:0,max:1,step:0.05,fmt:v=>f2(v)});
  addPresets(ctl,[{name:'Onshore E&P',v:{dv:0.4,bu:1.5/1.375,Tc:0.25,phi:1,rd:0.075,crp:0,lam:0}},{name:'Deepwater PSC',v:{dv:0.2,bu:1,Tc:0.3,phi:0.5,rd:0.09,crp:0.03,lam:0.7}},{name:'Midstream pipeline',v:{dv:0.6,bu:0.5,Tc:0.25,phi:1,rd:0.06,crp:0,lam:0}},{name:'Integrated major',v:{dv:0.25,bu:0.8,Tc:0.21,phi:1,rd:0.052,crp:0,lam:0}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(h('p',{class:'note',style:'margin:10px 0 2px'},h('b',{},'Production-sharing year')));
  hs.gross=sl('gross',{label:'Gross revenue',min:20,max:300,step:1,fmt:v=>'$'+f0(v)+' million'});
  hs.roy=sl('roy',{label:'Royalty',min:0,max:0.3,step:0.005,fmt:v=>f1(100*v)+' %'});
  hs.cap=sl('cap',{label:'Cost-oil limit (share of revenue after royalty)',min:0.2,max:1,step:0.01,fmt:v=>f0(100*v)+' %'});
  hs.costs=sl('costs',{label:'Recoverable costs this year',min:0,max:150,step:1,fmt:v=>'$'+f0(v)+' million'});
  hs.cSplit=sl('cSplit',{label:'Contractor share of profit oil',min:0.1,max:0.9,step:0.01,fmt:v=>f0(100*v)+' %'});
  ctl.append(out,out2);upd();root._u=upd;root._S=S;
}
