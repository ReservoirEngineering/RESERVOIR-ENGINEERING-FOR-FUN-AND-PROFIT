/* ============ LABS ============ */
const ols=(xs,ys)=>{const n=xs.length;let sx=0,sy=0,sxx=0,sxy=0;for(let i=0;i<n;i++){sx+=xs[i];sy+=ys[i];sxx+=xs[i]*xs[i];sxy+=xs[i]*ys[i]}const m=(n*sxy-sx*sy)/(n*sxx-sx*sx);return{m,c:(sy-m*sx)/n}};
const fR=T=>T+459.67;
const ranges=(arr,pos)=>{let lo=Infinity,hi=-Infinity;arr.forEach(v=>{if(isFinite(v)&&(!pos||v>0)){lo=Math.min(lo,v);hi=Math.max(hi,v)}});return[lo,hi]};
const dec10=(lo,hi)=>[Math.pow(10,Math.floor(Math.log10(lo))),Math.pow(10,Math.ceil(Math.log10(hi)))];

/* ---------- Lab 1: time scales ---------- */
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','How long until the rock notices its neighbor?');
  const S={k:1e-4,L:100,phi:0.06,mu:0.02,ct:2e-4},C={},out=h('div',{class:'out'});
  const P=new Plot(plots,{title:'Radius of investigation versus time',xmin:1,xmax:1e6,ymin:1,ymax:1e4,xlog:1,ylog:1,xl:'time since start of production (hours)',yl:'distance (ft)',
    xf:v=>({1:'1 h',10:'10 h',100:'100 h',1000:'1,000 h',1e4:'10k h',1e5:'100k h',1e6:'1M h'}[v]||fmtTick(v))});
  plots.append(out);
  const draw=()=>{
    const r=(k,t)=>Math.sqrt(k*t/(948*S.phi*S.mu*S.ct)),ts=logspace(1,1e6,120),f=948*S.phi*S.mu*S.ct;
    P.reset().line(ts.map(t=>[t,r(10,t)]),{c:'ink2',w:1.6,dash:'2 3'}).line(ts.map(t=>[t,r(S.k,t)]),{c:'accent',w:2.8})
     .hline(S.L,{c:'warn',label:'midplane between fractures'}).hline(1000,{c:'gas',label:'1,000 ft boundary',anchor:'end'});
    [[24,'1 day'],[730,'1 month'],[8766,'1 year'],[87660,'10 yr']].forEach(([t,l])=>P.vline(t,{c:'ink2',op:.5,dash:'2 4',label:l,bottom:1}));
    P.legend([{c:'accent',l:'this rock'},{c:'ink2',l:'same, 10 mD',dash:'2 3'}]).draw();
    const tL=f*S.L*S.L/S.k,tB=f*1e6/S.k,tC=f*S.L*S.L/10;
    out.innerHTML=`Interference at ${S.L} ft: <b>${fmtDur(tL)}</b><br>Reaching a 1,000 ft boundary: <b>${fmtDur(tB)}</b><br>Same spacing in a 10 mD rock: <b>${fmtDur(tC)}</b><br>Slowdown versus 10 mD: <b>${sci(10/S.k,2)}×</b>`+(tL>8766*3?`<br><span class="w">Linear flow can last most of the economic life.</span>`:'');
  };
  C.k=addSlider(ctl,S,'k',{label:'Permeability',min:1e-5,max:1e2,log:1,fmt:fmtPerm},draw);
  C.L=addSlider(ctl,S,'L',{label:'Distance to neighbor (half spacing)',min:10,max:500,step:5,fmt:v=>v+' ft'},draw);
  C.phi=addSlider(ctl,S,'phi',{label:'Porosity',min:0.02,max:0.15,step:0.005,fmt:v=>v.toFixed(3)},draw);
  C.mu=addSlider(ctl,S,'mu',{label:'Viscosity',min:0.01,max:2,log:1,fmt:v=>v.toPrecision(2)+' cP'},draw);
  C.ct=addSlider(ctl,S,'ct',{label:'Total compressibility',min:1e-6,max:1e-3,log:1,fmt:v=>v.toExponential(1)+' /psi'},draw);
  addPresets(ctl,[{name:'Shale gas',v:{k:1e-4,L:100,phi:.06,mu:.02,ct:2e-4}},{name:'Tight oil',v:{k:5e-4,L:100,phi:.07,mu:.5,ct:1.5e-5}},{name:'Conventional oil',v:{k:10,L:1000,phi:.15,mu:.5,ct:1e-5}}],p=>{for(const k in p.v)C[k].set(p.v[k]);draw()});
  draw();
}

/* ---------- Lab 2: pseudopressure ---------- */
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Why gas needs pseudopressure');
  const S={Tf:200,p1:5000,p2:4000},C={},out=h('div',{class:'out'});let tb=null,tbT=null;
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const A=new Plot(g2,{title:'Integrand 2p/(μz)',xmin:0,xmax:1e4,ymin:0,ymax:1,xl:'pressure (psia)',yl:'psia / cP'});
  const B=new Plot(g2,{title:'Viscosity × z-factor',xmin:0,xmax:1e4,ymin:0,ymax:1,xl:'pressure (psia)',yl:'μz (cP)'});
  plots.append(out);
  const draw=()=>{
    const T=fR(S.Tf);if(tbT!==S.Tf){tb=mpTable(T,1e4,400);tbT=S.Tf}
    const ps=linspace(100,1e4,100),f=ps.map(p=>2*p/(muGas(p,T)*zFactor(p,T))),mz=ps.map(p=>muGas(p,T)*zFactor(p,T));
    A.set({ymax:Math.max(...f)*1.1}).reset().band(S.p2,S.p1,null,null,{c:'gas',op:.18}).line(ps.map((p,i)=>[p,f[i]]),{c:'accent',w:2.6})
     .text(1500,f[14]*0.55,'low p: μz nearly constant, f ∝ p → use p²',{c:'ink2',size:10.5}).text(9800,Math.max(...f)*0.5,'high p: f nearly flat → use p',{c:'ink2',anchor:'end',size:10.5}).draw();
    B.set({ymin:Math.min(...mz)*0.8,ymax:Math.max(...mz)*1.1}).reset().band(S.p2,S.p1,null,null,{c:'gas',op:.18}).line(ps.map((p,i)=>[p,mz[i]]),{c:'oil',w:2.6}).draw();
    const mv=p=>{const dp=tb.p[1]-tb.p[0],i=Math.min(tb.p.length-2,Math.floor(p/dp)),fr=(p-tb.p[i])/dp;return tb.m[i]+fr*(tb.m[i+1]-tb.m[i])};
    const exact=mv(S.p1)-mv(S.p2),pb=(S.p1+S.p2)/2,mzb=muGas(pb,T)*zFactor(pb,T),a2=(S.p1*S.p1-S.p2*S.p2)/mzb,a1=2*S.p1*(S.p1-S.p2)/(muGas(S.p1,T)*zFactor(S.p1,T));
    const e=v=>((v/exact-1)*100);
    out.innerHTML=`Exact Δm: <b>${(exact/1e6).toFixed(1)}×10⁶</b> psia²/cP<br>p² form: ${(a2/1e6).toFixed(1)}×10⁶ → <b class="${Math.abs(e(a2))>5?'w':''}">${e(a2)>=0?'+':''}${e(a2).toFixed(1)}%</b><br>pressure form: ${(a1/1e6).toFixed(1)}×10⁶ → <b class="${Math.abs(e(a1))>5?'w':''}">${e(a1)>=0?'+':''}${e(a1).toFixed(1)}%</b><br>μz at p̄ = ${(pb).toFixed(0)} psia: ${mzb.toFixed(4)} cP (z = ${zFactor(pb,T).toFixed(3)}, μ = ${muGas(pb,T).toFixed(4)} cP)`;
  };
  C.T=addSlider(ctl,S,'Tf',{label:'Reservoir temperature',min:100,max:350,step:5,fmt:v=>v+' °F'},draw);
  C.p1=addSlider(ctl,S,'p1',{label:'Initial pressure p₁',min:500,max:10000,step:100,fmt:v=>v+' psia'},()=>{if(S.p2>=S.p1)C.p2.set(S.p1-100);draw()});
  C.p2=addSlider(ctl,S,'p2',{label:'Flowing pressure p₂',min:100,max:9900,step:100,fmt:v=>v+' psia'},()=>{if(S.p2>=S.p1)C.p1.set(S.p2+100);draw()});
  addPresets(ctl,[{name:'5000 → 4000',a:5000,b:4000},{name:'1500 → 500',a:1500,b:500},{name:'3500 → 1500',a:3500,b:1500},{name:'8000 → 500',a:8000,b:500}],p=>{C.p1.set(p.a);C.p2.set(p.b);draw()});
  ctl.append(h('p',{class:'note'},'Methane. The shaded band is your pressure window. Compare the two approximations with the exact pseudopressure difference. The p² form uses μz at the mean pressure. The pressure form uses 2p/(μz) at the starting pressure p₁.'));
  draw();
}

/* ---------- Lab 3: Langmuir and storage ---------- */
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Isotherm, desorption and where the gas sits');
  const S={VL:100,pL:650,pi:5000,p:1500,phi:0.06,Sw:0.3,rho:2.5,Tf:200},C={},out=h('div',{class:'out'});
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const A=new Plot(g2,{title:'Langmuir isotherm',xmin:0,xmax:5000,ymin:0,ymax:1,xl:'pressure (psia)',yl:'adsorbed gas (scf/ton)'});
  const B=new Plot(g2,{title:'Gas in place by storage mode',xmin:0,xmax:5000,ymin:0,ymax:1,xl:'pressure (psia)',yl:'scf per ft³ of rock'});
  plots.append(out);
  const draw=()=>{
    const T=fR(S.Tf),free=p=>S.phi*(1-S.Sw)/bgRcfScf(p,T),ads=p=>Langmuir(S.VL,S.pL,p)*S.rho*TON_PER_FT3_PER_GCC;
    const ps=linspace(50,S.pi,120),Vi=Langmuir(S.VL,S.pL,S.pi),Vp=Langmuir(S.VL,S.pL,S.p);
    A.set({xmax:S.pi,ymax:S.VL*1.14}).reset().hline(S.VL,{c:'ink2',dash:'2 4',label:'V_L',anchor:'end'}).band(S.p,S.pi,Vp,Vi,{c:'gas',op:.3})
      .line([[0,0],...ps.map(p=>[p,Langmuir(S.VL,S.pL,p)])],{c:'accent',w:2.8}).vline(S.pL,{c:'ink2',dash:'2 4',label:'p_L',dy:26}).vline(S.p,{c:'warn',label:'current'}).text((S.p+S.pi)/2,(Vp+Vi)/2,'desorbed',{c:'ink',anchor:'middle'}).draw();
    const fr=ps.map(p=>[p,free(p)]),ad=ps.map(p=>[p,ads(p)]),tot=ps.map(p=>[p,free(p)+ads(p)]);
    B.set({xmax:S.pi,ymax:Math.max(...tot.map(t=>t[1]))*1.08}).reset().line(fr,{c:'accent',w:2.4}).line(ad,{c:'gas',w:2.4}).line(tot,{c:'ink',w:2,dash:'5 3'}).vline(S.p,{c:'warn'})
      .legend([{c:'accent',l:'free'},{c:'gas',l:'adsorbed'},{c:'ink',l:'total',dash:'5 3'}]).draw();
    const Gi=free(S.pi)+ads(S.pi),Gp=free(S.p)+ads(S.p);
    out.innerHTML=`V_ads at ${S.pi} psia: <b>${Vi.toFixed(1)}</b> scf/ton, at ${S.p} psia: <b>${Vp.toFixed(1)}</b><br>Desorbed: <b>${(Vi-Vp).toFixed(1)} scf/ton</b> (${(100*(Vi-Vp)/Vi).toFixed(0)}% of initial adsorbed)<br>Adsorbed share of gas in place: <b>${(100*ads(S.pi)/Gi).toFixed(0)}%</b> at initial, <b>${(100*ads(S.p)/Gp).toFixed(0)}%</b> at current<br>Gas released, free expansion only: <b>${(100*(free(S.pi)-free(S.p))/Gi).toFixed(0)}%</b> of GIP<br>Gas released, with desorption: <b>${(100*(Gi-Gp)/Gi).toFixed(0)}%</b> of GIP`;
  };
  const upd=()=>{if(S.p>S.pi)C.p.set(S.pi);draw()};
  C.VL=addSlider(ctl,S,'VL',{label:'Langmuir capacity V_L',min:20,max:800,step:5,fmt:v=>v+' scf/ton'},draw);
  C.pL=addSlider(ctl,S,'pL',{label:'Langmuir pressure p_L',min:50,max:2000,step:10,fmt:v=>v+' psia'},draw);
  C.pi=addSlider(ctl,S,'pi',{label:'Initial pressure',min:1000,max:8000,step:100,fmt:v=>v+' psia'},upd);
  C.p=addSlider(ctl,S,'p',{label:'Current (or abandonment) pressure',min:100,max:8000,step:50,fmt:v=>v+' psia'},upd);
  C.phi=addSlider(ctl,S,'phi',{label:'Porosity (free gas)',min:0.005,max:0.15,step:0.005,fmt:v=>v.toFixed(3)},draw);
  C.Sw=addSlider(ctl,S,'Sw',{label:'Water saturation',min:0,max:0.95,step:0.05,fmt:v=>v.toFixed(2)},draw);
  C.rho=addSlider(ctl,S,'rho',{label:'Bulk density',min:1.2,max:2.9,step:0.05,fmt:v=>v.toFixed(2)+' g/cc'},draw);
  C.Tf=addSlider(ctl,S,'Tf',{label:'Temperature',min:90,max:350,step:5,fmt:v=>v+' °F'},draw);
  addPresets(ctl,[{name:'Shale gas',v:{VL:100,pL:650,pi:5000,p:1500,phi:.06,Sw:.3,rho:2.5,Tf:200}},{name:'Coal seam',v:{VL:500,pL:400,pi:1500,p:300,phi:.01,Sw:.8,rho:1.4,Tf:110}}],p=>{for(const k in p.v)C[k].set(p.v[k]);draw()});
  ctl.append(h('p',{class:'note'},'scf/ft³ uses a short ton and the Hall-Yarborough z-factor. Capacity is in scf/ton.'));
  draw();
}

/* ---------- Lab 4: Knudsen ---------- */
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Knudsen number and apparent permeability');
  const S={p:500,dp:10,T:350,alpha:1,gas:'CH4'},C={},out=h('div',{class:'out'});
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const A=new Plot(g2,{title:'Knudsen number versus pressure',xmin:10,xmax:1e4,ymin:1e-4,ymax:1e3,xlog:1,ylog:1,xl:'pressure (psia)',yl:'Kn = λ / d_p'});
  const B=new Plot(g2,{title:'Apparent permeability, k_app / k_∞',xmin:10,xmax:1e4,ymin:1,ymax:200,xlog:1,ylog:1,xl:'pressure (psia)',yl:'k_app / k_∞'});
  plots.append(out);
  const draw=()=>{
    const dm=GASD[S.gas],kn=(p,d)=>knudsen(p,S.T,dm,d),ps=logspace(10,1e4,100);
    A.reset().band(null,null,1e-4,0.01,{c:'accent',op:.07}).band(null,null,0.01,0.1,{c:'oil',op:.12}).band(null,null,0.1,10,{c:'gas',op:.13}).band(null,null,10,1e3,{c:'warn',op:.1})
     .text(9500,0.0006,'Continuum',{c:'ink2',anchor:'end'}).text(9500,0.025,'Slip',{c:'ink2',anchor:'end'}).text(9500,0.9,'Transition',{c:'ink2',anchor:'end'}).text(9500,60,'Free molecular',{c:'ink2',anchor:'end'});
    [2,10,50,300].forEach(d=>{A.line(ps.map(p=>[p,kn(p,d)]),{c:'ink2',w:1.1,op:.55,dash:'3 3'});A.text(12,kn(12,d)*1.15,d+' nm',{c:'ink2',size:9.5})});
    A.line(ps.map(p=>[p,kn(p,S.dp)]),{c:'accent',w:2.8}).dots([[S.p,kn(S.p,S.dp)]],{c:'warn',r:6}).draw();
    const solid=[],dash=[];ps.forEach(p=>{const k=kn(p,S.dp),r=1+S.alpha*k;(k<=0.1?solid:dash).push([p,r])});
    if(solid.length&&dash.length)dash.push(solid[0]);
    const kc=kn(S.p,S.dp);
    B.reset().hline(1,{c:'ink2',dash:'2 3'}).line(solid,{c:'accent',w:2.8}).line(dash,{c:'warn',w:2.2,dash:'6 4'}).dots([[S.p,1+S.alpha*kc]],{c:'warn',r:6})
     .legend([{c:'accent',l:'slip-valid (Kn ≤ 0.1)'},{c:'warn',l:'beyond validity',dash:'6 4'}]).draw();
    const lam=meanFreePath(S.p,S.T,dm)*1e9;
    out.innerHTML=`Mean free path λ: <b>${lam.toPrecision(3)} nm</b> (ideal gas)<br>Kn = <b>${kc.toPrecision(3)}</b> → <b>${knRegime(kc)}</b><br>Slippage factor b_K = α·Kn·p = <b>${(S.alpha*kc*S.p).toFixed(0)} psi</b><br>k_app/k_∞ (first-order): <b>${(1+S.alpha*kc).toFixed(2)}</b>${kc>0.1?`<br><span class="w">Outside the slip range. Use a transition or Knudsen-diffusion model.</span>`:''}`;
  };
  C.p=addSlider(ctl,S,'p',{label:'Pressure',min:10,max:1e4,log:1,fmt:v=>Math.round(v)+' psia'},draw);
  C.dp=addSlider(ctl,S,'dp',{label:'Pore-throat diameter d_p',min:1,max:1000,log:1,fmt:v=>v.toPrecision(3)+' nm'},draw);
  C.T=addSlider(ctl,S,'T',{label:'Temperature',min:300,max:420,step:5,fmt:v=>v+' K'},draw);
  C.alpha=addSlider(ctl,S,'alpha',{label:'Rarefaction coefficient α',min:0.5,max:2,step:0.05,fmt:v=>v.toFixed(2)},draw);
  addSelect(ctl,'l4gas','Gas (kinetic diameter)',[['CH4','Methane 0.38 nm'],['N2','Nitrogen 0.364 nm'],['CO2','CO₂ 0.33 nm'],['C2H6','Ethane 0.44 nm']],'CH4',v=>{S.gas=v;draw()});
  addPresets(ctl,[{name:'10 nm, 500 psia',p:500,d:10},{name:'10 nm, 5000 psia',p:5000,d:10},{name:'2 nm, 500 psia',p:500,d:2},{name:'100 nm, 500 psia',p:500,d:100}],q=>{C.p.set(q.p);C.dp.set(q.d);draw()});
  draw();
}

/* ---------- Lab 5: slip versus compaction ---------- */
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Slip versus compaction');
  const S={g:1e-4,b:100,pi:5000},C={},out=h('div',{class:'out'});
  const P=new Plot(plots,{title:'Effective permeability relative to initial, k_eff / k_i',xmin:0,xmax:5000,ymin:0,ymax:2,ylog:0,xrev:1,xl:'pressure (psia), falling to the right',yl:'k_eff / k_i'});
  plots.append(out);
  const draw=()=>{
    const comp=p=>Math.exp(-S.g*(S.pi-p)),slip=p=>(1+S.b/p)/(1+S.b/S.pi),ps=linspace(S.pi,40,160);
    const comb=ps.map(p=>comp(p)*slip(p)),mx=Math.max(...comb,...ps.map(slip));
    const ps_=(-S.b+Math.sqrt(S.b*S.b+4*S.b/S.g))/2;
    P.set({xmax:S.pi,ymin:0,ymax:Math.min(6,Math.max(1.5,mx*1.08))}).reset().hline(1,{c:'ink2',dash:'2 3'})
     .line(ps.map(p=>[p,comp(p)]),{c:'ink2',w:1.8,dash:'6 4'}).line(ps.map(p=>[p,slip(p)]),{c:'gas',w:1.8,dash:'6 4'}).line(ps.map((p,i)=>[p,comb[i]]),{c:'accent',w:3});
    if(ps_<S.pi)P.vline(ps_,{c:'warn',label:'minimum',dy:70,anchor:'end'});
    P.legend([{c:'ink2',l:'compaction only',dash:'6 4'},{c:'gas',l:'slip only',dash:'6 4'},{c:'accent',l:'combined'}]).draw();
    const kmin=ps_<S.pi?comp(ps_)*slip(ps_):null;
    out.innerHTML=ps_<S.pi?`Minimum at <b>${ps_.toFixed(0)} psia</b>, k_eff/k_i = <b>${kmin.toFixed(2)}</b><br>Above it compaction wins, below it slip wins.<br>At 100 psia: <b>${(comp(100)*slip(100)).toFixed(2)}</b>`:`p* = ${ps_.toFixed(0)} psia lies above the initial pressure, so there is no minimum in this range. Slip wins from the start and k_eff/k_i rises as pressure falls.<br>At 100 psia: <b>${(comp(100)*slip(100)).toFixed(2)}</b>`;
  };
  C.g=addSlider(ctl,S,'g',{label:'Stress sensitivity γ',min:1e-5,max:5e-4,log:1,fmt:v=>v.toExponential(1)+' /psi'},draw);
  C.b=addSlider(ctl,S,'b',{label:'Slippage factor b_K',min:10,max:2000,log:1,fmt:v=>Math.round(v)+' psi'},draw);
  C.pi=addSlider(ctl,S,'pi',{label:'Initial pressure',min:2000,max:8000,step:100,fmt:v=>v+' psia'},draw);
  addPresets(ctl,[{name:'Stiff, high slip',g:2e-5,b:300},{name:'Typical shale',g:1e-4,b:100},{name:'Soft, low slip',g:3e-4,b:30}],q=>{C.g.set(q.g);C.b.set(q.b);draw()});
  draw();
}

/* ---------- Lab 6: sqrt(t) diagnostic ---------- */
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','What the square-root-of-time line can and cannot tell you');
  const B=1.3,mu=0.6,hh=80,phi=0.07,ct=1.8e-5,C1=4.064*B*mu/hh,K_T=2e-4,X_T=7500,TC=1500,C0=0.8;
  const slopeOf=(k,x)=>C1/(x*Math.sqrt(k*phi*mu*ct)),kx2Of=m=>Math.pow(C1/m,2)/(phi*mu*ct);
  const rng=mulberry32(11),data=[];
  for(let t=20;t<=4000;t+=40){const tau=t/TC,g=slabP(tau)/(2*Math.sqrt(tau/Math.PI));data.push({t,y:(C0+slopeOf(K_T,X_T)*Math.sqrt(t)*g)*Math.exp(0.015*randn(rng))})}
  const S={t0:100,t1:600,x:12000,reveal:false,constr:false},C={},out=h('div',{class:'out'});
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const A=new Plot(g2,{title:'Δp/q versus √t',xmin:0,xmax:64,ymin:0,ymax:1,xl:'√t  (√hours)',yl:'Δp/q  (psi per STB/D)'});
  const Lg=new Plot(g2,{title:'Same data, log-log',xmin:10,xmax:5000,ymin:1,ymax:100,xlog:1,ylog:1,xl:'t (hours)',yl:'Δp/q'});
  const K=new Plot(plots,{title:'All pairs (k, x_mf) that produce your fitted line',xmin:1000,xmax:5e4,ymin:1,ymax:3e4,xlog:1,ylog:1,xl:'effective fracture length x_mf (ft)',yl:'permeability (nD)'});
  plots.append(out);
  const draw=()=>{
    const w=data.filter(d=>d.t>=S.t0&&d.t<=S.t1);
    if(w.length<4){out.innerHTML='Widen the window.';return}
    const f=ols(w.map(d=>Math.sqrt(d.t)),w.map(d=>d.y)),kx2=kx2Of(f.m),kx=S.x,kimp=kx2/(kx*kx);
    const ymax=Math.max(...data.map(d=>d.y))*1.05;
    A.set({ymax}).reset().band(Math.sqrt(S.t0),Math.sqrt(S.t1),null,null,{c:'accent',op:.1}).dots(data.map(d=>[Math.sqrt(d.t),d.y]),{c:'ink',r:2.6,op:.8})
     .line([[0,f.c],[64,f.c+f.m*64]],{c:'accent',w:2.4});
    if(S.reveal)A.line([[0,C0],[64,C0+slopeOf(K_T,X_T)*64]],{c:'oil',w:2,dash:'6 4'});
    A.legend([{c:'accent',l:'fit in window'}].concat(S.reveal?[{c:'oil',l:'true linear-flow line',dash:'6 4'}]:[])).draw();
    const tm=Math.sqrt(S.t0*S.t1),ym=f.c+f.m*Math.sqrt(tm);
    Lg.set({ymin:Math.pow(10,Math.floor(Math.log10(Math.min(...data.map(d=>d.y))))),ymax:Math.pow(10,Math.ceil(Math.log10(ymax)))}).reset().band(S.t0,S.t1,null,null,{c:'accent',op:.1})
     .dots(data.map(d=>[d.t,d.y]),{c:'ink',r:2.6,op:.8}).line(logspace(20,4000,40).map(t=>[t,ym*Math.pow(t/tm,0.5)]),{c:'warn',w:1.8,dash:'6 4'}).legend([{c:'warn',l:'slope +1/2',dash:'6 4'}]).draw();
    const xs=logspace(1000,5e4,40);
    K.reset();
    if(S.constr)K.band(5000,10000,null,null,{c:'gas',op:.16}).text(5200,2.2,'independent constraint',{c:'ink2',size:10});
    K.line(xs.map(x=>[x,kx2/(x*x)*1e6]),{c:'accent',w:2.8}).dots([[kx,kimp*1e6]],{c:'warn',r:6});
    if(S.reveal)K.dots([[X_T,K_T*1e6]],{c:'oil',r:7});
    K.legend([{c:'accent',l:'k·x_mf² from your slope'},{c:'warn',l:'your chosen x_mf'}].concat(S.reveal?[{c:'oil',l:'truth'}]:[])).draw();
    const alt=[2500,5000,10000,20000].map(x=>`${x.toLocaleString()} ft → ${(kx2/(x*x)*1e6).toFixed(0)} nD`).join('<br>');
    out.innerHTML=`Fitted slope: <b>${f.m.toFixed(4)}</b> psi/(STB/D)/√hr, intercept ${f.c.toFixed(2)}<br>Composite k·x_mf²: <b>${Math.round(kx2).toLocaleString()} mD·ft²</b>${S.reveal?` (true ${Math.round(K_T*X_T*X_T).toLocaleString()}, ${((kx2/(K_T*X_T*X_T)-1)*100>=0?'+':'')}${((kx2/(K_T*X_T*X_T)-1)*100).toFixed(0)}%)`:''}<br>At x_mf = ${Math.round(kx).toLocaleString()} ft: <b>k = ${(kimp*1e6).toFixed(0)} nD</b>${S.constr?`<br>With x_mf between 5,000 and 10,000 ft: <b>${(kx2/1e8*1e6).toFixed(0)} to ${(kx2/2.5e7*1e6).toFixed(0)} nD</b>`:''}<br>Other pairs on the same line:<br>${alt}`;
  };
  C.t0=addSlider(ctl,S,'t0',{label:'Fit window starts',min:20,max:1500,step:20,fmt:v=>v+' h'},()=>{if(S.t1<S.t0+200)C.t1.set(S.t0+200);draw()});
  C.t1=addSlider(ctl,S,'t1',{label:'Fit window ends',min:300,max:4000,step:50,fmt:v=>v+' h'},()=>{if(S.t1<S.t0+200)C.t0.set(Math.max(20,S.t1-200));draw()});
  C.x=addSlider(ctl,S,'x',{label:'Assumed x_mf (N_f × x_f)',min:1000,max:5e4,log:1,fmt:v=>Math.round(v).toLocaleString()+' ft'},draw);
  addCheck(ctl,'l6c','Add an independent constraint on x_mf',false,v=>{S.constr=v;draw()});
  addCheck(ctl,'l6r','Reveal the true values',false,v=>{S.reveal=v;draw()});
  ctl.append(h('p',{class:'note'},'Try this: slide the window end out to 4000 h and watch the slope and k·x² drift as linear flow ends. Then ask what x_mf you would need to believe.'));
  draw();
}

/* ---------- Lab 7A: Duong explorer ---------- */
function lab7a(root){
  const{ctl,plots}=shell(root,'Lab 7A','Duong model and its diagnostics');
  const S={q1:30000,a:1.2,m:1.15},C={},out=h('div',{class:'out'});
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const ax={xmin:1,xmax:11000,xlog:1,ylog:1,xl:'time (days)'};
  const PA=new Plot(g2,{...ax,title:'Rate (Mscf/d) and cumulative (Mscf)',ymin:1,ymax:1e8,yl:'Mscf/d or Mscf'});
  const PD=new Plot(g2,{...ax,title:'D(t) = m/t − a t^(−m)',ymin:1e-5,ymax:1,yl:'D (1/day)'});
  const PB=new Plot(g2,{...ax,title:'b(t) = d(1/D)/dt',ymin:-1,ymax:3,ylog:0,yl:'b'});
  const PQ=new Plot(g2,{...ax,title:'q / G_p  (slope = −m)',ymin:1e-6,ymax:10,yl:'q/G_p (1/day)'});
  plots.append(out);
  const draw=()=>{
    const ts=logspace(1,T30,140),q=t=>duongQ(S,t),G=t=>duongGp(S,t),D=t=>S.m/t-S.a*Math.pow(t,-S.m),bb=t=>{const u=Math.pow(t,1-S.m);return S.m*(1-S.a*u)/Math.pow(S.m-S.a*u,2)};
    const qs=ts.map(q),Gs=ts.map(G),[lo,hi]=dec10(...ranges([...qs,...Gs],1));
    PA.set({ymin:lo,ymax:hi}).reset().line(ts.map((t,i)=>[t,qs[i]]),{c:'accent',w:2.6}).line(ts.map((t,i)=>[t,Gs[i]]),{c:'gas',w:2.6}).legend([{c:'accent',l:'rate'},{c:'gas',l:'cumulative'}]).draw();
    const Ds=ts.map(D),[dl,dh]=dec10(...ranges(Ds,1));
    PD.set({ymin:dl,ymax:dh}).reset().line(ts.map((t,i)=>[t,Ds[i]]),{c:'warn',w:2.6}).draw();
    PB.reset().hline(1,{c:'ink2',label:'b = 1',dash:'4 4'}).hline(0,{c:'ink2',op:.5,dash:'2 3'}).line(ts.map(t=>[t,bb(t)]),{c:'oil',w:2.6}).draw();
    const rs=ts.map((t,i)=>qs[i]/Gs[i]),[rl,rh]=dec10(...ranges(rs,1));
    PQ.set({ymin:rl,ymax:rh}).reset().line(ts.map((t,i)=>[t,rs[i]]),{c:'accent',w:2.6}).text(30,rs[Math.floor(ts.length*0.12)]*2.2,'slope = −'+S.m.toFixed(2),{c:'ink'}).draw();
    const r=q(365)/q(30)*100,eur=G(T30)/1e6,pred=ST.d.hook;
    out.innerHTML=`Rate at day 365 ÷ rate at day 30: <b>${r.toFixed(0)}%</b>${pred!=null?`<br>Your opening prediction: <b>${pred}%</b> (${Math.abs(pred-r)<=8?'close':pred>r?'too optimistic':'too pessimistic'})`:'<br>Lock a prediction at the top of the page to compare.'}<br>30-year cumulative: <b>${eur.toFixed(2)} Bcf</b>${S.a>S.m?`<br><span class="w">a &gt; m: D is negative until day ${Math.pow(S.a/S.m,1/(S.m-1)).toFixed(1)}, so the model rate still rises. Forecast only after D turns positive.</span>`:''}`;
    updateHookRevisit();
  };
  C.q1=addSlider(ctl,S,'q1',{label:'q₁ (rate at t = 1 day)',min:1000,max:100000,log:1,fmt:v=>Math.round(v).toLocaleString()+' Mscf/d'},draw);
  C.a=addSlider(ctl,S,'a',{label:'a (q/G_p at t = 1)',min:0.3,max:3,step:0.05,fmt:v=>v.toFixed(2)},draw);
  C.m=addSlider(ctl,S,'m',{label:'m (slope magnitude)',min:1.01,max:1.8,step:0.01,fmt:v=>v.toFixed(2)},draw);
  addPresets(ctl,[{name:'Opening example',q1:30000,a:1.2,m:1.15},{name:'Gentler',q1:30000,a:0.9,m:1.05},{name:'Steeper',q1:30000,a:1.8,m:1.3}],p=>{C.q1.set(p.q1);C.a.set(p.a);C.m.set(p.m);draw()});
  draw();root._redraw=draw;
}

/* ---------- Lab 7B: fit versus forecast ---------- */
function lab7b(root){
  const{ctl,plots}=shell(root,'Lab 7B','Fit the past, forecast the future');
  const S={months:24,noise:0.04,het:0.4,tc:3,seed:7,restrict:false,reveal:false},C={},show={};
  MODELS.forEach(m=>show[m.id]=m.id!=='exp');
  let cache={key:''};
  const out=h('div',{class:'out'}),tbl=h('div',{class:'plot',style:'overflow-x:auto'});
  const P=new Plot(plots,{title:'Rate history, model fits and forecasts',xmin:10,xmax:11000,ymin:1,ymax:3e4,xlog:1,ylog:1,xl:'time (days, log scale)',yl:'gas rate (Mscf/d)'});
  plots.append(tbl,out);
  const chips=h('div',{class:'chipset'});
  MODELS.forEach(m=>{const c=h('input',{type:'checkbox',id:'l7m-'+m.id});c.checked=show[m.id];c.addEventListener('change',()=>{show[m.id]=c.checked;draw()});chips.append(h('label',{for:'l7m-'+m.id},c,h('i',{style:'background:'+m.color}),m.name))});
  const render=()=>{
    const{truth,full,win,fits,teur}=cache,ts=logspace(10,T30,120),tEnd=win[win.length-1].t;
    P.reset().band(0.1,tEnd+15,null,null,{c:'accent',op:.08}).vline(tEnd+15,{c:'ink2',label:'history ends',dy:14,anchor:'end'});
    fits.forEach(f=>{if(show[f.M.id])P.line(ts.map(t=>[t,f.M.q(f.p,t)]),{c:f.M.color,w:1.9})});
    if(S.reveal){P.line(ts.map(t=>[t,truth(t)]),{c:'ink',w:3,dash:'7 4'});P.dots(full.slice(win.length).map(d=>[d.t,d.q]),{c:'ink',r:2.4,op:.35})}
    P.dots(win.map(d=>[d.t,d.q]),{c:'ink',r:3.2});
    P.legend(S.reveal?[{c:'ink',l:'truth',dash:'7 4'}]:[]).draw();
    const mx=Math.max(...fits.map(f=>f.eur),S.reveal?teur:0)*1.08;
    let rows=fits.map(f=>{const bad=f.M.id==='hyp'&&f.p.b>1;return `<tr><td><span class="dot" style="background:${f.M.color}"></span>${f.M.name}</td><td>${f.r2.toFixed(3)}</td><td class="${bad?'w':''}">${esc(f.M.note(f.p))}</td><td>${(f.eur/1e6).toFixed(2)}</td><td style="width:34%"><div class="barc"><i style="width:${100*f.eur/mx}%;background:${f.M.color}"></i>${S.reveal?`<u style="left:${100*teur/mx}%"></u>`:''}</div></td></tr>`}).join('');
    tbl.innerHTML=`<table class="cmp"><thead><tr><th>Model</th><th>R² (history)</th><th>Shape</th><th>30-yr EUR, Bcf</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
    const pool=fits.filter(f=>f.M.id!=='exp'),vals=pool.map(f=>f.eur),spread=Math.max(...vals)/Math.min(...vals),best=Math.max(...pool.map(f=>f.r2));
    const good=pool.filter(f=>f.r2>=best-0.02);
    let txt=`${good.length} non-exponential models fit within 0.02 of the best R² (${best.toFixed(3)}). Their EURs span <b>${(Math.min(...good.map(f=>f.eur))/1e6).toFixed(2)} to ${(Math.max(...good.map(f=>f.eur))/1e6).toFixed(2)} Bcf</b>, a factor of <b>${(Math.max(...good.map(f=>f.eur))/Math.min(...good.map(f=>f.eur))).toFixed(2)}</b>.`;
    if(S.reveal){const near=pool.slice().sort((a,b)=>Math.abs(a.eur-teur)-Math.abs(b.eur-teur))[0];txt+=`<br>True 30-year EUR: <b>${(teur/1e6).toFixed(2)} Bcf</b>. Closest model: ${near.M.name} (${((near.eur/teur-1)*100>=0?'+':'')}${((near.eur/teur-1)*100).toFixed(0)}%). Highest R² model: ${pool.slice().sort((a,b)=>b.r2-a.r2)[0].M.name} (${((pool.slice().sort((a,b)=>b.r2-a.r2)[0].eur/teur-1)*100>=0?'+':'')}${((pool.slice().sort((a,b)=>b.r2-a.r2)[0].eur/teur-1)*100).toFixed(0)}%).`}
    else txt+=`<br>Which one do you believe? Commit to a range, then reveal the truth.`;
    out.innerHTML=txt;
  };
  const compute=()=>{
    const key=[S.months,S.noise,S.het,S.tc,S.seed,S.restrict].join('|');
    if(key!==cache.key){const truth=makeTruth(S.tc,S.het),full=makeData(truth,S.seed,S.noise,72),win=full.slice(0,S.months);
      cache={key,truth,full,win,fits:fitAll(win,{bmax:S.restrict?1:2}),teur:cumTo(truth,T30)}}
    render();
  };
  const draw=()=>{if(cache.key)render()};
  const sched=debounce(compute,220),go=()=>{out.textContent='Fitting seven models…';sched()};
  C.months=addSlider(ctl,S,'months',{label:'Months of history used',min:6,max:72,step:1,fmt:v=>v+' months'},go);
  C.noise=addSlider(ctl,S,'noise',{label:'Measurement noise',min:0,max:0.15,step:0.005,fmt:v=>(v*100).toFixed(1)+'%'},go);
  C.het=addSlider(ctl,S,'het',{label:'Spacing heterogeneity',min:0,max:1.2,step:0.05,fmt:v=>v.toFixed(2)},go);
  C.tc=addSlider(ctl,S,'tc',{label:'True interference time',min:0.5,max:8,step:0.25,fmt:v=>v.toFixed(2)+' yr'},go);
  addCheck(ctl,'l7r','Restrict hyperbolic b to 1 or less',false,v=>{S.restrict=v;go()});
  ctl.append(h('div',{class:'note',style:'margin:0'},'Show models:'),chips);
  const row=h('div',{class:'presets'});
  row.append(h('button',{type:'button',onclick:()=>{S.seed++;go()}},'New well'));
  addCheck(ctl,'l7t','Reveal truth',false,v=>{S.reveal=v;draw()});
  ctl.append(row);
  compute();root._ready=true;
}

/* ---------- Lab 8: Blasingame ---------- */
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Operating changes in rate space and in material-balance space');
  const N=1000,PI=5000,RC=30,S={scen:'ramp',pw0:2500,pw1:2300,day:205,ramp:400,tc:600},C={},out=h('div',{class:'out'});
  const g2=h('div',{class:'plots two'});plots.append(g2);
  const R=new Plot(g2,{title:'Rate versus time',xmin:0,xmax:N,ymin:1,ymax:1e4,ylog:1,xl:'time (days)',yl:'rate (STB/D)'});
  const W=new Plot(g2,{title:'Flowing pressure versus time',xmin:0,xmax:N,ymin:0,ymax:PI,xl:'time (days)',yl:'p_wf (psi)'});
  const F=new Plot(plots,{title:'Blasingame functions versus material-balance time',xmin:1,xmax:2000,ymin:1e-4,ymax:1,xlog:1,ylog:1,xl:'t_mb (days)',yl:'q_n, q_n,i, q_n,id'});
  plots.append(out);
  const pwf=()=>S.scen==='constant'?(()=>S.pw0):S.scen==='step'?(n=>n<S.day?S.pw0:S.pw1):(n=>n<S.day?S.pw0:S.pw0+(S.pw1-S.pw0)*Math.min(1,(n-S.day)/S.ramp));
  const draw=()=>{
    const pw=pwf(),q=simulateWell(PI,pw,N,S.tc,RC),b=blasingame(q,PI,pw,N),qr=simulateWell(PI,()=>S.pw0,N,S.tc,RC),br=blasingame(qr,PI,()=>S.pw0,N);
    const ts=Array.from({length:N},(_,i)=>i+1);
    const [lo,hi]=dec10(...ranges(Array.from(q).slice(1),1));
    R.set({ymin:Math.max(1,lo),ymax:hi}).reset().line(ts.map(n=>[n,q[n]]),{c:'accent',w:2.4});if(S.scen!=='constant')R.vline(S.day,{c:'warn',label:'change',dy:14});R.draw();
    W.reset().line(ts.map(n=>[n,pw(n)]),{c:'gas',w:2.4}).draw();
    const f1=[b.tmb.map((x,i)=>[x,b.qn[i]])],ref=br.tmb.map((x,i)=>[x,br.qn[i]]);
    const allv=[...b.qn,...br.qn],[fl,fh]=dec10(...ranges(allv,1));
    F.set({ymin:1e-5,ymax:10}).reset().line(ref,{c:'ink2',w:1.8,dash:'6 4'}).line(f1[0],{c:'accent',w:2.8});
    if(b.mono){F.line(b.tmb.map((x,i)=>[x,b.F2[i]]),{c:'gas',w:1.8}).line(b.tmb.map((x,i)=>[x,b.F3[i]]),{c:'warn',w:1.8})}else{F.line(br.tmb.map((x,i)=>[x,br.F2[i]]),{c:'gas',w:1.4,dash:'2 3',op:.7}).line(br.tmb.map((x,i)=>[x,br.F3[i]]),{c:'warn',w:1.4,dash:'2 3',op:.7})}
    F.legend([{c:'accent',l:'F1 = q_n (this well)'},{c:'ink2',l:'F1, constant p_wf reference',dash:'6 4'}].concat(b.mono?[{c:'gas',l:'F2 (integral)'},{c:'warn',l:'F3 (derivative)'}]:[{c:'gas',l:'F2, reference only',dash:'2 3'},{c:'warn',l:'F3, reference only',dash:'2 3'}])).draw();
    let peak=0,late=0;const interp=x=>{for(let i=1;i<br.tmb.length;i++)if(br.tmb[i]>=x&&br.tmb[i-1]<=x)return br.qn[i-1]+(br.qn[i]-br.qn[i-1])*(x-br.tmb[i-1])/(br.tmb[i]-br.tmb[i-1]);return NaN};
    b.tmb.forEach((x,i)=>{const r=interp(x);if(!isFinite(r))return;const g=Math.abs(b.qn[i]/r-1);if(x>20)peak=Math.max(peak,g);if(b.t[i]>=Math.max(700,S.day+400))late=Math.max(late,g)});
    const jump=S.scen!=='constant'?q[Math.min(N,S.day+1)]/q[S.day-1]:1;
    out.innerHTML=(S.scen!=='constant'?`Rate change across day ${S.day}: <b>×${jump.toFixed(2)}</b><br>`:'')+`Peak excursion of F1 from the constant-pressure curve: <b>${(peak*100).toFixed(0)}%</b><br>Gap after the event has faded (late days): <b>${(late*100).toFixed(1)}%</b><br>`+(b.mono?'t_mb increases monotonically, so F2 and F3 are shown.':'<span class="w">The rate rise makes t_mb non-monotonic, so F2 and F3 cannot be built for this history. The dotted F2 and F3 belong to the constant-pressure reference. Analyze the segments before and after the event separately.</span>');
  };
  const sel8=addSelect(ctl,'l8s','Operating scenario',[['constant','Constant flowing pressure'],['step','Step change (choke or lift switch)'],['ramp','Gradual pressure ramp']],'ramp',v=>{S.scen=v;draw()});
  C.pw0=addSlider(ctl,S,'pw0',{label:'Initial p_wf',min:500,max:4500,step:100,fmt:v=>v+' psi'},draw);
  C.pw1=addSlider(ctl,S,'pw1',{label:'p_wf after the change',min:200,max:4500,step:100,fmt:v=>v+' psi'},draw);
  C.day=addSlider(ctl,S,'day',{label:'Day of the change',min:50,max:600,step:5,fmt:v=>v+' d'},draw);
  C.ramp=addSlider(ctl,S,'ramp',{label:'Ramp length',min:30,max:400,step:10,fmt:v=>v+' d'},draw);
  C.tc=addSlider(ctl,S,'tc',{label:'Interference time scale',min:200,max:1500,step:50,fmt:v=>v+' d'},draw);
  addPresets(ctl,[{name:'Mild ramp (F2, F3 shown)',s:'ramp',pw1:2300,ramp:400},{name:'Choke change as a step',s:'step',pw1:1000,ramp:200}],p=>{S.scen=p.s;sel8.value=p.s;C.pw1.set(p.pw1);C.ramp.set(p.ramp);draw()});
  ctl.append(h('p',{class:'note'},'Rates come from a single-phase matrix-slab model with the rate history built by superposition. A step makes a short-lived excursion in normalized rate that fades back to the constant-pressure trend. A gradual ramp barely disturbs it. Do not read flow regimes from the excursion.'));
  draw();
}

/* ---------- Capstone: calibration game ---------- */
function lab9(root){
  const{ctl,plots}=shell(root,'Capstone lab','State a range you would defend',{nopin:1});
  const SEEDS=[101,202,303,404,505],mk=i=>{const r=mulberry32(SEEDS[i]*7+3),tc=1+5*r(),het=0.15+0.85*r(),truth=makeTruth(tc,het),full=makeData(truth,SEEDS[i],0.05,72);return{truth,full,win:full.slice(0,24),teur:cumTo(truth,T30)/1e6,fits:null}};
  const G={i:Math.min(ST.d.game.length,4),lo:1,hi:6,locked:false,help:false,w:null},C={},out=h('div',{class:'out'}),sum=h('div',{class:'out'});
  const P=new Plot(plots,{title:'',xmin:10,xmax:11000,ymin:1,ymax:3e4,xlog:1,ylog:1,xl:'time (days)',yl:'gas rate (Mscf/d)'});
  plots.append(out,sum);
  const info=h('div',{class:'out'}),btnLock=h('button',{class:'btn pri',type:'button'},'Lock my range'),btnNext=h('button',{class:'btn',type:'button'},'Next well'),btnReset=h('button',{class:'btn',type:'button'},'Restart the game');
  const setWell=()=>{G.w=mk(G.i);G.locked=false;draw()};
  const draw=()=>{
    const w=G.w,ts=logspace(10,T30,100);
    info.innerHTML=`Well <b>${G.i+1} of 5</b>. You see 24 months. Give a 10th and 90th percentile for 30-year cumulative gas. A well-calibrated 80% interval should hold the truth about 4 times in 5.`;
    P.reset().dots(w.win.map(d=>[d.t,d.q]),{c:'ink',r:3.2});
    if(G.help){if(!w.fits)w.fits=fitAll(w.win,{bmax:2});w.fits.forEach(f=>{if(f.M.id!=='exp')P.line(ts.map(t=>[t,f.M.q(f.p,t)]),{c:f.M.color,w:1.4,op:.85})})}
    if(G.locked){P.line(ts.map(t=>[t,w.truth(t)]),{c:'ink',w:3,dash:'7 4'});P.dots(w.full.slice(24).map(d=>[d.t,d.q]),{c:'ink',r:2.4,op:.35})}
    P.draw();
    btnLock.disabled=G.locked;btnNext.disabled=!G.locked||G.i>=4&&ST.d.game.length>=5;btnNext.style.display=G.i>=4?'none':'';
    if(G.locked){const inside=G.lo<=w.teur&&w.teur<=G.hi,wide=G.hi/G.lo>10,hit=inside&&!wide;out.innerHTML=`True 30-year EUR: <b>${w.teur.toFixed(2)} Bcf</b>. Your range: ${G.lo.toFixed(2)} to ${G.hi.toFixed(2)}. <b class="${hit?'':'w'}">${wide?(inside?'Inside, but the range spans more than 10× and does not count.':'Outside, and the range was wider than 10× anyway.'):inside?'Inside.':'Outside: truth was '+(w.teur>G.hi?(w.teur/G.hi).toFixed(2)+'× above your high.':(G.lo/w.teur).toFixed(2)+'× below your low.')}</b>`}
    else out.innerHTML=`Your range spans a factor of <b>${(G.hi/G.lo).toFixed(1)}</b>.`+(G.hi/G.lo>10?' <span class="w">Wider than 10×: it will not count as a hit.</span>':'');
    const gm=ST.d.game;
    if(gm.length){const hits=gm.filter(r=>r.hit).length,gm2=Math.exp(gm.reduce((a,r)=>a+Math.log(r.hi/r.lo),0)/gm.length);
      sum.innerHTML=`Results so far: <b>${hits} of ${gm.length}</b> inside your range; typical width factor ${gm2.toFixed(1)}.`+(gm.length>=5?`<br>${hits>=4&&gm2<8?'Well calibrated and still useful.':hits<4?'Overconfident. Real wells sit outside narrow ranges more often than analysts expect. Widen the interval or study the diagnostics for each miss.':'Right on target but very wide. A range that wide may be too cautious to be useful.'}`:'');
    }else sum.innerHTML='No wells scored yet.';
  };
  C.lo=addSlider(ctl,G,'lo',{label:'Low case (P90)',min:0.1,max:30,log:1,fmt:v=>v.toFixed(2)+' Bcf'},()=>{if(G.lo>G.hi/1.05)C.lo.set(Math.max(0.1,G.hi/1.05));draw()});
  C.hi=addSlider(ctl,G,'hi',{label:'High case (P10)',min:0.1,max:30,log:1,fmt:v=>v.toFixed(2)+' Bcf'},()=>{if(G.hi<G.lo*1.05)C.hi.set(Math.min(30,G.lo*1.05));draw()});
  addCheck(ctl,'l9h','Show the seven model fits as a hint',false,v=>{G.help=v;draw()});
  btnLock.addEventListener('click',()=>{if(G.locked)return;G.locked=true;const w=G.w,wide=G.hi/G.lo>10,hit=G.lo<=w.teur&&w.teur<=G.hi&&!wide;ST.d.game[G.i]={hit,wide,lo:G.lo,hi:G.hi,eur:+w.teur.toFixed(3)};ST.d.game.length=Math.max(ST.d.game.length,G.i+1);ST.save();draw();refreshProgress()});
  btnNext.addEventListener('click',()=>{if(G.i<4){G.i++;setWell()}});
  btnReset.addEventListener('click',()=>{ST.d.game=[];ST.save();G.i=0;setWell();refreshProgress()});
  ctl.append(btnLock,btnNext,btnReset,info);
  if(ST.d.game.length>=5)G.i=4;
  setWell();
  if(ST.d.game[G.i]){G.locked=true;G.lo=ST.d.game[G.i].lo;G.hi=ST.d.game[G.i].hi;C.lo.set(G.lo);C.hi.set(G.hi);draw()}
}
