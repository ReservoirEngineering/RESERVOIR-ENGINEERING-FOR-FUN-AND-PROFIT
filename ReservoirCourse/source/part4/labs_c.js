/* ============ LABS 11-15 ============ */
/* ---- Lab 11: dual porosity ---- */
function lab11(root){
  const{ctl,plots}=shell(root,'Lab 11','Dual porosity: the dip in the derivative');plots.classList.add('two');
  const S={w:0.05,l:-6};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Dimensionless pressure derivative',xlog:1,ylog:1,xmin:1,xmax:1e8,ymin:0.05,ymax:2,xl:'dimensionless time t_D',yl:'p_D′ = dp_D / d ln t_D'});
  const pB=new Plot(plots,{title:'Dimensionless pressure, semilog',xlog:1,xmin:1,xmax:1e8,ymin:0,ymax:14,xl:'dimensionless time t_D',yl:'p_D'});
  const T=lgs(1,1e8,64);
  function upd(){
    const lam=Math.pow(10,S.l),o={omega:S.w,lam},D=T.map(t=>dpdWell(t,o)),P=T.map(t=>pdWell(t,o)),ref=T.map(t=>pdWell(t,{}));
    pA.reset().hline(0.5,{c:'ink2',dash:'5 4',label:'0.5',anchor:'end'}).line(T.map((t,i)=>[t,dpdWell(t,{})]),{c:'ink2',w:1.4,dash:'4 3',noPin:1}).line(T.map((t,i)=>[t,D[i]]),{c:'warn',w:2.6})
      .legend([{c:'warn',l:'dual porosity'},{c:'ink2',l:'single porosity',dash:'4 3'}]).draw();
    pB.reset().line(T.map((t,i)=>[t,ref[i]]),{c:'ink2',w:1.4,dash:'4 3',noPin:1}).line(T.map((t,i)=>[t,P[i]]),{c:'accent',w:2.6}).draw();
    let mi=0;for(let i=0;i<D.length;i++)if(D[i]<D[mi])mi=i;
    out.innerHTML=`Smallest derivative <b>${f3(D[mi])}</b> at ⟦t_D\\approx${sci(T[mi],2)}⟧. The two semilog lines are separated by ⟦\\tfrac12\\ln(1/\\omega)=${f2(0.5*Math.log(1/S.w))}⟧ in ⟦p_D⟧. The minimum falls near ⟦t_D\\approx(\\omega/\\lambda)\\ln(1/\\omega)=${sci(S.w/lam*Math.log(1/S.w),2)}⟧ for small ω. A larger λ moves it earlier.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Naturally fractured reservoir: fractures carry the flow, the matrix supplies the storage'));
  addSlider(ctl,S,'w',{label:'Storativity ratio ω',min:0.001,max:0.5,log:1,fmt:v=>(+v.toPrecision(2))},upd);
  addSlider(ctl,S,'l',{label:'Interporosity flow λ (log₁₀)',min:-8,max:-3,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 12: gas pseudopressure ---- */
function lab12(root){
  const{ctl,plots}=shell(root,'Lab 12','Gas: when pressure, p² or pseudopressure will do');plots.classList.add('two');
  const S={pr:2400};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Gas viscosity and z-factor (property table, 195 °F)',xmin:0,xmax:2500,ymin:0,ymax:0.03,xl:'pressure (psia)',yl:'μ z (cP)'});
  const pB=new Plot(plots,{title:'Error of the approximations for a drawdown from p_r',xmin:0,xmax:2500,ymin:-60,ymax:60,xl:'flowing pressure p_wf (psia)',yl:'error in Δm (%)'});
  const Pg=linspace(15,2500,120);
  function upd(){
    const pr=S.pr;
    pA.reset().line(Pg.map(p=>[p,muOf(p)*zOf(p)]),{c:'accent',w:2.6}).draw();
    const W=linspace(50,pr-20,60),mu0=(p)=>muOf(p)*zOf(p);
    const ex=w=>mOfP(pr)-mOfP(w),pbar=w=>(pr+w)/2,mzb=w=>mu0(pbar(w));
    const e2=w=>((pr*pr-w*w)/mzb(w)/ex(w)-1)*100,mr=mu0(pr),e1=w=>(2*pr*(pr-w)/mr/ex(w)-1)*100;
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).hline(5,{c:'ok',dash:'2 3',label:'±5 %',anchor:'end'}).hline(-5,{c:'ok',dash:'2 3'}).line(W.map(w=>[w,e2(w)]),{c:'gas',w:2.4}).line(W.map(w=>[w,e1(w)]),{c:'warn',w:2.4,dash:'5 3'})
      .legend([{c:'gas',l:'p² method'},{c:'warn',l:'pressure form, μz at p_r',dash:'5 3'}]).draw();
    const w=Math.max(100,pr/3);
    out.innerHTML=`From ⟦p_r=${f0(pr)}⟧ psia, ⟦m(p_r)=${sci(mOfP(pr),4)}⟧ psi²/cP. For a drawdown to ${f0(w)} psia: exact ⟦\\Delta m=${sci(ex(w),4)}⟧; the p² form (μz at p̄) is off by <b>${f1(e2(w))}%</b> and the pressure form by <b>${f1(e1(w))}%</b>. ⟦\\mu z⟧ at ${f0(pr)} psia is ${f(mu0(pr),4)}.`;
    function f(v,d){return Number(v).toFixed(d)}
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Pseudopressure ⟦m(p)=∫2p′/(μz)dp′⟧ is built from the property table in the repository'));
  addSlider(ctl,S,'pr',{label:'Reservoir pressure p_r',min:600,max:2500,step:10,fmt:v=>f0(v)+' psia'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 13: oil IPR ---- */
function lab13(root){
  const{ctl,plots}=shell(root,'Lab 13','Oil inflow performance: constant PI and Vogel');plots.classList.add('two');
  const S={pr:3500,pb:2500,qt:900,pt:2800,pw:1500,src:'test',k:20,h:40,mu:1.2,B:1.25,re:745,sk:0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Inflow performance relationship',xmin:0,xmax:4000,ymin:0,ymax:4000,xl:'rate q (STB/D)',yl:'flowing pressure p_wf (psia)'});
  const pB=new Plot(plots,{title:'Where the rate goes as drawdown grows',xmin:0,xmax:4000,ymin:0,ymax:100,xl:'flowing pressure p_wf (psia)',yl:'rate as % of constant-PI rate'});
  function curves(){
    const pr=S.pr,pb=Math.min(S.pb,pr);let J;
    if(S.src==='darcy')J=0.00708*S.k*S.h/(S.mu*S.B*(Math.log(S.re/RT.rw)-0.75+S.sk));
    else if(S.pt>=pb)J=S.qt/(pr-S.pt);
    else{const V=x=>1-0.2*x-0.8*x*x;J=S.qt/((pr-pb)+pb/1.8*V(S.pt/pb))}
    const V=x=>1-0.2*x-0.8*x*x,qb=J*(pr-pb),qmax=qb+J*pb/1.8;
    const q=p=>p>=pb?J*(pr-p):qb+J*pb/1.8*V(p/pb),qlin=p=>J*(pr-p);
    return{J,pb,qb,qmax,q,qlin,pr}}
  function upd(){
    S.pt=Math.min(S.pt,S.pr-50);S.pw=Math.min(S.pw,S.pr);const c=curves(),P=linspace(0,c.pr,100);
    pA.set({xmax:Math.max(1000,Math.ceil(c.J*c.pr*1.05/500)*500),ymax:Math.ceil(c.pr/500)*500}).reset().line(P.map(p=>[c.qlin(p),p]),{c:'ink2',w:1.6,dash:'5 4'}).line(P.map(p=>[c.q(p),p]),{c:'accent',w:2.6})
      .hline(c.pb,{c:'gas',dash:'3 3',label:'bubble point',anchor:'end'}).dots([[c.q(S.pw),S.pw]],{c:'warn',r:5});
    if(S.src==='test')pA.dots([[S.qt,S.pt]],{c:'oil',r:5});pA.legend([{c:'ink2',l:'constant PI',dash:'5 4'},{c:'accent',l:'with Vogel below p_b'}]).draw();
    pB.set({xmax:Math.ceil(c.pr/500)*500}).reset().line(P.filter(p=>c.qlin(p)>0).map(p=>[p,100*c.q(p)/c.qlin(p)]),{c:'accent',w:2.4}).draw();
    out.innerHTML=`⟦PI=${f2(c.J)}⟧ STB/D/psi above the bubble point. ⟦q_b=${f0(c.qb)}⟧, ⟦q_{max}=${f0(c.qmax)}⟧ STB/D (constant PI would say ${f0(c.J*c.pr)}). At ⟦p_{wf}=${f0(S.pw)}⟧ psia the rate is <b>${f0(c.q(S.pw))} STB/D</b>, against ${f0(c.qlin(S.pw))} for a constant PI.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Reservoir'));
  addSlider(ctl,S,'pr',{label:'Average pressure p̄_r',min:1500,max:5000,step:10,fmt:v=>f0(v)+' psia'},upd);
  addSlider(ctl,S,'pb',{label:'Bubble point p_b',min:500,max:5000,step:10,fmt:v=>f0(v)+' psia'},upd);
  addSelect(ctl,'ipr-src','Productivity index from',[['test','A flow test'],['darcy','Darcy equation']],S.src,v=>{S.src=v;upd()});
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Flow test point'));
  addSlider(ctl,S,'qt',{label:'Test rate',min:100,max:3000,step:10,fmt:v=>f0(v)+' STB/D'},upd);
  addSlider(ctl,S,'pt',{label:'Test flowing pressure',min:500,max:4900,step:10,fmt:v=>f0(v)+' psia'},upd);
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Darcy inputs (r_w = 0.3 ft)'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:1,max:200,log:1,fmt:v=>(+v.toPrecision(3))+' md'},upd);
  addSlider(ctl,S,'h',{label:'Net pay h',min:10,max:150,step:1,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'sk',{label:'Skin S',min:-3,max:20,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'pw',{label:'Read the rate at p_wf =',min:0,max:5000,step:10,fmt:v=>f0(v)+' psia'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 14: gas deliverability ---- */
const GDATA={
 carmen:{name:'Carmen 11-1 (p̄_r = 2,204 psia)',pr:2204,pw:[1705,1598,1401,1178],q:[4377,4984,5955,6859]},
 ex151:{name:'Example 15.1 data (p̄_r = 4,300 psia)',pr:4300,pw:[4130,3894,3775,3684],q:[1759,3364,4280,4580]}
};
function lab14(root){
  const{ctl,plots}=shell(root,'Lab 14','Gas deliverability: C and n, LIT, and an isochronal test');plots.classList.add('two');
  const S={set:'carmen',fit:'lsq',k:15,skin:1,t1:2};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Back-pressure plot',xlog:1,ylog:1,xmin:1000,xmax:50000,ymin:1e6,ymax:3e7,xl:'rate q (Mscf/D)',yl:'p̄_r² − p_wf² (psia²)'});
  const pB=new Plot(plots,{title:'LIT plot: (p̄_r² − p_wf²)/q against q',xmin:0,xmax:50000,ymin:0,ymax:2000,xl:'rate q (Mscf/D)',yl:'Δ(p²)/q'});
  function pts(){
    if(S.set==='iso'){const P=isoPar({k:S.k,skin:S.skin,t1:S.t1}),R=isochronal(P),q=[...P.q,P.q5];return{pr:P.pi,q:q.slice(0,4),d2:R.kp.slice(0,4).map(p=>P.pi*P.pi-p*p),R,P,ext:{q:P.q5,d2:P.pi*P.pi-R.kp[4]**2}}}
    const G=GDATA[S.set];return{pr:G.pr,q:G.q,d2:G.pw.map(p=>G.pr*G.pr-p*p)}}
  function upd(){
    const D=pts(),pr=D.pr,AOFd=pr*pr-14.7*14.7;let n,C;
    if(S.fit==='two'){n=Math.log(D.q[D.q.length-1]/D.q[0])/Math.log(D.d2[D.d2.length-1]/D.d2[0]);C=D.q[0]/Math.pow(D.d2[0],n)}
    else{const f=cnFit(D.q,D.d2);n=f.n;C=f.C}
    n=clamp(n,0.4,1.05);
    const lit=linfit(D.q,D.d2.map((d,i)=>d/D.q[i])),A=lit.a,B=lit.b,qL=B>0?(-A+Math.sqrt(A*A+4*B*AOFd))/(2*B):AOFd/A,qC=C*Math.pow(AOFd,n);
    const xmin=Math.pow(10,Math.floor(Math.log10(Math.min(...D.q)/2))),xmax=Math.pow(10,Math.ceil(Math.log10(Math.max(qC,qL,...D.q)*1.2)));
    pA.set({xmin,xmax,ymin:Math.pow(10,Math.floor(Math.log10(Math.min(...D.d2)/1.5))),ymax:Math.pow(10,Math.ceil(Math.log10(AOFd*1.3)))}).reset()
      .line([[xmin,Math.pow(xmin/C,1/n)],[xmax,Math.pow(xmax/C,1/n)]],{c:'warn',w:1.8,dash:'5 4'}).hline(AOFd,{c:'ink2',dash:'3 3',label:'p̄_r² − 14.7²',anchor:'end'})
      .dots(D.q.map((q,i)=>[q,D.d2[i]]),{c:'accent',r:4.5}).dots([[qC,AOFd]],{c:'gas',r:6});
    if(D.ext)pA.dots([[D.ext.q,D.ext.d2]],{c:'oil',r:5});
    pA.legend([{c:'accent',l:'test points'},{c:'warn',l:'C and n line',dash:'5 4'}].concat(D.ext?[{c:'oil',l:'extended flow point'}]:[])).draw();
    const qs=linspace(0,Math.max(...D.q)*1.1,40);
    pB.set({xmax:Math.max(...D.q)*1.2,ymax:Math.max(...D.d2.map((d,i)=>d/D.q[i]))*1.3,ymin:0}).reset().dots(D.q.map((q,i)=>[q,D.d2[i]/q]),{c:'accent',r:4.5}).line(qs.map(q=>[q,A+B*q]),{c:'warn',w:2,dash:'5 4'}).draw();
    out.innerHTML=`C and n fit: ⟦n=${n.toFixed(4)}⟧, ⟦C=${sci(C,4)}⟧. Absolute open flow ⟦q_{AOF}=C(\\bar p_r^2-14.7^2)^n⟧ = <b>${f0(qC)}</b> Mscf/D. LIT fit: ⟦A=${f1(A)}⟧, ⟦B=${sci(B,3)}⟧, giving <b>${f0(qL)}</b> Mscf/D.${D.R?` Isochronal test: periods of ${S.t1} hr, extended flow 24 hr at ${f0(D.P.q5)} Mscf/D reaching ${f0(D.R.kp[4])} psia. The stabilised deliverability is ⟦C_{ext}=${sci(D.R.Cn,4)}⟧ giving <b>${f0(D.R.AOF)}</b> Mscf/D.`:''}`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Test data'));
  addSelect(ctl,'gd-set','Data set',[['carmen','Carmen 11-1'],['ex151','Example 15.1 (4,300 psia)'],['iso','Isochronal test, Tosca 7-1 (generated, synthetic)']],S.set,v=>{S.set=v;upd();fillCalc(root)});
  addSelect(ctl,'gd-fit','Fit for C and n',[['lsq','Least squares, all points'],['two','First and last point']],S.fit,v=>{S.fit=v;upd()});
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Isochronal test only: reservoir inputs'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:3,max:100,step:1,fmt:v=>f0(v)+' md'},upd);
  addSlider(ctl,S,'skin',{label:'Skin S',min:-2,max:10,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'t1',{label:'Flow period length',min:1,max:6,step:0.5,fmt:v=>v.toFixed(1)+' hr'},upd);
  ctl.append(out,h('p',{class:'note'},'The isochronal data are generated by the repository code from the gas property table; they are synthetic.'));
  upd();root._u=upd;
}
/* ---- Lab 15: rate decline from a closed reservoir (Fetkovich) ---- */
function lab15(root){
  const{ctl,plots}=shell(root,'Lab 15','Constant-pressure production: type curve and forecast');plots.classList.add('two');
  const S={re:1000,k:50,dp:1500,h:40};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Decline-curve type curve',xlog:1,ylog:1,xmin:1e-4,xmax:10,ymin:1e-3,ymax:30,xl:'t_Dd',yl:'q_Dd'});
  const pB=new Plot(plots,{title:'Rate forecast for the well',xlog:1,xmin:0.01,xmax:3000,ymin:0,ymax:1000,xl:'time (days)',yl:'rate q (STB/D)'});
  const FIX={phi:0.18,mu:1.5,ct:1.2e-5,B:1.25,rw:0.3};
  const FAM=[10,30,100,300,1000,1e4];
  const cache={};function curve(reD){if(cache[reD])return cache[reD];const T=lgs(1e-6,1e6,70);return cache[reD]=T.map(t=>fetk(t,reD)).filter(p=>p[1]>1e-6&&p[0]>1e-5)}
  function upd(){
    const reD=S.re/FIX.rw;
    pA.reset();FAM.forEach(r=>pA.line(curve(r),{c:'ink2',w:1,op:.4,noPin:1}));
    const cur=curve(reD);pA.line(cur,{c:'warn',w:2.6}).line(lgs(1e-4,10,40).map(t=>[t,Math.exp(-t)]),{c:'accent',w:1.6,dash:'5 3'}).legend([{c:'warn',l:'r_eD = '+f0(reD)},{c:'accent',l:'e^(−t_Dd)',dash:'5 3'}]).draw();
    const kh=S.k*S.h,qf=kh*S.dp/(141.2*FIX.mu*FIX.B),th=FIX.phi*FIX.mu*FIX.ct*FIX.rw**2/(0.0002637*S.k);   /* hours per unit t_D */
    const Td=lgs(0.01,3000,70),qd=Td.map(d=>Math.max(0,qf*qdCP(d*24/th,{outer:'closed',reD}))),Qd=Td.map(d=>qf*QdCP(d*24/th,{outer:'closed',reD})*th/24);
    const PV=Math.PI*(S.re*S.re-FIX.rw**2)*S.h*FIX.phi/5.615,Nmax=PV*FIX.ct*S.dp/FIX.B;
    const qmax=Math.ceil(Math.max(...qd)*1.1/100)*100||100;
    pB.set({ymax:qmax,xmax:3000}).reset().line(Td.map((d,i)=>[d,qd[i]]),{c:'accent',w:2.6}).draw();
    const ok=Td.map((d,i)=>i).filter(i=>qd[i]>2e-3*qd[0]),i1=ok[ok.length-1],i0=Math.max(0,i1-8),D=Math.log(qd[i0]/qd[i1])/(Td[i1]-Td[i0]);
    out.innerHTML=`Initial rate scale ⟦kh\\Delta p/(141.2\\mu B)=${f0(qf)}⟧ STB/D. Pore volume ${f2(PV/1e6)} MMRB, so the reservoir can give ⟦N_{pi}=c_tV_p\\Delta p/B⟧ = <b>${f0(Nmax)}</b> STB. Late exponential decline ⟦D_i≈${sci(D,3)}⟧ per day. Cumulative at 3,000 days: ${f0(Qd[69])} STB (${f1(100*Qd[69]/Nmax)}% of N<sub>pi</sub>).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Oil well held at constant flowing pressure (φ = 0.18, μ = 1.5 cp, c_t = 1.2×10⁻⁵ 1/psi, B = 1.25, r_w = 0.3 ft)'));
  addSlider(ctl,S,'re',{label:'Drainage radius r_e',min:200,max:5000,log:1,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'k',{label:'Permeability k',min:1,max:500,log:1,fmt:v=>(+v.toPrecision(3))+' md'},upd);
  addSlider(ctl,S,'h',{label:'Net pay h',min:10,max:150,step:1,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'dp',{label:'Drawdown p̄ − p_wf',min:100,max:4000,step:10,fmt:v=>f0(v)+' psi'},upd);
  ctl.append(out);upd();root._u=upd;
}
