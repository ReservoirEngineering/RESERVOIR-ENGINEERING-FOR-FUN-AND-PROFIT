/* ============ LABS 7-8: gas deliverability test and gas well decline (synthetic well) ============ */
/* ---- Lab 7: four-point flow-after-flow test on a synthetic well ---- */
const GT0={pr:2500,err:1,qmax:12000};
function gtRun(S){
  const aof=aofHoup(S.pr,FAF0.a,FAF0.b),qm=Math.min(S.qmax,0.92*aof),q=[0.25,0.5,0.75,1].map(x=>x*qm);
  const d=fafData({pr:S.pr,a:FAF0.a,b:FAF0.b,q,scat:FAF0.scat},S.err),fit=fafFit(d);
  const bad=!(fit.a>0&&fit.b>0),aH=aofHoup(S.pr,Math.max(fit.a,1e-3),Math.max(fit.b,0)),aR=aofRS(fit.C,fit.n,S.pr);
  return{aof,qm,d,fit,bad,aH,aR};
}
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Four-point test: Houpeurt and Rawlins–Schellhardt (synthetic well)');plots.classList.add('two');
  const S={...GT0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Houpeurt plot: (p_r² − p_wf²)/q against q',xmin:0,xmax:14000,ymin:0,ymax:600,xl:'rate q, Mscf/D',yl:'Δp²/q, psi²/(Mscf/D)'});
  const pB=new Plot(plots,{title:'Rawlins–Schellhardt plot (log–log)',xmin:1e5,xmax:1e7,ymin:1e3,ymax:1e5,xlog:1,ylog:1,xl:'p_r² − p_wf², psi²',yl:'rate q, Mscf/D'});
  const pC=new Plot(plots,{title:'Inflow performance',xmin:0,xmax:30,ymin:0,ymax:3000,xl:'rate, MMscf/D',yl:'flowing pressure, psia'});
  function upd(){
    const R=gtRun(S),{d,fit}=R,pr=S.pr,aT=FAF0.a,bT=FAF0.b,Dmax=pr*pr-AOFpsi*AOFpsi;
    const xm=niceMax(Math.max(R.qm,1)*1.15,[1,2,5,10]);
    const hy=Math.max(...d.map(r=>r.dp2/r.q),aT+bT*xm)*1.15;
    pA.set({xmax:xm,ymax:niceMax(hy,[1,2,2.5,5,10])});
    pA.reset().line([[0,aT],[xm,aT+bT*xm]],{c:'ink2',w:1.6,dash:'5 4',noPin:1}).line([[0,fit.a],[xm,fit.a+fit.b*xm]],{c:'accent',w:2.4}).dots(d.map(r=>[r.q,r.dp2/r.q]),{c:'warn',r:5.5})
      .text(xm*0.03,aT*0.75,'dashed: true well',{c:'ink2',size:10.5}).draw();
    const gx=lgs(Math.max(d[0].dp2*0.5,1e4),Dmax*1.1,30),qT=x=>(-aT+Math.sqrt(aT*aT+4*bT*x))/(2*bT);
    const yMax=Math.pow(10,Math.ceil(Math.log10(Math.max(R.aR,R.aH,R.aof)*1.1)));
    pB.set({xmin:Math.pow(10,Math.floor(Math.log10(d[0].dp2*0.5))),xmax:Math.pow(10,Math.ceil(Math.log10(Dmax*1.05))),ymin:Math.pow(10,Math.floor(Math.log10(d[0].q*0.7))),ymax:yMax});
    pB.reset().line(gx.map(x=>[x,qT(x)]),{c:'ink2',w:1.6,dash:'5 4',noPin:1}).line([[d[0].dp2*0.6,rsQ(fit.C,fit.n,d[0].dp2*0.6)],[Dmax,R.aR]],{c:'accent',w:2.4}).dots(d.map(r=>[r.dp2,r.q]),{c:'warn',r:5.5})
      .vline(Dmax,{c:'ink2',dash:'2 3'}).dots([[Dmax,R.aR]],{c:'accent',r:5}).text(Dmax*0.9,R.aR*1.5,'AOF (fit)',{c:'accent',size:11,anchor:'end'}).draw();
    const Q=linspace(0,Math.max(R.aof,R.aH,R.aR)*1.02,70),mm=1000,pw=(f)=>Q.map(q=>[q/mm,f(q)]);
    pC.set({xmax:niceMax(Math.max(R.aof,R.aH,R.aR)/mm*1.05,[1,2,2.5,5,10]),ymax:niceMax(pr*1.05,[1,2,2.5,5,10])});
    pC.reset().line(pw(q=>pwfHoup(pr,aT,bT,q)),{c:'ink2',w:1.6,dash:'5 4',noPin:1}).line(pw(q=>pwfHoup(pr,Math.max(fit.a,1e-3),Math.max(fit.b,0),q)),{c:'accent',w:2.4})
      .line(pw(q=>{const x=Math.pow(q/fit.C,1/fit.n);return Math.sqrt(Math.max(pr*pr-x,0))}),{c:'oil',w:2,dash:'6 4'}).dots(d.map(r=>[r.q/mm,r.pwf]),{c:'warn',r:5.5})
      .text(0.4,pr*0.13,'solid: Houpeurt',{c:'ink2',size:10.5}).text(0.4,pr*0.05,'dashed: R–S fit',{c:'ink2',size:10.5}).draw();
    out.innerHTML=`Test rates ⟦${d.map(r=>f0(r.q)).join(', ')}⟧ Mscf/D. Houpeurt fit: ⟦a=${f1(fit.a)}⟧, ⟦b=${f4(fit.b)}⟧, so the open flow is <b>${f0(R.aH)}</b> Mscf/D. Rawlins–Schellhardt fit: ⟦n=${f3(fit.n)}⟧, ⟦C=${f4(fit.C)}⟧, open flow <b>${f0(R.aR)}</b> Mscf/D. True well: ⟦a=${f1(aT)}⟧, ⟦b=${f4(bT)}⟧, open flow ${f0(R.aof)} Mscf/D.${R.bad?' With this scatter one coefficient comes out negative, so the quadratic form is not supported by the data.':''}`;
  }
  const hs={},sl=(k,o)=>hs[k]=addSlider(ctl,S,k,o,upd);
  sl('pr',{label:'Average reservoir pressure',min:1500,max:3500,step:50,fmt:v=>f0(v)+' psia'});
  sl('err',{label:'Scatter on flowing pressure (fixed pattern)',min:0,max:3,step:0.1,fmt:v=>f1(v)+' %'});
  sl('qmax',{label:'Largest test rate (others at 25, 50, 75 %)',min:4000,max:20000,step:500,fmt:v=>f0(v)+' Mscf/D'});
  addPresets(ctl,[{name:'Exact data',v:{pr:2500,err:0,qmax:12000}},{name:'1 % scatter',v:{...GT0}},{name:'Low rates only',v:{pr:2500,err:1,qmax:5000}}],p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  ctl.append(out,h('p',{class:'note'},'The well and its test are synthetic. The laminar coefficient comes from k = 15 md, h = 40 ft, T = 640 °R, μ = 0.02 cP, z = 0.90, r_e = 1,500 ft, r_w = 0.30 ft, S = 0, and the turbulence coefficient is b = 0.005625. The scatter is a fixed pattern applied to the flowing pressures.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 8: gas well decline with a non-Darcy term (illustrative inputs) ---- */
const GD0={qi:10,Gmax:6,fB:0.4,qab:0.5};
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Gas well decline: the non-Darcy term and material balance (illustrative)');plots.classList.add('two');
  const S={...GD0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time',xmin:0,xmax:5,ymin:0.1,ymax:100,ylog:1,xl:'time, years',yl:'rate, MMscf/D'});
  const pB=new Plot(plots,{title:'Nominal decline against time',xmin:0,xmax:5,ymin:0,ymax:2,xl:'time, years',yl:'D(t), per year'});
  const pC=new Plot(plots,{title:'Rate against cumulative production',xmin:0,xmax:6,ymin:0,ymax:10,xl:'cumulative, Bscf',yl:'rate, MMscf/D'});
  function upd(){
    const G=gasDecl({qi:S.qi,fB:S.fB,Gmax:S.Gmax}),tab=G.tOf(S.qab),tm=niceMax(tab*1.05),T=tgrid(tm,100),Q=T.map(t=>G.qOf(t));
    const Dn=q=>YR/(G.Gm*(G.A+2*G.B*q)),De=Dn(S.qi),Dl=Dn(1e-9),yr=decades(S.qab*0.6,S.qi*1.3);
    pA.set({xmax:tm,...yr});
    pA.reset().line(T.map((t,i)=>[t,Q[i]]),{c:'accent',w:2.8}).line(T.map(t=>[t,S.qi*Math.exp(-De*t)]),{c:'ink2',w:1.5,dash:'5 4',noPin:1}).line(T.map(t=>[t,S.qab*Math.exp(Dl*(tab-t))]),{c:'warn',w:1.5,dash:'2 3',noPin:1})
      .hline(S.qab,{c:'warn',dash:'4 3'}).text(tm*0.98,S.qab*1.5,'economic limit',{c:'warn',size:10.5,anchor:'end'}).text(tm*0.98,S.qi*2.4,'dashed: early decline',{c:'ink2',size:10.5,anchor:'end'}).text(tm*0.98,S.qi*1.7,'dotted: late decline',{c:'ink2',size:10.5,anchor:'end'}).draw();
    pB.set({xmax:tm,ymax:niceMax(Math.max(Dl,De)*1.15,[1,2,2.5,5,10])});
    pB.reset().line(T.map((t,i)=>[t,Dn(Q[i])]),{c:'accent',w:2.8}).hline(Dl,{c:'warn',dash:'2 3',label:'late (Darcy) decline',anchor:'end'}).draw();
    const Gp=Q.map(q=>G.GpOf(q)/1000);
    pC.set({xmax:niceMax(S.Gmax*1.02,[1,2,2.5,5,10]),ymax:niceMax(S.qi*1.1,[1,2,2.5,5,10])});
    pC.reset().line(Gp.map((g,i)=>[g,Q[i]]),{c:'accent',w:2.8}).line([[0,S.qi],[S.Gmax,0]],{c:'ink2',w:1.4,dash:'5 4',noPin:1}).dots([[0,S.qi]],{c:'accent',r:4}).draw();
    const G0=gasDecl({qi:S.qi,fB:0,Gmax:S.Gmax});
    out.innerHTML=`Initial nominal decline ⟦${f3(De)}⟧ per year, rising to ⟦${f3(Dl)}⟧ per year as the rate falls (ratio ⟦${f2(Dl/De)}⟧). The limit of ⟦${f2(S.qab)}⟧ MMscf/D is reached after <b>${f2(tab)}</b> years with ⟦${f2(G.GpOf(S.qab)/1000)}⟧ Bscf produced. With no non-Darcy term the same well takes ⟦${f2(G0.tOf(S.qab))}⟧ years (⟦D=${f3(G0.A?YR/(G0.Gm*G0.A):0)}⟧ per year).`;
  }
  const hs={},sl=(k,o)=>hs[k]=addSlider(ctl,S,k,o,upd);
  sl('qi',{label:'Initial rate q_i',min:1,max:50,log:1,fmt:v=>f1(v)+' MMscf/D'});
  sl('Gmax',{label:'Producible gas to the flowing pressure',min:1,max:30,step:0.5,fmt:v=>f1(v)+' Bscf'});
  sl('fB',{label:'Non-Darcy share of the initial drawdown',min:0,max:0.9,step:0.01,fmt:v=>f0(100*v)+' %'});
  sl('qab',{label:'Economic limit q_ab',min:0.05,max:5,log:1,fmt:v=>f2(v)+' MMscf/D'});
  addPresets(ctl,[{name:'Darcy flow only',v:{...GD0,fB:0}},{name:'40 % non-Darcy',v:{...GD0}},{name:'80 % non-Darcy',v:{...GD0,fB:0.8}}],p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  ctl.append(out,h('p',{class:'note'},'Illustrative inputs. Volumetric reservoir, constant flowing pressure, constant z, with the drawdown falling in proportion to cumulative production. The drawdown at the start is the unit of pressure.'));upd();root._u=upd;root._S=S;
}
