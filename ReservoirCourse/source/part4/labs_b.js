/* ============ LABS 7-10 ============ */
/* ---- Lab 7: boundaries (the drawdown data against a model) ---- */
const DDS=(()=>{const idx=[];let last=-1;for(let i=0;i<DRAW.t.length;i++){const l=Math.log10(DRAW.t[i]);if(l-last>=0.025||i===DRAW.t.length-1){idx.push(i);last=l}}return idx})();
const DDT=DDS.map(i=>DRAW.t[i]),DDP=DDS.map(i=>DRAW.dp[i]);
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Reservoir boundaries: matching the drawdown');plots.classList.add('two');
  const S={k:74.2,S:2.4,C:0.0034,re:1275,outer:'closed'};const out=h('div',{class:'out'});
  const ddd=bourdet(DRAW.t,DRAW.dp,0.2),DDD=DDS.map(i=>ddd[i]);
  const pA=new Plot(plots,{title:'Drawdown data and model, log–log (synthetic test data)',xlog:1,ylog:1,xmin:0.001,xmax:1000,ymin:1,ymax:1000,xl:'time (hr)',yl:'Δp and Δp′ (psi)'});
  const pB=new Plot(plots,{title:'Late drawdown: pressure against time (linear)',xmin:0,xmax:500,ymin:3750,ymax:4000,xl:'time (hr)',yl:'p_wf (psia)'});
  const T=lgs(0.003,500,56);
  function mdl(t){const CD=CDof(S.C,RT.phi,RT.ct,RT.h,RT.rw),o={CD,S:S.S,outer:S.outer,reD:S.re/RT.rw},tD=KF.tD(S.k,t,RT.phi,RT.mu,RT.ct,RT.rw),f=KF.dp(RT.q,RT.B,RT.mu,S.k,RT.h);return[f*pdWell(tD,o),f*dpdWell(tD,o)]}
  function upd(){
    const M=T.map(t=>[t,...mdl(t)]);
    pA.reset().dots(DDT.map((t,i)=>[t,DDP[i]]).filter((p,i)=>i%2===0),{c:'accent',r:2.4}).dots(DDT.map((t,i)=>[t,DDD[i]]).filter((p,i)=>p[1]>0&&i%2===0),{c:'warn',r:2.4})
      .line(M.map(p=>[p[0],p[1]]),{c:'accent',w:2}).line(M.map(p=>[p[0],p[2]]),{c:'warn',w:2,dash:'5 3'}).legend([{c:'accent',l:'Δp'},{c:'warn',l:'Δp′',dash:'5 3'}]).draw();
    const TL=linspace(60,500,40);pB.reset().dots(DRAW.t.map((t,i)=>[t,RT.pi-DRAW.dp[i]]).filter((p,i)=>i%6===0&&p[0]>=60),{c:'accent',r:2.6}).line(TL.map(t=>[t,RT.pi-mdl(t)[0]]),{c:'warn',w:2.2}).draw();
    let ss=0,n=0;DDT.forEach((t,i)=>{if(t>=0.01){ss+=(mdl(t)[0]-DDP[i])**2;n++}});const rms=Math.sqrt(ss/n);
    const A=Math.PI*S.re*S.re/43560,PV=Math.PI*S.re*S.re*RT.h*RT.phi/5.615,msl=0.23395*RT.q*RT.B/(PV*RT.ct);
    out.innerHTML=`Mismatch (RMS pressure) <b>${f2(rms)} psi</b>. ${S.outer==='infinite'?'An infinite reservoir has no boundary, so the late pressure keeps falling on a straight semilog line.':`Drainage radius ${f0(S.re)} ft is <b>${f1(A)} acres</b> and holds ${f2(PV/1e6)} MMRB of pore volume. In pseudosteady state ⟦dp/dt=-0.23395\\,qB/(c_tV_p)=${f3(msl)}⟧ psi/hr.`}`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Model parameters. Start from the default and adjust until both curves follow the data.'));
  addSelect(ctl,'bd-outer','Outer boundary',[['infinite','None (infinite)'],['closed','Closed circle (no flow)'],['cp','Constant-pressure circle']],S.outer,v=>{S.outer=v;upd();fillCalc(root)});
  addSlider(ctl,S,'k',{label:'Permeability k',min:30,max:150,step:0.1,fmt:v=>v.toFixed(1)+' md'},upd);
  addSlider(ctl,S,'S',{label:'Skin S',min:-2,max:8,step:0.05,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'C',{label:'Wellbore storage C',min:0.0005,max:0.03,log:1,fmt:v=>(+v.toPrecision(3))+' bbl/psi'},upd);
  addSlider(ctl,S,'re',{label:'Outer radius r_e',min:300,max:5000,log:1,fmt:v=>f0(v)+' ft'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 8: superposition and a sealing fault ---- */
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Superposition in time, and a sealing fault as an image well');plots.classList.add('two');
  const S={k:74,S:2,q1:400,q2:600,q3:0,t1:50,t2:100,L:0,mode:'steps'};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate history',xmin:0,xmax:300,ymin:0,ymax:800,xl:'time (hr)',yl:'rate (STB/D)'});
  const pB=new Plot(plots,{title:'Bottomhole pressure from superposition',xmin:0,xmax:300,ymin:3500,ymax:4250,xl:'time (hr)',yl:'p_wf (psia)'});
  const sched=()=>S.mode==='single'?[[0,S.q1]]:S.mode==='bu'?[[0,S.q1],[S.t1,-S.q1]]:[[0,S.q1],[S.t1,S.q2-S.q1],[S.t2,S.q3-S.q2]];
  const dpD=(t,L)=>{const tD=KF.tD(S.k,t,RT.phi,RT.mu,RT.ct,RT.rw);return pDLine(tD,1)+S.S+(L>0?pDLine(tD,2*L/RT.rw):0)};
  const p=(t,L)=>{let s=0;for(const[tj,dq]of sched())if(t>tj)s+=dq*dpD(t-tj,L);return RT.pi-KF.dp(1,RT.B,RT.mu,S.k,RT.h)*s};
  const qAt=t=>{let q=0;for(const[tj,dq]of sched())if(t>=tj)q+=dq;return q};
  function upd(){
    if(S.t2<S.t1+10)S.t2=S.t1+10;const T=linspace(0.02,300,260),T2=lgs(0.02,300,10);
    pA.reset().line(linspace(0,300,601).map(t=>[t,qAt(t)]),{c:'accent',w:2.4}).draw();
    const base=T.map(t=>[t,p(t,0)]),withF=T.map(t=>[t,p(t,S.L)]);
    pB.reset();if(S.L>0)pB.line(base,{c:'ink2',w:1.4,dash:'4 3',noPin:1});pB.line(withF,{c:'accent',w:2.4}).legend(S.L>0?[{c:'ink2',l:'no fault',dash:'4 3'},{c:'accent',l:'fault at '+f0(S.L)+' ft'}]:[{c:'accent',l:'no fault'}]).draw();
    const m=KF.m(1,RT.B,RT.mu,S.k,RT.h)*S.q1,tf=S.L>0?948*RT.phi*RT.mu*RT.ct*(2*S.L)**2/S.k:0;
    out.innerHTML=`First-rate semilog slope ⟦m=162.6qB\\mu/(kh)=${f1(m)}⟧ psi/cycle.${S.L>0?` The fault is felt once ⟦r_{inv}\\approx2L⟧, at about <b>${fmtDur(tf)}</b>. After that, a single-rate drawdown has ⟦2m=${f1(2*m)}⟧ psi/cycle.`:' Add a fault to see the slope double.'} Pressure at 300 hr: <b>${f1(p(300,S.L))} psia</b>.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Rate schedule'));
  addSelect(ctl,'sp-mode','Schedule',[['single','One rate'],['bu','Rate, then shut in'],['steps','Three rates']],S.mode,v=>{S.mode=v;upd()});
  addSlider(ctl,S,'q1',{label:'First rate q₁',min:100,max:800,step:10,fmt:v=>f0(v)+' STB/D'},upd);
  addSlider(ctl,S,'t1',{label:'Change at t₁',min:10,max:200,step:1,fmt:v=>f0(v)+' hr'},upd);
  addSlider(ctl,S,'q2',{label:'Second rate q₂ (three rates)',min:0,max:800,step:10,fmt:v=>f0(v)+' STB/D'},upd);
  addSlider(ctl,S,'t2',{label:'Second change at t₂',min:20,max:250,step:1,fmt:v=>f0(v)+' hr'},upd);
  addSlider(ctl,S,'q3',{label:'Third rate q₃ (three rates)',min:0,max:800,step:10,fmt:v=>f0(v)+' STB/D'},upd);
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Boundary and reservoir'));
  addSlider(ctl,S,'L',{label:'Distance to a sealing fault (0 = none)',min:0,max:1500,step:10,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'k',{label:'Permeability k',min:10,max:300,step:1,fmt:v=>f0(v)+' md'},upd);
  addSlider(ctl,S,'S',{label:'Skin S',min:-3,max:10,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out,h('p',{class:'note'},'Uses the line-source solution with the reference fluid and rock (h = 50 ft, φ = 0.19, μ = 1.9 cp, c_t = 3.2×10⁻⁵ 1/psi, p_i = 4,250 psia). Rates are surface rates.'));
  upd();root._u=upd;
}
/* ---- Lab 9: buildup analysis ---- */
function lab9(root){
  const{ctl,plots}=shell(root,'Lab 9','Buildup analysis: Horner, MDH and equivalent time');plots.classList.add('two');
  const S={tp:500,t1:2,t2:20,plot:'horner'};const out=h('div',{class:'out'});
  const pwf0=BUILD.p[0],DP=BUILD.p.map(p=>p-pwf0);
  const pA=new Plot(plots,{title:'Shut-in pressure (synthetic test data)',xlog:1,xmin:1,xmax:1e4,ymin:3800,ymax:4300,xl:'Horner ratio (t_p + Δt) / Δt',yl:'p_ws (psia)'});
  const pB=new Plot(plots,{title:'Log–log: Δp and derivative against equivalent time',xlog:1,ylog:1,xmin:0.001,xmax:200,ymin:1,ymax:1000,xl:'shut-in time Δt (hr)',yl:'Δp and Δp′ (psi)'});
  const pts=BUILD.dt.map((d,i)=>({d,p:BUILD.p[i],dp:DP[i]})).filter(x=>x.d>0);
  function upd(){
    if(S.t2<S.t1*1.4)S.t2=S.t1*1.4;
    const X=S.plot==='horner'?d=>(S.tp+d)/d:d=>d;
    pA.set(S.plot==='horner'?{xmin:1,xmax:1e4,xrev:0,xl:'Horner ratio (t_p + Δt) / Δt',title:'Horner plot'}:{xmin:0.01,xmax:200,xl:'shut-in time Δt (hr)',title:'MDH plot'}).reset();
    const win=pts.filter(x=>x.d>=S.t1&&x.d<=S.t2);
    pA.dots(pts.filter((x,i)=>i%2===0).map(x=>[X(x.d),x.p]),{c:'ink2',r:2.2}).dots(win.map(x=>[X(x.d),x.p]),{c:'accent',r:3});
    let txt='Too few points in the window.',m=0;
    if(win.length>3){
      const f=linfit(win.map(x=>Math.log10(X(x.d))),win.map(x=>x.p));m=Math.abs(f.b);
      const k=162.6*RT.q*RT.mu*RT.B/(m*RT.h),sign=S.plot==='horner'?1:-1;
      const lo=S.plot==='horner'?1:0.01,hi=S.plot==='horner'?1e4:200;
      pA.line([[lo,f.a+f.b*Math.log10(lo)],[hi,f.a+f.b*Math.log10(hi)]],{c:'warn',w:1.8,dash:'5 4'});
      const p1=f.a+f.b*Math.log10(X(1)),ps=S.plot==='horner'?f.a:null,Sk=1.151*((p1-pwf0)/m-Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))+3.2275);
      txt=`Window ${fmtDur(S.t1)} to ${fmtDur(S.t2)}. Slope <b>${f2(m)}</b> psi/cycle gives ⟦k=162.6qB\\mu/(mh)⟧ = <b>${f1(k)}</b> md. The line gives ⟦p_{1hr}=${f1(p1)}⟧ psia, so ⟦S=1.151[(p_{1hr}-p_{wf})/m-\\log(k/\\phi\\mu c_tr_w^2)+3.2275]⟧ = <b>${f2(Sk)}</b>.${ps!==null?` Extrapolating to a ratio of 1 gives ⟦p^*=${f1(ps)}⟧ psia.`:''}`}
    pA.legend([{c:'accent',l:'points in window'},{c:'warn',l:'straight line',dash:'5 4'}]).draw();
    const ta=pts.map(x=>S.tp*x.d/(S.tp+x.d)),dd=bourdet(pts.map(x=>x.d),pts.map(x=>x.dp),0.15),da=bourdet(ta,pts.map(x=>x.dp),0.15);
    pB.reset().line(pts.map(x=>[x.d,x.dp]),{c:'accent',w:2.2}).line(pts.map((x,i)=>[x.d,dd[i]]).filter(p=>p[1]>0),{c:'ink2',w:1.6,dash:'3 3'}).line(pts.map((x,i)=>[x.d,da[i]]).filter(p=>p[1]>0),{c:'warn',w:2.2,dash:'5 3'})
      .legend([{c:'accent',l:'Δp'},{c:'ink2',l:'derivative on Δt',dash:'3 3'},{c:'warn',l:'derivative on equivalent time',dash:'5 3'}]).draw();
    out.innerHTML=txt;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Data: 120 hr of buildup after 500 hr at 409 STB/D. Last flowing pressure 3,809.0 psia.'));
  addSelect(ctl,'bu-plot','Plot',[['horner','Horner'],['mdh','Miller–Dyes–Hutchinson']],S.plot,v=>{S.plot=v;upd()});
  addSlider(ctl,S,'tp',{label:'Producing time t_p',min:50,max:3000,step:10,fmt:v=>f0(v)+' hr'},upd);
  addSlider(ctl,S,'t1',{label:'Window starts at Δt =',min:0.05,max:60,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  addSlider(ctl,S,'t2',{label:'Window ends at Δt =',min:0.1,max:120,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 10: fractured wells ---- */
const FZ={q:200,B:1.2,mu:0.8,h:50,phi:0.08,ct:1.5e-5,rw:0.3};
function lab10(root){
  const{ctl,plots}=shell(root,'Lab 10','A fractured well: ½ and ¼ slopes and geometrical skin');plots.classList.add('two');
  const S={k:0.5,xf:250,kfw:200,show:'ic'};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Log–log diagnostic (synthetic well)',xlog:1,ylog:1,xmin:0.01,xmax:1e5,ymin:1,ymax:1000,xl:'time (hr)',yl:'Δp and Δp′ (psi)'});
  const pB=new Plot(plots,{title:'Pressure against √t: linear flow is a straight line',xmin:0,xmax:20,ymin:0,ymax:100,xl:'√t (hr^½)',yl:'Δp (psi)'});
  const dpd=(fn,tD)=>{const e=0.05;return(fn(tD*Math.exp(e))-fn(tD*Math.exp(-e)))/(2*e)};
  function upd(){
    const f=KF.dp(FZ.q,FZ.B,FZ.mu,S.k,FZ.h),T=lgs(0.01,1e5,90),tD=t=>0.0002637*S.k*t/(FZ.phi*FZ.mu*FZ.ct*S.xf*S.xf),fn=S.show==='ic'?pDfracIC:pDfracUF;
    const lin=t=>4.06*FZ.q*FZ.B/(FZ.h*S.xf)*Math.sqrt(FZ.mu*t/(S.k*FZ.phi*FZ.ct)),bm=44.11*FZ.q*FZ.B*FZ.mu/(FZ.h*Math.sqrt(S.kfw)*Math.pow(FZ.phi*FZ.mu*FZ.ct*S.k,0.25)),bil=t=>bm*Math.pow(t,0.25);
    const P=T.map(t=>[t,f*fn(tD(t)),f*dpd(fn,tD(t))]),Sg=S.show==='ic'?-Math.log(S.xf/(2.015*FZ.rw)):-Math.log(S.xf/(2.718*FZ.rw));
    const top=Math.pow(10,Math.ceil(Math.log10(Math.max(...P.map(p=>p[1]))*1.5)));
    pA.set({ymax:Math.max(100,top),ymin:Math.max(0.01,top/1e5)}).reset().line(T.map(t=>[t,lin(t)]),{c:'gas',w:1.2,dash:'3 3'}).line(T.map(t=>[t,bil(t)]),{c:'oil',w:1.2,dash:'3 3'})
      .line(P.map(p=>[p[0],p[1]]),{c:'accent',w:2.6}).line(P.map(p=>[p[0],p[2]]),{c:'warn',w:2.2,dash:'5 3'})
      .legend([{c:'accent',l:'Δp'},{c:'warn',l:'Δp′',dash:'5 3'},{c:'gas',l:'linear-flow line (½ slope)',dash:'3 3'},{c:'oil',l:'bilinear-flow line (¼ slope)',dash:'3 3'}]).draw();
    const ts=linspace(0,Math.sqrt(40),50);const ymax=Math.max(10,Math.ceil(f*fn(tD(40))*1.1/10)*10);
    pB.set({ymax,xmax:Math.sqrt(40)}).reset().line(ts.filter(s=>s>0).map(s=>[s,f*fn(tD(s*s))]),{c:'accent',w:2.4}).line(ts.map(s=>[s,lin(s*s)]),{c:'gas',w:1.4,dash:'4 3'}).draw();
    const FCD=S.kfw/(S.k*S.xf);
    out.innerHTML=`⟦F_{CD}=k_fw_f/(kx_f)=${f1(FCD)}⟧. Geometrical skin ⟦S_G=${f2(Sg)}⟧, equivalent radius ⟦r_{we}=${S.show==='ic'?'x_f/2.015':'x_f/2.718'}=${f1(S.xf/(S.show==='ic'?2.015:2.718))}⟧ ft. IARF needs ⟦t_{Dxf}\\gtrsim2⟧, at about <b>${fmtDur(2*FZ.phi*FZ.mu*FZ.ct*S.xf*S.xf/(0.0002637*S.k))}</b>. The early derivative is half of Δp (linear flow); on the bilinear line it is one quarter.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Well: q = 200 STB/D, h = 50 ft, φ = 0.08, μ = 0.8 cp, c_t = 1.5×10⁻⁵ 1/psi, B = 1.2 RB/STB (synthetic)'));
  addSelect(ctl,'fr-model','Fracture model',[['ic','Infinite conductivity'],['uf','Uniform flux']],S.show,v=>{S.show=v;upd()});
  addSlider(ctl,S,'k',{label:'Matrix permeability k',min:0.02,max:5,log:1,fmt:v=>(+v.toPrecision(3))+' md'},upd);
  addSlider(ctl,S,'xf',{label:'Half-length x_f',min:50,max:600,step:5,fmt:v=>f0(v)+' ft'},upd);
  addSlider(ctl,S,'kfw',{label:'Fracture conductivity k_f w_f',min:5,max:20000,log:1,fmt:v=>f0(v)+' md·ft'},upd);
  ctl.append(out,h('p',{class:'note'},'The two coloured straight lines are the linear-flow and bilinear-flow asymptotes. The curves are the infinite-conductivity or uniform-flux solutions, which have no bilinear regime; the bilinear line shows where a finite-conductivity fracture would run along it when the conductivity is low.'));
  upd();root._u=upd;
}
