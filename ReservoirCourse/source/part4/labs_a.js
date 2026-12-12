/* ============ LABS 1-5 ============ */
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3);
/* reference test: the drawdown and buildup problem (synthetic test data supplied with the problem) */
const RT={pi:4250,phi:0.19,ct:3.2e-5,h:50,q:409,rw:0.3,B:1.35,mu:1.9,tp:500};
const DDN=DD.t.findIndex(v=>v>=500);                       /* index of the shut-in point */
const DRAW={t:DD.t.slice(1,DDN+1),dp:DD.p.slice(1,DDN+1).map(p=>RT.pi-p)};
const BUILD={dt:BU.dt,p:BU.p,pwf0:BU.pwf0};                /* generated buildup (ddbu_generate.py), 500 hr at 409 STB/D then shut in */
/* buildup analysis shared by Lab 9, the checks and the worked example */
const buPts=()=>BUILD.dt.map((d,i)=>({d,p:BUILD.p[i],dp:BUILD.p[i]-BUILD.pwf0}));
function buDeriv(tp=RT.tp){const P=buPts(),t=P.map(x=>x.d),dp=P.map(x=>x.dp),ta=t.map(d=>tp*d/(tp+d));
  const a=bourdet(t,dp,0.1),b=bourdet(ta,dp,0.1);a[a.length-1]=NaN;b[b.length-1]=NaN;return{P,t,dp,ta,dT:a,dA:b}}
function buFit(t1,t2,tp=RT.tp){const P=buPts().filter(x=>x.d>=t1&&x.d<=t2);
  const f=linfit(P.map(x=>Math.log10((tp+x.d)/x.d)),P.map(x=>x.p)),m=Math.abs(f.b),k=162.6*RT.q*RT.mu*RT.B/(m*RT.h);
  const p1=f.a+f.b*Math.log10(tp+1),S=1.151*((p1-BUILD.pwf0)/m-Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))+3.2275);
  return{n:P.length,m,k,ps:f.a,p1,S}}
/* flattest stretch of the equivalent-time derivative: longest window, at least one log cycle, with max/min within 10% */
function buRadial(tp=RT.tp,tol=1.10){const D=buDeriv(tp),n=D.t.length;let best={span:0,i:0,j:0};
  for(let i=2;i<n-2;i++){if(!(D.dA[i]>0))continue;let lo=D.dA[i],hi=D.dA[i],j=i;
    for(let q=i+1;q<n-2;q++){const v=D.dA[q];if(!(v>0))break;lo=Math.min(lo,v);hi=Math.max(hi,v);if(hi/lo>tol)break;j=q}
    const span=Math.log(D.t[j]/D.t[i]);if(span>best.span)best={span,i,j}}
  const lv=D.dA.slice(best.i,best.j+1).reduce((a,b)=>a+b,0)/(best.j-best.i+1);
  return{t1:D.t[best.i],t2:D.t[best.j],level:lv,cycles:best.span/Math.LN10}}
const logT=n=>linspace(0,1,n);
const lgs=(a,b,n)=>Array.from({length:n},(_,i)=>a*Math.pow(b/a,i/(n-1)));
/* sampled model: returns arrays on a log time grid */
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Pressure around a producing well');plots.classList.add('two');
  const S={k:50,t:10,q:409,phi:RT.phi,mu:RT.mu,ct:RT.ct};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Pressure drop versus distance from the well',xlog:1,xmin:0.3,xmax:10000,ymin:0,ymax:400,xl:'distance r (ft)',yl:'p_i − p (psi)'});
  const pB=new Plot(plots,{title:'Pressure drop versus time at three distances',xlog:1,xmin:0.01,xmax:1000,ymin:0,ymax:400,xl:'time t (hr)',yl:'p_i − p (psi)'});
  const dpAt=(r,t)=>t<=0?0:KF.dp(S.q,RT.B,S.mu,S.k,RT.h)*pDLine(KF.tD(S.k,t,S.phi,S.mu,S.ct,RT.rw),r/RT.rw);
  function upd(){
    const R=lgs(0.3,10000,90),ri=rInv(S.k,S.t,S.phi,S.mu,S.ct),top=Math.max(20,Math.ceil(dpAt(RT.rw,S.t*10)*1.15/20)*20);
    pA.set({ymax:top}).reset();
    [[S.t/10,'ink2',.55],[S.t,'accent',1],[S.t*10,'warn',.7]].forEach(([t,c,op],i)=>pA.line(R.map(r=>[r,dpAt(r,t)]),{c,w:i===1?2.6:1.6,op,dash:i===1?'':'4 3'}));
    pA.vline(ri,{c:'gas',label:'r_inv'}).legend([{c:'ink2',l:fmtDur(S.t/10),dash:'4 3'},{c:'accent',l:fmtDur(S.t)},{c:'warn',l:fmtDur(S.t*10),dash:'4 3'}]).draw();
    const T=lgs(0.01,1000,80),rs=[[RT.rw,'accent'],[100,'oil'],[500,'warn']],tm=Math.max(20,Math.ceil(dpAt(RT.rw,1000)*1.1/20)*20);
    pB.set({ymax:tm}).reset();rs.forEach(([r,c])=>pB.line(T.map(t=>[t,dpAt(r,t)]),{c,w:2.2}));
    pB.legend([{c:'accent',l:'at the well (0.3 ft)'},{c:'oil',l:'100 ft away'},{c:'warn',l:'500 ft away'}]).draw();
    out.innerHTML=`At ⟦t=${f1(S.t)}⟧ hr the radius of investigation is <b>${f0(ri)} ft</b>. The well sees <b>${f1(dpAt(RT.rw,S.t))} psi</b> of drawdown. At 100 ft the drop is ${f1(dpAt(100,S.t))} psi and at 500 ft it is ${f1(dpAt(500,S.t))} psi. Hydraulic diffusivity ⟦\\eta=0.0002637k/(\\phi\\mu c_t)=${f0(0.0002637*S.k/(S.phi*S.mu*S.ct)*1)}⟧ ft²/hr.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Rock, fluid and rate (h = 50 ft, B = 1.35 RB/STB, r_w = 0.3 ft)'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:1,max:500,step:1,fmt:v=>f0(v)+' md'},upd);
  addSlider(ctl,S,'t',{label:'Elapsed time t',min:0.1,max:1000,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  addSlider(ctl,S,'q',{label:'Rate q',min:50,max:1000,step:1,fmt:v=>f0(v)+' STB/D'},upd);
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.05,max:0.35,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.3,max:20,log:1,fmt:v=>(+v.toPrecision(3))+' cp'},upd);
  addSlider(ctl,S,'ct',{label:'Total compressibility c_t',min:5e-6,max:1e-4,log:1,fmt:v=>(v*1e6).toFixed(1)+' ×10⁻⁶ 1/psi'},upd);
  ctl.append(out);upd();root._u=upd;
}
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','The line-source solution and its straight-line form');plots.classList.add('two');
  const S={k:74,S:2.4,rD:1,mode:'exact'};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Dimensionless pressure at distance r_D',xlog:1,xmin:0.01,xmax:1e6,ymin:0,ymax:8,xl:'dimensionless time t_D',yl:'p_D'});
  const pB=new Plot(plots,{title:'Pressure drop at the well (field units, semilog)',xlog:1,xmin:0.01,xmax:1000,ymin:0,ymax:500,xl:'time (hr)',yl:'p_i − p_wf (psi)'});
  function upd(){
    const T=lgs(0.01,1e6,120);
    pA.reset().line(T.map(t=>[t,pDLine(t,S.rD)]),{c:'accent',w:2.6}).line(T.map(t=>[t,pDLog(t,S.rD)]),{c:'warn',w:1.8,dash:'5 4'})
      .vline(25*S.rD*S.rD,{c:'gas',label:'t_D = 25 r_D²',bottom:1}).legend([{c:'accent',l:'exact (Ei)'},{c:'warn',l:'log approximation',dash:'5 4'}]).draw();
    const m=KF.m(RT.q,RT.B,RT.mu,S.k,RT.h),k=S.k,c=Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))-3.2275+0.8686*S.S;
    const dpw=t=>{const tD=KF.tD(k,t,RT.phi,RT.mu,RT.ct,RT.rw);return KF.dp(RT.q,RT.B,RT.mu,k,RT.h)*(pDLine(tD,1)+S.S)};
    const lin=t=>m*(Math.log10(t)+c),Tt=lgs(0.01,1000,100),top=Math.ceil(Math.max(dpw(1000),lin(1000))*1.1/50)*50;
    pB.set({ymax:top}).reset().line(Tt.map(t=>[t,dpw(t)]),{c:'accent',w:2.6}).line(Tt.map(t=>[t,lin(t)]),{c:'warn',w:1.8,dash:'5 4'})
      .vline(379200*RT.phi*RT.mu*RT.ct*RT.rw**2/k,{c:'gas',label:'t_D = 100',bottom:1}).legend([{c:'accent',l:'line source plus skin'},{c:'warn',l:'straight line, slope m',dash:'5 4'}]).draw();
    out.innerHTML=`Slope ⟦m=162.6qB\\mu/(kh)=${f1(m)}⟧ psi per log cycle. The line gives ${f1(lin(1))} psi at 1 hr. The log form holds once ⟦t_D>100⟧, which is ${fmtDur(379200*RT.phi*RT.mu*RT.ct*RT.rw**2/k)} here. Skin adds ⟦0.87\\,mS=${f1(0.8686*m*S.S)}⟧ psi to every point.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Dimensionless plot'));
  addSlider(ctl,S,'rD',{label:'Distance r_D = r / r_w',min:1,max:100,log:1,fmt:v=>(+v.toPrecision(3))},upd);
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Field-unit plot (q = 409 STB/D, h = 50 ft, φ = 0.19, μ = 1.9 cp, c_t = 3.2×10⁻⁵ 1/psi)'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:5,max:500,step:1,fmt:v=>f0(v)+' md'},upd);
  addSlider(ctl,S,'S',{label:'Skin S',min:-4,max:15,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);upd();root._u=upd;
}
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Drawdown analysis: pick the straight line');plots.classList.add('two');
  const S={t1:10,t2:100};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Drawdown on a semilog plot (synthetic test data)',xlog:1,xmin:0.001,xmax:1000,ymin:0,ymax:500,xl:'time (hr)',yl:'p_i − p_wf (psi)'});
  const pB=new Plot(plots,{title:'Local slope of the data and the chosen window',xlog:1,xmin:0.01,xmax:1000,ymin:0,ymax:120,xl:'time (hr)',yl:'slope (psi per log cycle)'});
  const dd=bourdet(DRAW.t,DRAW.dp,0.2),PTS=DRAW.t.map((t,i)=>[t,DRAW.dp[i]]);
  let s1,s2;
  function upd(){
    if(S.t2<S.t1*1.5)S.t2=S.t1*1.5;
    const win=PTS.filter(p=>p[0]>=S.t1&&p[0]<=S.t2),rest=PTS.filter((p,i)=>i%3===0);
    pA.reset().dots(rest,{c:'ink2',r:2.2}).dots(win.filter((p,i)=>i%2===0),{c:'accent',r:3});
    let txt='Too few points in the window. Widen it.';
    if(win.length>3){
      const f=linfit(win.map(p=>Math.log10(p[0])),win.map(p=>p[1])),m=f.b,kk=162.6*RT.q*RT.B*RT.mu/(m*RT.h),p1=f.a,sk=1.151*(p1/m-Math.log10(kk/(RT.phi*RT.mu*RT.ct*RT.rw**2))+3.2275);
      pA.line([[0.001,f.a-3*m],[1000,f.a+3*m]],{c:'warn',w:1.8,dash:'5 4'}).dots([[1,p1]],{c:'warn',r:5});
      txt=`Window ${fmtDur(S.t1)} to ${fmtDur(S.t2)} (${win.length} points). Slope ⟦m=${f2(m)}⟧ psi/cycle, so ⟦k=162.6qB\\mu/(mh)=${f1(kk)}⟧ md. The line gives ⟦\\Delta p_{1hr}=${f1(p1)}⟧ psi, so skin ⟦S=${f2(sk)}⟧ and the skin pressure drop is ⟦0.87mS=${f1(0.8686*m*sk)}⟧ psi.`}
    pA.vline(S.t1,{c:'accent',dash:'3 3'}).vline(S.t2,{c:'accent',dash:'3 3'}).legend([{c:'accent',l:'points in window'},{c:'warn',l:'fitted line',dash:'5 4'}]).draw();
    pB.reset().band(S.t1,S.t2,0,120,{c:'accent',op:.12}).line(DRAW.t.map((t,i)=>[t,dd[i]*Math.LN10]),{c:'accent',w:2.2}).draw();
    out.innerHTML=txt;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Fit window (the line is a least-squares fit of the points inside it)'));
  s1=addSlider(ctl,S,'t1',{label:'Window starts at',min:0.01,max:300,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  s2=addSlider(ctl,S,'t2',{label:'Window ends at',min:0.1,max:500,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  addPresets(ctl,[{name:'Good window',a:10,b:100},{name:'Too early',a:0.01,b:0.5},{name:'Too late',a:250,b:500}],p=>{S.t1=p.a;S.t2=p.b;s1.set(p.a);s2.set(p.b);upd()});
  ctl.append(out,h('p',{class:'note'},'Data are synthetic test data supplied with the problem: 0 to 500 hr of drawdown at 409 STB/D, then 120 hr of buildup.'));
  upd();root._u=upd;
}
const CDof=(C,phi,ct,h,rw)=>0.8936*C/(phi*ct*h*rw*rw);          /* C in bbl/psi */
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Wellbore storage and skin on a log–log plot');plots.classList.add('two');
  const S={k:74,C:0.01,S:2};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Pressure change and Bourdet derivative',xlog:1,ylog:1,xmin:0.001,xmax:1000,ymin:1,ymax:1000,xl:'time (hr)',yl:'Δp and Δp′ (psi)'});
  const pB=new Plot(plots,{title:'Shape of the hump: p_D′ versus t_D / C_D',xlog:1,ylog:1,xmin:0.1,xmax:1e5,ymin:0.01,ymax:100,xl:'t_D / C_D',yl:'dimensionless derivative'});
  function upd(){
    const CD=CDof(S.C,RT.phi,RT.ct,RT.h,RT.rw),o={CD,S:S.S},f=KF.dp(RT.q,RT.B,RT.mu,S.k,RT.h),T=lgs(0.001,1000,64);
    const P=T.map(t=>{const tD=KF.tD(S.k,t,RT.phi,RT.mu,RT.ct,RT.rw);return[t,f*pdWell(tD,o),f*dpdWell(tD,o)]});
    const plat=70.6*RT.q*RT.B*RT.mu/(S.k*RT.h),us=t=>RT.q*RT.B*t/(24*S.C);
    let te=null;for(const p of P){if(p[2]>0&&Math.abs(p[2]/plat-1)<0.05&&p[0]>0.01){te=p[0];break}}
    const top=Math.pow(10,Math.ceil(Math.log10(Math.max(...P.map(p=>p[1]))*1.2)));
    pA.set({ymax:Math.max(100,top),ymin:Math.max(0.1,Math.pow(10,Math.floor(Math.log10(Math.min(...P.filter(p=>p[1]>0).map(p=>p[1]))))))}).reset()
      .line([[0.001,us(0.001)],[1000,us(1000)]],{c:'gas',w:1.3,dash:'3 3'}).hline(plat,{c:'ink2',dash:'5 4',label:'IARF level',anchor:'end'})
      .line(P.map(p=>[p[0],p[1]]),{c:'accent',w:2.6}).line(P.map(p=>[p[0],p[2]]),{c:'warn',w:2.2,dash:'5 3'});
    if(te)pA.vline(te,{c:'oil',label:'storage over',bottom:1});
    pA.legend([{c:'accent',l:'Δp'},{c:'warn',l:'Δp′',dash:'5 3'},{c:'gas',l:'unit slope',dash:'3 3'}]).draw();
    const X=lgs(0.1,1e5,70);pB.reset().hline(0.5,{c:'ink2',dash:'5 4',label:'0.5 (IARF)',anchor:'end'}).line(X.map(x=>[x,dpdWell(x*CD,o)]),{c:'warn',w:2.4}).draw();
    out.innerHTML=`⟦C_D=0.8936\\,C/(\\phi c_t h r_w^2)=${f1(CD)}⟧, so ⟦C_De^{2S}=${sci(CD*Math.exp(2*S.S),3)}⟧. The derivative plateau is ⟦70.6qB\\mu/(kh)=${f1(plat)}⟧ psi. ${te?`The derivative is within 5% of the plateau from about <b>${fmtDur(te)}</b>.`:'The derivative has not reached the plateau within 1,000 hr.'} Rule of thumb for the end of storage: ⟦t_D/C_D\\approx60+3.5S=${f0(60+3.5*S.S)}⟧.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Well and reservoir (q = 409 STB/D, h = 50 ft, φ = 0.19, μ = 1.9 cp)'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:5,max:300,step:1,fmt:v=>f0(v)+' md'},upd);
  addSlider(ctl,S,'C',{label:'Wellbore storage C',min:0.0005,max:0.2,log:1,fmt:v=>(+v.toPrecision(3))+' bbl/psi'},upd);
  addSlider(ctl,S,'S',{label:'Skin S',min:-4,max:12,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Lab 5: manual type-curve match ---- */
const TCG={q:3200,B:1.35,mu:1.9,h:88,phi:0.185,ct:4.2e-5,rw:0.3,pi:3150};
const TCCURVES=[10,30,100,170,300,1000,3000];
const _tcCache={};
function tcCurve(c){if(_tcCache[c])return _tcCache[c];const X=lgs(0.01,1e4,50);return _tcCache[c]=X.map(x=>{const[p,d]=bourdetTC(x,c);return[x,p,d]})}
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Type-curve matching, done by sliding');plots.classList.add('two');
  const S={lp:-1.9,lt:1.3,c:'30'};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Data (shifted) on the type curves',xlog:1,ylog:1,xmin:0.01,xmax:1e4,ymin:0.01,ymax:100,xl:'t_D / C_D',yl:'p_D and p_D′'});
  const pB=new Plot(plots,{title:'Same data, field units',xlog:1,ylog:1,xmin:0.0001,xmax:100,ymin:1,ymax:10000,xl:'time (hr)',yl:'Δp and Δp′ (psi)'});
  const T=TCX,idx=[];T.t.forEach((t,i)=>{if(i>0)idx.push(i)});
  const dat=bourdet(idx.map(i=>T.t[i]),idx.map(i=>T.dp[i]),0.1),KEEP=idx.filter((i,j)=>j%2===0);
  const model=()=>{const c=+S.c,Pm=Math.pow(10,S.lp),Tm=Math.pow(10,S.lt),k=Pm*141.2*TCG.q*TCG.B*TCG.mu/TCG.h,CD=0.0002637*k/(TCG.phi*TCG.mu*TCG.ct*TCG.rw**2*Tm),Sk=0.5*Math.log(c/CD);
    const pts=idx.map((i,j)=>({x:Tm*T.t[i],yp:Pm*T.dp[i],yd:Pm*dat[j]})),curve=tcCurve(c);
    let ss=0,n=0;pts.forEach(p=>{if(p.x>0.05&&p.x<1e4){const[,cp,cd]=bourdetTC(p.x,c);if(cp>0&&p.yp>0&&isFinite(cp)){ss+=Math.log(cp/p.yp)**2;n++}if(p.yd>0&&cd>0&&isFinite(cd)){ss+=Math.log(cd/p.yd)**2;n++}}});
    return{c,Pm,Tm,k,CD,Sk,pts,curve,rms:Math.sqrt(ss/Math.max(1,n))}};
  let best=null;
  function upd(){
    const m=model();
    pA.reset();TCCURVES.filter(c=>c!==m.c).forEach(c=>pA.line(tcCurve(c).map(p=>[p[0],p[1]]),{c:'ink2',w:1,op:.35,noPin:1}).line(tcCurve(c).map(p=>[p[0],p[2]]),{c:'ink2',w:1,op:.35,dash:'3 3',noPin:1}));
    pA.line(m.curve.map(p=>[p[0],p[1]]),{c:'accent',w:2.2}).line(m.curve.map(p=>[p[0],p[2]]),{c:'warn',w:2.2,dash:'5 3'})
      .dots(KEEP.map(i=>[m.Tm*T.t[i],m.Pm*T.dp[i]]),{c:'accent',r:2.6}).dots(KEEP.map(i=>{const j=idx.indexOf(i);return[m.Tm*T.t[i],m.Pm*dat[j]]}).filter(p=>p[1]>0),{c:'warn',r:2.6})
      .legend([{c:'accent',l:'p_D (curve and data)'},{c:'warn',l:'p_D′',dash:'5 3'}]).draw();
    pB.reset().line(idx.map(i=>[T.t[i],T.dp[i]]),{c:'accent',w:2.2}).line(idx.map((i,j)=>[T.t[i],dat[j]]).filter(p=>p[1]>0),{c:'warn',w:2,dash:'5 3'}).draw();
    out.innerHTML=`Match: ⟦p_D/\\Delta p=${sci(m.Pm,3)}⟧ and ⟦(t_D/C_D)/t=${f1(m.Tm)}⟧ per hr on the ⟦C_De^{2S}=${m.c}⟧ curve. Then ⟦k=141.2qB\\mu\\,(p_D/\\Delta p)/h=${f1(m.k)}⟧ md, ⟦C_D=0.0002637k/[\\phi\\mu c_tr_w^2\\,(t_D/C_D)/t]=${f0(m.CD)}⟧, ⟦S=\\tfrac12\\ln(C_De^{2S}/C_D)=${f2(m.Sk)}⟧. Average mismatch ${(m.rms*100).toFixed(1)}%.`;
  }
  const sA=addSlider(ctl,S,'lp',{label:'Pressure shift, log₁₀(p_D / Δp)',min:-3.5,max:-1,step:0.005,fmt:v=>v.toFixed(3)},upd);
  const sB=addSlider(ctl,S,'lt',{label:'Time shift, log₁₀[(t_D/C_D) / t]',min:-1,max:3,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSelect(ctl,'tc-curve','Type curve C_D e^{2S}',TCCURVES.map(c=>[String(c),String(c)]),S.c,v=>{S.c=v;upd()});
  addPresets(ctl,[{name:'Start over',lp:-1.9,lt:1.3,c:'30'},{name:'Snap to the best match',snap:1}],p=>{
    if(p.snap){let b={e:1e9};for(const c of TCCURVES){let lp=Math.log10(0.0058),lt=Math.log10(90),st=0.3,S0={lp,lt,c:String(c)};const ev=(a,b2)=>{S.lp=a;S.lt=b2;S.c=String(c);return model().rms};let e=ev(lp,lt);for(let it=0;it<40;it++){let im=0;for(const[da,db]of[[st,0],[-st,0],[0,st],[0,-st]]){const e2=ev(lp+da,lt+db);if(e2<e){e=e2;lp+=da;lt+=db;im=1}}if(!im)st/=2}if(e<b.e)b={e,lp,lt,c:String(c)}}
      S.lp=b.lp;S.lt=b.lt;S.c=b.c}else{S.lp=p.lp;S.lt=p.lt;S.c=p.c}
    sA.set(S.lp);sB.set(S.lt);const sel=ctl.querySelector('#tc-curve');if(sel)sel.value=S.c;upd()});
  ctl.append(out,h('p',{class:'note'},'Data: a drawdown with p_i = 3,150 psia, q = 3,200 STB/D, h = 88 ft, φ = 0.185, c_t = 4.2×10⁻⁵ 1/psi, μ = 1.9 cp, B = 1.35 RB/STB, r_w = 0.3 ft (synthetic test data supplied with the problem).'));
  upd();root._u=upd;
}
/* ---- Lab 6: Bourdet derivative from raw pressures ---- */
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Computing the Bourdet derivative from raw data');plots.classList.add('two');
  const S={L:0.1,noise:0,t:10};const out=h('div',{class:'out'});
  const t=TP1.t.slice(1),dp0=TP1.p.slice(1).map(p=>4500-p);
  const rnd=(()=>{let s=12345;const a=[];for(let i=0;i<t.length;i++){s=(s*1664525+1013904223)>>>0;const u1=(s+1)/4294967297;s=(s*1664525+1013904223)>>>0;const u2=(s+1)/4294967297;a.push(Math.sqrt(-2*Math.log(u1))*Math.cos(2*Math.PI*u2))}return a})();
  const pA=new Plot(plots,{title:'Pressure change and derivative (log–log)',xlog:1,ylog:1,xmin:0.0003,xmax:500,ymin:1,ymax:1000,xl:'time (hr)',yl:'Δp and Δp′ (psi)'});
  const pB=new Plot(plots,{title:'Derivative only, linear scale',xlog:1,xmin:0.01,xmax:500,ymin:0,ymax:80,xl:'time (hr)',yl:'Δp′ (psi)'});
  function upd(){
    const dp=dp0.map((v,i)=>v+S.noise*rnd[i]),d=bourdet(t,dp,Math.max(S.L,1e-6));
    const at=tt=>{let b=0;for(let i=0;i<t.length-1;i++)if(Math.abs(t[i]-tt)<Math.abs(t[b]-tt))b=i;return b};
    const i=at(S.t),pts=t.map((x,j)=>[x,d[j]]).filter((p,j)=>j<t.length-1&&p[1]>0);
    pA.reset().line(t.map((x,j)=>[x,dp[j]]),{c:'accent',w:2.2}).line(pts,{c:'warn',w:1.8,dash:'5 3'}).dots([[t[i],d[i]]],{c:'warn',r:5}).legend([{c:'accent',l:'Δp'},{c:'warn',l:'Δp′ (window L)',dash:'5 3'}]).draw();
    pB.reset().line(pts,{c:'warn',w:2}).dots([[t[i],d[i]]],{c:'warn',r:5}).draw();
    out.innerHTML=`At ⟦t=${f2(t[i])}⟧ hr, ⟦\\Delta p=${f2(dp[i])}⟧ psi and the derivative is <b>${f2(d[i])} psi</b> (window ⟦L=${S.L.toFixed(2)}⟧ in ln t, gauge noise ${S.noise.toFixed(2)} psi).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'p_i = 4,500 psia. Optional random gauge noise is synthetic.'));
  addSlider(ctl,S,'L',{label:'Smoothing window L (ln t)',min:0,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'noise',{label:'Added gauge noise (synthetic)',min:0,max:1,step:0.01,fmt:v=>v.toFixed(2)+' psi'},upd);
  addSlider(ctl,S,'t',{label:'Read the derivative at t =',min:0.01,max:400,log:1,fmt:v=>(+v.toPrecision(3))+' hr'},upd);
  ctl.append(out);upd();root._u=upd;
}
