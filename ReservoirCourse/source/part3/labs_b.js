/* ============ LABS 6-9 ============ */
/* ---- synthetic reservoir history (labelled synthetic in the lab) ---- */
const SYN={N:20e6,B:1500,tDy:3,rD:5,Pi:2422.394208,P:[2350,2250,2150,2050,1950,1850,1750,1650]};
const SCEN={dep:{t:'Depletion only (no gas cap, no aquifer)',m:0,B:0},cap:{t:'Gas cap, no aquifer',m:0.25,B:0},wat:{t:'Water drive, no gas cap',m:0,B:SYN.B},both:{t:'Gas cap and water drive',m:0.25,B:SYN.B}};
function pulseSum(hist,tDy,rD){ // hist [[t,p]...] with hist[0] the initial state; returns S_k=sum dp_j WeD for k=1..n
  const n=hist.length-1,dp=[];for(let i=1;i<=n;i++)dp.push(i===1?(hist[0][1]-hist[1][1])/2:(hist[i-2][1]-hist[i][1])/2);
  const S=[];for(let k=1;k<=n;k++){let s=0;for(let j=1;j<=k;j++)s+=dp[j-1]*weD(tDy*(hist[k][0]-hist[j-1][0]),rD);S.push(s)}return S}
function synData(sc,noise,rDa){
  const f=(k,p)=>interp1(FPVT.P,FPVT[k],p),Pi=SYN.Pi,Boi=f('Bo',Pi),Rsi=f('Rs',Pi),Bgi=f('Bg',Pi);
  const hist=[[0,Pi]].concat(SYN.P.map((p,i)=>[0.5*(i+1),p])),St=pulseSum(hist,SYN.tDy,SYN.rD),Sa=pulseSum(hist,SYN.tDy,rDa);
  return SYN.P.map((p,k)=>{const Bo=f('Bo',p),Rs=f('Rs',p),Bg=f('Bg',p),Eo=mbeEo(Bo,Boi,Rsi,Rs,Bg),Eg=mbeEg(Boi,Bg,Bgi);
    const r=((Math.sin((k+1)*12.9898+7.13)*43758.5453)%1+1)%1*2-1,F=(SYN.N*Eo+SYN.N*sc.m*Eg+sc.B*St[k])*(1+noise*r);
    return{p,Eo,Eg,F,S:Sa[k],St:St[k]}})}
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Havlena–Odeh straight-line plots');plots.classList.add('two');
  const S={sc:'dep',plot:'A',m:0.25,rD:5,noise:0.01};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Straight-line plot',xmin:0,xmax:1,ymin:0,ymax:1,xl:'',yl:''});
  const pB=new Plot(plots,{title:'Departure of each point from the fitted line (%)',xmin:0,xmax:9,ymin:-10,ymax:10,xl:'history step',yl:'relative residual (%)'});
  const info={A:['E_o (RB/STB)','F (RB)'],B:['E_g/E_o','F/E_o (STB)'],C:['E_o + m E_g (RB/STB)','F (RB)'],D:['ΣΔp·W_eD / E_o (psi)','F/E_o (STB)']};
  function upd(){
    const sc=SCEN[S.sc],D=synData(sc,S.noise,S.rD);let X,Y,fit,res,txt;
    if(S.plot==='A'){X=D.map(d=>d.Eo);Y=D.map(d=>d.F);const m=fitThroughOrigin(X,Y);fit={m,b:0};txt=`slope ⟦N=${f0(m/1e6,2)}⟧ MMSTB`}
    else if(S.plot==='B'){X=D.map(d=>d.Eg/d.Eo);Y=D.map(d=>d.F/d.Eo);const l=fitLine(X,Y);fit=l;txt=`intercept ⟦N=${f0(l.b/1e6,2)}⟧ MMSTB, slope ⟦Nm=${f0(l.m/1e6,2)}⟧ MMSTB, so ⟦m=${(l.m/l.b).toFixed(3)}⟧`}
    else if(S.plot==='C'){X=D.map(d=>d.Eo+S.m*d.Eg);Y=D.map(d=>d.F);const m=fitThroughOrigin(X,Y);fit={m,b:0};txt=`slope ⟦N=${f0(m/1e6,2)}⟧ MMSTB with ⟦m=${S.m.toFixed(2)}⟧`}
    else{X=D.map(d=>d.S/d.Eo);Y=D.map(d=>d.F/d.Eo);const l=fitLine(X,Y);fit=l;txt=`intercept ⟦N=${f0(l.b/1e6,2)}⟧ MMSTB, slope ⟦B=${f0(l.m,0)}⟧ RB/psi with ⟦r_D=${S.rD.toFixed(1)}⟧`}
    res=X.map((x,i)=>(Y[i]-(fit.m*x+fit.b))/(fit.m*x+fit.b)*100);
    const xm=Math.max(...X)*1.08,ym=Math.max(...Y,fit.m*xm+fit.b)*1.08,x0=S.plot==='A'||S.plot==='C'?0:Math.min(...X)*0.9,xs=[x0,xm];
    const nice=(v)=>v>=1e6?(v/1e6).toFixed(1)+'M':fmtTick(v);
    pA.set({title:'Plot '+S.plot+': '+info[S.plot][1]+' versus '+info[S.plot][0],xmin:x0,xmax:xm,ymin:S.plot==='B'||S.plot==='D'?Math.min(...Y)*0.9:0,ymax:ym,xl:info[S.plot][0],yl:info[S.plot][1],xf:v=>+v.toPrecision(3)+'',yf:nice}).reset()
      .line(xs.map(x=>[x,fit.m*x+fit.b]),{c:'accent',w:2.2}).dots(X.map((x,i)=>[x,Y[i]]),{c:'gas',r:5}).draw();
    const rm=Math.max(3,Math.ceil(Math.max(...res.map(Math.abs))*1.2));
    pB.set({ymin:-rm,ymax:rm}).reset().hline(0,{c:'ink2',dash:'2 3'}).line(res.map((r,i)=>[i+1,r]),{c:'accent',w:2}).dots(res.map((r,i)=>[i+1,r]),{c:'gas',r:4}).draw();
    const rms=Math.sqrt(res.reduce((a,b)=>a+b*b,0)/res.length);
    out.innerHTML=`<b>Synthetic history</b> (generated here, not field data): ${sc.t}; true ⟦N=${f0(SYN.N/1e6,1)}⟧ MMSTB, ⟦m=${sc.m.toFixed(2)}⟧, ⟦B=${sc.B}⟧ RB/psi, noise ±${(S.noise*100).toFixed(1)}%.<br>Fit: ${txt}. RMS departure ${rms.toFixed(2)}%.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Choose the reservoir and the plot'));
  addSelect(ctl,'l6sc','Synthetic reservoir',Object.entries(SCEN).map(([k,v])=>[k,v.t]),S.sc,v=>{S.sc=v;upd();fillCalc(root)});
  addSelect(ctl,'l6pl','Plot',[['A','A: F versus E_o'],['B','B: F/E_o versus E_g/E_o'],['C','C: F versus E_o + m E_g'],['D','D: F/E_o versus ΣΔp·W_eD/E_o']],S.plot,v=>{S.plot=v;upd();fillCalc(root)});
  addSlider(ctl,S,'m',{label:'Assumed m (plot C)',min:0,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'rD',{label:'Assumed aquifer r_D (plot D)',min:1.5,max:10,step:0.5,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'noise',{label:'Data scatter',min:0,max:0.03,step:0.001,fmt:v=>(v*100).toFixed(1)+' %'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- Plum Nearly gas ---- */
const PLUM=(()=>{const t=PLUM_RAW.reduce((a,b)=>a+b,0),y=PLUM_RAW.map(v=>v/t),g=gasMix(y),w=wichertAziz(g.Tpc,g.ppc,y[10],y[9]);return{y,g,w}})();
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Gas material balance: p/z, z-factor and water influx');plots.classList.add('two');
  const S={T:235,eps:0};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'p/z versus cumulative gas produced',xmin:0,xmax:80,ymin:0,ymax:7000,xl:'cumulative gas G_p (Bcf)',yl:'p/z (psia)'});
  const pB=new Plot(plots,{title:'Gas z-factor versus pressure (Hall–Yarborough)',xmin:0,xmax:8000,ymin:0.6,ymax:1.4,xl:'pressure (psia)',yl:'z'});
  const D=GAS_HIST.map(r=>[r[0]/1e3,r[1]/r[2]]);
  function upd(){
    const T=S.T,zi=zHY((T+459.67)/PLUM.w.Tp,7644/PLUM.w.pp),Gv=43560*640*58*0.19*(1-0.355)/bgFt3(zi,7644,T)/1e9;
    const l=fitLine(D.map(d=>d[0]),D.map(d=>d[1])),Gp_=-l.b/l.m,pz0=7644/zi;
    const xm=Math.max(80,Math.ceil(Math.max(Gp_,Gv/(1-S.eps))*1.05/10)*10),ps=[0,xm];
    pA.set({xmax:xm}).reset().line(ps.map(x=>[x,Math.max(0,pz0*(1-x/Gv))]),{c:'oil',w:2,dash:'6 3'}).line(ps.map(x=>[x,Math.max(0,pz0*(1-(1-S.eps)*x/Gv))]),{c:'wat',w:2.2})
      .line([[0,l.b],[Gp_,0]],{c:'accent',w:2}).dots(D,{c:'gas',r:5}).vline(Gp_,{c:'accent',dash:'2 3',label:'G from data',anchor:'end',dy:26}).vline(Gv,{c:'oil',dash:'2 3',label:'G volumetric',anchor:'end',dy:12})
      .legend([{c:'gas',l:'pressure–depletion test'},{c:'accent',l:'line through the test'},{c:'oil',l:'volumetric, no influx'},{c:'wat',l:'with influx fraction'}]).draw();
    const P=linspace(100,8000,80);
    pB.reset().line(P.map(p=>[p,zHY((T+459.67)/PLUM.w.Tp,p/PLUM.w.pp)]),{c:'accent',w:2.4}).dots(GAS_HIST.map(r=>[r[1],r[2]]),{c:'gas',r:5}).dots([[7644,zi]],{c:'warn',r:6}).draw();
    out.innerHTML=`Composition (normalized): ⟦M=${PLUM.g.M.toFixed(2)}⟧, ⟦\\gamma_g=${PLUM.g.gg.toFixed(3)}⟧; Kay ⟦T_{pc}=${PLUM.g.Tpc.toFixed(1)}⟧ °R, ⟦p_{pc}=${PLUM.g.ppc.toFixed(1)}⟧ psia; after Wichert–Aziz ⟦T'_{pc}=${PLUM.w.Tp.toFixed(1)}⟧ °R, ⟦p'_{pc}=${PLUM.w.pp.toFixed(1)}⟧ psia.<br>At ${f0(T,0)} °F and 7,644 psia: ⟦T_{pr}=${((T+459.67)/PLUM.w.Tp).toFixed(3)}⟧, ⟦p_{pr}=${(7644/PLUM.w.pp).toFixed(2)}⟧, ⟦z_i=${zi.toFixed(3)}⟧, ⟦B_{gi}=${bgFt3(zi,7644,T).toFixed(5)}⟧ ft³/scf. Volumetric ⟦G=${f0(Gv,1)}⟧ Bcf; line through the test gives <b>${f0(Gp_,1)} Bcf</b> (${f0(Gp_/Gv*100,0)}% of volumetric).<br>${S.eps>0?'<b>Synthetic influx:</b> with '+f0(S.eps*100,0)+'% of each withdrawal replaced by water, the p/z line shows an apparent ⟦G/(1-\\varepsilon)⟧ = '+f0(Gv/(1-S.eps),1)+' Bcf.':''}`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Plum Nearly gas, 640 acres, 58 ft, φ = 0.19, S_wi = 0.355'));
  addSlider(ctl,S,'T',{label:'Reservoir temperature',min:150,max:300,step:1,fmt:v=>v.toFixed(0)+' °F'},upd);
  addSlider(ctl,S,'eps',{label:'Synthetic influx fraction ε',min:0,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- pot aquifer ---- */
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Pot aquifer: influx proportional to pressure drop');plots.classList.add('two');
  const S={th:360,re:18000,h:35,phi:0.192,cf:4.30e-6,cw:3.10e-6,rate:2,t:200};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Cumulative influx versus time',xmin:0,xmax:300,ymin:0,ymax:5,xl:'time (days)',yl:'W_e (MMRB)'});
  const pB=new Plot(plots,{title:'Influx versus pressure drop',xmin:0,xmax:600,ymin:0,ymax:5,xl:'pressure drop p_i − p (psi)',yl:'W_e (MMRB)'});
  const par=()=>({re:S.re,rR:3600,h:S.h,phi:S.phi,theta:S.th,cf:S.cf,cw:S.cw});
  function upd(){
    const P=par(),PV=potPV(P),ct=S.cf+S.cw,ctPV=ct*PV,We=t=>ctPV*S.rate*t/1e6,dp=S.rate*S.t;
    const ym=Math.max(1,Math.ceil(We(300)*1.1));
    pA.set({ymax:ym}).reset().line([[0,0],[300,We(300)]],{c:'accent',w:2.4}).dots([[S.t,We(S.t)]],{c:'gas',r:6}).vline(S.t,{c:'ink2',dash:'2 3'}).draw();
    pB.set({xmax:Math.max(100,S.rate*300),ymax:ym}).reset().line([[0,0],[S.rate*300,We(300)]],{c:'accent',w:2.4}).dots([[dp,We(S.t)]],{c:'gas',r:6}).draw();
    out.innerHTML=`⟦PV_a=\\pi(r_e^2-r_R^2)h\\phi\\,(\\theta/360)/5.615⟧ = <b>${sci(PV,4)} RB</b>. ⟦c_t=c_w+c_f=${sci(ct,3)}⟧ 1/psi, so ⟦c_tPV_a=${f0(ctPV,0)}⟧ RB/psi.<br>After ${S.t.toFixed(0)} days at ${S.rate.toFixed(2)} psi/d: ⟦\\Delta p=${f0(dp,0)}⟧ psi and ⟦W_e=c_tPV_a\\Delta p=${f0(We(S.t)*1e6,0)}⟧ RB (${(We(S.t)).toFixed(4)} MMRB).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Aquifer geometry and rock'));
  addSlider(ctl,S,'th',{label:'Encroachment angle θ',min:30,max:360,step:5,fmt:v=>v.toFixed(0)+'°'},upd);
  addSlider(ctl,S,'re',{label:'Aquifer outer radius r_e',min:5000,max:40000,step:100,fmt:v=>f0(v,0)+' ft'},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:10,max:100,step:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.05,max:0.35,step:0.001,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'cf',{label:'Formation compressibility c_f',min:1e-6,max:1.5e-5,step:1e-7,fmt:v=>(v*1e6).toFixed(2)+' e-6 1/psi'},upd);
  addSlider(ctl,S,'cw',{label:'Water compressibility c_w',min:2e-6,max:5e-6,step:1e-7,fmt:v=>(v*1e6).toFixed(2)+' e-6 1/psi'},upd);
  addSlider(ctl,S,'rate',{label:'Pressure decline rate',min:0.2,max:6,step:0.05,fmt:v=>v.toFixed(2)+' psi/d'},upd);
  addSlider(ctl,S,'t',{label:'Elapsed time',min:10,max:300,step:5,fmt:v=>v.toFixed(0)+' days'},upd);
  ctl.append(out,h('p',{class:'note'},'Reservoir radius 3,600 ft and initial pressure 3,192 psia are fixed.'));upd();root._u=upd;
}
/* ---- van Everdingen–Hurst via Fathaddin ---- */
function lab9(root){
  const{ctl,plots}=shell(root,'Lab 9','Unsteady-state influx with superposition');plots.classList.add('two');
  const S={k:50,h:22.7,mu:0.8,rD:10,phia:0.20,rR:2000,inf:false};
  const HIST=[[0,2500],[0.5,2490],[1,2472],[1.5,2444],[2,2408]];
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Dimensionless influx W_eD versus dimensionless time',xlog:1,ylog:1,xmin:0.1,xmax:1e4,ymin:0.1,ymax:200,xl:'t_D',yl:'W_eD'});
  const pB=new Plot(plots,{title:'Cumulative influx from superposition of pressure steps',xmin:0,xmax:2,ymin:0,ymax:200000,xl:'time (years)',yl:'W_e (RB)',yf:v=>(v/1e3).toFixed(0)+'k'});
  function upd(){
    const rD=S.inf?Infinity:S.rD,V=veh({k:S.k,h:S.h,mu:S.mu,ct:7e-6,phia:S.phia,rR:S.rR,rD,theta:360,hist:HIST}),T=logspace(0.1,1e4,70);
    const cur=[0.5,1,1.5,2].map(t=>[V.tDy*t,weD(V.tDy*t,rD)]);
    pA.reset().line(T.map(t=>[t,weD(t,Infinity)]),{c:'ink2',dash:'4 3',w:1.6}).line(T.map(t=>[t,weD(t,2)]),{c:'oil',w:1.4,op:.7}).line(T.map(t=>[t,weD(t,5)]),{c:'gas',w:1.4,op:.7}).line(T.map(t=>[t,weD(t,rD)]),{c:'accent',w:2.4}).dots(cur,{c:'warn',r:5})
      .legend([{c:'ink2',l:'infinite'},{c:'oil',l:'r_D = 2'},{c:'gas',l:'r_D = 5'},{c:'accent',l:'your aquifer'}]).draw();
    const W=V.rows.map(r=>[r.t,r.We]),ym=Math.max(1e5,Math.ceil(Math.max(...W.map(w=>w[1]))*1.15/5e4)*5e4);
    pB.set({ymax:ym}).reset().line([[0,0],...W],{c:'accent',w:2.4}).dots(W,{c:'gas',r:5}).draw();
    out.innerHTML=`⟦B=1.119\\,\\phi_a c_t r_R^2 h=${f0(V.B,2)}⟧ RB/psi; ⟦t_D=${V.tDy.toFixed(3)}\\,t⟧ with t in years (⟦r_D=${S.inf?'\\infty':S.rD.toFixed(1)}⟧).<br>Mid-point pressure pulses ⟦\\Delta p=${V.dp.map(d=>f0(d,0)).join(', ')}⟧ psi. ⟦W_{eD}⟧ at 0.5, 1, 1.5, 2 yr: ${cur.map(c=>c[1].toFixed(4)).join(', ')}.<br>⟦W_e⟧ at 0.5, 1, 1.5, 2 yr: <b>${V.rows.map(r=>f0(r.We,0)).join(', ')} RB</b>.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Aquifer properties (reservoir pressure 2,500 → 2,408 psia in 2 years)'));
  addSlider(ctl,S,'k',{label:'Aquifer permeability k',min:5,max:500,log:1,fmt:v=>v.toPrecision(3)+' md'},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:5,max:100,step:0.1,fmt:v=>v.toFixed(1)+' ft'},upd);
  addSlider(ctl,S,'mu',{label:'Water viscosity μ',min:0.2,max:1.5,step:0.01,fmt:v=>v.toFixed(2)+' cP'},upd);
  addSlider(ctl,S,'rD',{label:'Aquifer size r_D = r_e/r_R',min:1.5,max:10,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'phia',{label:'Aquifer porosity φ_a',min:0.05,max:0.35,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'rR',{label:'Reservoir radius r_R',min:500,max:5000,step:50,fmt:v=>f0(v,0)+' ft'},upd);
  addCheck(ctl,'l9inf','Infinite-acting aquifer',false,v=>{S.inf=v;upd();fillCalc(root)});
  ctl.append(out);upd();root._u=upd;
}
