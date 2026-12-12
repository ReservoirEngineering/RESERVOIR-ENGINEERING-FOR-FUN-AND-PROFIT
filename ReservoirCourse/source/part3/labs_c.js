/* ============ LABS 10-12 ============ */
const FET_HIST=[[0,3192],[2184,3100],[9000,3057],[23184,2976],[41448,2860],[63984,2780],[95400,2579],[135456,2431],[184080,2300],[237072,2281]];
function lab10a(root){
  const{ctl,plots}=shell(root,'Lab 10a','Fetkovich: aquifer as a decaying tank');plots.classList.add('two');
  const S={k:250,h:35,mu:0.4,ra:18000,cf:4.30e-6,cw:3.10e-6};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Reservoir pressure and aquifer average pressure',xmin:0,xmax:10000,ymin:2000,ymax:3300,xl:'time (days)',yl:'pressure (psia)'});
  const pB=new Plot(plots,{title:'Cumulative water influx',xmin:0,xmax:10000,ymin:0,ymax:1e7,xl:'time (days)',yl:'W_e (MMRB)',yf:v=>(v/1e6).toFixed(0)});
  const run=()=>fetk({k:S.k,h:S.h,mu:S.mu,ra:S.ra,rR:3600,theta:360,cw:S.cw,cf:S.cf,pi:3192,phi:0.192,hist:FET_HIST});
  function upd(){
    const R=run(),T=R.rows,d=t=>t/24;
    pA.reset().line(FET_HIST.map(x=>[d(x[0]),x[1]]),{c:'accent',w:2.4}).line([[0,3192],...T.map(r=>[d(r.t),r.pa])],{c:'gas',w:2.2,dash:'6 3'}).dots(FET_HIST.map(x=>[d(x[0]),x[1]]),{c:'accent',r:3})
      .legend([{c:'accent',l:'reservoir p'},{c:'gas',l:'aquifer average p_a'}]).draw();
    const W=[[0,0],...T.map(r=>[d(r.t),r.We])],ym=Math.max(1e7,Math.ceil(Math.max(...W.map(w=>w[1]))*1.1/1e6)*1e6);
    pB.set({ymax:ym}).reset().line(W,{c:'accent',w:2.4}).dots(W,{c:'gas',r:4}).draw();
    const last=T[T.length-1];
    out.innerHTML=`⟦J=\\dfrac{0.007082\\,kh}{\\mu[\\ln(r_a/r_R)-0.75]}=${f0(R.J,2)}⟧ RB/d/psi. ⟦W_{ei}=(c_w+c_f)PV_ap_i=${f0(R.Wei,0)}⟧ RB, ⟦W_{ei}/p_i=${f0(R.Wei/3192,1)}⟧ RB/psi.<br>Step 1 ⟦\\tau=${T[0].tau.toFixed(3)}⟧, step 2 ⟦\\tau=${T[1].tau.toFixed(3)}⟧. After ${f0(last.t/24,0)} days <b>⟦\\sum W_e=${f0(last.We,0)}⟧</b> RB and ⟦p_a=${f0(last.pa,0)}⟧ psia.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Aquifer (reservoir radius 3,600 ft, φ = 0.192)'));
  addSlider(ctl,S,'k',{label:'Aquifer permeability k',min:10,max:1000,log:1,fmt:v=>v.toPrecision(3)+' md'},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:10,max:100,step:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'mu',{label:'Water viscosity μ',min:0.2,max:1.2,step:0.01,fmt:v=>v.toFixed(2)+' cP'},upd);
  addSlider(ctl,S,'ra',{label:'Aquifer radius r_a',min:9000,max:40000,step:100,fmt:v=>f0(v,0)+' ft'},upd);
  ctl.append(out);upd();root._u=upd;
}
const ZGIG={p:[1800,1900,2000,2100,2200,2300,2681,2826,2986,3181,3456],z:[0.816,0.810,0.807,0.804,0.800,0.800,0.8509,0.8540,0.8585,0.8656,0.8780]};
function gigemFit(){const s=schilthuis(GIGEM);const l=fitLine(s.X,s.Y);return{G:l.b,J:l.m*1e9,s}}
function gigemForecast(G,J,mult){
  const D=GIGEM,s=schilthuis(D),Bgi=s.Bg[0],Gp=D.Gp[4]+2*mult*(D.Gp[4]-D.Gp[3])/2*1,I8=s.I[4];
  const f=p=>{const z=interp1(ZGIG.p,ZGIG.z,p),Bg=bgGig(z,p),I=I8+((D.p[0]-D.p[4])+(D.p[0]-p))/2*2;return Gp*1e9*Bg-G*1e9*(Bg-Bgi)-J*I};
  let lo=1500,hi=2681;for(let i=0;i<80;i++){const m=(lo+hi)/2;f(m)>0?hi=m:lo=m}
  const p=(lo+hi)/2,I=I8+((D.p[0]-D.p[4])+(D.p[0]-p))/2*2;
  return{p,I,We:J*I,Gp}}
function lab10b(root){
  const{ctl,plots}=shell(root,'Lab 10b','Schilthuis: steady-state influx and the Gigem gas plot');plots.classList.add('two');
  const F0=gigemFit(),S={G:Math.round(F0.G),J:Math.round(F0.J/10)*10,mult:1.25};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'G_pB_g/(B_g−B_gi) versus ∫Δp dt/(B_g−B_gi)',xmin:0,xmax:2.5e7,ymin:150,ymax:400,xl:'∫(p_i − p)dt / (B_g − B_gi)  (psi·yr per RB/scf)',yl:'Y (Bcf)',xf:v=>(v/1e6).toFixed(0)+'M'});
  const pB=new Plot(plots,{title:'Pressure history and 2-year forecast',xmin:2000,xmax:2010,ymin:2200,ymax:3600,xl:'year',yl:'pressure (psia)',xf:v=>v.toFixed(0)});
  function upd(){
    const sc=schilthuis(GIGEM),xm=2.5e7,fc=gigemForecast(S.G,S.J,S.mult);
    const line=[[0,S.G],[xm,S.G+S.J*xm/1e9]],res=sc.X.map((x,i)=>sc.Y[i]-(S.G+S.J*x/1e9));
    pA.reset().line(line,{c:'accent',w:2.4}).dots(sc.X.map((x,i)=>[x,sc.Y[i]]),{c:'gas',r:6}).draw();
    pB.reset().line(GIGEM.yr.map((y,i)=>[y,GIGEM.p[i]]),{c:'accent',w:2.4}).dots(GIGEM.yr.map((y,i)=>[y,GIGEM.p[i]]),{c:'accent',r:4}).line([[2008,GIGEM.p[4]],[2010,fc.p]],{c:'gas',w:2.2,dash:'6 3'}).dots([[2010,fc.p]],{c:'gas',r:6}).draw();
    out.innerHTML=`⟦B_{gi}=${sc.Bg[0].toFixed(7)}⟧ RB/scf. Points ⟦(X,Y)⟧: ${sc.X.map((x,i)=>'('+(x/1e6).toFixed(2)+'e6, '+sc.Y[i].toFixed(1)+')').join(', ')}.<br>Line: ⟦G=${S.G}⟧ Bcf, ⟦J=${f0(S.J,0)}⟧ RB/(psi·yr); largest miss ${f0(Math.max(...res.map(Math.abs)),1)} Bcf. Least-squares line: ⟦G=${f0(F0.G,1)}⟧ Bcf, ⟦J=${f0(F0.J,0)}⟧ RB/(psi·yr).<br>With the rate ×${S.mult.toFixed(2)} for 2008–2010: ⟦G_p=${f0(fc.Gp,2)}⟧ Bcf, <b>⟦p_{2010}=${f0(fc.p,0)}⟧</b> psia, ⟦\\int\\Delta p\\,dt=${f0(fc.I,0)}⟧ psi·yr, ⟦W_e=${f0(fc.We/1e6,1)}⟧ MMRB.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Choose the line, then the future rate'));
  addSlider(ctl,S,'G',{label:'Gas in place G (intercept)',min:150,max:350,step:1,fmt:v=>v.toFixed(0)+' Bcf'},upd);
  addSlider(ctl,S,'J',{label:'Influx constant J',min:0,max:20000,step:10,fmt:v=>f0(v,0)+' RB/psi/yr'},upd);
  addSlider(ctl,S,'mult',{label:'Future rate relative to 2006–2008',min:0.5,max:1.5,step:0.05,fmt:v=>v.toFixed(2)+' ×'},upd);
  ctl.append(out);upd();root._u=upd;
}
/* ---- history match and drive indices ---- */
function lsq2(D,m){ // least squares for N and B at a chosen gas-cap ratio m
  let a=0,b=0,cc=0,d=0,e=0;D.forEach(x=>{const u=x.Eo+m*x.Eg,v=x.S;a+=u*u;b+=u*v;cc+=v*v;d+=u*x.F;e+=v*x.F});
  const det=a*cc-b*b;return{N:(d*cc-b*e)/det/1e6,B:(a*e-b*d)/det}}
function lab11(root){
  const{ctl,plots}=shell(root,'Lab 11','History matching and drive indices');plots.classList.add('two');
  const S={N:28,m:0.10,B:300,rD:5};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Underground withdrawal: data and model',xmin:0.5,xmax:8.5,ymin:0,ymax:6e6,xl:'history step (6 months each)',yl:'F (MMRB)',yf:v=>(v/1e6).toFixed(0)});
  const pB=new Plot(plots,{title:'Drive indices of the model',xmin:1,xmax:8,ymin:0,ymax:1,xl:'history step',yl:'fraction of F'});
  const model=(D,N,m,B)=>D.map(d=>N*1e6*d.Eo+N*1e6*m*d.Eg+B*d.S);
  function upd(){
    const D=synData(SCEN.both,0.01,S.rD),Fm=model(D,S.N,S.m,S.B),rms=Math.sqrt(D.reduce((a,d,i)=>a+((Fm[i]-d.F)/d.F)**2,0)/D.length)*100;
    pA.set({ymax:Math.max(6e6,Math.ceil(Math.max(...D.map(d=>d.F),...Fm)*1.1/1e6)*1e6)}).reset().line(Fm.map((f,i)=>[i+1,f]),{c:'accent',w:2.4}).dots(D.map((d,i)=>[i+1,d.F]),{c:'gas',r:5}).legend([{c:'accent',l:'model'},{c:'gas',l:'data'}]).draw();
    const di=[],si=[],wi=[];D.forEach((d,i)=>{const t=Fm[i];di.push([i+1,S.N*1e6*d.Eo/t]);si.push([i+1,S.N*1e6*S.m*d.Eg/t]);wi.push([i+1,S.B*d.S/t])});
    pB.reset().line(di,{c:'oil',w:2.2}).line(si,{c:'gas',w:2.2}).line(wi,{c:'wat',w:2.2}).legend([{c:'oil',l:'depletion (DDI)'},{c:'gas',l:'gas cap (SDI)'},{c:'wat',l:'water (WDI)'}]).draw();
    const L=D.length-1;
    out.innerHTML=`<b>Synthetic history</b> (generated here): ⟦F=NE_o+NmE_g+B\\sum\\Delta p\\,W_{eD}⟧ with scatter ±1%. RMS misfit <b>${rms.toFixed(2)}%</b>.<br>Last step: DDI ${f0(di[L][1]*100,1)}%, SDI ${f0(si[L][1]*100,1)}%, WDI ${f0(wi[L][1]*100,1)}% (sum ${f0((di[L][1]+si[L][1]+wi[L][1])*100,1)}%).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Adjust three unknowns to match the history'));
  const sl={};
  sl.N=addSlider(ctl,S,'N',{label:'Oil in place N',min:5,max:60,step:0.01,fmt:v=>v.toFixed(2)+' MMSTB'},upd);
  sl.m=addSlider(ctl,S,'m',{label:'Gas-cap ratio m',min:0,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  sl.B=addSlider(ctl,S,'B',{label:'Aquifer constant B',min:0,max:4000,step:1,fmt:v=>f0(v,0)+' RB/psi'},upd);
  addSlider(ctl,S,'rD',{label:'Assumed aquifer r_D',min:1.5,max:10,step:0.5,fmt:v=>v.toFixed(1)},upd);
  ctl.append(h('button',{class:'btn',type:'button',onclick:()=>{const r=lsq2(synData(SCEN.both,0.01,S.rD),S.m);sl.N.set(Math.round(clamp(r.N,5,60)*100)/100);sl.B.set(Math.round(clamp(r.B,0,4000)));upd();fillCalc(root)}},'Fit N and B at this m (least squares)'));
  ctl.append(out);upd();root._u=upd;
}
/* ---- Tarner forecast ---- */
function lab12(root){
  const{ctl,plots}=shell(root,'Lab 12','Tarner forecast: solution-gas drive below the bubble point');plots.classList.add('two');
  const S={Sgc:0.05,nog:2.5,ng:2.5,krgE:0.601,Pab:200};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Recovery factor versus pressure',xrev:1,xmin:200,xmax:3000,ymin:0,ymax:0.35,xl:'reservoir pressure (psia)',yl:'N_p / N'});
  const pB=new Plot(plots,{title:'Instantaneous gas–oil ratio versus pressure',xrev:1,xmin:200,xmax:3000,ymin:0,ymax:5000,xl:'reservoir pressure (psia)',yl:'R (scf/STB)'});
  const pC=new Plot(plots,{title:'Relative permeability to gas and oil',xmin:0,xmax:0.7,ymin:0,ymax:1,xl:'gas saturation S_g',yl:'k_r'});
  function upd(){
    const R=Object.assign({},FRES,{Sgc:S.Sgc,nog:S.nog,ng:S.ng,krgE:S.krgE,Pab:S.Pab}),T=tarner(R,FPVT),rows=T.rows,L=rows[rows.length-1];
    pA.set({xmin:S.Pab,ymax:Math.max(0.35,Math.ceil(L.RF*25)/25)}).reset().line(rows.map(r=>[r.p,r.RF]),{c:'accent',w:2.4}).vline(R.Pb,{c:'warn',label:'p_b'}).draw();
    const gm=Math.max(...rows.map(r=>r.Rinst));
    pB.set({xmin:S.Pab,ymax:Math.ceil(gm*1.1/1000)*1000}).reset().line(rows.map(r=>[r.p,r.Rinst]),{c:'gas',w:2.4}).hline(R.GSG*0+T.Rsi,{c:'ink2',dash:'3 3',label:'R_si'}).vline(R.Pb,{c:'warn',label:'p_b'}).draw();
    const rp=corey(R.Swi,R.Sgc,R.nog,R.ng,R.kroE,R.krgE,R.Sorg),SG=linspace(0,1-R.Swi-R.Sorg,80);
    pC.reset().line(SG.map(s=>[s,rp.kro(s)]),{c:'oil',w:2.4}).line(SG.map(s=>[s,rp.krg(s)]),{c:'gas',w:2.4}).vline(L.Sg,{c:'ink2',dash:'2 3',label:'S_g at '+S.Pab+' psia'}).legend([{c:'oil',l:'k_ro'},{c:'gas',l:'k_rg'}]).draw();
    out.innerHTML=`⟦N=7758\\,Ah\\phi(1-S_{wi})/B_{oi}=${f0(T.N,0)}⟧ STB with ⟦B_{oi}=${T.Boi.toFixed(4)}⟧ RB/STB. Hydrocarbon pore volume ${f0(T.Hp,0)} RB.<br>At <b>${f0(L.p,0)} psia</b>: ⟦N_p=${f0(L.Np,0)}⟧ STB (<b>${f0(L.RF*100,2)}%</b>), ⟦G_p=${sci(L.Gp,6)}⟧ scf, cumulative GOR ${f0(L.Rcum,0)} scf/STB, ⟦S_g=${L.Sg.toFixed(3)}⟧.<br><b>Synthetic inputs:</b> correlation-generated fluid properties and Corey curves; the oil viscosity is a placeholder, so the gas–oil ratios are illustrative.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Gas relative permeability and abandonment'));
  addSlider(ctl,S,'Sgc',{label:'Critical gas saturation S_gc',min:0,max:0.2,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'ng',{label:'Gas Corey exponent n_g',min:1,max:4,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'nog',{label:'Oil Corey exponent n_og',min:1,max:4,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'krgE',{label:'Gas end-point k_rg',min:0.2,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Pab',{label:'Abandonment pressure',min:200,max:1000,step:50,fmt:v=>v.toFixed(0)+' psia'},upd);
  ctl.append(out);upd();root._u=upd;
}
