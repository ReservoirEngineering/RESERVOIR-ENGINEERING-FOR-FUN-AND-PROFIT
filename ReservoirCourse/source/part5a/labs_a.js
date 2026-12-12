/* ============ LABS 1-3: Arps decline, secant and tangent, terminal decline ============ */
const niceMax=(v,steps=[1,2,2.5,5,10])=>{if(!(v>0))return 1;const m=Math.pow(10,Math.floor(Math.log10(v))),r=v/m;for(const s of steps)if(r<=s+1e-9)return s*m;return 10*m};
const decades=(lo,hi)=>({ymin:Math.pow(10,Math.floor(Math.log10(lo)+1e-9)),ymax:Math.pow(10,Math.ceil(Math.log10(hi)-1e-9))});
const tgrid=(t1,n=90)=>linspace(0,t1,n);
/* ---- Lab 1: Arps explorer ---- */
const DECL0={qi:900,Di:1.1,b:0.72,qab:4};
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Arps decline: rate, cumulative and economic limit');plots.classList.add('two');
  const S={...DECL0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time',xmin:0,xmax:10,ymin:1,ymax:1000,ylog:1,xl:'time, years',yl:'rate, STB/D'});
  const pB=new Plot(plots,{title:'Cumulative production against time',xmin:0,xmax:10,ymin:0,ymax:100,xl:'time, years',yl:'cumulative, MSTB'});
  const pC=new Plot(plots,{title:'Rate against cumulative production',xmin:0,xmax:100,ymin:1,ymax:1000,ylog:1,xl:'cumulative, MSTB',yl:'rate, STB/D'});
  function upd(){
    const tab=tToQ(S.qi,S.Di,S.b,S.qab),tm=Math.min(niceMax(tab*1.05),100),T=tgrid(tm);
    const eur=npToQ(S.qi,S.Di,S.b,S.qab),yr=decades(S.qab*0.8,S.qi*1.2);
    pA.set({xmax:tm,...yr});
    const cl=(f)=>T.map(t=>[t,f(t)]);
    pA.reset().line(cl(t=>arpsQ(S.qi,S.Di,0,t)),{c:'ink2',w:1.4,dash:'5 4',noPin:1}).line(cl(t=>arpsQ(S.qi,S.Di,1,t)),{c:'ink2',w:1.4,dash:'2 3',noPin:1})
      .line(cl(t=>arpsQ(S.qi,S.Di,S.b,t)),{c:'accent',w:2.6}).hline(S.qab,{c:'warn',label:'economic limit',anchor:'end'}).vline(Math.min(tab,tm),{c:'warn',dash:'4 3'})
      .text(tm*0.97,Math.max(S.qab*1.6,arpsQ(S.qi,S.Di,0,tm*0.9)*1.25),'dashed: exponential, dotted: harmonic',{c:'ink2',size:10.5,anchor:'end'}).draw();
    const cum=t=>arpsNp(S.qi,S.Di,S.b,t)/1000;
    pB.set({xmax:tm,ymax:niceMax(eur/1000*1.1)});
    pB.reset().line(cl(cum),{c:'accent',w:2.6}).hline(eur/1000,{c:'warn',label:'reserves at the limit '+f0(eur/1000)+' MSTB',anchor:'end'}).draw();
    const Ms=cl(t=>t).map(p=>p[0]),qs=Ms.map(t=>arpsQ(S.qi,S.Di,S.b,t)),Ns=Ms.map(t=>cum(t));
    pC.set({xmax:niceMax(eur/1000*1.1),...yr});
    pC.reset().line(Ns.map((n,i)=>[n,qs[i]]),{c:'accent',w:2.6}).hline(S.qab,{c:'warn',dash:'5 4'}).draw();
    const Dab=arpsD(S.Di,S.b,tab);
    out.innerHTML=`Initial effective decline ⟦1-e^{-D_i}=${pc1(effFromNom(S.Di))}⟧ per year. The limit of ⟦${f1(S.qab)}⟧ STB/D is reached after ⟦t_{ab}=${tab<1000?f1(tab):f0(tab)}⟧ years with <b>${f0(eur)}</b> STB produced. At that time the effective decline has eased to ⟦${pc1(effFromNom(Dab))}⟧ per year.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.qi=sl('qi',{label:'Initial rate q_i',min:20,max:5000,log:1,fmt:v=>f0(v)+' STB/D'});
  hs.Di=sl('Di',{label:'Initial nominal decline D_i',min:0.02,max:3,log:1,fmt:v=>f2(v)+' per yr'});
  hs.b=sl('b',{label:'Decline exponent b',min:0,max:1,step:0.01,fmt:v=>f2(v)});
  hs.qab=sl('qab',{label:'Economic limit q_ab',min:0.5,max:100,log:1,fmt:v=>f1(v)+' STB/D'});
  addPresets(ctl,[{name:'Exponential, b = 0',v:{qi:900,Di:0.35,b:0,qab:10}},{name:'Hyperbolic, b = 0.5',v:{qi:600,Di:0.9,b:0.5,qab:10}},{name:'Harmonic, b = 1',v:{qi:400,Di:0.8,b:1,qab:20}},{name:'Example well',v:{...DECL0}}],p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 2: tangent and secant effective decline (illustrative well) ---- */
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Tangent and secant decline definitions (illustrative)');plots.classList.add('two');
  const S={Ds:0.6,b:1,qi:300};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time, with tangent and secant lines',xmin:0,xmax:2,ymin:10,ymax:1000,ylog:1,xl:'time, years',yl:'rate, STB/D'});
  const pB=new Plot(plots,{title:'Nominal decline against time',xmin:0,xmax:3,ymin:0,ymax:2,xl:'time, years',yl:'D(t), per year'});
  function upd(){
    const Di=DiFromSec(S.Ds,S.b),Dsn=nomFromEff(S.Ds),T=tgrid(2,60),T3=tgrid(3,60);
    pA.reset().line(T.map(t=>[t,arpsQ(S.qi,Di,S.b,t)]),{c:'accent',w:2.8}).line(T.map(t=>[t,S.qi*Math.exp(-Di*t)]),{c:'ink2',w:1.8,dash:'6 4',noPin:1}).line(T.map(t=>[t,S.qi*Math.pow(1-S.Ds,t)]),{c:'warn',w:1.8,dash:'2 3',noPin:1})
      .dots([[1,S.qi*(1-S.Ds)]],{c:'warn',r:5}).text(1.95,arpsQ(S.qi,Di,S.b,1.95)*1.25,'data (hyperbolic)',{c:'accent',size:11,anchor:'end'})
      .text(0.05,S.qi*Math.exp(-Di*0.5)*0.55,'tangent: D_i',{c:'ink2',size:11}).text(1.02,S.qi*(1-S.Ds)*1.35,'secant',{c:'warn',size:11}).draw();
    pB.set({ymax:Math.ceil(Di*1.15*5)/5});
    pB.reset().line(T3.map(t=>[t,arpsD(Di,S.b,t)]),{c:'accent',w:2.6}).hline(Di,{c:'ink2',dash:'5 4',label:'D_i',anchor:'end'}).hline(Dsn,{c:'warn',dash:'2 3',label:'secant, nominal',anchor:'end'}).draw();
    out.innerHTML=`First-year secant decline ⟦D_{esi}=${pc0(S.Ds)}⟧ with ⟦b=${f2(S.b)}⟧ gives a tangent nominal decline ⟦D_i=\\dfrac{(1-${f2(S.Ds)})^{-${f2(S.b)}}-1}{${f2(S.b)}}=${f3(Di)}⟧ per year. The tangent line alone would fall to ⟦${f1(S.qi*Math.exp(-Di))}⟧ STB/D in a year (effective decline ${pc1(effFromNom(Di))}). The data fall to ⟦${f1(S.qi*(1-S.Ds))}⟧ STB/D.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd);
  sl('Ds',{label:'First-year secant effective decline D_esi',min:0.05,max:0.9,step:0.01,fmt:v=>f0(100*v)+' %'});
  sl('b',{label:'Decline exponent b',min:0.1,max:1,step:0.01,fmt:v=>f2(v)});
  ctl.append(out,h('p',{class:'note'},'The initial rate of 300 STB/D and the declines are illustrative.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 3: terminal decline ---- */
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Hyperbolic forecast with a terminal decline');plots.classList.add('two');
  const S={...DECL0,a:0.10};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time',xmin:0,xmax:60,ymin:1,ymax:1000,ylog:1,xl:'time, years',yl:'rate, STB/D'});
  const pB=new Plot(plots,{title:'Cumulative production against time',xmin:0,xmax:60,ymin:0,ymax:1000,xl:'time, years',yl:'cumulative, MSTB'});
  function upd(){
    const H=hybrid(S.qi,S.Di,S.b,S.a,S.qab),tm=Math.min(niceMax(Math.max(H.tH,H.life)*1.04),150),T=tgrid(tm,140),yr=decades(S.qab*0.8,S.qi*1.2);
    const th=T.filter(t=>t<=H.tH+1e-9),tt=T.filter(t=>t<=H.life+1e-9);
    pA.set({xmax:tm,...yr});
    pA.reset().line(th.map(t=>[t,arpsQ(S.qi,S.Di,S.b,t)]),{c:'accent',w:2.6}).line(tt.map(t=>[t,hybQ(S.qi,S.Di,S.b,H,t)]),{c:'oil',w:2.4,dash:'6 4'}).hline(S.qab,{c:'warn',dash:'4 3'})
      .text(tm*0.98,S.qab*1.5,'economic limit',{c:'warn',size:10.5,anchor:'end'});
    if(H.tt>0&&H.tt<tm)pA.vline(H.tt,{c:'oil',dash:'3 3'}).dots([[H.tt,H.qt]],{c:'oil',r:5});
    pA.text(Math.min(tm*0.5,H.tH*0.55),arpsQ(S.qi,S.Di,S.b,Math.min(tm*0.5,H.tH*0.55))*2.1,'hyperbolic only',{c:'accent',size:11}).draw();
    const Np=(t)=>arpsNp(S.qi,S.Di,S.b,t)/1000,hN=(t)=>hybNp(S.qi,S.Di,S.b,H,t)/1000;
    pB.set({xmax:tm,ymax:niceMax(Math.max(H.NpH,H.Np)/1000*1.12)});
    pB.reset().line(th.map(t=>[t,Np(t)]),{c:'accent',w:2.6}).line(tt.map(t=>[t,hN(t)]),{c:'oil',w:2.4,dash:'6 4'})
      .text(tm*0.98,H.NpH/1000*1.04,'hyperbolic '+f0(H.NpH/1000),{c:'accent',size:11,anchor:'end'}).text(tm*0.98,H.Np/1000*0.9,'with terminal '+f0(H.Np/1000),{c:'oil',size:11,anchor:'end'}).draw();
    out.innerHTML=H.noTail?`The economic limit is reached in the hyperbolic period, before the nominal decline falls to ⟦D_t=${f4(H.Dt)}⟧, so the two forecasts agree: life ⟦${f1(H.tH)}⟧ years, ⟦${f0(H.NpH)}⟧ STB.`:
      (H.tt<=0?`The terminal decline ⟦D_t=${f4(H.Dt)}⟧ per year is at least ⟦D_i⟧, so the forecast is exponential from the start: life ⟦${f1(H.life)}⟧ years, ⟦${f0(H.Np)}⟧ STB.`:
      `⟦D_t=-\\ln(1-${f2(S.a)})=${f4(H.Dt)}⟧ per year. Transition at ⟦t_t=${f2(H.tt)}⟧ years and ⟦q_t=${f1(H.qt)}⟧ STB/D, then an exponential tail of ⟦${f1(H.texp)}⟧ years. Life <b>${f1(H.life)}</b> years and <b>${f0(H.Np)}</b> STB, against ${f1(H.tH)} years and ${f0(H.NpH)} STB for the hyperbola alone (${pc1(1-H.Np/H.NpH)} less oil, ${f1(H.tH-H.life)} fewer years).`);
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.qi=sl('qi',{label:'Initial rate q_i',min:50,max:3000,log:1,fmt:v=>f0(v)+' STB/D'});
  hs.Di=sl('Di',{label:'Initial nominal decline D_i',min:0.1,max:4,log:1,fmt:v=>f2(v)+' per yr'});
  hs.b=sl('b',{label:'Decline exponent b',min:0.05,max:1.6,step:0.01,fmt:v=>f2(v)});
  hs.qab=sl('qab',{label:'Economic limit q_ab',min:1,max:50,log:1,fmt:v=>f1(v)+' STB/D'});
  hs.a=sl('a',{label:'Minimum effective decline a',min:0.01,max:0.3,step:0.005,fmt:v=>f1(100*v)+' % per yr'});
  addPresets(ctl,[{name:'Example well',v:{...DECL0,a:0.10}},{name:'Low limit, 2 STB/D',v:{...DECL0,qab:2,a:0.10}},{name:'Fitted b above 1',v:{qi:800,Di:2,b:1.4,qab:5,a:0.07}}],p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
