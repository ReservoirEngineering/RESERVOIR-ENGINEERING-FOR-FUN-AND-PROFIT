/* ============ LABS 4-6: multilayer well, Parsifal 21-1 match, forecasting from a changing history ============ */
/* ---- Lab 4: multilayer well and early-time fits (illustrative layers) ---- */
const ML0={q1:500,q2:200,q3:100,e3:0.10,win:2};
const mlLayers=S=>[{q:S.q1,eff:0.40},{q:S.q2,eff:0.15},{q:S.q3,eff:S.e3}];
function mlFits(S){
  const L=mlLayers(S),n=Math.round(S.win*12)+1,t=Array.from({length:n},(_,i)=>i/12),q=t.map(x=>layerQ(L,x)),q0=q[0];
  return{L,t,q,q0,ex:fitArps(t,q,{mode:'exp',qi:q0}),hy:fitArps(t,q,{mode:'hypfix',qi:q0,bmax:1})};
}
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Multilayer well: sum of exponentials and early-time fits (illustrative)');plots.classList.add('two');
  const S={...ML0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time',xmin:0,xmax:20,ymin:1,ymax:1000,ylog:1,xl:'time, years',yl:'rate, STB/D'});
  const pB=new Plot(plots,{title:'Cumulative production against time',xmin:0,xmax:20,ymin:0,ymax:1200,xl:'time, years',yl:'cumulative, MSTB'});
  function upd(){
    const F=mlFits(S),L=F.L,T=tgrid(20,100),qtot=S.q1+S.q2+S.q3,yr=decades(1,Math.max(qtot*1.2,10));
    const tr=(f)=>T.map(t=>[t,f(t)]);
    pA.set(yr);
    pA.reset().line(tr(t=>L[0].q*Math.exp(-nomFromEff(L[0].eff)*t)),{c:'ink2',w:1.2,dash:'5 4',noPin:1}).line(tr(t=>L[1].q*Math.exp(-nomFromEff(L[1].eff)*t)),{c:'ink2',w:1.2,dash:'2 3',noPin:1}).line(tr(t=>L[2].q*Math.exp(-nomFromEff(L[2].eff)*t)),{c:'ink2',w:1.2,dash:'8 3 2 3',noPin:1})
      .line(tr(t=>layerQ(L,t)),{c:'accent',w:2.8}).line(tr(t=>arpsQ(F.q0,F.ex.Di,0,t)),{c:'warn',w:2,dash:'6 4'}).line(tr(t=>arpsQ(F.q0,F.hy.Di,F.hy.b,t)),{c:'oil',w:2,dash:'3 3'})
      .dots(F.t.map((t,i)=>[t,F.q[i]]),{c:'ink',r:2.2}).vline(S.win,{c:'ink2',dash:'2 3'})
      .text(19.8,yr.ymax*0.5,'solid: true sum',{c:'accent',size:11,anchor:'end'}).text(19.8,yr.ymax*0.3,'dotted: hyperbolic fit',{c:'oil',size:11,anchor:'end'}).text(19.8,yr.ymax*0.18,'dashed: exponential fit',{c:'warn',size:11,anchor:'end'}).draw();
    const tn=layerNp(L,20)/1000,hn=arpsNp(F.q0,F.hy.Di,F.hy.b,20)/1000,en=arpsNp(F.q0,F.ex.Di,0,20)/1000;
    pB.set({ymax:niceMax(tn*1.12)});
    pB.reset().line(tr(t=>layerNp(L,t)/1000),{c:'accent',w:2.8}).line(tr(t=>arpsNp(F.q0,F.hy.Di,F.hy.b,t)/1000),{c:'oil',w:2,dash:'3 3'}).line(tr(t=>arpsNp(F.q0,F.ex.Di,0,t)/1000),{c:'warn',w:2,dash:'6 4'})
      .text(19.8,tn*0.42,'true '+f0(tn),{c:'accent',size:11,anchor:'end'}).text(19.8,tn*0.31,'hyperbolic fit '+f0(hn),{c:'oil',size:11,anchor:'end'}).text(19.8,tn*0.20,'exponential fit '+f0(en),{c:'warn',size:11,anchor:'end'}).draw();
    const r2e=r2of(F.t,F.q,{qi:F.q0,Di:F.ex.Di,b:0}),r2h=r2of(F.t,F.q,{qi:F.q0,Di:F.hy.Di,b:F.hy.b});
    out.innerHTML=`Fitted to the first ⟦${f2(S.win)}⟧ years: exponential ⟦D=${f3(F.ex.Di)}⟧ per year (⟦r^2=${f4(r2e)}⟧); hyperbolic ⟦D_i=${f3(F.hy.Di)}⟧ per year, ⟦b=${f3(F.hy.b)}⟧ (⟦r^2=${f4(r2h)}⟧). At 20 years the true rate is ⟦${f1(layerQ(L,20))}⟧ STB/D, the hyperbolic fit gives ⟦${f1(arpsQ(F.q0,F.hy.Di,F.hy.b,20))}⟧ and the exponential fit ⟦${f1(arpsQ(F.q0,F.ex.Di,0,20))}⟧. Cumulative at 20 years: true <b>${f0(tn)}</b> MSTB, hyperbolic ${f0(hn)} (${pc0(1-hn/tn)} short), exponential ${f0(en)} (${pc0(1-en/tn)} short).`;
  }
  const hs={},sl=(k,o)=>hs[k]=addSlider(ctl,S,k,o,upd);
  sl('q1',{label:'Layer 1 initial rate (decline 40 %/yr)',min:100,max:1000,step:10,fmt:v=>f0(v)+' STB/D'});
  sl('q2',{label:'Layer 2 initial rate (decline 15 %/yr)',min:0,max:500,step:10,fmt:v=>f0(v)+' STB/D'});
  sl('q3',{label:'Layer 3 initial rate',min:0,max:400,step:10,fmt:v=>f0(v)+' STB/D'});
  sl('e3',{label:'Layer 3 effective decline',min:0.02,max:0.3,step:0.005,fmt:v=>f1(100*v)+' %/yr'});
  sl('win',{label:'Years of history used for the fits',min:0.5,max:4,step:0.25,fmt:v=>f2(v)+' yr'});
  addPresets(ctl,[{name:'Three layers',v:{...ML0}},{name:'Two similar layers',v:{q1:500,q2:300,q3:0,e3:0.10,win:2}},{name:'Tight third layer',v:{q1:500,q2:200,q3:300,e3:0.04,win:2}}],p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c.set(S[k]));upd()});
  ctl.append(out,h('p',{class:'note'},'The layer rates and declines are illustrative. They are chosen to show the effect, not taken from a field.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 5: Parsifal 21-1 decline match ---- */
const PFIT=(()=>{let c=null;return()=>{if(c)return c;const t=PARS.rows.map(r=>r.t),q=PARS.rows.map(r=>r.q);c={t,q,free:fitArps(t,q,{mode:'hyp',bmax:3}),forced:fitForced(t,q)};return c}})();
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Parsifal 21-1: fit, forecast and reserves');plots.classList.add('two');
  const F0=PFIT(),S={qi:F0.free.qi,Di:F0.free.Di,b:F0.free.b,qab:5,a:0.10};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Rate against time',xmin:0,xmax:40,ymin:1,ymax:3000,ylog:1,xl:'years since 1 March 2016',yl:'rate, STB/D'});
  const pB=new Plot(plots,{title:'Rate against cumulative production',xmin:0,xmax:1000,ymin:1,ymax:3000,ylog:1,xl:'cumulative, MSTB',yl:'rate, STB/D'});
  function upd(){
    const m={qi:S.qi,Di:S.Di,b:S.b},R=PARS.rows,tc=PARS.tCut,tab=tToQ(m.qi,m.Di,m.b,S.qab),H=hybrid(m.qi,m.Di,m.b,S.a,S.qab),rs=reservesAfter(m,tc,S.qab,S.a);
    const tm=Math.min(niceMax(Math.max(tab,H.life)*1.05),60),T=tgrid(tm,150),th=T.filter(t=>t<=tab),tg=T.filter(t=>t<=H.life);
    const err=Math.sqrt(sseOf(F0.t,F0.q,m)/R.length),np=t=>arpsNp(m.qi,m.Di,m.b,t)/1000;
    const yr=decades(S.qab*0.7,3000);
    pA.set({xmax:tm,...yr});
    pA.reset().line(th.map(t=>[t,arpsQ(m.qi,m.Di,m.b,t)]),{c:'accent',w:2.6}).line(tg.map(t=>[t,hybQ(m.qi,m.Di,m.b,H,t)]),{c:'oil',w:2.2,dash:'6 4'}).dots(R.map(r=>[r.t,r.q]),{c:'ink',r:3.2})
      .hline(S.qab,{c:'warn',dash:'4 3'}).vline(tc,{c:'ink2',dash:'2 3'}).text(tc+tm*0.012,yr.ymax*0.5,'1 Jan 2018',{c:'ink2',size:10.5}).text(tm*0.98,S.qab*1.5,'economic limit',{c:'warn',size:10.5,anchor:'end'}).draw();
    pB.set({xmax:niceMax(Math.max(np(tab),np(H.life<tab?H.life:tab))*1.08),...yr});
    pB.reset().line(th.map(t=>[np(t),arpsQ(m.qi,m.Di,m.b,t)]),{c:'accent',w:2.6}).line(tg.map(t=>[hybNp(m.qi,m.Di,m.b,H,t)/1000,hybQ(m.qi,m.Di,m.b,H,t)]),{c:'oil',w:2.2,dash:'6 4'}).dots(R.map(r=>[r.np/1000,r.q]),{c:'ink',r:3.2}).hline(S.qab,{c:'warn',dash:'4 3'}).draw();
    out.innerHTML=`Fit error: root-mean-square ⟦${f1(err)}⟧ STB/D over the 19 months. Production to the last data point: ⟦${f0(PARS.npData)}⟧ STB. To ⟦${f1(S.qab)}⟧ STB/D the hyperbola lasts ⟦${tab<1000?f1(tab):f0(tab)}⟧ years. Reserves on 1 January 2018: <b>${f0(rs.hyp)}</b> STB. With a minimum decline of ⟦${f1(100*S.a)}⟧ percent per year, the transition is at ⟦${f1(H.tt)}⟧ years and ⟦${f1(H.qt)}⟧ STB/D, life is ⟦${f1(H.life)}⟧ years, and reserves are <b>${f0(rs.hy)}</b> STB.`;
  }
  const hs={},sl=(k,o)=>hs[k]=addSlider(ctl,S,k,o,upd);
  sl('qi',{label:'Initial rate q_i',min:300,max:3000,step:1,fmt:v=>f0(v)+' STB/D'});
  sl('Di',{label:'Initial nominal decline D_i',min:0.05,max:4,step:0.005,fmt:v=>f3(v)+' per yr'});
  sl('b',{label:'Decline exponent b',min:0,max:1.5,step:0.005,fmt:v=>f3(v)});
  sl('qab',{label:'Economic limit q_ab',min:1,max:50,log:1,fmt:v=>f1(v)+' STB/D'});
  sl('a',{label:'Minimum effective decline a',min:0.02,max:0.3,step:0.005,fmt:v=>f1(100*v)+' % per yr'});
  addPresets(ctl,[{name:'Best fit',v:()=>PFIT().free},{name:'Forced through last point',v:()=>PFIT().forced}],p=>{const m=p.v();S.qi=m.qi;S.Di=m.Di;S.b=m.b;['qi','Di','b'].forEach(k=>hs[k].set(S[k]));upd()});
  ctl.append(out,h('p',{class:'note'},'Monthly volumes are converted to daily rates with the calendar days of each month and plotted at the start of the month. Time is measured from 1 March 2016. The data are in the Units and constants page.'));upd();root._u=upd;root._S=S;
}
/* ---- Lab 6: forecasting from a changing history ---- */
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Forecasting from part of a changing history (example well)');plots.classList.add('two');
  const S={s:0,e:12,mode:'exp'};const out=h('div',{class:'out'});
  const yr=m=>1999+(m+11)/12;
  const pA=new Plot(plots,{title:'Monthly average oil rate',xmin:1999.9,xmax:2010.6,ymin:10,ymax:2000,ylog:1,xl:'calendar year',yl:'rate, STB/D',xf:v=>String(Math.round(v))});
  const pB=new Plot(plots,{title:'Cumulative production after the fit period',xmin:1999.9,xmax:2010.6,ymin:0,ymax:1500,xl:'calendar year',yl:'cumulative, MSTB',xf:v=>String(Math.round(v))});
  function upd(){
    const s=Math.round(S.s),W=wellFit(s,Math.round(S.e),S.mode),e=W.e,f=W.f;
    const M=Array.from({length:127},(_,i)=>i),mq=W.mq,mc=W.mc;
    pA.reset().dots(M.filter(m=>m>=s&&m<=e).map(m=>[yr(m),WELLH[m]]),{c:'ink',r:3}).dots(M.filter(m=>m<s||m>e).map(m=>[yr(m),WELLH[m]]),{c:'ink2',r:2.4,op:.55})
      .line(M.filter(m=>m>=s).map(m=>[yr(m),mq(m)]),{c:'warn',w:2.4}).vline(yr(e),{c:'ink2',dash:'3 3'}).text(yr(e)+0.1,1500,'end of fit data',{c:'ink2',size:10.5}).draw();
    let cumA=[],c=0;M.forEach(m=>{c+=WELLH[m]*YR/12/1000;cumA.push([yr(m),c])});
    const fc=W.fc,act=W.act,base=cumA[e][1];
    pB.set({ymax:niceMax(Math.max(cumA[126][1],base+fc/1000)*1.1)});
    pB.reset().line(cumA,{c:'ink',w:2.2}).line(M.filter(m=>m>=e).map(m=>[yr(m),base+(mc(m)-mc(e))/1000]),{c:'warn',w:2.4,dash:'6 4'})
      .text(2010.5,cumA[126][1]*0.93,'actual',{c:'ink',size:11,anchor:'end'}).text(2010.5,(base+fc/1000)*1.04,'forecast',{c:'warn',size:11,anchor:'end'}).draw();
    const last12=W.last12;
    out.innerHTML=`${S.mode==='exp'?`Exponential fit to months ${s} to ${e}: ⟦q_i=${f0(f.qi)}⟧ STB/D, ⟦D=${f3(f.Di)}⟧ per year.`:`Hyperbolic fit to months ${s} to ${e}: ⟦q_i=${f0(f.qi)}⟧ STB/D, ⟦D_i=${f3(f.Di)}⟧ per year, ⟦b=${f3(f.b)}⟧.`} The model rate in the last month is ⟦${f0(mq(126))}⟧ STB/D, against an average of ⟦${f0(last12)}⟧ over the last 12 months of data. Cumulative after the fit period: forecast <b>${f0(fc/1000)}</b> MSTB, actual <b>${f0(act/1000)}</b> MSTB, a ratio of ⟦${f2(fc/act)}⟧.`;
  }
  const hs={},sl=(k,o)=>hs[k]=addSlider(ctl,S,k,o,upd);
  sl('s',{label:'First month used (month 0 is December 1999)',min:0,max:60,step:1,fmt:v=>f0(v)+' mo'});
  sl('e',{label:'Last month used',min:6,max:100,step:1,fmt:v=>f0(v)+' mo'});
  addSelect(ctl,'l6m','Model',[['exp','Exponential'],['hyp','Hyperbolic (b up to 1)']],S.mode,v=>{S.mode=v;upd()});
  addPresets(ctl,[{name:'First year',v:{s:0,e:12}},{name:'First two years',v:{s:0,e:25}},{name:'After the spring jump',v:{s:17,e:48}},{name:'Last stretch',v:{s:61,e:100}}],p=>{S.s=p.v.s;S.e=p.v.e;['s','e'].forEach(k=>hs[k].set(S[k]));upd()});
  ctl.append(out,h('p',{class:'note'},'Example monthly average rates for one well, 127 months from December 1999 (month 0). Filled dots are the data used for the fit and grey dots are the rest.'));upd();root._u=upd;root._S=S;
}
