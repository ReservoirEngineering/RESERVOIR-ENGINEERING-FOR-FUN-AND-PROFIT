/* ============ LABS 5-8: decision tree and utility, value of information, portfolio and farm-out, a risked development ============ */
const treeP=S=>({c:S.c,pH:S.pH,vH:S.vH,vM:S.vM,pN:S.pN,vN1:S.vN1,vN2:S.vN2,a:1/(S.R*1e6)});
/* ---- Lab 5: decision tree and risk attitude ---- */
const L5D={c:20,pH:0.45,vH:300,vM:40,pN:0.5,vN1:220,vN2:-30,R:667};
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Decision tree with an exponential utility (synthetic numbers, $ million)');plots.classList.add('two');
  const S={...L5D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Utility of a payoff',xmin:-50,xmax:350,ymin:-0.5,ymax:1,xl:'payoff, $ million',yl:'utility'});
  const pB=new Plot(plots,{title:'Certain equivalent against risk tolerance',xmin:2,xmax:3.7,ymin:0,ymax:150,xl:'log10 of risk tolerance, $ million',yl:'certain equivalent, $ million'});
  function upd(){
    const P=treeP(S),t=tree(P),a=1/S.R,X=linspace(-50,350,60);
    pA.set({ymin:Math.min(-0.2,uExp(-50,a)*1.1),ymax:Math.max(0.3,uExp(350,a)*1.05)});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'}).line(X.map(x=>[x,uExp(x,a)]),{c:'accent',w:2.6}).line([[-50,uExp(-50,a)],[350,uExp(350,a)]],{c:'ink2',w:1.2,dash:'3 3',noPin:1}).dots([[t.ceA,uExp(t.ceA,a)],[t.ceN,uExp(t.ceN,a)]],{c:'warn',r:5}).text(t.ceA+6,uExp(t.ceA,a)-0.07,'appraise',{c:'warn',size:11}).text(t.ceN+6,uExp(t.ceN,a)-0.07,'no appraisal',{c:'warn',size:11}).draw();
    const Rs=linspace(2,3.7,18).map(l=>Math.pow(10,l)),cA=[],cN=[];Rs.forEach((R,k)=>{const q=tree({...P,a:1/(R*1e6)});cA.push([Math.log10(R),q.ceA]);cN.push([Math.log10(R),q.ceN])});
    const all=[...cA,...cN].map(p=>p[1]);pB.set({ymin:Math.floor(Math.min(0,...all)/50)*50,ymax:Math.ceil(Math.max(...all,t.emvA,t.emvN)/50)*50});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).line(cA,{c:'accent',w:2.6,noPin:1}).line(cN,{c:'ink2',w:2.2,dash:'5 4',noPin:1}).vline(Math.log10(S.R),{c:'warn',dash:'3 3'}).text(3.68,pB.o.ymax*0.93,'solid: appraise · dashed: no appraisal',{c:'ink2',size:10.5,anchor:'end'}).draw();
    const best=t.emvA>=t.emvN?'appraise':'skip the appraisal',bc=t.ceA>=t.ceN?'appraise':'skip the appraisal';
    out.innerHTML=`<b>Appraise</b>: payoff after a high-quality result ${f1(t.dH)}, after a marginal result ${f1(t.dM)}; expected value <b>${f1(t.emvA)}</b>, certain equivalent ${f1(t.ceA)}. <b>No appraisal</b>: expected value <b>${f1(t.emvN)}</b>, certain equivalent ${f1(t.ceN)}. By expected value: ${best}. With a risk tolerance of $${f0(S.R)} million: ${bc}. The gap between expected value and certain equivalent is the risk premium: ${f1(t.emvA-t.ceA)} for appraising and ${f1(t.emvN-t.ceN)} for not.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.c=sl('c',{label:'Appraisal cost',min:0,max:80,step:1,fmt:v=>f0(v)+' $ million'});
  hs.pH=sl('pH',{label:'Chance of a high-quality result',min:0.05,max:0.95,step:0.01,fmt:v=>f2(v)});
  hs.vH=sl('vH',{label:'Development value, high quality',min:100,max:600,step:5,fmt:v=>f0(v)+' $ million'});
  hs.vM=sl('vM',{label:'Development value, marginal',min:-100,max:150,step:5,fmt:v=>f0(v)+' $ million'});
  hs.pN=sl('pN',{label:'No appraisal: chance of the good case',min:0.1,max:0.9,step:0.01,fmt:v=>f2(v)});
  hs.vN2=sl('vN2',{label:'No appraisal: value of the bad case',min:-200,max:0,step:5,fmt:v=>f0(v)+' $ million'});
  hs.R=sl('R',{label:'Risk tolerance R = 1/a',min:100,max:5000,step:10,fmt:v=>f0(v)+' $ million'});
  addPresets(ctl,[{name:'Base case',v:{...L5D}},{name:'Risk-averse, R = $150 million',v:{R:150}},{name:'Costly appraisal, $80 million',v:{c:80}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 6: Bayes and value of information ---- */
const L6D={...BAY0};
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Bayes updating and the value of a test (synthetic numbers, $ million)');plots.classList.add('two');
  const S={...L6D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Posterior chance of a hydrocarbon-bearing reservoir',xmin:0,xmax:1,ymin:0,ymax:1,xl:'prior chance, before the test',yl:'chance after the test'});
  const pB=new Plot(plots,{title:'Value of information against the prior chance',xmin:0,xmax:1,ymin:0,ymax:60,xl:'prior chance, before the test',yl:'value, $ million'});
  function upd(){
    const b=bayes(S),Pr=linspace(0.01,0.99,50),L=Pr.map(p=>bayes({...S,pH:p}));
    pA.reset().line([[0,0],[1,1]],{c:'ink2',w:1,dash:'3 3',noPin:1}).line(Pr.map((p,k)=>[p,L[k].postP]),{c:'accent',w:2.6}).line(Pr.map((p,k)=>[p,L[k].postN]),{c:'warn',w:2.2}).dots([[S.pH,b.postP],[S.pH,b.postN]],{c:'gas',r:5}).vline(S.pH,{c:'ink2',dash:'3 3'})
      .text(0.97,0.16,'blue: after a positive test',{c:'accent',size:10.5,anchor:'end'}).text(0.97,0.08,'orange: after a negative test',{c:'warn',size:10.5,anchor:'end'}).draw();
    const my=niceMax(Math.max(...L.map(l=>l.evpi),S.cost)*1.1,[1,2,2.5,5,10]);
    pB.set({ymax:my});pB.reset().line(Pr.map((p,k)=>[p,L[k].evpi]),{c:'ink2',w:2.2,dash:'5 4',noPin:1}).line(Pr.map((p,k)=>[p,L[k].evsi]),{c:'accent',w:2.6}).hline(S.cost,{c:'warn',dash:'4 3'}).vline(S.pH,{c:'ink2',dash:'3 3'})
      .text(0.97,my*0.93,'dashed: perfect information',{c:'ink2',size:10.5,anchor:'end'}).text(0.97,my*0.85,'solid: this test',{c:'accent',size:10.5,anchor:'end'}).text(0.97,S.cost+my*0.03,'test cost',{c:'warn',size:10.5,anchor:'end'}).draw();
    out.innerHTML=`Chance of a positive result P(S) = <b>${f3(b.ps)}</b>. After a positive result the chance of success is <b>${f3(b.postP)}</b> and the development is worth ${f1(b.dP)}. After a negative result the chance is ${f3(b.postN)} and the development is worth ${f1(b.dN)}, so it is not done. Without the test the value is ${f1(b.emv0)}. The test is worth <b>${f2(b.evsi)}</b> (expected value of sample information) against a cost of ${f1(S.cost)}, a net <b>${f2(b.net)}</b>. Perfect information would be worth ${f1(b.evpi)}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.pH=sl('pH',{label:'Prior chance P(H)',min:0.05,max:0.95,step:0.01,fmt:v=>f2(v)});
  hs.sens=sl('sens',{label:'Test detects a real reservoir, P(S|H)',min:0.5,max:1,step:0.01,fmt:v=>f2(v)});
  hs.fp=sl('fp',{label:'False positive rate, P(S|not H)',min:0,max:0.6,step:0.01,fmt:v=>f2(v)});
  hs.cost=sl('cost',{label:'Test cost',min:0,max:30,step:0.5,fmt:v=>f1(v)+' $ million'});
  hs.vH=sl('vH',{label:'Development value if H',min:100,max:500,step:5,fmt:v=>f0(v)+' $ million'});
  hs.vL=sl('vL',{label:'Development value if not H',min:-200,max:0,step:5,fmt:v=>f0(v)+' $ million'});
  addPresets(ctl,[{name:'Base case',v:{...L6D}},{name:'Poor test, false positives 0.5',v:{fp:0.5}},{name:'Very reliable test',v:{sens:0.98,fp:0.05}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 7: portfolio and farm-out ---- */
const L7D={lam:0.03,rho:0,Ps:0.25,V:300,C:30,f:0.5,kappa:0.8,cap:20};
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Portfolio weights and a farm-out (synthetic projects, $ million)');plots.classList.add('two');
  const S={...L7D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Best mix of three projects against risk aversion',xmin:0,xmax:0.15,ymin:0,ymax:1,xl:'risk aversion λ',yl:'fraction of capital'});
  const pB=new Plot(plots,{title:'Expected value against risk (standard deviation) of the best mix',xmin:0,xmax:6,ymin:0,ymax:6,xl:'standard deviation, $ million',yl:'expected value, $ million'});
  function upd(){
    const Pp={...PORT0,rho:S.rho},Ls=linspace(0.002,0.15,16),R=Ls.map(l=>portOpt(Pp,l)),r0=portOpt(Pp,S.lam);
    pA.reset().line(Ls.map((l,k)=>[l,R[k].w[0]]),{c:'accent',w:2.4,noPin:1}).line(Ls.map((l,k)=>[l,R[k].w[1]]),{c:'warn',w:2.4,noPin:1}).line(Ls.map((l,k)=>[l,R[k].w[2]]),{c:'oil',w:2.4,noPin:1}).vline(S.lam,{c:'ink2',dash:'3 3'})
      .text(0.148,0.93,'A: EMV 5, SD 5',{c:'accent',size:10.5,anchor:'end'}).text(0.148,0.85,'B: EMV 4, SD 2',{c:'warn',size:10.5,anchor:'end'}).text(0.148,0.77,'C: EMV 2, SD 1',{c:'oil',size:10.5,anchor:'end'}).draw();
    pB.reset().line(R.map(r=>[r.sd,r.m]),{c:'accent',w:2.6}).dots([[r0.sd,r0.m]],{c:'warn',r:6}).draw();
    const fm=farm({Ps:S.Ps,V:S.V,C:S.C,f:S.f,kappa:S.kappa,cap:S.cap});
    out.innerHTML=`<b>Portfolio</b> at λ = ${f3(S.lam)}: ${f0(100*r0.w[0])}% in A, ${f0(100*r0.w[1])}% in B, ${f0(100*r0.w[2])}% in C, with expected value ${f2(r0.m)} and standard deviation ${f2(r0.sd)}. <b>Farm-out</b> (the company keeps ${f0(100*S.f)}% and the partner carries part of its cost): expected value ${f1(fm.own)} before, <b>${f2(fm.emv)}</b> after. The dry-hole cost to the company falls from ${f1(fm.atRiskBefore)} to <b>${f1(fm.atRiskAfter)}</b>, and the value if successful becomes ${f1(fm.succ)} instead of ${f1(S.V)}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.lam=sl('lam',{label:'Risk aversion λ',min:0,max:0.15,step:0.005,fmt:v=>f3(v)});
  hs.rho=sl('rho',{label:'Correlation between projects',min:-0.5,max:0.9,step:0.05,fmt:v=>f2(v)});
  hs.Ps=sl('Ps',{label:'Farm-out well: chance of success',min:0.1,max:0.6,step:0.01,fmt:v=>f2(v)});
  hs.f=sl('f',{label:'Working interest kept',min:0.1,max:1,step:0.05,fmt:v=>f0(100*v)+' %'});
  hs.kappa=sl('kappa',{label:'Carry: share of your well cost paid by partner',min:0,max:1,step:0.05,fmt:v=>f0(100*v)+' %'});
  hs.cap=sl('cap',{label:'Cap on the carry',min:0,max:40,step:1,fmt:v=>f0(v)+' $ million'});
  addPresets(ctl,[{name:'Base case',v:{...L7D}},{name:'No carry',v:{kappa:0}},{name:'Correlated projects, ρ = 0.8',v:{rho:0.8}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 8: a risked development ---- */
const L8D={price:70,vol:0.30,p50:20,ratio:2,lift:12,capex:350,disc:0.10,rho:0,R:1000,N:5000,seed:11};
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','A risked development: price and volume uncertainty (synthetic model, $ million)');plots.classList.add('two');
  const S={...L8D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Distribution of the development value (NPV)',xmin:-400,xmax:2000,ymin:0,ymax:0.1,xl:'net present value, $ million',yl:'fraction of trials per bin'});
  const pB=new Plot(plots,{title:'Probability that the value is exceeded',xmin:-400,xmax:2000,ymin:0,ymax:1,xl:'net present value, $ million',yl:'probability of exceeding'});
  function upd(){
    const m=devRun(S),lo=Math.floor(Math.min(m.min,-100)/200)*200,hi=Math.max(lo+400,Math.ceil(Math.min(Math.max(m.p10,0)*2.2,m.max)/200)*200,Math.ceil((m.p10+1)/200)*200),sp=stepPts(m.s,lo,hi,36);
    pA.set({xmin:lo,xmax:hi,ymax:Math.ceil(sp.top*1.3*100)/100});
    pA.reset().area(sp.pts,0,{c:'accent',op:.35}).vline(0,{c:'ink2'}).vline(m.p90,{c:'warn',dash:'4 3'}).vline(m.p50,{c:'ink2',dash:'4 3'}).vline(m.p10,{c:'ok',dash:'4 3'}).vline(m.mean,{c:'gas'})
      .text(m.p90-(hi-lo)*0.01,pA.o.ymax*0.95,'P90',{c:'warn',size:11,anchor:'end'}).text(m.p50-(hi-lo)*0.01,pA.o.ymax*0.85,'P50',{c:'ink2',size:11,anchor:'end'}).text(m.p10+(hi-lo)*0.01,pA.o.ymax*0.95,'P10',{c:'ok',size:11}).text(m.mean+(hi-lo)*0.01,pA.o.ymax*0.75,'EMV',{c:'gas',size:11}).draw();
    const n=m.s.length;let j=0;const pts=linspace(lo,hi,70).map(x=>{while(j<n&&m.s[j]<x)j++;return[x,1-j/n]});
    pB.set({xmin:lo,xmax:hi});pB.reset().line(pts,{c:'accent',w:2.6}).hline(0.9,{c:'warn',dash:'3 3'}).hline(0.5,{c:'ink2',dash:'3 3'}).hline(0.1,{c:'ok',dash:'3 3'}).vline(0,{c:'ink2'}).draw();
    out.innerHTML=`Expected value <b>${f0(m.mean)}</b>. P90 <b>${f0(m.p90)}</b>, P50 ${f0(m.p50)}, P10 <b>${f0(m.p10)}</b>. Chance of a loss <b>${f1(100*m.ploss)}%</b>. Certain equivalent at a risk tolerance of $${f0(S.R)} million: ${f0(m.ce)}. The mean lies above the median because the value is skewed to the right.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.price=sl('price',{label:'Mean oil price',min:30,max:120,step:1,fmt:v=>f0(v)+' $/bbl'});
  hs.vol=sl('vol',{label:'Price volatility',min:0.05,max:0.6,step:0.01,fmt:v=>f0(100*v)+' %'});
  hs.p50=sl('p50',{label:'Volume, P50',min:5,max:40,step:0.5,fmt:v=>f1(v)+' million bbl'});
  hs.ratio=sl('ratio',{label:'Volume range, P10 ÷ P90',min:1.2,max:5,step:0.05,fmt:v=>f2(v)});
  hs.lift=sl('lift',{label:'Lifting cost',min:2,max:30,step:0.5,fmt:v=>f1(v)+' $/bbl'});
  hs.capex=sl('capex',{label:'Capital cost',min:100,max:800,step:10,fmt:v=>f0(v)+' $ million'});
  hs.disc=sl('disc',{label:'Discount rate',min:0.04,max:0.2,step:0.01,fmt:v=>f0(100*v)+' %'});
  hs.rho=sl('rho',{label:'Correlation of price and volume',min:-0.8,max:0.8,step:0.05,fmt:v=>f2(v)});
  hs.R=sl('R',{label:'Risk tolerance R = 1/a',min:100,max:5000,step:50,fmt:v=>f0(v)+' $ million'});
  addPresets(ctl,[{name:'Base case',v:{...L8D}},{name:'Low price, $50',v:{price:50}},{name:'Wide volume range, 4',v:{ratio:4}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
