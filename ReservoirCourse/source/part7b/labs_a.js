/* ============ LABS 1-4: chance of success, three ranges, oil in place by Monte Carlo, dependence ============ */
const niceMax=(v,steps=[1,2,2.5,5,10])=>{if(!(v>0))return 1;const m=Math.pow(10,Math.floor(Math.log10(v))),r=v/m;for(const s of steps)if(r<=s+1e-9)return s*m;return 10*m};
const setAll=(S,hs,p)=>{Object.assign(S,p);Object.entries(hs).forEach(([k,c])=>c&&c.set&&c.set(S[k]))};
/* step polygon for a histogram of sorted data s on [lo,hi] with nb bins; returns points and the tallest bar (fraction of samples per bin) */
function stepPts(s,lo,hi,nb){const h0=histo(s,lo,hi,nb),w=(hi-lo)/nb,n=s.length,pts=[];h0.forEach((c,k)=>{const y=c/n;pts.push([lo+k*w,y],[lo+(k+1)*w,y])});return{pts,top:Math.max(...h0)/n}}
/* ---- Lab 1: expected value and chance of success ---- */
const L1D={Vs:5.14,C:5.5,f:[0.90,0.85,0.90,0.90,0.95,0.95]};
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Expected value, chance of success and the break-even odds (synthetic well)');plots.classList.add('two');
  const S={Vs:L1D.Vs,C:L1D.C,f0:L1D.f[0],f1:L1D.f[1],f2:L1D.f[2],f3:L1D.f[3],f4:L1D.f[4],f5:L1D.f[5]};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Expected value of the well against chance of success',xmin:0,xmax:1,ymin:-6,ymax:6,xl:'chance of success, fraction',yl:'expected value, $ million'});
  const pB=new Plot(plots,{title:'Break-even chance against the ratio of success value to dry-hole cost',xmin:0.2,xmax:5,ymin:0,ymax:1,xl:'success value ÷ dry-hole cost',yl:'break-even chance of success'});
  const ps=()=>S.f0*S.f1*S.f2*S.f3*S.f4*S.f5;
  function upd(){
    const P=ps(),e=emv2(P,S.Vs,-S.C),be=cosBreakEven(S.Vs,-S.C),top=Math.max(S.Vs,S.C)*1.1;
    pA.set({ymin:-Math.ceil(S.C*1.1),ymax:Math.ceil(S.Vs*1.1)});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'}).line([[0,-S.C],[1,S.Vs]],{c:'accent',w:2.6}).vline(P,{c:'gas',dash:'4 3'}).dots([[P,e]],{c:'gas',r:6}).vline(be,{c:'warn',dash:'4 3'}).dots([[be,0]],{c:'warn',r:5})
      .text(Math.min(0.97,be+0.02),-S.C*0.12,'break-even '+pc1(be),{c:'warn',size:11,anchor:be>0.7?'end':'start'}).text(P>0.5?P-0.02:P+0.02,e+(e>=0?top*0.1:-top*0.1),'EMV '+f2(e),{c:'gas',size:11,anchor:P>0.5?'end':'start'}).draw();
    const R=linspace(0.2,5,60),rr=S.Vs/S.C;
    pB.reset().line(R.map(r=>[r,1/(1+r)]),{c:'accent',w:2.6}).dots([[clamp(rr,0.2,5),be]],{c:'warn',r:6}).text(clamp(rr,0.2,5)+0.1,be+0.06,'this well',{c:'warn',size:11}).draw();
    out.innerHTML=`The chance of success is the product of six factors: <b>${pc1(P)}</b>. The expected value is ${f2(P)} × ${f2(S.Vs)} − ${f2(1-P)} × ${f2(S.C)} = <b>$${f2(e)} million</b>. The break-even chance is ${pc1(be)}; the well adds value only above it. At the break-even odds the program can absorb ${f2(S.Vs/S.C)} dry holes for every success.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.Vs=sl('Vs',{label:'Value if successful (NPV)',min:1,max:30,step:0.05,fmt:v=>f2(v)+' $ million'});
  hs.C=sl('C',{label:'Cost of a dry hole',min:1,max:20,step:0.05,fmt:v=>f2(v)+' $ million'});
  PLAY.forEach((n,i)=>{hs['f'+i]=sl('f'+i,{label:'Chance: '+n.toLowerCase(),min:0.3,max:1,step:0.01,fmt:v=>f2(v)})});
  addPresets(ctl,[{name:'Base case',v:{Vs:5.14,C:5.5,f0:0.9,f1:0.85,f2:0.9,f3:0.9,f4:0.95,f5:0.95}},{name:'Frontier: weak seal',v:{f1:0.5}},{name:'Cheap dry hole, $2 million',v:{C:2}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 2: dice, and three different ranges ---- */
const L2D={N:30,sig:0.5,seed:3,dice:'prod'};
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Distributions, and three ranges that are easy to confuse (synthetic lognormal sample)');plots.classList.add('two');
  const S={...L2D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'One sample of well results with its three ranges',xmin:0,xmax:400,ymin:0,ymax:0.2,xl:'initial production of a new well, STB/D',yl:'fraction of sample per bin'});
  const pB=new Plot(plots,{title:'Width of each range as the sample grows',xmin:1,xmax:3,ymin:0,ymax:300,xl:'log10 of sample size N',yl:'range width, STB/D'});
  const pC=new Plot(plots,{title:'Two dice: probability of each outcome',xmin:0,xmax:37,ymin:0,ymax:0.18,xl:'outcome',yl:'probability'});
  function upd(){
    const r=rangesSample(S.N,S.sig,S.seed),s=sortA(r.a),hi=Math.ceil(r.trueP[1]*1.7/50)*50,sp=stepPts(s,0,hi,24);
    pA.set({xmax:hi,ymax:Math.ceil(sp.top*1.9*100)/100});
    pA.reset().area(sp.pts,0,{c:'accent',op:.35}).band(r.pi[0],r.pi[1],0,pA.o.ymax*0.07,{c:'warn',op:.3}).band(r.pr[0],r.pr[1],pA.o.ymax*0.08,pA.o.ymax*0.15,{c:'gas',op:.4}).band(r.ci[0],r.ci[1],pA.o.ymax*0.16,pA.o.ymax*0.23,{c:'ok',op:.55}).vline(r.m,{c:'ink2',dash:'4 3'})
      .text(hi*0.97,pA.o.ymax*0.93,'green: confidence interval for the mean',{c:'ok',size:10.5,anchor:'end'}).text(hi*0.97,pA.o.ymax*0.86,'orange: P90 to P10 of the sample',{c:'gas',size:10.5,anchor:'end'}).text(hi*0.97,pA.o.ymax*0.79,'red: 95% prediction interval',{c:'warn',size:10.5,anchor:'end'}).draw();
    const Ns=[3,5,8,12,20,30,50,80,130,200,320,500,1000],W=Ns.map(n=>{const q=rangesSample(n,S.sig,S.seed);return{n,ci:q.ci[1]-q.ci[0],pi:q.pi[1]-q.pi[0],pr:q.pr[1]-q.pr[0]}});
    const ym=niceMax(Math.max(...W.map(w=>Math.max(w.pi,w.pr)))*1.05);
    pB.set({ymax:ym});pB.reset().line(W.map(w=>[Math.log10(w.n),w.ci]),{c:'ok',w:2.6,noPin:1}).line(W.map(w=>[Math.log10(w.n),w.pi]),{c:'warn',w:2.2,noPin:1}).line(W.map(w=>[Math.log10(w.n),w.pr]),{c:'gas',w:2.2,dash:'5 4',noPin:1}).vline(Math.log10(S.N),{c:'ink2',dash:'3 3'})
      .text(2.97,ym*0.31,'N = 10, 100, 1000 at 1, 2, 3',{c:'ink2',size:10,anchor:'end'}).draw();
    const dd=diceStats(S.dice),pm=dd.pmf,mxp=Math.max(...pm.map(p=>p[1]));
    pC.set({xmax:S.dice==='sum'?13:37,ymax:Math.ceil(mxp*1.3*100)/100});
    pC.reset();pm.forEach(([v,q])=>pC.area([[v-0.4,0],[v-0.4,q],[v+0.4,q],[v+0.4,0]],0,{c:'oil',op:.55}));pC.vline(dd.mean,{c:'warn',dash:'4 3'}).vline(dd.median,{c:'accent',dash:'2 3'}).text(pC.o.xmax*0.97,pC.o.ymax*0.92,'dashed orange: mean '+f2(dd.mean),{c:'warn',size:10.5,anchor:'end'}).text(pC.o.xmax*0.97,pC.o.ymax*0.84,'dotted: median '+f1(dd.median)+', '+(dd.modes.length>1?'modes ':'mode ')+dd.modes.join(' and '),{c:'accent',size:10.5,anchor:'end'}).draw();
    out.innerHTML=`Sample of ${S.N} wells: mean ${f1(r.m)}, standard deviation ${f1(r.s)} STB/D. <b>Confidence interval</b> for the mean (95%): ${f1(r.ci[0])} to ${f1(r.ci[1])}. <b>Prediction interval</b> for the next single well (95%): ${f1(Math.max(0,r.pi[0]))} to ${f1(r.pi[1])}. <b>P90 to P10</b> of the sample: ${f1(r.pr[0])} to ${f1(r.pr[1])}. The true population values are mean ${f1(r.truth)} and P90 to P10 of ${f1(r.trueP[0])} to ${f1(r.trueP[1])}. Dice (${S.dice==='sum'?'sum':'product'}): mean ${f2(dd.mean)}, median ${f1(dd.median)}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.N=sl('N',{label:'Sample size N',min:3,max:1000,step:1,fmt:v=>f0(v)+' wells'});
  hs.sig=sl('sig',{label:'Spread (log standard deviation)',min:0.1,max:1,step:0.05,fmt:v=>f2(v)});
  hs.seed=sl('seed',{label:'Random sample number',min:1,max:20,step:1,fmt:v=>f0(v)});
  addSelect(ctl,'l2dice','Dice outcome shown',[['prod','Product of two dice'],['sum','Sum of two dice']],S.dice,v=>{S.dice=v;upd()});
  addPresets(ctl,[{name:'Small sample, N = 5',v:{N:5}},{name:'Large sample, N = 1000',v:{N:1000}},{name:'Wide spread',v:{sig:0.9}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 3: oil in place by Monte Carlo ---- */
const L3D={N:5000,seed:7,hmode:15,phiM:0.21,phiS:0.025,soM:0.75,soS:0.05};
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Oil in place by Monte Carlo (synthetic distributions)');plots.classList.add('two');
  const S={...L3D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Distribution of oil in place',xmin:0,xmax:40,ymin:0,ymax:0.1,xl:'oil in place, million STB',yl:'fraction of trials per bin'});
  const pB=new Plot(plots,{title:'Probability that the oil in place is exceeded',xmin:0,xmax:40,ymin:0,ymax:1,xl:'oil in place, million STB',yl:'probability of exceeding'});
  function upd(){
    const P={...OIP0,hmode:S.hmode,phiM:S.phiM,phiS:S.phiS,soM:S.soM,soS:S.soS},R=oipRun(S.N,S.seed,P,0),a=Array.from(R.v,x=>x/1e6),m=summ(a),hi=niceMax(m.p10*1.7,[1,2,2.5,5,10]),sp=stepPts(m.s,0,hi,30);
    pA.set({xmax:hi,ymax:Math.ceil(sp.top*1.3*100)/100});
    pA.reset().area(sp.pts,0,{c:'accent',op:.35}).vline(m.p90,{c:'warn',dash:'4 3'}).vline(m.p50,{c:'ink2',dash:'4 3'}).vline(m.p10,{c:'ok',dash:'4 3'}).vline(m.mean,{c:'gas'})
      .text(m.p90-hi*0.01,pA.o.ymax*0.95,'P90',{c:'warn',size:11,anchor:'end'}).text(m.p50-hi*0.01,pA.o.ymax*0.85,'P50',{c:'ink2',size:11,anchor:'end'}).text(m.p10+hi*0.01,pA.o.ymax*0.95,'P10',{c:'ok',size:11}).text(m.mean+hi*0.01,pA.o.ymax*0.75,'mean',{c:'gas',size:11}).draw();
    const cp=[];for(let k=0;k<=60;k++){const x=hi*k/60;let c=0;cp.push([x,0])}
    const n=m.s.length;let j=0;const pts=cp.map(([x])=>{while(j<n&&m.s[j]<x)j++;return[x,1-j/n]});
    pB.set({xmax:hi});pB.reset().line(pts,{c:'accent',w:2.6}).hline(0.9,{c:'warn',dash:'3 3'}).hline(0.5,{c:'ink2',dash:'3 3'}).hline(0.1,{c:'ok',dash:'3 3'}).dots([[m.p90,0.9],[m.p50,0.5],[m.p10,0.1]],{c:'accent',r:5}).draw();
    const T=oipTornado(P),sw=Math.max(...T.map(t=>t.hi-t.lo))/1e6,nm={A:'area',h:'net thickness',phi:'porosity',So:'oil saturation',Bo:'formation volume factor'};
    out.innerHTML=`${f0(S.N)} trials. Mean <b>${f1(m.mean)}</b> million STB. <b>P90 ${f1(m.p90)}</b>, P50 ${f1(m.p50)}, <b>P10 ${f1(m.p10)}</b> (the value exceeded with 90 percent probability is the low case). One input at a time moved from its P90 to its P10 value (others at the middle): `+T.map(t=>`${nm[t.k]} ${f1(Math.abs(t.hi-t.lo)/1e6)}`).join(', ')+' million STB of swing.';
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.N=sl('N',{label:'Number of trials',min:200,max:20000,step:100,fmt:v=>f0(v)});
  hs.seed=sl('seed',{label:'Random sample number',min:1,max:20,step:1,fmt:v=>f0(v)});
  hs.hmode=sl('hmode',{label:'Most likely net thickness',min:10,max:25,step:0.5,fmt:v=>f1(v)+' ft'});
  hs.phiM=sl('phiM',{label:'Mean porosity',min:0.12,max:0.30,step:0.005,fmt:v=>f3(v)});
  hs.phiS=sl('phiS',{label:'Porosity standard deviation',min:0.005,max:0.06,step:0.0025,fmt:v=>f3(v)});
  hs.soM=sl('soM',{label:'Mean oil saturation',min:0.5,max:0.9,step:0.01,fmt:v=>f2(v)});
  hs.soS=sl('soS',{label:'Oil saturation standard deviation',min:0.01,max:0.1,step:0.005,fmt:v=>f3(v)});
  addPresets(ctl,[{name:'Base case',v:{...L3D}},{name:'Few trials, N = 200',v:{N:200}},{name:'Tight porosity',v:{phiS:0.008}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 4: dependence between porosity and saturation ---- */
const L4D={rho:0.6,N:5000,seed:7};
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Dependence: a Gaussian copula between porosity and oil saturation (synthetic)');plots.classList.add('two');
  const S={...L4D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Porosity and oil saturation of 500 trials',xmin:0.12,xmax:0.30,ymin:0.55,ymax:0.95,xl:'porosity, fraction',yl:'oil saturation, fraction'});
  const pB=new Plot(plots,{title:'Oil in place with and without the dependence',xmin:0,xmax:40,ymin:0,ymax:0.1,xl:'oil in place, million STB',yl:'fraction of trials per bin'});
  function upd(){
    const R0=oipRun(S.N,S.seed,OIP0,0),R1=oipRun(S.N,S.seed,OIP0,S.rho),a0=Array.from(R0.v,x=>x/1e6),a1=Array.from(R1.v,x=>x/1e6),m0=summ(a0),m1=summ(a1);
    const pts=[];for(let i=0;i<500;i++)pts.push([R1.phi[i],R1.so[i]]);
    pA.reset().dots(pts,{c:'accent',r:2}).draw();
    const hi=niceMax(Math.max(m0.p10,m1.p10)*1.7),s0=stepPts(m0.s,0,hi,30),s1=stepPts(m1.s,0,hi,30);
    pB.set({xmax:hi,ymax:Math.ceil(Math.max(s0.top,s1.top)*1.3*100)/100});
    pB.reset().line(s0.pts,{c:'ink2',w:1.8,dash:'5 4',noPin:1}).line(s1.pts,{c:'accent',w:2.6}).text(hi*0.97,pB.o.ymax*0.93,'solid: with ρ = '+f2(S.rho),{c:'accent',size:10.5,anchor:'end'}).text(hi*0.97,pB.o.ymax*0.85,'dashed: independent',{c:'ink2',size:10.5,anchor:'end'}).draw();
    const r=(m1.p10-m1.p90),r0=(m0.p10-m0.p90);
    out.innerHTML=`Independent inputs: P90 ${f1(m0.p90)}, P50 ${f1(m0.p50)}, P10 ${f1(m0.p10)} million STB (spread ${f1(r0)}). With a correlation of ${f2(S.rho)} between porosity and oil saturation: P90 ${f1(m1.p90)}, P50 ${f1(m1.p50)}, P10 ${f1(m1.p10)} (spread <b>${f1(r)}</b>). The mean barely moves (${f1(m0.mean)} against ${f1(m1.mean)}), but the spread changes by ${f0(100*(r/r0-1))} percent.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.rho=sl('rho',{label:'Correlation ρ (porosity, saturation)',min:-0.9,max:0.9,step:0.05,fmt:v=>f2(v)});
  hs.N=sl('N',{label:'Number of trials',min:500,max:20000,step:100,fmt:v=>f0(v)});
  hs.seed=sl('seed',{label:'Random sample number',min:1,max:20,step:1,fmt:v=>f0(v)});
  addPresets(ctl,[{name:'Independent, ρ = 0',v:{rho:0}},{name:'Strong positive, ρ = 0.9',v:{rho:0.9}},{name:'Negative, ρ = −0.6',v:{rho:-0.6}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
