const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const sigm=x=>1/(1+Math.exp(-x));
const logit=p=>Math.log(p/(1-p));
function mulberry32(seed){let a=seed>>>0;return function(){a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}}
function randn(r){let u=0;while(u===0)u=r();const v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function logspace(a,b,n){const o=[];for(let i=0;i<n;i++)o.push(Math.exp(Math.log(a)+(Math.log(b)-Math.log(a))*i/(n-1)));return o}
function linspace(a,b,n){const o=[];for(let i=0;i<n;i++)o.push(a+(b-a)*i/(n-1));return o}

function nelderMead(f,x0,o={}){
  const n=x0.length,maxIt=o.maxIt||700,step=o.step||0.5;
  let P=[x0.slice()];
  for(let i=0;i<n;i++){const x=x0.slice();x[i]+=step;P.push(x)}
  let F=P.map(f);
  for(let it=0;it<maxIt;it++){
    const idx=F.map((_,i)=>i).sort((a,b)=>F[a]-F[b]);
    P=idx.map(i=>P[i]);F=idx.map(i=>F[i]);
    if(it>30&&Math.abs(F[n]-F[0])<1e-13)break;
    const c=new Array(n).fill(0);
    for(let i=0;i<n;i++)for(let j=0;j<n;j++)c[j]+=P[i][j]/n;
    const w=P[n];
    const xr=c.map((v,j)=>v+(v-w[j])),fr=f(xr);
    if(fr<F[0]){
      const xe=c.map((v,j)=>v+2*(v-w[j])),fe=f(xe);
      if(fe<fr){P[n]=xe;F[n]=fe}else{P[n]=xr;F[n]=fr}
    }else if(fr<F[n-1]){P[n]=xr;F[n]=fr}
    else{
      const xc=fr<F[n]?c.map((v,j)=>v+0.5*(xr[j]-v)):c.map((v,j)=>v+0.5*(w[j]-v)),fc=f(xc);
      if(fc<Math.min(fr,F[n])){P[n]=xc;F[n]=fc}
      else{for(let i=1;i<=n;i++){P[i]=P[i].map((v,j)=>P[0][j]+0.5*(v-P[0][j]));F[i]=f(P[i])}}
    }
  }
  let b=0;for(let i=1;i<=n;i++)if(F[i]<F[b])b=i;
  return{x:P[b],f:F[b]};
}

/* ---------- gas properties (methane; supplementary correlations) ---------- */
const GAS={Tc:343.0,pc:667.0,M:16.043};
function zFactor(p,T){const pr=p/GAS.pc,Tr=T/GAS.Tc,t=1/Tr;
  const A=0.06125*t*Math.exp(-1.2*(1-t)*(1-t)),B=t*(14.76-9.76*t+4.58*t*t),C=t*(90.7-242.2*t+42.4*t*t),D=2.18+2.82*t;
  const F=Y=>-A*pr+(Y+Y*Y+Y*Y*Y-Y*Y*Y*Y)/Math.pow(1-Y,3)-B*Y*Y+C*Math.pow(Y,D);
  let lo=1e-12,hi=0.99;for(let i=0;i<70;i++){const mid=0.5*(lo+hi);if(F(mid)>0)hi=mid;else lo=mid}
  return A*pr/(0.5*(lo+hi))}
function muGas(p,T){ // Lee-Gonzalez-Eakin, cP
  const z=zFactor(p,T),rho=1.4935e-3*p*GAS.M/(z*T),M=GAS.M;
  const K=(9.4+0.02*M)*Math.pow(T,1.5)/(209+19*M+T),X=3.5+986/T+0.01*M,Y=2.4-0.2*X;
  return 1e-4*K*Math.exp(X*Math.pow(rho,Y));
}
function mpTable(T,pmax,N=300){
  const p=[],m=[];let acc=0,prev=0;
  for(let i=0;i<=N;i++){
    const pi=pmax*i/N,g=pi===0?0:2*pi/(muGas(pi,T)*zFactor(pi,T));
    if(i>0)acc+=0.5*(g+prev)*(pmax/N);
    p.push(pi);m.push(acc);prev=g;
  }
  return{p,m};
}
const Langmuir=(VL,pL,p)=>VL*p/(pL+p);
const bgRcfScf=(p,T)=>0.02827*zFactor(p,T)*T/p;
const TON_PER_FT3_PER_GCC=0.0312138; // short tons per ft3 of bulk rock per (g/cc)

/* ---------- Knudsen / slip ---------- */
const kB=1.380649e-23,PSI=6894.757;
const GASD={CH4:0.38,N2:0.364,CO2:0.33,C2H6:0.44}; // nm, kinetic diameters
function meanFreePath(pPsi,TK,dm_nm){const d=dm_nm*1e-9;return kB*TK/(Math.SQRT2*Math.PI*d*d*pPsi*PSI)} // m
function knudsen(pPsi,TK,dm_nm,dp_nm){return meanFreePath(pPsi,TK,dm_nm)/(dp_nm*1e-9)}
function knRegime(kn){return kn<0.01?'Continuum':kn<=0.1?'Slip':kn<=10?'Transition':'Free molecular'}

/* ---------- 1-D slab (matrix block between fractures) ---------- */
function erfcPos(x){const t=1/(1+0.3275911*x);return(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x)}
function ierfc(x){return Math.exp(-x*x)/Math.sqrt(Math.PI)-x*erfcPos(x)}
function slabS(tau){ // constant-pressure rate shape; ->1/sqrt(pi tau) early, exponential late
  if(tau<0.05){let s=1;for(let k=1;k<=4;k++)s+=2*(k%2?-1:1)*Math.exp(-k*k/tau);return s/Math.sqrt(Math.PI*tau)}
  let s=0;for(let n=0;n<40;n++){const e=2*n+1;s+=Math.exp(-e*e*Math.PI*Math.PI*tau/4)}return 2*s;
}
function slabP(tau){ // constant-rate drawdown shape; ->2 sqrt(tau/pi) early, tau+1/3 late
  if(tau<=0)return 0;
  if(tau<0.2){const r=Math.sqrt(tau);let s=1/Math.sqrt(Math.PI);for(let n=1;n<=8;n++)s+=2*ierfc(n/r);return 2*r*s}
  let s=0;for(let n=1;n<=40;n++)s+=Math.exp(-n*n*Math.PI*Math.PI*tau)/(n*n);
  return tau+1/3-(2/(Math.PI*Math.PI))*s;
}

/* ---------- synthetic well generator ("ground truth" known) ---------- */
const ZN=[-1.6,-1.0,-0.5,0,0.5,1.0,1.6];
function truthShape(t,tc,het){let s=0;for(const z of ZN){const ti=tc*Math.exp(2*het*z);s+=Math.sqrt(Math.PI/ti)*slabS(t/ti)}return s/ZN.length}
function makeTruth(tcYears,het,q30=8000){
  const tc=tcYears*365.25,Qs=q30/truthShape(30,tc,het);
  return t=>Qs*truthShape(t,tc,het);
}
const MONTH=30.4375, T30=30*365.25;
function makeData(truth,seed,noise,months){
  const r=mulberry32(seed),d=[];
  for(let k=1;k<=months;k++){const t=(k-0.5)*MONTH;d.push({t,q:truth(t)*Math.exp(noise*randn(r))})}
  return d;
}
function cumTo(fn,T,n=2500){ // trapezoid on log grid, start 1e-3 d
  const g=logspace(1e-3,T,n);let s=fn(g[0])*g[0]*2,prev=fn(g[0]);
  for(let i=1;i<n;i++){const v=fn(g[i]);s+=0.5*(v+prev)*(g[i]-g[i-1]);prev=v}return s;
}

/* ---------- decline models ---------- */
function dataStats(d){
  const f=d[0],l=d[d.length-1];let Gp=0;const G=d.map(p=>{Gp+=p.q*MONTH;return Gp-p.q*MONTH/2});
  // regress ln(q/Gp) vs ln t
  let sx=0,sy=0,sxx=0,sxy=0;const n=d.length;
  d.forEach((p,i)=>{const x=Math.log(p.t),y=Math.log(p.q/G[i]);sx+=x;sy+=y;sxx+=x*x;sxy+=x*y});
  const slope=(n*sxy-sx*sy)/(n*sxx-sx*sx),icpt=(sy-slope*sx)/n;
  return{q0:f.q,t0:f.t,qN:l.q,tN:l.t,D0:Math.log(f.q/l.q)/(l.t-f.t),GpN:Gp,G,slope,icpt};
}
function duongQ(p,t){const e=p.a/(1-p.m)*(Math.pow(t,1-p.m)-1);return p.q1*Math.pow(t,-p.m)*Math.exp(e)}
function duongGp(p,t){const e=p.a/(1-p.m)*(Math.pow(t,1-p.m)-1);return p.q1/p.a*Math.exp(e)}
function duongQ1(q,t,a,m){return q/(Math.pow(t,-m)*Math.exp(a/(1-m)*(Math.pow(t,1-m)-1)))}
const MODELS=[
 {id:'exp',name:'Exponential',color:'#8a97a3',
  dec:x=>({qi:Math.exp(x[0]),D:Math.exp(x[1])}),
  q:(p,t)=>p.qi*Math.exp(-p.D*t),
  starts:s=>[[Math.log(s.q0*1.1),Math.log(Math.max(s.D0,1e-5))],[Math.log(s.q0),Math.log(0.002)]],
  note:p=>`D = ${(p.D*365.25).toFixed(2)} /yr`},
 {id:'hyp',name:'Arps hyperbolic',color:'#d9534f',
  dec:(x,o)=>({qi:Math.exp(x[0]),D:Math.exp(x[1]),b:(o.bmax||2)*sigm(x[2])}),
  q:(p,t)=>p.qi*Math.pow(1+p.b*p.D*t,-1/p.b),
  starts:(s,o)=>{const bm=o.bmax||2,L=[];for(const b of [0.3,0.9,1.5])for(const k of [0.3,1,4])L.push([Math.log(s.q0*1.5),Math.log(Math.max(s.D0,1e-5)*k),logit(Math.min(b,bm*0.9)/bm)]);return L},
  note:p=>`b = ${p.b.toFixed(2)}${p.b>1?' (>1)':''}`},
 {id:'harm',name:'Harmonic',color:'#c78f2a',
  dec:x=>({qi:Math.exp(x[0]),D:Math.exp(x[1])}),
  q:(p,t)=>p.qi/(1+p.D*t),
  starts:s=>[[Math.log(s.q0*1.3),Math.log(0.01)],[Math.log(s.q0*2),Math.log(0.05)],[Math.log(s.q0*1.1),Math.log(0.002)]],
  note:()=>'b = 1'},
 {id:'ple',name:'Power-law exponential',color:'#4aa57a',
  dec:x=>({qi:Math.exp(x[0]),Di:Math.exp(x[1]),n:sigm(x[2]),Dinf:Math.exp(x[3])}),
  q:(p,t)=>p.qi*Math.exp(-p.Di*Math.pow(t,p.n)-p.Dinf*t),
  starts:s=>{const L=[];for(const n of [0.25,0.5,0.75])for(const Di of [0.03,0.2,0.8])for(const Dinf of [1e-5,5e-4])L.push([Math.log(s.q0*1.5),Math.log(Di),logit(n),Math.log(Dinf)]);return L},
  note:p=>`n = ${p.n.toFixed(2)}, D∞ = ${(p.Dinf*365.25).toFixed(3)} /yr`},
 {id:'se',name:'Stretched exponential',color:'#3b8fd0',
  dec:x=>({q0:Math.exp(x[0]),tau:Math.exp(x[1]),n:sigm(x[2])}),
  q:(p,t)=>p.q0*Math.exp(-Math.pow(t/p.tau,p.n)),
  starts:s=>{const L=[];for(const n of [0.3,0.5,0.8])for(const tau of [30,150,800])L.push([Math.log(s.q0*1.6),Math.log(tau),logit(n)]);return L},
  note:p=>`n = ${p.n.toFixed(2)}, τ = ${p.tau.toFixed(0)} d`},
 {id:'dng',name:'Duong',color:'#a35fc4',
  dec:x=>({q1:Math.exp(x[0]),a:Math.exp(x[1]),m:1.005+1.0*sigm(x[2])}),
  q:(p,t)=>duongQ(p,t),
  starts:s=>{const L=[],m0=clamp(-s.slope,1.02,1.9),a0=Math.exp(s.icpt);
    const mm=[m0,1.05,1.2,1.4],aa=[a0,0.8,1.5,2.5];
    for(let i=0;i<mm.length;i++)for(let j=0;j<aa.length;j++){const m=mm[i],a=aa[j];L.push([Math.log(duongQ1(s.q0,s.t0,a,m)),Math.log(a),logit(clamp((m-1.005)/1.0,0.02,0.98))])}return L},
  note:p=>`a = ${p.a.toFixed(2)}, m = ${p.m.toFixed(2)}`},
 {id:'lgm',name:'Logistic growth',color:'#c9558c',
  dec:x=>({K:Math.exp(x[0]),a:Math.exp(x[1]),n:0.05+1.1*sigm(x[2])}),
  q:(p,t)=>p.K*p.n*p.a*Math.pow(t,p.n-1)/Math.pow(p.a+Math.pow(t,p.n),2),
  starts:s=>{const L=[];for(const n of [0.35,0.6,0.9])for(const k of [1.5,4,12]){const K=s.GpN*k,tn=Math.pow(s.tN,n),a=tn*(K/s.GpN-1);L.push([Math.log(K),Math.log(a),logit(clamp((n-0.05)/1.1,0.02,0.98))])}return L},
  note:p=>`K = ${(p.K/1e6).toFixed(2)} Bcf, n = ${p.n.toFixed(2)}`},
];
function fitModel(M,data,opt){
  const st=dataStats(data),lq=data.map(p=>Math.log(p.q));
  const obj=x=>{const p=M.dec(x,opt);let s=0;for(let i=0;i<data.length;i++){const v=M.q(p,data[i].t);if(!(v>0)||!isFinite(v))return 1e9;const e=Math.log(v)-lq[i];s+=e*e}return s};
  let best=null;
  for(const x0 of M.starts(st,opt)){const r=nelderMead(obj,x0,{maxIt:500,step:0.4});if(!best||r.f<best.f)best=r}
  const r2=nelderMead(obj,best.x,{maxIt:900,step:0.15});if(r2.f<best.f)best=r2;
  const p=M.dec(best.x,opt);
  // R^2 on linear rate in fit window
  const mean=data.reduce((a,d)=>a+d.q,0)/data.length;let sr=0,stt=0;
  data.forEach(d=>{const v=M.q(p,d.t);sr+=(d.q-v)**2;stt+=(d.q-mean)**2});
  const eur=M.id==='dng'?duongGp(p,T30):M.id==='lgm'?p.K*Math.pow(T30,p.n)/(p.a+Math.pow(T30,p.n)):cumTo(t=>M.q(p,t),T30);
  return{M,p,sse:best.f,r2:1-sr/stt,eur};
}
function fitAll(data,opt={}){return MODELS.map(M=>fitModel(M,data,opt))}

/* ---------- Blasingame-style well (variable pwf) ---------- */
function simulateWell(pi,pwfFn,N,tc,Rc){
  const Pt=new Float64Array(N+2);for(let k=0;k<=N+1;k++)Pt[k]=slabP(k/tc);
  const q=new Float64Array(N+1),d1=Pt[1]-Pt[0];
  for(let n=1;n<=N;n++){
    let acc=0;for(let j=1;j<n;j++)acc+=q[j]*(Pt[n-j+1]-Pt[n-j]);
    q[n]=((pi-pwfFn(n))/Rc-acc)/d1;
  }
  return q;
}
function blasingame(q,pi,pwfFn,N){
  const out={t:[],tmb:[],qn:[],F2:[],F3:[],mono:true};let Gp=0;
  for(let n=1;n<=N;n++){
    Gp+=q[n];const dp=pi-pwfFn(n);
    if(q[n]>0&&dp>0){out.t.push(n);out.tmb.push(Gp/q[n]);out.qn.push(q[n]/dp)}
  }
  const L=out.tmb.length;
  for(let i=1;i<L;i++)if(out.tmb[i]<=out.tmb[i-1])out.mono=false;
  if(out.mono){
    let I=out.qn[0]*out.tmb[0];
    out.F2.push(out.qn[0]);
    for(let i=1;i<L;i++){I+=0.5*(out.qn[i]+out.qn[i-1])*(out.tmb[i]-out.tmb[i-1]);out.F2.push(I/out.tmb[i])}
    const w=4;
    for(let i=0;i<L;i++){const a=Math.max(0,i-w),b=Math.min(L-1,i+w);
      out.F3.push(b>a?-(out.F2[b]-out.F2[a])/(Math.log(out.tmb[b])-Math.log(out.tmb[a])):NaN)}
  }
  return out;
}
if(typeof module!=='undefined')module.exports={clamp,mulberry32,randn,logspace,linspace,nelderMead,zFactor,muGas,mpTable,Langmuir,bgRcfScf,meanFreePath,knudsen,knRegime,slabS,slabP,makeTruth,makeData,cumTo,MODELS,fitAll,fitModel,duongQ,duongGp,simulateWell,blasingame,T30,MONTH,dataStats};
/* ============ UI INFRASTRUCTURE ============ */
module.exports={duongQ,knudsen,meanFreePath,zFactor,muGas,mpTable,simulateWell,blasingame,slabP,GAS};
