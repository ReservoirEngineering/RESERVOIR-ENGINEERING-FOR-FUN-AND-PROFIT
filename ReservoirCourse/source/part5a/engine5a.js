/* ============ ENGINE: decline curves, terminal decline, multilayer, matching, gas deliverability ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const lgs=(a,b,n)=>linspace(Math.log10(a),Math.log10(b),n).map(v=>Math.pow(10,v));
function linfit(x,y){const n=x.length;let sx=0,sy=0,sxx=0,sxy=0;for(let i=0;i<n;i++){sx+=x[i];sy+=y[i];sxx+=x[i]*x[i];sxy+=x[i]*y[i]}const b=(n*sxy-sx*sy)/(n*sxx-sx*sx),a=(sy-b*sx)/n;return{a,b}}
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3),f4=v=>f0(v,4),f5=v=>f0(v,5);
const pc0=v=>f0(100*v,0)+'%',pc1=v=>f0(100*v,1)+'%';
const YR=365.25;

/* ---------- Arps decline: q in STB/D (or Mscf/D), Di in 1/year, t in years, cumulative in STB (or Mscf) ---------- */
const isExp=b=>b<1e-9, isHar=b=>Math.abs(b-1)<1e-9;
function arpsQ(q,Di,b,t){return isExp(b)?q*Math.exp(-Di*t):q/Math.pow(1+b*Di*t,1/b)}
function arpsNp(q,Di,b,t){
  if(isExp(b))return YR*q/Di*(1-Math.exp(-Di*t));
  if(isHar(b))return YR*q/Di*Math.log(1+Di*t);
  return YR*q/(Di*(1-b))*(1-Math.pow(1+b*Di*t,(b-1)/b));
}
const arpsD=(Di,b,t)=>Di/(1+b*Di*t);                           /* nominal decline at time t */
function tToQ(q,Di,b,qab){return isExp(b)?Math.log(q/qab)/Di:(Math.pow(q/qab,b)-1)/(b*Di)}   /* years to reach qab */
function npToQ(q,Di,b,qab){                                    /* cumulative to rate qab, STB */
  if(qab>=q)return 0;
  if(isExp(b))return YR*(q-qab)/Di;
  if(isHar(b))return YR*q/Di*Math.log(q/qab);
  return YR*Math.pow(q,b)/(Di*(1-b))*(Math.pow(q,1-b)-Math.pow(qab,1-b));
}
const effFromNom=D=>1-Math.exp(-D), nomFromEff=a=>-Math.log(1-a);
const secFromDi=(Di,b)=>isExp(b)?1-Math.exp(-Di):1-Math.pow(1+b*Di,-1/b);           /* one-year secant effective decline */
const DiFromSec=(Ds,b)=>isExp(b)?-Math.log(1-Ds):(Math.pow(1-Ds,-b)-1)/b;
/* hybrid forecast: hyperbolic until the nominal decline falls to Dt = -ln(1-a), then exponential, to the economic limit qab */
function hybrid(q,Di,b,a,qab){
  const Dt=nomFromEff(a);let tt=b>0?(1/Dt-1/Di)/b:0;
  if(isExp(b)||Dt>=Di)tt=0;
  const qt=tt>0?arpsQ(q,Di,b,tt):q;
  const tH=tToQ(q,Di,b,qab);
  if(tt>0&&qt<=qab){return{Dt,tt:tH,qt:qab,texp:0,life:tH,Np1:npToQ(q,Di,b,qab),Np2:0,Np:npToQ(q,Di,b,qab),noTail:true,tH,NpH:npToQ(q,Di,b,qab)}}
  const D2=tt>0?Dt:Di,q0=tt>0?qt:q;
  const texp=Math.log(q0/qab)/D2,Np1=tt>0?arpsNp(q,Di,b,tt):0,Np2=YR*(q0-qab)/D2;
  return{Dt,tt,qt,texp,life:tt+texp,Np1,Np2,Np:Np1+Np2,tH,NpH:npToQ(q,Di,b,qab)};
}
/* rate and cumulative curves for plotting */
function hybQ(q,Di,b,H,t){return(H.tt>0&&t>H.tt)?H.qt*Math.exp(-H.Dt*(t-H.tt)):arpsQ(q,Di,b,t)}
function hybNp(q,Di,b,H,t){return(H.tt>0&&t>H.tt)?H.Np1+YR*(H.qt-hybQ(q,Di,b,H,t))/H.Dt:arpsNp(q,Di,b,t)}

/* ---------- multilayer: layers [{q,D}] with nominal D in 1/year ---------- */
const LAYERS0=[{q:500,eff:0.40},{q:200,eff:0.15},{q:100,eff:0.10}];
const layerQ=(L,t)=>L.reduce((s,l)=>s+l.q*Math.exp(-nomFromEff(l.eff)*t),0);
const layerNp=(L,t)=>L.reduce((s,l)=>{const D=nomFromEff(l.eff);return s+YR*l.q/D*(1-Math.exp(-D*t))},0);

/* ---------- Nelder-Mead (small, for 2 or 3 parameters) ---------- */
function nelder(fn,x0,step,iter=800){
  const n=x0.length;let S=[x0.slice()];
  for(let i=0;i<n;i++){const x=x0.slice();x[i]+=step[i];S.push(x)}
  let F=S.map(fn);
  for(let it=0;it<iter;it++){
    const o=F.map((v,i)=>i).sort((a,b)=>F[a]-F[b]);S=o.map(i=>S[i]);F=o.map(i=>F[i]);
    if(Math.abs(F[n]-F[0])<1e-14*(1+Math.abs(F[0]))&&it>60)break;
    const c=Array(n).fill(0);for(let i=0;i<n;i++)for(let j=0;j<n;j++)c[j]+=S[i][j]/n;
    const pt=(k)=>c.map((v,j)=>v+k*(S[n][j]-v)),xr=pt(-1),fr=fn(xr);
    if(fr<F[0]){const xe=pt(-2),fe=fn(xe);if(fe<fr){S[n]=xe;F[n]=fe}else{S[n]=xr;F[n]=fr}}
    else if(fr<F[n-1]){S[n]=xr;F[n]=fr}
    else{const xc=fr<F[n]?pt(-0.5):pt(0.5),fc=fn(xc);
      if(fc<Math.min(fr,F[n])){S[n]=xc;F[n]=fc}else{for(let i=1;i<=n;i++){S[i]=S[0].map((v,j)=>v+0.5*(S[i][j]-v));F[i]=fn(S[i])}}}
  }
  const o=F.map((v,i)=>i).sort((a,b)=>F[a]-F[b]);return{x:S[o[0]],f:F[o[0]]};
}
/* least-squares fit of rate to an Arps curve. mode: 'exp' (b=0), 'hyp' (b free in [0,bmax]), 'hypfix' (qi fixed) */
function fitArps(t,q,o={}){
  const bmax=o.bmax==null?1:o.bmax,sse=(qi,Di,b)=>{let s=0;for(let i=0;i<t.length;i++){const r=arpsQ(qi,Di,b,t[i])-q[i];s+=r*r}return s};
  const qm=q[0];
  if(o.mode==='exp'){
    if(o.qi!=null){const r=nelder(x=>sse(o.qi,Math.exp(x[0]),0),[Math.log(0.5)],[0.4]);return{qi:o.qi,Di:Math.exp(r.x[0]),b:0,sse:r.f}}
    const r=nelder(x=>sse(Math.exp(x[0]),Math.exp(x[1]),0),[Math.log(qm),Math.log(0.5)],[0.2,0.4]);return{qi:Math.exp(r.x[0]),Di:Math.exp(r.x[1]),b:0,sse:r.f}}
  const bt=x=>bmax/(1+Math.exp(-x));
  let best=null;
  for(const b0 of[0.2,0.5,0.8]){
    const x0=o.qi!=null?[Math.log(0.5),Math.log(b0/(bmax-b0))]:[Math.log(qm),Math.log(0.5),Math.log(b0/(bmax-b0))];
    const fn=o.qi!=null?(x=>sse(o.qi,Math.exp(x[0]),bt(x[1]))):(x=>sse(Math.exp(x[0]),Math.exp(x[1]),bt(x[2])));
    const r=nelder(fn,x0,o.qi!=null?[0.4,0.6]:[0.2,0.4,0.6],1500);
    if(!best||r.f<best.f)best={x:r.x,f:r.f}}
  return o.qi!=null?{qi:o.qi,Di:Math.exp(best.x[0]),b:bt(best.x[1]),sse:best.f}:{qi:Math.exp(best.x[0]),Di:Math.exp(best.x[1]),b:bt(best.x[2]),sse:best.f};
}
const r2of=(t,q,m)=>{const mean=q.reduce((a,b)=>a+b,0)/q.length;let ss=0,st=0;for(let i=0;i<t.length;i++){ss+=Math.pow(q[i]-arpsQ(m.qi,m.Di,m.b,t[i]),2);st+=Math.pow(q[i]-mean,2)}return 1-ss/st};


/* hyperbolic fit forced through the last data point: qi follows from (Di, b) */
function fitForced(t,q,o={}){
  const bmax=o.bmax==null?3:o.bmax,tl=t[t.length-1],ql=q[q.length-1],bt=x=>bmax/(1+Math.exp(-x));
  const sse=(Di,b)=>{const qi=ql*Math.pow(1+b*Di*tl,1/b);let s=0;for(let i=0;i<t.length;i++){const r=arpsQ(qi,Di,b,t[i])-q[i];s+=r*r}return s};
  let best=null;
  for(const b0 of[0.3,0.6,0.9]){const r=nelder(x=>sse(Math.exp(x[0]),bt(x[1])),[Math.log(1.5),Math.log(b0/(bmax-b0))],[0.3,0.5],1500);if(!best||r.f<best.f)best=r}
  const Di=Math.exp(best.x[0]),b=bt(best.x[1]);return{qi:ql*Math.pow(1+b*Di*tl,1/b),Di,b,sse:best.f};
}
const sseOf=(t,q,m)=>{let s=0;for(let i=0;i<t.length;i++){const r=arpsQ(m.qi,m.Di,m.b,t[i])-q[i];s+=r*r}return s};
/* reserves after time tc: to the economic limit along the hyperbola, or along the hybrid forecast */
function reservesAfter(m,tc,qab,a){
  const tab=tToQ(m.qi,m.Di,m.b,qab),hyp=Math.max(arpsNp(m.qi,m.Di,m.b,tab)-arpsNp(m.qi,m.Di,m.b,tc),0);
  if(a==null)return{hyp,tab};
  const H=hybrid(m.qi,m.Di,m.b,a,qab);let hy;
  if(H.tt>tc)hy=arpsNp(m.qi,m.Di,m.b,H.tt)-arpsNp(m.qi,m.Di,m.b,tc)+H.Np2;
  else{const qc=hybQ(m.qi,m.Di,m.b,H,tc);hy=Math.max(YR*(qc-qab)/H.Dt,0)}
  return{hyp,tab,hy,H};
}

/* ---------- Parsifal 21-1 monthly oil production (BBL per calendar month, Mar-16 to Sep-17) ---------- */
const PARS_M=[['Mar-16',2016,2,49579],['Apr-16',2016,3,40280],['May-16',2016,4,36570],['Jun-16',2016,5,32597],['Jul-16',2016,6,28208],['Aug-16',2016,7,27316],['Sep-16',2016,8,23326],['Oct-16',2016,9,22268],['Nov-16',2016,10,19102],['Dec-16',2016,11,18497],['Jan-17',2017,0,17325],['Feb-17',2017,1,14863],['Mar-17',2017,2,14110],['Apr-17',2017,3,13384],['May-17',2017,4,12807],['Jun-17',2017,5,11062],['Jul-17',2017,6,10754],['Aug-17',2017,7,10712],['Sep-17',2017,8,11214]];
const PARS=(()=>{const d0=Date.UTC(2016,2,1),dim=(y,m)=>new Date(Date.UTC(y,m+1,0)).getUTCDate();
  const rows=PARS_M.map(r=>{const days=dim(r[1],r[2]),td=(Date.UTC(r[1],r[2],1)-d0)/864e5;return{lab:r[0],bbl:r[3],days,q:r[3]/days,td,t:td/YR}});
  let c=0;rows.forEach(r=>{c+=r.bbl;r.np=c});
  const tCut=(Date.UTC(2018,0,1)-d0)/864e5/YR;return{rows,tCut,npData:c}})();

/* ---------- example well with a rate history (monthly average oil rate, STB/D), months 0 to 126 ---------- */
const WELLH=[966,889,865,874,822,761,676,679,731,658,703,662,622,786,642,652,967,1046,941,860,892,793,778,590,728,688,679,734,663,652,584,555,583,533,505,517,500,524,433,496,457,420,456,424,458,420,398,367,410,316,338,293,237,226,188,156,176,123,107,110,211,318,306,305,315,271,293,282,322,345,185,279,324,244,218,236,227,236,285,248,242,253,234,283,254,238,192,218,201,273,207,279,263,256,126,216,217,182,270,264,175,150,215,155,189,110,195,148,234,55,103,76,82,41,100,285,191,184,48,100,159,193,158,152,116,91,86];


/* fit the example well history over months s to e (month 0 = December 1999) and compare the forecast with what happened to month 126 */
function wellFit(s,e,mode){
  e=Math.max(e,s+5);const t=[],q=[];for(let i=s;i<=e;i++){t.push((i-s)/12);q.push(WELLH[i])}
  const f=mode==='exp'?fitArps(t,q,{mode:'exp'}):fitArps(t,q,{mode:'hyp',bmax:1});
  const mq=m=>arpsQ(f.qi,f.Di,f.b,(m-s)/12),mc=m=>arpsNp(f.qi,f.Di,f.b,(m-s)/12);
  let act=0;for(let m=e+1;m<=126;m++)act+=WELLH[m]*YR/12;
  return{s,e,f,mq,mc,fc:mc(126)-mc(e),act,ratio:(mc(126)-mc(e))/act,last12:WELLH.slice(115,127).reduce((a,b)=>a+b,0)/12};
}

/* ---------- gas deliverability ---------- */
const AOFpsi=14.7;
/* Houpeurt: pr^2 - pwf^2 = a q + b q^2 ; q in Mscf/D */
const gasDp2=(a,b,q)=>a*q+b*q*q;
function aofHoup(pr,a,b,pb=AOFpsi){const D=pr*pr-pb*pb;return b>1e-14?(-a+Math.sqrt(a*a+4*b*D))/(2*b):D/a}
function pwfHoup(pr,a,b,q){return Math.sqrt(Math.max(pr*pr-gasDp2(a,b,q),0))}
/* Rawlins-Schellhardt: q = C (pr^2 - pwf^2)^n */
const rsQ=(C,n,dp2)=>C*Math.pow(dp2,n);
const aofRS=(C,n,pr,pb=AOFpsi)=>C*Math.pow(pr*pr-pb*pb,n);
/* coefficient a from reservoir properties (field units): 1422 mu z T /(k h) [ln(0.472 re/rw)+S] */
const gasA=(k,h,T,mu,z,re,rw,S)=>1422*mu*z*T/(k*h)*(Math.log(0.472*re/rw)+S);
/* synthetic flow-after-flow test: four rates, deterministic scatter on pwf */
const FAF0={pr:2500,a:null,b:0.005625,q:[3000,6000,9000,12000],scat:[1,-1,0.6,-0.4]};
FAF0.a=gasA(15,40,640,0.02,0.9,1500,0.3,0);
function fafData(F,err){return F.q.map((q,i)=>{const w=pwfHoup(F.pr,F.a,F.b,q),w2=Math.min(w*(1+err*F.scat[i]/100),0.995*F.pr);return{q,pwf:w2,dp2:F.pr*F.pr-w2*w2}})}
/* least-squares line through (x,y) pairs, plus the pieces for log-log */
function fafFit(d){
  const h=linfit(d.map(r=>r.q),d.map(r=>r.dp2/r.q)),lg=linfit(d.map(r=>Math.log(r.dp2)),d.map(r=>Math.log(r.q)));
  return{a:h.a,b:h.b,n:lg.b,C:Math.exp(lg.a)};
}

/* ---------- gas well decline under a quadratic backpressure equation (constant pwf, volumetric tank, constant z) ----------
   A q + B q^2 = dm0 (1 - Gp/Gmax). Time follows from the differential equation: t = (Gmax/dm0)[A ln(qi/q) + 2B(qi - q)] */
function gasDecl(p){ /* p: qi (MMscf/D), fB (fraction of the initial drawdown that is non-Darcy), Gmax (Bscf) */
  const dm0=1,qi=p.qi,B=p.fB*dm0/(qi*qi),A=(1-p.fB)*dm0/qi,Gm=p.Gmax*1000; /* Gmax in MMscf */
  const tOf=q=>Gm/dm0*(A*Math.log(qi/q)+2*B*(qi-q))/YR;           /* years */
  const qOf=t=>{if(t<=0)return qi;let lo=1e-9*qi,hi=qi;for(let i=0;i<80;i++){const m=(lo+hi)/2;if(tOf(m)>t)lo=m;else hi=m}return(lo+hi)/2};
  const GpOf=q=>Gm*(1-(A*q+B*q*q)/dm0);
  return{tOf,qOf,GpOf,A,B,Gm};
}

