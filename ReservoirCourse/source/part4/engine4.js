/* ============ ENGINE 4: transient flow and well testing (field units) ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const logspace=(a,b,n)=>Array.from({length:n},(_,i)=>Math.pow(10,Math.log10(a)+(Math.log10(b)-Math.log10(a))*i/(n-1)));
const EULER=0.5772156649015329;

/* ---- exponential integral: E1(x) = -Ei(-x), x>0 ---- */
function E1(x){
  if(x<=0)return Infinity;
  if(x<1){let s=-EULER-Math.log(x),t=1;for(let k=1;k<60;k++){t*=-x/k;const d=-t/k;s+=d;if(Math.abs(d)<1e-17*Math.abs(s))break}return s}
  let b=x+1,c=1e300,d=1/b,hh=d;
  for(let i=1;i<300;i++){const an=-i*i;b+=2;d=1/(an*d+b);c=b+an/c;const del=c*d;hh*=del;if(Math.abs(del-1)<1e-16)break}
  return hh*Math.exp(-x);
}
const pDLine=(tD,rD=1)=>0.5*E1(rD*rD/(4*tD));         /* p_D = -0.5 Ei(-rD^2/4tD) */
const pDLog=(tD,rD=1)=>0.5*(Math.log(tD/(rD*rD))+0.80907);

/* ---- exponentially scaled modified Bessel functions ---- */
function asym(nu,x,sign){const mu=4*nu*nu;let s=1,t=1;for(let k=1;k<40;k++){const nt=sign*t*(mu-(2*k-1)**2)/(k*8*x);if(Math.abs(nt)>Math.abs(t)&&k>3)break;t=nt;s+=t;if(Math.abs(t)<1e-17)break}return s}
function i0e(x){
  if(x<25){let t=1,s=1;const q=x*x/4;for(let k=1;k<200;k++){t*=q/(k*k);s+=t;if(t<1e-17*s)break}return s*Math.exp(-x)}
  return asym(0,x,-1)/Math.sqrt(2*Math.PI*x);
}
function i1e(x){
  if(x<25){let t=x/2,s=t;const q=x*x/4;for(let k=1;k<200;k++){t*=q/(k*(k+1));s+=t;if(t<1e-17*s)break}return s*Math.exp(-x)}
  return asym(1,x,-1)/Math.sqrt(2*Math.PI*x);
}
function k0e(x){
  if(x>=25)return asym(0,x,1)*Math.sqrt(Math.PI/(2*x));
  const h=0.04,T=Math.acosh(1+745/Math.max(x,1e-300)),n=Math.min(Math.ceil(T/h),4000);let s=0.5;
  for(let j=1;j<=n;j++)s+=Math.exp(-x*(Math.cosh(j*h)-1));
  return s*h;
}
function k1e(x){
  if(x>=25)return asym(1,x,1)*Math.sqrt(Math.PI/(2*x));
  const h=0.04,T=Math.acosh(1+745/Math.max(x,1e-300)),n=Math.min(Math.ceil(T/h),4000);let s=0.5;
  for(let j=1;j<=n;j++){const c=Math.cosh(j*h);s+=Math.exp(-x*(c-1))*c}
  return s*h;
}

/* ---- Stehfest inversion (N even) ---- */
const _fact=n=>{let f=1;for(let i=2;i<=n;i++)f*=i;return f};
const _SW={};
function stehfestW(N=12){
  if(_SW[N])return _SW[N];const n2=N/2,V=[];
  for(let i=1;i<=N;i++){let a=0;for(let k=Math.floor((i+1)/2);k<=Math.min(i,n2);k++)a+=Math.pow(k,n2)*_fact(2*k)/(_fact(n2-k)*_fact(k)*_fact(k-1)*_fact(i-k)*_fact(2*k-i));V.push(((n2+i)%2?-1:1)*a)}
  return _SW[N]=V;
}
function stehfest(F,t,N=12){const V=stehfestW(N),a=Math.LN2/t;let s=0;for(let i=1;i<=N;i++)s+=V[i-1]*F(a*i);return a*s}

/* ---- radial model in Laplace space (dimensionless, constant rate) ----
   opts: outer 'infinite'|'closed'|'cp', reD, S, CD, omega, lam  (omega=1: single porosity) */
function pdUnit(u,o,rD=1){
  const w=o.omega||1,lam=o.lam||0;
  const f=w>=1?1:(w*(1-w)*u+lam)/((1-w)*u+lam),z=Math.sqrt(u*f),x=rD*z;
  let num=k0e(x)*Math.exp(-(rD-1)*z),den=k1e(z);
  if(o.outer==='closed'||o.outer==='cp'){
    const ze=z*o.reD,ratio=o.outer==='closed'?k1e(ze)/i1e(ze):-k0e(ze)/i0e(ze);
    num+=ratio*i0e(x)*Math.exp(-(2*o.reD-rD-1)*z);den-=ratio*i1e(z)*Math.exp(-2*(o.reD-1)*z);
  }
  return num/(u*z*den);
}
function pdHat(u,o,rD=1){
  const A=(o.S||0)+u*pdUnit(u,o,1),CD=o.CD||0,pwf=A/(u*(1+CD*u*A));
  if(rD===1)return pwf;
  const qsf=1/u-CD*u*pwf;return u*qsf*pdUnit(u,o,rD);
}
/* A negative skin is solved in the equivalent-wellbore-radius frame (r_we = r_w e^-S), which keeps the Laplace inversion stable. */
function _eq(tD,o,rD){const S=o.S||0;if(S>=0)return[tD,o,rD];const e=Math.exp(S);
  return[tD*e*e,Object.assign({},o,{S:0,CD:(o.CD||0)*e*e,reD:o.reD?o.reD*e:o.reD,lam:o.lam?o.lam/(e*e):o.lam}),rD===1?1:rD*e]}
const pdWell=(tD,o,rD=1)=>{const[t,q,r]=_eq(tD,o,rD);return stehfest(u=>pdHat(u,q,r),t)};
const dpdWell=(tD,o,rD=1)=>{const[t,q,r]=_eq(tD,o,rD);return t*stehfest(u=>u*pdHat(u,q,r),t)};   /* Bourdet derivative dpD/dln tD */
const qdHatCP=(u,o)=>{const A=(o.S||0)+u*pdUnit(u,o,1);return 1/(u*A)};
const qdCP=(tD,o)=>stehfest(u=>qdHatCP(u,o),tD);
const QdCP=(tD,o)=>stehfest(u=>qdHatCP(u,o)/u,tD);
/* type curve with equivalent wellbore radius: p_D and derivative against tD/CD for one CD*exp(2S) */
function bourdetTC(tDoverCD,CDe2S){const o={CD:CDe2S},t=tDoverCD*CDe2S;return[pdWell(t,o),dpdWell(t,o)]}

/* ================= data-analysis and test functions ================= */
function erf(x){const s=x<0?-1:1;x=Math.abs(x);if(x>6)return s;let t=x,sum=x;for(let n=1;n<200;n++){t*=2*x*x/(2*n+1);sum+=t;if(t<1e-17*sum)break}return s*2/Math.sqrt(Math.PI)*Math.exp(-x*x)*sum}
/* least squares line y=a+bx */
function linfit(x,y){const n=x.length;let sx=0,sy=0,sxx=0,sxy=0;for(let i=0;i<n;i++){sx+=x[i];sy+=y[i];sxx+=x[i]*x[i];sxy+=x[i]*y[i]}const b=(n*sxy-sx*sy)/(n*sxx-sx*sx),a=(sy-b*sx)/n;let ss=0;for(let i=0;i<n;i++)ss+=(y[i]-a-b*x[i])**2;return{a,b,rms:Math.sqrt(ss/n)}}
/* Bourdet derivative with smoothing window L (natural-log units), weighted central difference */
function bourdet(t,dp,L=0.2){
  const n=t.length,d=new Array(n).fill(NaN);
  for(let i=1;i<n-1;i++){
    let j=i-1,dl=Math.log(t[i]/t[j]);while(j>0&&dl<L){j--;dl=Math.log(t[i]/t[j])}
    const pl=(dp[i]-dp[j])/dl;
    let k=i+1,dr=Math.log(t[k]/t[i]);while(k<n-1&&dr<L){k++;dr=Math.log(t[k]/t[i])}
    const pr=(dp[k]-dp[i])/dr;d[i]=(pl*dr+pr*dl)/(dl+dr);
  }
  d[n-1]=d[n-2];return d;
}
/* field-unit radial flow */
const KF={dp:(q,B,mu,k,h)=>141.2*q*B*mu/(k*h),m:(q,B,mu,k,h)=>162.6*q*B*mu/(k*h),tD:(k,t,phi,mu,ct,rw)=>0.0002637*k*t/(phi*mu*ct*rw*rw)};
const rInv=(k,t,phi,mu,ct)=>Math.sqrt(k*t/(948*phi*mu*ct));
/* uniform-flux and infinite-conductivity fractures, tDxf = 0.0002637 k t/(phi mu ct xf^2) */
function pDfracUF(t){return Math.sqrt(Math.PI*t)*erf(1/(2*Math.sqrt(t)))+0.5*E1(1/(4*t))}
function pDfracIC(t){const s=Math.sqrt(t);return Math.sqrt(Math.PI*t)*(erf(0.134/s)+erf(0.866/s))*0.5+0.067*E1(0.018/t)+0.433*E1(0.75/t)}
/* IPR */
const vogel=(qmax,pr,pwf)=>qmax*(1-0.2*pwf/pr-0.8*(pwf/pr)**2);
const vogelQmax=(q,pr,pwf)=>q/(1-0.2*pwf/pr-0.8*(pwf/pr)**2);
function cnFit(q,dp2){const x=dp2.map(Math.log),y=q.map(Math.log),f=linfit(x,y);return{n:f.b,C:Math.exp(f.a),rms:f.rms}}
/* gas PVT tables (PVT from data4.js) */
function _interp(xs,ys,x){let lo=0,hi=xs.length-1;if(x<=xs[0])lo=0,hi=1;else if(x>=xs[hi])lo=hi-1;else while(hi-lo>1){const m=(lo+hi)>>1;if(xs[m]>x)hi=m;else lo=m}return ys[lo]+(ys[hi]-ys[lo])*(x-xs[lo])/(xs[hi]-xs[lo])}
const zOf=p=>_interp(PVT.p,PVT.z,p),muOf=p=>_interp(PVT.p,PVT.mu,p);
let _MP=null;
function mpTable(){if(_MP)return _MP;const n=4000,p0=PVT.p[0],p1=PVT.p[PVT.p.length-1],P=[],M=[0];for(let i=0;i<n;i++)P.push(p0+(p1-p0)*i/(n-1));
  const f=p=>2*p/(muOf(p)*zOf(p));for(let i=1;i<n;i++)M.push(M[i-1]+0.5*(f(P[i])+f(P[i-1]))*(P[i]-P[i-1]));return _MP={P,M}}
const mOfP=p=>{const T=mpTable();return _interp(T.P,T.M,p)},pOfM=m=>{const T=mpTable();return _interp(T.M,T.P,m)};
/* true isochronal test (port of trueisochronal.py): super-position with the log approximation */
function isoPar(o={}){return Object.assign({pi:2500,k:15,h:43,phi:0.21,Sw:0.32,TF:195,skin:1,re:833,rw:0.365,q:[1250,1750,2500,3250],q5:1400,t1:2,t2:24},o)}
function isoCt(P){const p=P.pi,dz=(zOf(p+1)-zOf(p-1))/2;return(1-P.Sw)*(1/p-dz/zOf(p))}
function isoDm(t,rc,P,mu,ct){if(t<=0)return 0;const T=P.TF+460,coef=1422*T/(P.k*P.h),conv=0.0002637*P.k/(P.phi*mu*ct*P.rw*P.rw);let s=0;for(const[tj,dq]of rc){const dt=t-tj;if(dt>1e-6)s+=dq*(0.5*(Math.log(conv*dt)+0.80907)+P.skin)}return coef*s}
function isochronal(P){
  const mi=mOfP(P.pi),mu=muOf(P.pi),ct=isoCt(P),rc=[],kt=[],kp=[];let t=0;
  for(let i=0;i<4;i++){
    rc.push([t,P.q[i]]);t+=P.t1;const pw=pOfM(mi-isoDm(t,rc,P,mu,ct));kt.push(t);kp.push(pw);
    if(i<3){rc.push([t,-P.q[i]]);const tgt=P.pi-0.02*(P.pi-pw);let g=0;while(pOfM(mi-isoDm(t,rc,P,mu,ct))<tgt&&g++<20000)t+=0.1}
  }
  rc.push([t,P.q5-P.q[3]]);t+=P.t2;kt.push(t);kp.push(pOfM(mi-isoDm(t,rc,P,mu,ct)));
  const q=[...P.q,P.q5],d2=kp.map(p=>P.pi*P.pi-p*p);
  let n=Math.log(q[3]/q[0])/Math.log(d2[3]/d2[0]);n=clamp(n,0.5,1);const C=q[0]/Math.pow(d2[0],n),Cn=q[4]/Math.pow(d2[4],n),AOF=Cn*Math.pow(P.pi*P.pi-14.7*14.7,n);
  return{rc,tEnd:t,kt,kp,n,C,Cn,AOF};
}
function isoPressure(res,P,t){const mi=mOfP(P.pi);return Math.min(pOfM(mi-isoDm(t,res.rc,P,muOf(P.pi),isoCt(P))),P.pi)}
/* Fetkovich variables for a closed circle (constant pressure): returns [tDd,qDd] */
function fetk(tD,reD){const l=Math.log(reD)-0.5,q=qdCP(tD,{outer:'closed',reD});return[2*tD/((reD*reD-1)*l),q*l]}
