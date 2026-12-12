/* ============ ENGINE: expected value, distributions and intervals, Monte Carlo, copulas, decision trees, Bayes, portfolios, risked development ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3),f4=v=>f0(v,4);
const f5v=v=>Number(v).toFixed(5);
const pc0=v=>f0(100*v,0)+'%',pc1=v=>f0(100*v,1)+'%',pc2=v=>f0(100*v,2)+'%';
const usd=v=>(v<0?'−$':'$')+f0(Math.abs(v)),usdM=v=>(v<0?'−$':'$')+f2(Math.abs(v)/1e6)+' million';
const YR=365.25,MO=YR/12;
/* ---------- random numbers and the normal distribution ---------- */
function rng(seed){let a=(seed>>>0)||1;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296||1e-12}}
function erf(x){const s=x<0?-1:1;x=Math.abs(x);const t=1/(1+0.3275911*x),y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);return s*y}
const nCDF=z=>0.5*(1+erf(z/Math.SQRT2));
function nInv(p){p=clamp(p,1e-12,1-1e-12);const a=[-39.69683028665376,220.9460984245205,-275.9285104469687,138.357751867269,-30.66479806614716,2.506628277459239],b=[-54.47609879822406,161.5858368580409,-155.6989798598866,66.80131188771972,-13.28068155288572],c=[-0.007784894002430293,-0.3223964580411365,-2.400758277161838,-2.549732539343734,4.374664141464968,2.938163982698783],d=[0.007784695709041462,0.3224671290700398,2.445134137142996,3.754408661907416];
  if(p<0.02425){const q=Math.sqrt(-2*Math.log(p));return(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)}
  if(p>1-0.02425){const q=Math.sqrt(-2*Math.log(1-p));return-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)}
  const q=p-0.5,r=q*q;return(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)}
const tInv=(p,nu)=>{const z=nInv(p);return z+(z**3+z)/(4*nu)+(5*z**5+16*z**3+3*z)/(96*nu*nu)+(3*z**7+19*z**5+17*z**3-15*z)/(384*nu**3)};
/* ---------- samplers: u is a uniform (0,1) number ---------- */
const sUnif=(a,b,u)=>a+(b-a)*u;
const sTri=(a,c,b,u)=>{const F=(c-a)/(b-a);return u<F?a+Math.sqrt(u*(b-a)*(c-a)):b-Math.sqrt((1-u)*(b-a)*(b-c))};
const sTN=(mu,sd,lo,hi,u)=>{const pl=nCDF((lo-mu)/sd),ph=nCDF((hi-mu)/sd);return mu+sd*nInv(pl+u*(ph-pl))};
const sLN=(p50,sig,u)=>p50*Math.exp(sig*nInv(u));
/* ---------- statistics ---------- */
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const sdev=a=>{const m=mean(a);return Math.sqrt(a.reduce((s,x)=>s+(x-m)*(x-m),0)/(a.length-1))};
const sortA=a=>Float64Array.from(a).sort();
const qnt=(s,p)=>{const x=p*(s.length-1),k=Math.floor(x),f=x-k;return k+1<s.length?s[k]*(1-f)+s[k+1]*f:s[k]};
/* reserves convention: P90 is exceeded with 90 percent probability, so it is the 10th percentile of the values */
const Pk=(s,k)=>qnt(s,1-k/100);
function summ(a){const s=sortA(a);return{n:a.length,mean:mean(a),sd:sdev(a),p90:Pk(s,90),p50:Pk(s,50),p10:Pk(s,10),min:s[0],max:s[s.length-1],ploss:a.filter(x=>x<0).length/a.length,s}}
function histo(s,lo,hi,nb){const h=new Array(nb).fill(0);for(const x of s){const k=Math.floor((x-lo)/(hi-lo)*nb);if(k>=0&&k<nb)h[k]++}return h}
/* ---------- module 1: expected value and chance of success ---------- */
const emv2=(Ps,Vs,Vf)=>Ps*Vs+(1-Ps)*Vf;
const cosBreakEven=(Vs,Vf)=>-Vf/(Vs-Vf);
const allowDH=(sumPos,dh)=>sumPos/dh;
const PLAY=['Trap','Seal','Reservoir','Charge','Timing','Retention'];
/* ---------- module 2: dice and three kinds of range ---------- */
function dicePMF(kind){const m=new Map();for(let a=1;a<=6;a++)for(let b=1;b<=6;b++){const v=kind==='sum'?a+b:a*b;m.set(v,(m.get(v)||0)+1/36)}return[...m.entries()].sort((x,y)=>x[0]-y[0])}
function diceStats(kind){const p=dicePMF(kind);let c=0,med=null,mode=null,mx=0,mn=0;for(const[v,q]of p){mn+=v*q;if(q>mx+1e-12){mx=q;mode=v}c+=q;if(med===null&&c>=0.5-1e-12)med=v}const modes=p.filter(x=>Math.abs(x[1]-mx)<1e-9).map(x=>x[0]);return{mean:mn,median:med,mode,modes,pmf:p}}
function rangesSample(n,sig,seed,p50=100){const r=rng(seed),a=[];for(let i=0;i<n;i++)a.push(sLN(p50,sig,r()));const m=mean(a),s=sdev(a),t=tInv(0.975,n-1),s_=sortA(a);
  return{a,m,s,ci:[m-t*s/Math.sqrt(n),m+t*s/Math.sqrt(n)],pi:[m-t*s*Math.sqrt(1+1/n),m+t*s*Math.sqrt(1+1/n)],pr:[Pk(s_,90),Pk(s_,10)],truth:p50*Math.exp(sig*sig/2),trueP:[p50*Math.exp(-1.2815516*sig),p50*Math.exp(1.2815516*sig)]}}
/* ---------- modules 3 and 4: oil in place by Monte Carlo ---------- */
const OIP0={Amin:800,Amax:1200,hmin:10,hmode:15,hmax:25,phiM:0.21,phiS:0.025,soM:0.75,soS:0.05,boMin:1.1,boMode:1.2,boMax:1.3};
const oip=(A,h,phi,So,Bo)=>7758*A*h*phi*So/Bo;
function oipRun(N,seed,P,rho){P=P||OIP0;rho=rho||0;const r=rng(seed),out=new Float64Array(N),PH=new Float64Array(N),SO=new Float64Array(N);
  for(let i=0;i<N;i++){const uA=r(),uh=r(),z1=nInv(r()),z2=nInv(r()),uB=r();const za=z1,zb=rho*z1+Math.sqrt(1-rho*rho)*z2;
    const A=sUnif(P.Amin,P.Amax,uA),h=sTri(P.hmin,P.hmode,P.hmax,uh),phi=sTN(P.phiM,P.phiS,0,1,nCDF(za)),So=sTN(P.soM,P.soS,0,1,nCDF(zb)),Bo=sTri(P.boMin,P.boMode,P.boMax,uB);
    out[i]=oip(A,h,phi,So,Bo);PH[i]=phi;SO[i]=So}
  return{v:out,phi:PH,so:SO}}
function oipTornado(P){P=P||OIP0;const med={A:(P.Amin+P.Amax)/2,h:sTri(P.hmin,P.hmode,P.hmax,0.5),phi:P.phiM,So:P.soM,Bo:sTri(P.boMin,P.boMode,P.boMax,0.5)};
  const lo={A:sUnif(P.Amin,P.Amax,0.1),h:sTri(P.hmin,P.hmode,P.hmax,0.1),phi:sTN(P.phiM,P.phiS,0,1,0.1),So:sTN(P.soM,P.soS,0,1,0.1),Bo:sTri(P.boMin,P.boMode,P.boMax,0.9)};
  const hi={A:sUnif(P.Amin,P.Amax,0.9),h:sTri(P.hmin,P.hmode,P.hmax,0.9),phi:sTN(P.phiM,P.phiS,0,1,0.9),So:sTN(P.soM,P.soS,0,1,0.9),Bo:sTri(P.boMin,P.boMode,P.boMax,0.1)};
  const f=o=>oip(o.A,o.h,o.phi,o.So,o.Bo);return['A','h','phi','So','Bo'].map(k=>({k,lo:f({...med,[k]:lo[k]}),hi:f({...med,[k]:hi[k]})})).sort((a,b)=>(b.hi-b.lo)-(a.hi-a.lo))}
/* ---------- module 5: decision tree and utility ---------- */
const TREE0={c:20,pH:0.45,vH:300,vM:40,pN:0.5,vN1:220,vN2:-30,a:1.5e-9};
const uExp=(x,a)=>1-Math.exp(-a*x),ceExp=(eu,a)=>-Math.log(1-eu)/a;
function tree(P){const dH=Math.max(P.vH,0)-P.c,dM=Math.max(P.vM,0)-P.c,emvA=P.pH*dH+(1-P.pH)*dM,emvN=P.pN*P.vN1+(1-P.pN)*P.vN2,a=P.a*1e6;
  const euA=P.pH*uExp(dH,a)+(1-P.pH)*uExp(dM,a),euN=P.pN*uExp(P.vN1,a)+(1-P.pN)*uExp(P.vN2,a);
  return{dH,dM,emvA,emvN,ceA:ceExp(euA,a),ceN:ceExp(euN,a),devM:P.vM>0&&dM<0?'no':'yes'}}
/* ---------- module 6: Bayes and value of information ---------- */
const BAY0={pH:0.30,sens:0.80,fp:0.25,cost:8,vH:260,vL:-50};
function bayes(P){const ps=P.sens*P.pH+P.fp*(1-P.pH),postP=P.sens*P.pH/ps,postN=(1-P.sens)*P.pH/(1-ps),dP=postP*P.vH+(1-postP)*P.vL,dN=postN*P.vH+(1-postN)*P.vL,emv0=Math.max(P.pH*P.vH+(1-P.pH)*P.vL,0);
  const evp=ps*Math.max(dP,0),evn=(1-ps)*Math.max(dN,0),evsi=evp+evn-emv0,evpi=P.pH*Math.max(P.vH,0)+(1-P.pH)*Math.max(P.vL,0)-emv0;
  return{ps,postP,postN,dP,dN,emv0,evsi,net:evsi-P.cost,evpi,evTest:evp+evn-P.cost}}
/* ---------- module 7: portfolio and farm-out ---------- */
const PORT0={mu:[5,4,2],sd:[5,2,1],rho:0,k:1};
function portOpt(P,lam){let best=null;const st=0.005;for(let a=0;a<=1+1e-9;a+=st)for(let b=0;a+b<=1+1e-9;b+=st){const w=[a,b,Math.max(0,1-a-b)];let v=0,m=0;for(let i=0;i<3;i++){m+=w[i]*P.mu[i];for(let j=0;j<3;j++)v+=w[i]*w[j]*P.sd[i]*P.sd[j]*(i===j?1:P.rho)}const o=m-lam*P.k*v;if(!best||o>best.o)best={w,o,m,sd:Math.sqrt(v)}}return best}
const FARM0={Ps:0.25,V:300,C:30,f:0.5,kappa:0.8,cap:20};
function farm(P){const own=emv2(P.Ps,P.V,-P.C),share=P.f*P.C,carry=Math.min(P.kappa*share,P.cap),dry=share-carry,succ=P.f*P.V+carry;
  return{own,dry,succ,emv:emv2(P.Ps,succ,-dry),atRiskBefore:P.C,atRiskAfter:dry}}
/* ---------- module 8: a risked development ---------- */
const DEV0={price:70,vol:0.30,p50:20,ratio:2,lift:12,capex:350,disc:0.10,rho:0,R:1000,N:20000,seed:11};
const PROF=[0.16,0.16,0.16,0.16,0.16,0.04,0.04,0.04,0.04,0.04];
function devRun(P){const r=rng(P.seed),n=P.N,sp=Math.sqrt(Math.log(1+P.vol*P.vol)),mp=Math.log(P.price)-sp*sp/2,sv=Math.log(P.ratio)/(2*1.2815516),out=new Float64Array(n);
  let ann=0;PROF.forEach((s,k)=>{ann+=s/Math.pow(1+P.disc,k+1)});
  for(let i=0;i<n;i++){const z1=nInv(r()),z2=nInv(r());const zp=z1,zv=P.rho*z1+Math.sqrt(1-P.rho*P.rho)*z2;const price=Math.exp(mp+sp*zp),V=P.p50*Math.exp(sv*zv);out[i]=V*(price-P.lift)*ann-P.capex}
  const s=summ(out),a=1/P.R;let eu=0;for(const x of out)eu+=1-Math.exp(-a*x);eu/=n;s.ce=-Math.log(1-eu)/a;s.out=out;return s}
