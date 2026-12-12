/* ============ ENGINE: payout, discounting, NPV and IRR, decline cash flow, spacing, facilities, cost of capital, PSC ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3),f4=v=>f0(v,4);
const f5v=v=>Number(v).toFixed(5);
const pc0=v=>f0(100*v,0)+'%',pc1=v=>f0(100*v,1)+'%',pc2=v=>f0(100*v,2)+'%';
const usd=v=>(v<0?'−$':'$')+f0(Math.abs(v)),usdM=v=>(v<0?'−$':'$')+f2(Math.abs(v)/1e6)+' million';
const YR=365.25,MO=YR/12;
/* ---------- discounting ---------- */
const effM=i=>Math.pow(1+i,1/12)-1;
/* discount factor at time m months. A: (1+i)^(-m/12); B: nominal APR i/12 per month; C: effective monthly rate (same as A at whole months) */
function dfm(i,m,meth='C'){return meth==='B'?Math.pow(1+i/12,-m):Math.pow(1+i,-m/12)}
/* cash flows cf[0] at t=0, cf[k] at month k (end of month) or mid-month if mid */
function npvM(cf,i,meth='C',mid=false){let s=cf[0];for(let k=1;k<cf.length;k++)s+=cf[k]*dfm(i,k-(mid?0.5:0),meth);return s}
/* annual cash flows: cf[0] at t=0, cf[k] at end of year k (or mid-year) */
function npvY(cf,i,mid=false){let s=cf[0];for(let k=1;k<cf.length;k++)s+=cf[k]/Math.pow(1+i,k-(mid?0.5:0));return s}
function npvCont(cf,i){const lam=Math.log(1+i);let s=cf[0];for(let k=1;k<cf.length;k++)s+=cf[k]*Math.exp(-lam*k/12);return s}
/* all roots of NPV(r)=0 on (-0.9,50) for a function npv(r) */
function roots(fn,lo=-0.9,hi=50,n=3000){
  const R=[];let a=lo,fa=fn(a);
  for(let k=1;k<=n;k++){const b=lo+(hi-lo)*Math.pow(k/n,3),fb=fn(b);if(isFinite(fa)&&isFinite(fb)&&fa*fb<0){let x=a,y=b,fx=fa;for(let j=0;j<80;j++){const m=0.5*(x+y),fm=fn(m);if(fx*fm<=0)y=m;else{x=m;fx=fm}}R.push(0.5*(x+y))}a=b;fa=fb}
  return R;}
const irrY=cf=>roots(r=>npvY(cf,r));
const irrM=cf=>roots(r=>npvM(cf,r,'C'),-0.9,50,160);
function payoutIdx(cf){let c=0;for(let k=0;k<cf.length;k++){const p=c;c+=cf[k];if(c>=0&&k>0&&p<0)return k-1+(-p)/cf[k]}return null}
function payoutDisc(cf,i,meth='C'){let c=cf[0];for(let k=1;k<cf.length;k++){const p=c,d=cf[k]*dfm(i,k,meth);c+=d;if(c>=0&&p<0)return k-1+(-p)/d}return null}
const ntir=(cf,inv)=>cf.slice(1).filter(x=>x>0).reduce((a,b)=>a+b,0)/inv;
/* ---------- Arps ---------- */
const hypQ=(q,D,b,t)=>b===0?q*Math.exp(-D*t):q/Math.pow(1+b*D*t,1/b);
const hypNp=(q,D,b,t)=>b===0?YR*q/D*(1-Math.exp(-D*t)):YR*q/(D*(1-b))*(1-Math.pow(1+b*D*t,(b-1)/b));
/* ---------- SPEE payout example (decline, constant price, NRI, severance, opex per month) ---------- */
const SPEE0={qi:200,Di:0.3,b:0.5,price:25,nri:0.85,sev:0.10,inv:1e6,opex:2000,disc:0.10};
function speeEcon(P){
  const cf=[-P.inv],oil=[0];
  for(let m=1;m<=1200;m++){const v=hypNp(P.qi,P.Di,P.b,m/12)-hypNp(P.qi,P.Di,P.b,(m-1)/12),net=v*P.price*P.nri*(1-P.sev)-P.opex;if(net<0)break;cf.push(net);oil.push(v)}
  const qel=P.opex/(P.price*P.nri*(1-P.sev)),qelD=qel/MO;
  const tel=qelD>=P.qi?0:(P.b===0?Math.log(P.qi/qelD)/P.Di:(Math.pow(P.qi/qelD,P.b)-1)/(P.b*P.Di));
  let c=0;const cum=cf.map(x=>(c+=x));
  const sum=cf.slice(1).reduce((a,b)=>a+b,0),po=payoutIdx(cf);
  return{cf,cum,oil,months:cf.length-1,inv:P.inv,sum:sum-0,net:sum-P.inv,npv:npvM(cf,P.disc),ntir:sum/P.inv,pi:sum/P.inv,payout:po,dpay:payoutDisc(cf,P.disc),qel,qelD,tel,eur:oil.reduce((a,b)=>a+b,0)};}
/* ---------- the four comparison projects (Table of annual cash flows) ---------- */
const PROJ={A:[-3500,900,900,900,900,900,900,900,900],B:[-3500,100,100,100,100,100,100,100,6600],C:[-3500,6500,100,100,100,100,100,100,100],D:[-17500,4500,4500,4500,4500,4500,4500,4500,4500],
 M:[-100,500,-600]};
/* ---------- single hydraulically fractured well: hyperbolic then exponential, monthly ---------- */
const WELL0={oilP:55,gasP:2.9,btu:1045,disc:0.10,drill:9.2e6,fac:0.875e6,opexBbl:2.75,opexMo:8600,opexMcf:0.1,roy:0.1667,sevO:0.046,sevG:0.071,gor:450,qi:900,Di:1.45,b:0.62,maxLife:480,aMin:0.08,escO:0,escG:0,capO:1e9,capG:1e9,escC:0,qab:0};
function wellEcon(P){
  const Dt=-Math.log(1-P.aMin),tswY=-(1/P.b)*(1/P.Di-1/Dt),sw=Math.max(0,Math.round(12*tswY)),qsw=hypQ(P.qi,P.Di,P.b,tswY);
  const cumSw=hypNp(P.qi,P.Di,P.b,sw/12);
  const rate=m=>m<=sw?hypQ(P.qi,P.Di,P.b,m/12):qsw*Math.exp(-Dt*(m/12-tswY));
  const cumF=m=>m===0?0:(m<=sw?hypNp(P.qi,P.Di,P.b,m/12):cumSw+YR*(qsw-rate(m))/Dt);
  const cf=[-(P.drill+P.fac)],oil=[0],gas=[0],q=[P.qi],cum=[0],pO=[P.oilP],pG=[P.gasP];let last=0,limit=null;
  for(let m=1;m<=P.maxLife;m++){
    const v=cumF(m)-cumF(m-1),g=v*P.gor/1000,t=m/12;
    const po=Math.min(P.oilP*Math.pow(1+P.escO,t),P.capO),pg=Math.min(P.gasP*Math.pow(1+P.escG,t),P.capG),cs=Math.pow(1+P.escC,t);
    const ro=v*po,rg=g*pg*P.btu/1000,sev=ro*P.sevO+rg*P.sevG,net=(ro+rg-sev)*(1-P.roy)-(P.opexMo+P.opexBbl*v+P.opexMcf*g)*cs;
    q.push(rate(m));pO.push(po);pG.push(pg);
    if((net<0||rate(m)<P.qab)&&limit===null){limit=m}
    const x=limit!==null?0:net;cf.push(x);oil.push(limit!==null?0:v);gas.push(limit!==null?0:g);if(limit===null)last=m;
  }
  const inv=P.drill+P.fac,sum=cf.slice(1).reduce((a,b)=>a+b,0);let c=0;const cc=cf.map(x=>(c+=x));
  return{cf,oil,gas,q,cum:cc,sw,Dt,tsw:tswY,qsw,last,limit,inv,sum,net:sum-inv,ntir:sum/inv,npv:i=>npvM(cf,i),get irr(){return this._i||(this._i=irrM(cf))},payout:payoutIdx(cf),dpay:payoutDisc(cf,P.disc),cumOil:oil.reduce((a,b)=>a+b,0),cumGas:gas.reduce((a,b)=>a+b,0),pO,pG};}
/* ---------- gas z-factor (Hall-Yarborough) and Sutton pseudocriticals ---------- */
function zHY(Tpr,Ppr){const t=1/Tpr,A=0.06125*t*Math.exp(-1.2*(1-t)*(1-t)),B=t*(14.76-9.76*t+4.58*t*t),C=t*(90.7-242.2*t+42.4*t*t),D=2.18+2.82*t;
  let y=0.001;for(let k=0;k<60;k++){const F=-A*Ppr+(y+y*y+y*y*y-y*y*y*y)/Math.pow(1-y,3)-B*y*y+C*Math.pow(y,D);const dF=(1+4*y+4*y*y-4*y*y*y+y*y*y*y)/Math.pow(1-y,4)-2*B*y+C*D*Math.pow(y,D-1);const yn=y-F/dF;y=clamp(yn,1e-9,0.99);if(Math.abs(F)<1e-12)break}
  return A*Ppr/y}
const suttonPc=g=>({Tpc:169.2+349.5*g-74*g*g,Ppc:756.8-131*g-3.6*g*g});
function zGas(p,T,g){const pc=suttonPc(g);return zHY((T+459.67)/pc.Tpc,p/pc.Ppc)}
/* ---------- spacing example: per-well monthly gas volumes (MMscf per month), 360 months, from the supplied simulation results ---------- */
const WPS=[16,8,4,2,1],SPAC=[40,80,160,320,640];
const SP0={cost:1.25e6,disc:0.10,price:2.4,roy:0.125,sev:0.072,opexV:0.10,opexF:2500,maxM:360};
function spacingEcon(P,j,V){
  const w=WPS[j],cf=[-P.cost*w],vol=[0];let limit=null;
  for(let k=0;k<Math.min(P.maxM,V[j].length);k++){
    const v=V[j][k]*1000*w,net=v*P.price*(1-P.sev)*(1-P.roy)-v*P.opexV-P.opexF*w;
    if(net<0&&limit===null)limit=k+1;cf.push(limit!==null?0:net);vol.push(limit!==null?0:v)}
  const inv=P.cost*w,gas=vol.reduce((a,b)=>a+b,0);
  return{cf,w,inv,gas,limit,npv:npvM(cf,P.disc),pvr:npvM(cf,P.disc)/inv,get irr(){return this._i||(this._i=irrM(cf))},life:limit!==null?limit-1:cf.length-1,payout:payoutIdx(cf)};}
/* ---------- 12th Man facilities ---------- */
const FAC0={phi:0.24,sw:0.33,h:144,A:540,g:0.72,T:188,pi:3422,C:0.0225,n:0.9,qmin:200,disc:0.10,Cd:31e6,qd:25000,m:0.6,pwf:600,price:3.5,opexF:7500,opexV:0.55,roy:0.1667,dG:0,maxY:30,tdA:0.5,tdB:15000};
function facSetup(P){
  const zi=zGas(P.pi,P.T,P.g),Bgi=0.02827*zi*(P.T+459.67)/P.pi,G0=43560*P.A*P.h*P.phi*(1-P.sw)/Bgi/1000*(1+P.dG);
  const qmax=P.C*Math.pow(P.pi*P.pi-P.pwf*P.pwf,P.n);
  const N=120,zt=[];for(let k=0;k<=N;k++)zt.push(zGas(Math.max(14.7,P.pi*k/N),P.T,P.g));
  const zf=p=>{const x=clamp(p/P.pi,0,1)*N,k=Math.min(N-1,Math.floor(x));return zt[k]+(zt[k+1]-zt[k])*(x-k)};
  return{zi,Bgi,G:G0,qmax,zf};}
function facRun(P,Q,S){
  S=S||facSetup(P);const cap=P.Cd*Math.pow(Q/P.qd,P.m),delay=Math.round(12*(P.tdA+Q/P.tdB));
  const cf=[-cap];for(let k=1;k<=delay;k++)cf.push(0);
  let Gp=0,life=0,limit=null,q0=0;const rate=[],mo=[];
  const maxM=P.maxY*12;
  for(let m=1;m<=maxM-delay;m++){
    const pz=P.pi/S.zi*(1-Gp/S.G);let p=pz*S.zi;for(let it=0;it<8;it++){const z=S.zf(p),pn=pz*z;if(Math.abs(pn-p)<0.5){p=pn;break}p=pn}
    const qu=p>P.pwf?P.C*Math.pow(p*p-P.pwf*P.pwf,P.n):0,q=Math.min(qu,Q);
    if(q<P.qmin)break;
    const v=q*MO,net=v*P.price*(1-P.roy)-P.opexF-P.opexV*v;
    if(net<0){break}
    cf.push(net);Gp+=v;life=m;rate.push(q);if(m===1)q0=q}
  const sum=cf.slice(1).reduce((a,b)=>a+b,0),npv=npvM(cf,P.disc);
  return{Q,cap,delay,cf,life,Gp,npv,pvr:npv/cap,get irr(){return this._i||(this._i=irrM(cf))},payout:payoutIdx(cf),rate,q0,lifeY:(life+delay)/12};}
/* ---------- cost of capital ---------- */
const unlever=(bl,Tc,de)=>bl/(1+(1-Tc)*de),relever=(bu,Tc,de)=>bu*(1+(1-Tc)*de);
const WACC0={dv:0.40,rf:0.04,mrp:0.055,bu:1.0909,Tc:0.25,phi:1,rd:0.075,crp:0,lam:0};
function waccCalc(P){const de=P.dv/(1-P.dv),bl=relever(P.bu,P.Tc,de),re=P.rf+bl*P.mrp+P.lam*P.crp,rdAT=P.rd*(1-P.phi*P.Tc),w=P.dv*rdAT+(1-P.dv)*re;return{de,bl,re,rdAT,w}}
const realRate=(nom,infl)=>(1+nom)/(1+infl)-1;
/* ---------- production sharing contract, one year ---------- */
const PSC0={gross:100,roy:0.10,cap:0.60,costs:80,carry:0,cSplit:0.40};
function pscCalc(P){const afterRoy=P.gross*(1-P.roy),limit=P.cap*afterRoy,avail=P.costs+P.carry,costOil=Math.min(limit,avail),carryOut=avail-costOil,profit=afterRoy-costOil,cProfit=profit*P.cSplit,gProfit=profit-cProfit;
  return{afterRoy,limit,costOil,carryOut,profit,cProfit,gProfit,contr:costOil+cProfit,gov:P.gross*P.roy+gProfit,govShare:(P.gross*P.roy+gProfit)/P.gross,net:costOil+cProfit-P.costs}}
/* ---------- other ranking measures ---------- */
function grr(cf,r,T){let B=0,I=0;cf.forEach((x,k)=>{if(x>0)B+=x*Math.pow(1+r,T-k);else I+=-x/Math.pow(1+r,k)});return{B,I,g:Math.pow(B/I,1/T)-1}}
const cagr=(EV,BV,n)=>Math.pow(EV/BV,1/n)-1;
const termVal=(Pn,r,g)=>Pn*(1+g)/(r-g);
const ytm=(P0,C,F,T)=>{let lo=-0.5,hi=1;for(let j=0;j<200;j++){const y=0.5*(lo+hi);let pv=0;for(let t=1;t<=T;t++)pv+=C/Math.pow(1+y,t);pv+=F/Math.pow(1+y,T);if(pv>P0)lo=y;else hi=y}return 0.5*(lo+hi)};
