/* ============ NUMERICS: Part 3 material balance ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),linspace=(a,b,n)=>{const o=[];for(let i=0;i<n;i++)o.push(a+(b-a)*i/(n-1));return o};
const interp1=(X,Y,x)=>{const n=X.length;if(x<=X[0])return Y[0];if(x>=X[n-1])return Y[n-1];let i=0;while(X[i+1]<x)i++;return Y[i]+(Y[i+1]-Y[i])*(x-X[i])/(X[i+1]-X[i])};
const logspace=(a,b,n)=>{const o=[];for(let i=0;i<n;i++)o.push(Math.exp(Math.log(a)+(Math.log(b)-Math.log(a))*i/(n-1)));return o};
const GAMMA_W=0.465,GAMMA_O=0.320;

/* ---------- contacts ---------- */
/* pressure at depth z (ft subsea, negative downward) from a known point: p = p0 + gamma*(z0 - z) */
const pAt=(p0,z0,g,z)=>p0+g*(z0-z);
/* water line: p = pw + gw (zw - z); oil line: p = po + go (zo - z). FWL where they cross */
function contacts(oil,wat,go,gw){
  const zFWL=(oil.p+go*oil.z-wat.p-gw*wat.z)/(go-gw);
  const pFWL=oil.p+go*(oil.z-zFWL);
  const lko=oil.z-0, hkw=wat.z;
  return{zFWL,pFWL};
}
/* ---------- volumetrics ---------- */
function trap(h,A){let s=0;for(let i=1;i<h.length;i++)s+=(h[i]-h[i-1])*(A[i]+A[i-1])/2;return s}
function simpsonHybrid(h,A){ // Simpson on pairs of intervals, trapezoid on any leftover interval at the top
  const n=h.length-1,dh=h[1]-h[0];let s=0,i=0;
  for(;i+2<=n;i+=2)s+=dh/3*(A[i]+4*A[i+1]+A[i+2]);
  if(i<n)s+=(h[n]-h[i])*(A[n]+A[i])/2;
  return s}
const OOIP=(Vac,phi,ntg,Swi,Boi)=>7758.4*Vac*phi*ntg*(1-Swi)/Boi;

/* ---------- oil MBE ---------- */
const mbeF=(Np,Bo,Rp,Rs,Bg,Wp,Bw)=>Np*(Bo+(Rp-Rs)*Bg)+Wp*Bw;
const mbeEo=(Bo,Boi,Rsi,Rs,Bg)=>(Bo-Boi)+(Rsi-Rs)*Bg;
const mbeEg=(Boi,Bg,Bgi)=>Boi*(Bg/Bgi-1);
const mbeEfw=(Boi,Swi,cw,cf,dp)=>Boi*((Swi*cw+cf)/(1-Swi))*dp;
function fitThroughOrigin(X,Y){let sxy=0,sxx=0;for(let i=0;i<X.length;i++){sxy+=X[i]*Y[i];sxx+=X[i]*X[i]}return sxy/sxx}
function fitLine(X,Y){const n=X.length,mx=X.reduce((a,b)=>a+b,0)/n,my=Y.reduce((a,b)=>a+b,0)/n;let sxy=0,sxx=0;for(let i=0;i<n;i++){sxy+=(X[i]-mx)*(Y[i]-my);sxx+=(X[i]-mx)**2}const m=sxy/sxx;return{m,b:my-m*mx}}

/* ---------- gas properties ---------- */
const GASCOMP=[ // name, MW, Tc (R), pc (psia), HHV (Btu/scf)
 ['C1',16.043,343.0,667.0,1010],['C2',30.070,549.8,706.5,1769],['C3',44.097,665.7,616.0,2516],['iC4',58.124,734.6,529.1,3250],['nC4',58.124,765.3,550.7,3260],
 ['iC5',72.151,829.0,490.4,4000],['nC5',72.151,845.5,488.6,4010],['C6',86.178,913.4,436.9,4756],['N2',28.0134,227.16,492.3,0],['CO2',44.0095,547.6,1071.0,0],['H2S',34.0809,671.8,1306.0,637]];
const PLUM_RAW=[77.367,5.021,3.375,1.149,0.559,0.735,0.331,0.704,0.528,6.471,3.520];
function gasMix(y){ // y: mole fractions summing to 1
  let M=0,T=0,p=0;GASCOMP.forEach((c,i)=>{M+=y[i]*c[1];T+=y[i]*c[2];p+=y[i]*c[3]});
  return{M,gg:M/28.97,Tpc:T,ppc:p}}
function wichertAziz(Tpc,ppc,yH2S,yCO2){
  const A=yH2S+yCO2,B=yH2S,e=120*(Math.pow(A,0.9)-Math.pow(A,1.6))+15*(Math.pow(B,0.5)-Math.pow(B,4));
  const Tp=Tpc-e;return{Tp,pp:ppc*Tp/(Tpc+B*(1-B)*e),e}}
function zHY(Tpr,ppr){ // Hall-Yarborough
  const t=1/Tpr,A=0.06125*t*Math.exp(-1.2*(1-t)**2);
  const B=t*(14.76-9.76*t+4.58*t*t),C=t*(90.7-242.2*t+42.4*t*t),D=2.18+2.82*t;
  let Y=0.001;
  for(let i=0;i<100;i++){
    const f=-A*ppr+(Y+Y*Y+Y**3-Y**4)/(1-Y)**3-B*Y*Y+C*Math.pow(Y,D);
    const df=(1+4*Y+4*Y*Y-4*Y**3+Y**4)/(1-Y)**4-2*B*Y+C*D*Math.pow(Y,D-1);
    const dY=f/df;Y-=dY;if(Y<=0)Y=1e-6;if(Y>=1)Y=0.99;if(Math.abs(dY)<1e-12)break}
  return A*ppr/Y}
const BG_FT3=(z,p,TR)=>0.02827*z*TR/p; /* ft3/scf with psc 14.65 and Tsc 519.67: Bg=(14.65/p)(z T/519.67) */
const bgFt3=(z,p,T)=>(14.65/p)*z*(T+459.67)/519.67;
const bgRB=(z,p,T)=>bgFt3(z,p,T)/5.615;
const GAS_HIST=[[0,7644,1.2061],[2924.5,6794,1.1343],[5872.0,6026,1.0715],[8501.0,5412,1.0237],[10018.0,5086,0.9995]];

/* ---------- aquifers ---------- */
const INF_AB=[[1,1.532787,0.571654],[10,1.541028,0.676410],[100,1.239466,0.768089],[1e3,0.915613,0.834147],[1e4,0.684906,0.876378],[1e5,0.538558,0.902510],[1e6,0.436972,0.920611],[1e7,0.365947,0.933385],[1e8,0.315943,0.942423],[1e9,0.279469,0.949029],[1e10,0.250020,0.954365]];
function weDInf(tD){if(tD<=0)return 0;let k=INF_AB.length-1;for(let i=0;i<INF_AB.length;i++)if(tD<=INF_AB[i][0]){k=i;break}
  const r=INF_AB[k],last=tD>1e10?[0,0.243619,0.955614]:r;return last[1]*Math.pow(tD,last[2])}
const FIN=[ // rD, tD limit, poly [a4,a3,a2,a1,a0], plateau
 [1.5,0.8,[-5.4837,11.898,-9.5579,3.4517,0.13179],0.624],[2.0,5,[-0.022021,0.26280,-1.0996,1.9292,0.24553],1.500],
 [2.5,10,[-0.0016782,0.042117,-0.38065,1.4971,0.34633],2.624],[3.0,24,[-9.9524e-5,0.0058450,-0.12149,1.0633,0.58577],4.000],
 [3.5,40,[-1.7309e-5,0.0017016,-0.059210,0.86932,0.91772],5.625],[4.0,50,[-6.6544e-6,8.5806e-4,-0.040134,0.82026,1.0631],7.499],
 [4.5,100,[-8.7131e-7,2.1096e-4,-0.017911,0.62956,1.7400],9.625],[5.0,120,[-4.8331e-7,1.4181e-4,-0.014698,0.64146,1.7227],12.000],
 [6.0,220,[-6.6466e-8,3.5633e-5,-0.0067348,0.53036,2.6570],17.500],[7.0,500,[-4.5918e-9,5.4080e-6,-0.0021981,0.35619,5.1933],24.000],
 [8.0,500,[-4.7668e-9,5.8055e-6,-0.0024877,0.44082,4.1325],31.500],[9.0,500,[-4.7035e-9,5.7621e-6,-0.0025508,0.49147,3.6649],40.036],
 [10.0,500,[-3.1762e-9,4.3054e-6,-0.0021740,0.49849,3.5078],49.420]];
function weDFin(tD,rD){const r=FIN.find(x=>Math.abs(x[0]-rD)<1e-9);if(!r)return NaN;if(tD>r[1])return r[3];const c=r[2];return(((c[0]*tD+c[1])*tD+c[2])*tD+c[3])*tD+c[4]}
/* Fathaddin: the finite value cannot exceed the infinite-acting value; use the smaller one */
function weD(tD,rD){if(!isFinite(rD)||rD>10.0001)return weDInf(tD);
  const rr=FIN.map(x=>x[0]);let f;
  if(rD<=1.5)f=weDFin(tD,1.5);else{let i=0;while(rr[i+1]<rD)i++;const a=weDFin(tD,rr[i]),b=weDFin(tD,rr[i+1]);f=a+(b-a)*(rD-rr[i])/(rr[i+1]-rr[i])}
  return Math.min(f,weDInf(tD))}
function veh(P){ // P: {k,h,mu,ct,phia,rR,rD,theta,pi,hist:[[yr,p],...]}; returns rows
  const f=P.theta/360,B=1.119*P.phia*P.ct*P.rR*P.rR*P.h*f,tDy=0.006328*P.k*365.25/(P.phia*P.mu*P.ct*P.rR*P.rR);
  const H=P.hist,n=H.length-1,dp=[];
  for(let i=1;i<=n;i++)dp.push(i===1?(H[0][1]-H[1][1])/2:(H[i-2][1]-H[i][1])/2);
  const rows=[];
  for(let k=1;k<=n;k++){let We=0;const t=H[k][0];
    for(let j=1;j<=k;j++){const tj=H[j-1][0];const tD=tDy*(t-tj);We+=B*dp[j-1]*weD(tD,P.rD)}
    rows.push({t,tD:tDy*t,We,dp:dp.slice(0,k)})}
  return{B,tDy,dp,rows}}
function fetk(P){ // P: {k,h,mu,ra,rR,theta,cw,cf,pi,phi,hist:[[hours,p],...]}
  const f=P.theta/360,J=0.007082*P.k*P.h*f/(P.mu*(Math.log(P.ra/P.rR)-0.75));
  const PV=Math.PI*(P.ra**2-P.rR**2)*P.h*P.phi*f/5.615,Wei=(P.cw+P.cf)*PV*P.pi,rows=[];
  let pa=P.pi,We=0,pPrev=P.pi;
  const H=P.hist;
  for(let n=1;n<H.length;n++){
    const dt=H[n][0]-H[n-1][0],pm=(H[n-1][1]+H[n][1])/2,tau=J*P.pi*dt/(24*Wei);
    const dWe=(Wei/P.pi)*(pa-pm)*(1-Math.exp(-tau));We+=dWe;pa=P.pi*(1-We/Wei);
    rows.push({t:H[n][0],p:H[n][1],pm,tau,dWe,We,pa})}
  return{J,PV,Wei,rows}}
/* pot aquifer */
function potWe(P,dp){return(P.cw+P.cf)*P.PV*dp}
const potPV=(P)=>Math.PI*(P.re**2-P.rR**2)*P.h*P.phi*(P.theta/360)/5.615;

/* ---------- tarner forecast (solution-gas drive) ---------- */
const FPVT={P:[200.0,300.0,400.0,500.0,600.0,700.0,800.0,900.0,1000.0,1100.0,1200.0,1300.0,1400.0,1500.0,1600.0,1700.0,1800.0,1900.0,2000.0,2100.0,2200.0,2300.0,2400.0,2422.39,2500.0,2600.0,2700.0,2800.0,2900.0,3000.0],Rs:[31.708,49.345,68.143,87.877,108.400,129.608,151.425,173.792,196.659,219.989,243.748,267.908,292.444,317.335,342.563,368.111,393.964,420.109,446.534,473.228,500.179,527.381,554.822,561.000,561.000,561.000,561.000,561.000,561.000,561.000],Bo:[1.05428,1.06092,1.06811,1.07575,1.08380,1.09223,1.10100,1.11011,1.11953,1.12924,1.13924,1.14951,1.16005,1.17085,1.18189,1.19318,1.20470,1.21645,1.22842,1.24062,1.25302,1.26564,1.27846,1.28136,1.27987,1.27795,1.27603,1.27412,1.27221,1.27030],muo:[2.3105,2.1013,1.9214,1.7671,1.6344,1.5197,1.4198,1.3323,1.2551,1.1866,1.1254,1.0705,1.0210,0.9761,0.9353,0.8979,0.8637,0.8321,0.8030,0.7760,0.7509,0.7276,0.7058,0.7011,0.7061,0.7128,0.7197,0.7269,0.7344,0.7422],Z:[0.97956,0.96960,0.95985,0.95033,0.94107,0.93211,0.92346,0.91516,0.90726,0.89976,0.89272,0.88616,0.88012,0.87461,0.86966,0.86529,0.86152,0.85836,0.85581,0.85387,0.85254,0.85181,0.85165,0.85170,0.85207,0.85303,0.85452,0.85651,0.85898,0.86190],Bg:[0.0151730,0.0100125,0.0074339,0.0058881,0.0048590,0.0041251,0.0035760,0.0031501,0.0028106,0.0025340,0.0023047,0.0021118,0.0019475,0.0018063,0.0016838,0.0015768,0.0014827,0.0013996,0.0013256,0.0012596,0.0012005,0.0011473,0.0010993,0.0010892,0.0010559,0.0010164,0.0009805,0.0009477,0.0009176,0.0008900],mug:[0.01255,0.01267,0.01281,0.01296,0.01312,0.01330,0.01349,0.01370,0.01391,0.01415,0.01439,0.01465,0.01492,0.01521,0.01550,0.01581,0.01613,0.01646,0.01680,0.01715,0.01751,0.01788,0.01825,0.01834,0.01863,0.01902,0.01941,0.01980,0.02019,0.02059]};
const FRES={Pi:3000,Pb:2422.394208,Pab:200,A:1765,h:35,phi:0.125,Swi:0.32,Sgc:0.05,Sorg:0.05,nog:2.5,ng:2.5,kroE:0.8,krgE:0.601,GSG:0.66,D:6328,T:155,API:35.5};
function corey(Swi,Sgc,nog,ng,kroE,krgE,Sorg){const dn=Math.max(1-Swi-Sorg-Sgc,1e-12);
  return{kro:Sg=>kroE*Math.pow(clamp((1-Swi-Sg-Sorg)/dn,0,1),nog),krg:Sg=>krgE*Math.pow(clamp((Sg-Sgc)/dn,0,1),ng)}}
function tarner(R,PVT){ // R: reservoir data; PVT: {P,Rs,Bo,muo,Bg,mug} ascending arrays
  const f=(k,p)=>interp1(PVT.P,PVT[k],p);
  const Boi=f('Bo',R.Pi),Rsi=f('Rs',R.Pi),N=7758.0*R.A*R.h*R.phi*(1-R.Swi)/Boi;
  const rp=corey(R.Swi,R.Sgc,R.nog,R.ng,R.kroE,R.krgE,R.Sorg);
  let grid=PVT.P.filter(p=>p>=R.Pab&&p<=R.Pi);grid.push(R.Pi,R.Pb,R.Pab);
  grid=[...new Set(grid)].sort((a,b)=>b-a);
  const rows=[];let Npp=0,Gpp=0,Rprev=Rsi;
  for(const p of grid){
    const Bo=f('Bo',p),Rs=f('Rs',p),Bg=f('Bg',p),muo=f('muo',p),mug=f('mug',p);let Np,Gp,Sg=0,Rp;
    if(p>=R.Pb-1e-9){Rp=Rsi;Np=N*(Bo-Boi)/Bo;Gp=Rp*Np}
    else{
      const Eo=(Bo-Boi)+(Rsi-Rs)*Bg;
      const step=Re=>{const Ra=0.5*(Rprev+Re),dN=(N*Eo-Npp*(Bo-Rs*Bg)-Gpp*Bg)/((Bo-Rs*Bg)+Ra*Bg),Ns=Npp+Math.max(dN,0),Gs=Gpp+Ra*(Ns-Npp),
        So=(1-R.Swi)*(1-Ns/N)*Bo/Boi,sg=clamp(1-R.Swi-So,0,1-R.Swi),kro=rp.kro(sg),krg=rp.krg(sg);
        return[Ns,Gs,sg,Rs+(krg/Math.max(kro,1e-12))*(muo/Math.max(mug,1e-12))*(Bo/Math.max(Bg,1e-12))]};
      let Rit=Math.max(Rs,Rprev);
      for(let it=0;it<200;it++){const s=step(Rit),Rn=0.6*s[3]+0.4*Rit;if(Math.abs(Rn-Rit)<=1e-7*Math.max(1,Rn)){Rit=Rn;break}Rit=Rn}
      const s=step(Rit);Np=s[0];Gp=s[1];Sg=s[2];Rp=Rit}
    Np=Math.max(Np,Npp);Gp=Math.max(Gp,Gpp);
    rows.push({p,Bo,Rs,Bg,Np,Gp,Rinst:Rp,Sg,RF:Np/N,Rcum:Np>0?Gp/Np:NaN,kro:rp.kro(Sg),krg:rp.krg(Sg)});
    Npp=Np;Gpp=Gp;Rprev=Rp}
  return{N,Boi,Rsi,Hp:N*Boi,rows}}

/* ---------- pore compressibility (Newman): cf = a/(1+b*chi*phi)^(1/b) ---------- */
const cfNewman=(phi,ls)=>ls?0.853531/Math.pow(1+1.07538*2.30304e6*phi,1/1.07538):9.73e-5/Math.pow(1+0.7*79.8181*phi,1/0.7);
/* ---------- Schilthuis gas-with-influx plot (Gigem) ---------- */
const GIGEM={T:160,yr:[2000,2002,2004,2006,2008],p:[3456,3181,2986,2826,2681],Gp:[0,17.52,35.04,52.56,70.08],z:[0.8780,0.8656,0.8585,0.8540,0.8509]};
const bgGig=(z,p)=>0.0050207*z*619.67/p;
function schilthuis(D){
  const n=D.p.length,Bg=D.p.map((p,i)=>bgGig(D.z[i],p)),I=[0];
  for(let i=1;i<n;i++)I.push(I[i-1]+((D.p[0]-D.p[i-1])+(D.p[0]-D.p[i]))/2*(D.yr[i]-D.yr[i-1]));
  const X=[],Y=[];for(let i=1;i<n;i++){X.push(I[i]/(Bg[i]-Bg[0]));Y.push(D.Gp[i]*Bg[i]/(Bg[i]-Bg[0]))}
  return{Bg,I,X,Y}}
