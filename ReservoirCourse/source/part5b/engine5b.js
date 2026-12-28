/* ============ ENGINE: waterflood, sweep, injectivity, EOR, simulation ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const lgs=(a,b,n)=>linspace(Math.log10(a),Math.log10(b),n).map(v=>Math.pow(10,v));
function linfit(x,y){const n=x.length;let sx=0,sy=0,sxx=0,sxy=0;for(let i=0;i<n;i++){sx+=x[i];sy+=y[i];sxx+=x[i]*x[i];sxy+=x[i]*y[i]}const b=(n*sxy-sx*sy)/(n*sxx-sx*sx),a=(sy-b*sx)/n;return{a,b}}
/* ---------- relative permeability and fractional flow (Corey) ---------- */
/* P: Swi,Sor,nw,no,krwm,krom,muw,muo ; optional gravity: k (md), A (ft2), qt (RB/D), dg (specific gravity difference), alpha (deg, positive = displacement updip) */
const WF0={Swi:0.2,Sor:0.2,nw:1.5,no:1.5,krwm:1,krom:1,muw:1,muo:2.01,L:600,A:26400,phi:0.22,h:20,Bo:1.25,Bw:1.02,qw:900,k:100,dg:0.2,alpha:0};
function corey(S,P){const se=clamp((S-P.Swi)/(1-P.Swi-P.Sor),0,1);return{krw:P.krwm*Math.pow(se,P.nw),kro:P.krom*Math.pow(1-se,P.no),se}}
function fw(S,P){
  const c=corey(S,P);if(c.krw<=0)return 0;
  let num=1;
  if(P.alpha&&P.k){const qt=P.qw*P.Bw;num=1-0.001127*P.k*c.kro*P.A/(P.muo*qt)*(0.433*P.dg)*Math.sin(P.alpha*Math.PI/180)}
  return clamp(num/(1+(c.kro/c.krw)*(P.muw/P.muo)),0,1);
}
function dfw(S,P){const e=1e-5,a=Math.max(P.Swi,S-e),b=Math.min(1-P.Sor,S+e);return(fw(b,P)-fw(a,P))/(b-a)}
function Mend(P){return(P.krwm/P.muw)/(P.krom/P.muo)} /* end-point mobility ratio */
/* Welge tangent: the point where the chord from (Swi, fw(Swi)) has its largest slope */
function welge(P){
  const a=P.Swi,b=1-P.Sor,f0=fw(a,P),sl=S=>(fw(S,P)-f0)/(S-a);
  let best=a+1e-4,bv=-1;for(let i=1;i<=2000;i++){const S=a+(b-a)*i/2000,v=sl(S);if(v>bv){bv=v;best=S}}
  let lo=Math.max(a+1e-6,best-(b-a)/2000),hi=Math.min(b,best+(b-a)/2000);
  for(let i=0;i<60;i++){const m1=lo+(hi-lo)/3,m2=hi-(hi-lo)/3;if(sl(m1)<sl(m2))lo=m1;else hi=m2}
  const Sf=(lo+hi)/2,m=sl(Sf);
  return{Sf,fwf:fw(Sf,P),m,Savg:a+1/m,tDbt:1/m,shock:Sf>a+0.01,f0}
}
/* volumes and times for the 1-D flood */
function wfVol(P){const PV=P.L*P.A*P.phi/5.615;return{PV,ooip:(1-P.Swi)*PV/P.Bo,mov:(1-P.Swi-P.Sor)*PV/P.Bo,qin:P.qw*P.Bw}}
/* production after breakthrough: producer saturation Swe from Sf to 1-Sor */
function postBT(P,Swe){const f=fw(Swe,P),d=Math.max(dfw(Swe,P),1e-9),Savg=clamp(Swe+(1-f)/d,P.Swi,1-P.Sor);return{Swe,fw:f,d,Savg,WiD:1/d,NpD:Savg-P.Swi}}
function floodCurve(P,n=80){
  const w=welge(P),V=wfVol(P),pts=[];
  pts.push({WiD:0,NpD:0,fw:0,Swe:P.Swi});
  pts.push({WiD:w.tDbt,NpD:w.tDbt,fw:w.fwf,Swe:w.Sf,bt:1});
  const hi=1-P.Sor-0.002;
  for(let i=0;i<=n;i++){const S=w.Sf+(hi-w.Sf)*Math.pow(i/n,1.2),r=postBT(P,S);if(r.WiD<=pts[pts.length-1].WiD)continue;pts.push({WiD:r.WiD,NpD:r.NpD,fw:r.fw,Swe:S})}
  const t=p=>({...p,t:p.WiD*V.PV/V.qin,Np:p.NpD*V.PV/P.Bo,Wi:p.WiD*V.PV/P.Bw,RF:p.NpD/(1-P.Swi),wor:p.fw>=1?1e6:(p.fw/P.Bw)/((1-p.fw)/P.Bo)});
  return{w,V,pts:pts.map(t)};
}
/* cumulative oil (pore volumes) at an injected pore-volume count WiD (>=0) */
function npdAt(P,WiD,fc){fc=fc||floodCurve(P);const pts=fc.pts;if(WiD<=fc.w.tDbt)return WiD;
  for(let i=2;i<pts.length;i++)if(pts[i].WiD>=WiD){const a=pts[i-1],b=pts[i],f=(WiD-a.WiD)/(b.WiD-a.WiD);return a.NpD+f*(b.NpD-a.NpD)}
  return pts[pts.length-1].NpD}
/* saturation profile at dimensionless time tD (pore volumes injected) */
function profile(P,tD){
  const w=welge(P),pts=[],hi=1-P.Sor;
  const xs=tD*w.m;
  if(xs<=1){ /* before breakthrough */
    pts.push([0,hi]);for(let i=0;i<=60;i++){const S=hi-(hi-w.Sf)*i/60;pts.push([Math.min(1,tD*dfw(S,P)),S])}
    pts.push([xs,w.Sf]);pts.push([xs+1e-9,P.Swi]);pts.push([1,P.Swi]);return{pts,xf:xs,Sout:P.Swi,bt:false}}
  /* after breakthrough: characteristics reach x=1 at saturation Sw2 where tD*dfw(Sw2)=1 */
  let lo=w.Sf,hh=hi-1e-6;for(let i=0;i<70;i++){const mid=(lo+hh)/2;if(tD*dfw(mid,P)>1)lo=mid;else hh=mid}
  const S2=(lo+hh)/2;pts.push([0,hi]);for(let i=0;i<=60;i++){const S=hi-(hi-S2)*i/60;pts.push([Math.min(1,tD*dfw(S,P)),S])}
  return{pts,xf:1,Sout:S2,bt:true}}
/* ---------- Dykstra-Parsons and layered models ---------- */
function dpStats(k){
  const s=[...k].sort((a,b)=>b-a),N=s.length,pg=s.map((_,i)=>(i+1)/N*100),near=v=>{let b=0;for(let i=0;i<N;i++)if(Math.abs(pg[i]-v)<Math.abs(pg[b]-v))b=i;return b};
  const i50=near(50),i84=near(84.1),k50=s[i50],k841=s[i84];
  const lg=k.map(Math.log10),mu=lg.reduce((a,b)=>a+b,0)/N,sd=Math.sqrt(lg.reduce((a,b)=>a+(b-mu)*(b-mu),0)/(N-1));
  return{s,pg,k50,k841,V:(k50-k841)/k50,i50,i84,Vfit:1-Math.pow(10,-sd),mu,sd,N}}
function lorenz(k,phi,h){ /* layers sorted by k/phi descending; returns cumulative PV (x) and flow capacity (y) and the coefficient */
  const n=k.length,ph=phi||k.map(()=>1),hh=h||k.map(()=>1),idx=k.map((_,i)=>i).sort((a,b)=>k[b]/ph[b]-k[a]/ph[a]);
  let sx=0,sy=0;const tx=idx.reduce((a,i)=>a+ph[i]*hh[i],0),ty=idx.reduce((a,i)=>a+k[i]*hh[i],0),X=[0],Y=[0];
  idx.forEach(i=>{sx+=ph[i]*hh[i]/tx;sy+=k[i]*hh[i]/ty;X.push(sx);Y.push(sy)});
  let A=0;for(let i=1;i<X.length;i++)A+=(X[i]-X[i-1])*(Y[i]+Y[i-1])/2;return{X,Y,L:(A-0.5)/0.5,idx}}
/* Stiles (M=1): layers sorted by k descending; returns WOR, Np fraction and C_j at each breakthrough step */
function stiles(L,M){ /* L: [{k,h,phi}] */
  M=M||1;const a=[...L].sort((x,y)=>y.k-x.k),n=a.length,kh=a.map(l=>l.k*l.h),tot=kh.reduce((x,y)=>x+y,0),ph=a.map(l=>l.phi*l.h),pt=ph.reduce((x,y)=>x+y,0),out=[];
  for(let j=0;j<n;j++){let C=0;for(let i=0;i<=j;i++)C+=kh[i];C/=tot;let sw=0;for(let i=0;i<=j;i++)sw+=ph[i];for(let i=j+1;i<n;i++)sw+=ph[i]*a[i].k/a[j].k;
    out.push({j:j+1,C,wor:C>=1?Infinity:M*C/(1-C),wc:C>=1?1:M*C/(1+(M-1)*C),RF:sw/pt,fwc:C})}
  return out}
/* layer set with a chosen Dykstra-Parsons coefficient: log-normal quantiles, equal thickness and porosity (synthetic) */
function normInv(p){const a=[-39.69683028665376,220.9460984245205,-275.9285104469687,138.357751867269,-30.66479806614716,2.506628277459239],b=[-54.47609879822406,161.5858368580409,-155.6989798598866,66.80131188771908,-13.28068155288572],c=[-0.007784894002430293,-0.3223964580411365,-2.400758277161838,-2.549732539343734,4.374664141464968,2.938163982698783],d=[0.007784695709041462,0.3224671290700398,2.445134137142996,3.754408661907416];
  const pl=0.02425,ph=1-pl;let q,r;if(p<pl){q=Math.sqrt(-2*Math.log(p));return(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)}
  if(p>ph){q=Math.sqrt(-2*Math.log(1-p));return-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)}
  q=p-0.5;r=q*q;return(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)}
function layersFromV(V,n,k50,phi){const sg=-Math.log(1-V);return Array.from({length:n},(_,i)=>({k:k50*Math.exp(sg*normInv((i+0.5)/n)),h:1,phi}))}
/* ---------- areal sweep, recovery accounting ---------- */
const EAafter=(Ebt,r)=>clamp(Ebt+0.2749*Math.log(Math.max(r,1)),0,1); /* r = Wi/Wi,bt */
/* ---------- injectivity ---------- */
const IIradial=(k,h,muw,Bw,re,rw,S)=>0.00708*k*h/(muw*Bw*(Math.log(re/rw)-0.75+S)); /* BWPD/psi */
function dpComposite(iw,k,h,lw,lo,rb,rw,re,S,ln){return iw/(0.00708*k*h)*((1/lw)*Math.log(rb/rw)+(1/lo)*Math.log(re/rb)+S/(ln||lw))}
const fillUp=(phi,h,As,Sgi,Sgf,Bw)=>phi*h*As*(Sgi-Sgf)/5.615/Bw; /* bbl; As in ft2 */
/* ---------- EOR ---------- */
const CaNum=(mu,u,sig)=>3.528e-6*mu*u/sig; /* mu cP, u ft/day, sigma dyn/cm */
const SorCa=(Ca,Sref,Smin,Cs,m)=>Smin+(Sref-Smin)/(1+Math.pow(Ca/Cs,m));
const langmuir=(c,Gm,KL)=>Gm*KL*c/(1+KL*c), dLang=(c,Gm,KL)=>Gm*KL/Math.pow(1+KL*c,2);
const polyR=(c,th,rb,phi,Sw,Gm,KL)=>(1-th)+rb/(phi*Sw)*(Gm*KL/(1+KL*c)); /* shock retardation for injection at concentration c (secant slope of the isotherm): front speed = 1/R times the water speed */
const polyRtan=(c,th,rb,phi,Sw,Gm,KL)=>(1-th)+rb/(phi*Sw)*dLang(c,Gm,KL); /* tangent slope: small changes in concentration, trailing edge */
const marx=(alpha,t)=>Math.sqrt(4*alpha*t);
const andrade=(T,Tref,muref,B)=>muref*Math.exp(B*(1/(T+459.67)-1/(Tref+459.67))); /* degF -> degR */
function npv(cf,r){return cf.reduce((a,c,t)=>a+c/Math.pow(1+r,t),0)}
/* ---------- 1-D two-phase simulator (explicit and implicit upwind) ---------- */
function sim1d(P,N,tDend,opt){
  opt=opt||{};const dx=1/N,S=new Float64Array(N).fill(P.Swi),f=s=>fw(s,P),imp=!!opt.implicit;
  const dtMax=opt.dt||0.5*dx/Math.max(1e-6,welge(P).m*1.2),mx=dfwMax(P);let t=0,Wout=0,Nout=0,steps=0;const hist=[];
  const dt0=imp?(opt.dt||0.02):dx/Math.max(mx,1e-6)*(opt.cfl||0.5);
  while(t<tDend-1e-12){
    const dt=Math.min(dt0,tDend-t);
    if(!imp){ /* inflow fw=1 at x=0, producer at x=1 */
      const F=new Float64Array(N+1);F[0]=1;for(let i=1;i<=N;i++)F[i]=f(S[i-1]);
      for(let i=0;i<N;i++)S[i]=clamp(S[i]-dt/dx*(F[i+1]-F[i]),P.Swi,1-P.Sor);
      Nout+=dt*(1-F[N]);
    }else{ /* backward Euler, upwind flux: each cell depends only on the cell upstream, so solve cell by cell; the residual is monotone in S, so bisection always converges */
      let up=1;const c=dt/dx;
      for(let i=0;i<N;i++){let lo=P.Swi,hi=1-P.Sor;const So=S[i],g=x=>x-So+c*(f(x)-up);
        if(g(hi)<=0)S[i]=hi;else if(g(lo)>=0)S[i]=lo;else{for(let k=0;k<50;k++){const m=(lo+hi)/2;if(g(m)>0)hi=m;else lo=m}S[i]=(lo+hi)/2}
        up=f(S[i])}
      Nout+=dt*(1-up);
    }
    t+=dt;steps++;
  }
  return{S:Array.from(S),x:Array.from({length:N},(_,i)=>(i+0.5)*dx),steps,Nout}
}
function dfwMax(P){let m=0;for(let i=0;i<=400;i++){const s=P.Swi+(1-P.Swi-P.Sor)*i/400;m=Math.max(m,dfw(s,P))}return m}
/* ---- Streamline engine (book Eq. 13.144), used by Lab 5S ---- */
function slWells(C){ /* C: {inj:[[x,y,q]], prod:[[x,y,q]], walls:'none'|'vertical'|'horizontal'|'corner', h, phi} */
  const W=[],refl=(x,y)=>{const o=[[x,y]];if(C.walls==='vertical'||C.walls==='corner')o.push([-x,y]);if(C.walls==='horizontal'||C.walls==='corner')o.push([x,-y]);if(C.walls==='corner')o.push([-x,-y]);return o};
  const k=5.615/(2*Math.PI*C.h*C.phi);
  C.inj.forEach(w=>refl(w[0],w[1]).forEach(p=>W.push([p[0],p[1],k*w[2]])));
  C.prod.forEach(w=>refl(w[0],w[1]).forEach(p=>W.push([p[0],p[1],-k*w[2]])));
  return W;
}
function slVel(W,x,y){let u=0,v=0,dmin=1e30;for(const w of W){const dx=x-w[0],dy=y-w[1],r2=dx*dx+dy*dy;u+=w[2]*dx/r2;v+=w[2]*dy/r2;if(r2<dmin)dmin=r2}return[u,v,Math.sqrt(dmin)]}
function slTrace(C){ /* returns {paths:[[[t,x,y],...]], cap:[time or null]} for particles on a ring around each injector */
  const W=slWells(C),n=C.n,out=[],cap=[],tmax=C.tmax,r0=C.r0||1,rc=C.rc||2;
  C.inj.forEach(w=>{for(let j=0;j<n;j++){const a=2*Math.PI*j/n+Math.PI/2;let x=w[0]+r0*Math.cos(a),y=w[1]+r0*Math.sin(a),t=0;const P=[[0,x,y]];let tc=null,last=0;
    while(t<tmax){const f=(px,py)=>slVel(W,px,py);const k1=f(x,y),sp=Math.hypot(k1[0],k1[1]);
      let hh=Math.min(C.dtmax||1,0.01*k1[2]/Math.max(sp,1e-12),tmax-t);
      const k2=f(x+.5*hh*k1[0],y+.5*hh*k1[1]),k3=f(x+.5*hh*k2[0],y+.5*hh*k2[1]),k4=f(x+hh*k3[0],y+hh*k3[1]);
      const nx=x+hh/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]),ny=y+hh/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]);
      let hit=null;for(const p of C.prod){const d0=Math.hypot(x-p[0],y-p[1]),d1=Math.hypot(nx-p[0],ny-p[1]);if(d1<=rc){const fr=d0>rc?(d0-rc)/(d0-d1):0;hit=t+fr*hh;break}}
      if(hit!==null){tc=hit;P.push([hit,nx,ny]);break}
      x=nx;y=ny;t+=hh;if(t-last>=(C.rec||2)){P.push([t,x,y]);last=t}}
    if(tc===null)P.push([t,x,y]);out.push(P);cap.push(tc)}});
  return{paths:out,cap};
}
function slAt(P,t){ /* position on a recorded path at time t (null after capture) */
  if(t>=P[P.length-1][0])return null;let i=1;while(i<P.length&&P[i][0]<t)i++;const a=P[i-1],b=P[i],f=(t-a[0])/((b[0]-a[0])||1);return[a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])];
}
