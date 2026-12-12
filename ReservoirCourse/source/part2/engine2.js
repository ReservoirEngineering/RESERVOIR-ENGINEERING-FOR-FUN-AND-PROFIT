/* ============ PART II NUMERICS (testable in Node) ============ */
const G0=9.80665, PSI_PA=6894.757293168, MD_M2=9.869233e-16, FT_M=0.3048, CP_PAS=1e-3, BBL_M3=0.158987294928, DAY_S=86400;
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
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),sigm=x=>1/(1+Math.exp(-x)),logspace=(a,b,n)=>{const o=[];for(let i=0;i<n;i++)o.push(Math.exp(Math.log(a)+(Math.log(b)-Math.log(a))*i/(n-1)));return o},linspace=(a,b,n)=>{const o=[];for(let i=0;i<n;i++)o.push(a+(b-a)*i/(n-1));return o};
/* capillarity */
const pcYL=(sig,th,r)=>2*sig*Math.cos(th*Math.PI/180)/r;            // Pa, sig N/m, r m
const riseH=(sig,th,drho,r)=>2*sig*Math.cos(th*Math.PI/180)/(drho*G0*r);  // m
/* p_c models, Se in (0,1] */
const Se_=(Sw,Swr,Snr)=>(Sw-Swr)/(1-Swr-Snr);
const pcBC=(Se,pe,lam)=>pe*Math.pow(Se,-1/lam);
const pcBA=(Se,ps,lam)=>ps*(Math.pow(Se,-1/lam)-1);
const pcVG=(Se,alpha,n)=>{const m=1-1/n;return Math.pow(Math.pow(Se,-1/m)-1,1/n)/alpha};
const dpcBA_dSe=(Se,ps,lam)=>-(ps/lam)*Math.pow(Se,-1/lam-1);
const thomeer=(pc,pd,G,Vinf)=>pc<=pd?0:Vinf*Math.exp(-G/Math.log10(pc/pd));
const tkt=(sig,k)=>0.43*sig/Math.sqrt(k);                           // psi; sig dyn/cm, k mD
/* Leverett J (oilfield): pc psi, k mD, phi, sig dyn/cm */
const JOF=0.2166;
const Jfun=(pc,k,phi,sig,cos=1)=>JOF*pc*Math.sqrt(k/phi)/(sig*cos);
const pcFromJ=(J,k,phi,sig,cos=1)=>J*sig*cos/(JOF*Math.sqrt(k/phi));
const JOF_exact=()=>PSI_PA/1e-3*Math.sqrt(MD_M2);
const LEV={Sw:[0.146,0.156,0.177,0.225,0.302,0.406,0.601,0.791,0.891,0.980],pc:[179.930,119.552,90.607,69.246,55.144,43.906,26.169,15.749,10.553,8.055]};
/* Land trapping */
const landC=(Sgtmax,Sgimax)=>1/Sgtmax-1/Sgimax;
const landT=(Sgi,C)=>Sgi/(1+C*Sgi);
/* Skjaeveland-type imbibition p_c (supplementary) */
function pcSkj(Sw,P){const{Swr,Sor,cw,aw,co,ao}=P;const a=(Sw-Swr)/(1-Swr),b=(1-Sw-Sor)/(1-Sor);
  const pw=a>1e-9?cw/Math.pow(a,aw):1e9,po=b>1e-9?co/Math.pow(b,ao):1e9;return pw-po}
/* Reynolds, Forchheimer, Klinkenberg */
const Re_=(rho,u,l,mu)=>rho*u*l/mu;
const klink=(k,b,p)=>k*(1+b/p);
/* Poiseuille, bundle, Kozeny-Carman (SI) */
const poiQ=(r,dp,mu,L)=>Math.PI*r**4*dp/(8*mu*L);
const poiU=(s,r,dpdx_abs,mu)=>dpdx_abs*(r*r-s*s)/(4*mu);
const kBundle=(phi,r)=>phi*r*r/8;
const kKC=(phi,d,C=5)=>d*d/(36*C)*phi**3/Math.pow(1-phi,2);  // spheres: S=6/d -> k=d^2 phi^3/(36 C (1-phi)^2)
/* radial */
const rad_q=(k,h,dp,mu,B,re,rw,s=0)=>k*h*dp/(141.2*mu*B*(Math.log(re/rw)+s));
const rad_A=(q,mu,B,k,h)=>141.2*q*mu*B/(k*h);
const rad_p=(pe,A,re,r)=>pe-A*Math.log(re/r);
const hawkins=(k,ks,rs,rw)=>(k/ks-1)*Math.log(rs/rw);
function keffRadialSeries(rs,ks,rw,re,k){return Math.log(re/rw)/(Math.log(rs/rw)/ks+Math.log(re/rs)/k)}
const sph_q=(k,dp,mu,B,rw,re)=>0.01416*k*dp/(mu*B*(1/rw-1/re));
/* inclined linear */
function incl(P){const SG=141.5/(131.5+P.api),gam=0.433*SG,z1=P.L*Math.sin(P.th*Math.PI/180),A=P.h*P.w,C=0.001127*P.k*A/(P.mu*P.Bo*P.L);
  const Phi0=P.p0,Phi1=P.p1+gam*z1,qx=-C*(Phi1-Phi0);const u=Math.abs(qx)*P.Bo*5.615/A;return{SG,gam,z1,A,C,Phi0,Phi1,qx,u,v:u/P.phi,p1thr:P.p0-gam*z1}}
const tpss=(re,phi,mu,ct,k)=>1200*re*re*phi*mu*ct/k;
/* gas */
const sutton=g=>({Tpc:169.2+349.5*g-74.0*g*g,ppc:756.8-131.0*g-3.6*g*g});
function zHY(ppr,Tpr){const t=1/Tpr,A=0.06125*t*Math.exp(-1.2*(1-t)**2),B=t*(14.76-9.76*t+4.58*t*t),C=t*(90.7-242.2*t+42.4*t*t),D=2.18+2.82*t;
  let Y=Math.max(1e-4,0.0125*ppr*t*Math.exp(-1.2*(1-t)**2));
  for(let i=0;i<60;i++){const f=-A*ppr+(Y+Y*Y+Y**3-Y**4)/Math.pow(1-Y,3)-B*Y*Y+C*Math.pow(Y,D);
    const df=(1+4*Y+4*Y*Y-4*Y**3+Y**4)/Math.pow(1-Y,4)-2*B*Y+C*D*Math.pow(Y,D-1);let Yn=Y-f/df;if(Yn<=0)Yn=Y/2;if(Yn>=1)Yn=(1+Y)/2;if(Math.abs(Yn-Y)<1e-12){Y=Yn;break}Y=Yn}
  return A*ppr/Y}
function muLGE(p,TR,M,z){const rho=1.4935e-3*p*M/(z*TR),K=(9.4+0.02*M)*Math.pow(TR,1.5)/(209+19*M+TR),X=3.5+986/TR+0.01*M,Y=2.4-0.2*X;return 1e-4*K*Math.exp(X*Math.pow(rho,Y))}
function gasProps(p,TF,gam){const{Tpc,ppc}=sutton(gam),TR=TF+459.67,z=zHY(p/ppc,TR/Tpc),M=28.97*gam,mu=muLGE(p,TR,M,z);return{z,mu,TR,g:2*p/(mu*z)}}
function mTable(TF,gam,pmax,N=700,p0=14.7){const P=[p0],Mm=[0],g0=gasProps(p0,TF,gam).g,Gs=[g0];let acc=0,prev=g0;
  for(let i=1;i<=N;i++){const p=p0+(pmax-p0)*i/N,g=gasProps(p,TF,gam).g;acc+=0.5*(g+prev)*(pmax-p0)/N;P.push(p);Mm.push(acc);Gs.push(g);prev=g}return{p:P,m:Mm,g:Gs}}
const mAt=(T,p)=>{const P=T.p;if(p<=P[0])return 0;if(p>=P[P.length-1])return T.m[T.m.length-1];const f=(p-P[0])/(P[P.length-1]-P[0])*(P.length-1),i=Math.floor(f),w=f-i;return T.m[i]*(1-w)+T.m[i+1]*w};
const gasC=()=>0.001127*2*Math.PI*5.615*520/(2*14.7);
const BgRB=(z,T,p)=>0.005035*z*T/p;
/* relative permeability */
const Swn_=(Sw,Swir,Sorw)=>(Sw-Swir)/(1-Swir-Sorw);
const corey=(P,Sw)=>{const x=clamp01(Swn_(Sw,P.Swir,P.Sorw));return{krw:P.krw0*Math.pow(x,P.nw),kro:P.kro0*Math.pow(1-x,P.no)}};
const clamp01=x=>Math.min(1,Math.max(0,x));
const bcb=(P,Sw)=>{const x=clamp01(Swn_(Sw,P.Swir,P.Sorw)),l=P.lam;return{krw:P.krw0*Math.pow(x,(2+3*l)/l),kro:P.kro0*(1-x)**2*(1-Math.pow(x,(2+l)/l))}};
const chierici=(P,Sw)=>{const x=clamp01(Swn_(Sw,P.Swir,P.Sorw));if(x<=0)return{krw:0,kro:P.kro0};if(x>=1)return{krw:P.krw0,kro:0};const O=x/(1-x);
  return{krw:P.krw0*Math.exp(-P.Aw*Math.pow(O,-P.Bw)),kro:P.kro0*Math.exp(-P.Ao*Math.pow(O,P.Bo))}};
const vgm=(P,Sw)=>{const x=clamp01(Swn_(Sw,P.Swir,P.Sorw)),m=1-1/P.n;return{krw:P.krw0*Math.sqrt(x)*Math.pow(1-Math.pow(1-Math.pow(x,1/m),m),2),kro:P.kro0*Math.sqrt(1-x)*Math.pow(1-Math.pow(x,1/m),2*m)}};
const SCAL={Swir:0.25,Sorw:0.30,kro0:0.85,krw0:0.25,Sw:[0.3,0.346,0.403,0.489,0.592,0.68],krw:[0.0008,0.005,0.014,0.05,0.13,0.26],kro:[0.67,0.51,0.38,0.17,0.04,0]};
function coreyFit(D,use){ // through-origin log-linear LS on points flagged in use[]
  let sw=0,sww=0,so=0,soo=0;const rows=[];
  D.Sw.forEach((s,i)=>{const x=Swn_(s,D.Swir,D.Sorw);const r={Sw:s,x,krw:D.krw[i],kro:D.kro[i]};
    r.okw=x>0&&x<1&&D.krw[i]>0&&use[i];r.oko=x>0&&x<1&&D.kro[i]>0&&use[i];
    if(r.okw){r.xw=Math.log(x);r.yw=Math.log(D.krw[i]/D.krw0);sw+=r.xw*r.yw;sww+=r.xw*r.xw}
    if(r.oko){r.xo=Math.log(1-x);r.yo=Math.log(D.kro[i]/D.kro0);so+=r.xo*r.yo;soo+=r.xo*r.xo}rows.push(r)});
  return{nw:sww?sw/sww:NaN,no:soo?so/soo:NaN,rows,sxyw:sw,sxxw:sww,sxyo:so,sxxo:soo}}
function stone(P,Sw,Sg,variant){ // P: {Swc,Som,kro0,krw0,krg0,row:Sw->kro,rw:Sw->krw,rog:Sg->kro,rg:Sg->krg}
  const So=1-Sw-Sg;const krow=P.row(Sw),krog=P.rog(Sg),krw=P.rw(Sw),krg=P.rg(Sg);let k;
  if(variant==='I'){const D=1-P.Swc-P.Som,So_=(So-P.Som)/D,Sw_=(Sw-P.Swc)/D,Sg_=Sg/D;if(So_<=0)return 0;
    k=So_/((1-Sw_)*(1-Sg_))*krow*krog/P.kro0}
  else k=P.kro0*((krw/P.krw0+krow/P.kro0)*(krg/P.krg0+krog/P.kro0)-(krw/P.krw0+krg/P.krg0));
  return Math.min(P.kro0,Math.max(0,k))}
function killough(P,Sg,Sgi){ // P:{Sgtmax,Sgmax,Cl,drain:Sg->kr,imb:Sg->kr}
  const C=P.Cl,Sgt=landT(Sgi,C),Sgtb=landT(P.Sgmax,C);if(Sg<=Sgt)return 0;if(Sg>=Sgi)return P.drain(Sgi);
  const St=Sgtb+(Sg-Sgt)*(P.Sgmax-Sgtb)/(Sgi-Sgt);return P.imb(St)*P.drain(Sgi)/P.imb(P.Sgmax)}
const lamPar=(f,k,h)=>{let a=0,b=0;f.forEach((fi,i)=>{a+=fi*k[i]});return a};
function laminated(k,h){const H=h.reduce((a,b)=>a+b,0);let par=0,inv=0;k.forEach((ki,i)=>{par+=ki*h[i];inv+=h[i]/ki});return{H,par:par/H,perp:H/inv}}
const fw=(krw,kro,muw,muo)=>1/(1+(kro*muw)/(krw*muo));
if(typeof module!=='undefined')module.exports={nelderMead,clamp,pcYL,riseH,Se_,pcBC,pcBA,pcVG,thomeer,tkt,Jfun,pcFromJ,LEV,JOF,JOF_exact,landC,landT,pcSkj,Re_,klink,poiQ,kBundle,kKC,rad_q,rad_A,rad_p,hawkins,keffRadialSeries,sph_q,incl,tpss,sutton,zHY,muLGE,gasProps,mTable,mAt,gasC,BgRB,corey,bcb,chierici,vgm,SCAL,coreyFit,stone,killough,laminated,fw,Swn_};

