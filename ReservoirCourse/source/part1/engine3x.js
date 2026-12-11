/* ============ PART I NUMERICS (testable in Node) ============ */
const R_OF=10.7316;
/* units */
const apiSG=a=>141.5/(131.5+a),sgApi=g=>141.5/g-131.5;
const rhoWlb=62.4,galFt3=7.4805;
const ppgOf=a=>apiSG(a)*rhoWlb/galFt3;
/* porosity of ideal packings */
const phiCubic=()=>1-Math.PI/6,phiFCC=()=>1-Math.PI/(3*Math.SQRT2);
const phiCyl3=()=>{const b=1+2*Math.sqrt(3)/3;return 1-2/(b*b)};
/* permeability corrections */
function linfit(x,y){const n=x.length,mx=x.reduce((a,b)=>a+b,0)/n,my=y.reduce((a,b)=>a+b,0)/n;let sxy=0,sxx=0,syy=0;x.forEach((v,i)=>{sxy+=(v-mx)*(y[i]-my);sxx+=(v-mx)**2;syy+=(y[i]-my)**2});const m=sxy/sxx;return{m,c:my-m*mx,r2:sxy*sxy/(sxx*syy)}}
const KLK={x:[4.16667e-6,4.56621e-6,4.9505e-6,5.49451e-6,6.28931e-6,8.26446e-6],A:[1.42e-19,1.53e-19,1.66e-19,1.82e-19,2.07e-19,2.65e-19],B:[1.91e-19,2.05e-19,2.24e-19,2.47e-19,2.79e-19,3.49e-19],C:[2.22e-19,2.31e-19,2.58e-19,2.82e-19,3.18e-19,3.99e-19]};
const kappF=(k,beta,rho,mu,u)=>1/(1/k+beta*rho/mu*u);
const kbar2=(kx,ky)=>Math.sqrt(kx*ky);
const rwEff=(rw,kx,ky)=>rw*0.5*(Math.pow(kx/ky,0.25)+Math.pow(ky/kx,0.25));
const xScale=(kx,ky)=>Math.pow(ky/kx,0.25);
const Lprime=(L,kbar,ki)=>L*Math.sqrt(kbar/ki);
/* rock compressibility (psi^-1) */
const crHall=phi=>1.87e-6*Math.pow(phi,-0.415);
const crNewSand=phi=>97.32e-6/Math.pow(1+55.8721*phi,1.42859);
const crNewLime=phi=>0.853531/Math.pow(1+2.47664e6*phi,0.92990);
/* pressure and contacts */
const gradW=sg=>0.433*sg;
const gGas=(g,p,z,TR)=>0.01875*g*p/(z*TR);
const zFWL=(p1,z1,gw,p2,z2,go)=>(p2-p1+gw*z1-go*z2)/(gw-go);
const zFOL=(p2,z2,go,p3,z3,gg)=>(p3-p2+go*z2-gg*z3)/(go-gg);
/* van der Waals (fit from VDW.xlsx table) */
const VDW=[[1,14.77526,14.75685438],[0.8,18.469075,18.44032943],[0.64,23.08634375,23.04145461],[0.512,28.85792969,28.78784087],[0.4096,36.07241211,35.96299703],[0.32768,45.09051514,44.91974717],[0.262144,56.36314392,56.09669691],[0.2097152,70.4539299,70.03834652],[0.16777216,88.06741238,87.41951353],[0.134217728,110.0842655,109.0747675],[0.107374182,137.6053318,136.0335745],[0.002417852,6110.904309,9304.401627]];
const pVDW=(nRT,nb,an2,V)=>nRT/(V-nb)-an2/(V*V);
/* gas */
const ppcStanding=g=>706-51.7*g-11.1*g*g,TpcStanding=g=>187+330*g-71.5*g*g;
const ppcElsh=g=>787.06-147.34*g-7.916*g*g,TpcElsh=g=>149.18+358.14*g-66.976*g*g;
const kay=(y,Tc,pc)=>({T:y.reduce((a,v,i)=>a+v*Tc[i],0),p:y.reduce((a,v,i)=>a+v*pc[i],0)});
function sbv(y,Tc,pc){let s1=0,s2=0,K=0;y.forEach((v,i)=>{s1+=v*Tc[i]/pc[i];s2+=v*Math.sqrt(Tc[i]/pc[i]);K+=v*Tc[i]/Math.sqrt(pc[i])});const J=s1/3+2/3*s2*s2,T=K*K/J;return{T,p:T/J,J,K}}
function wichertAziz(T,p,yco2,yh2s){const A=yco2+yh2s,e=120*(Math.pow(A,0.9)-Math.pow(A,1.6))+15*(Math.sqrt(yh2s)-Math.pow(yh2s,4));const T2=T-e;return{T:T2,p:p*T2/(T+yh2s*(1-yh2s)*e),eps:e}}
const ckb=(T,p,yc,yh,yn)=>({T:T-80*yc+130*yh-250*yn,p:p+440*yc+600*yh-170*yn});
const rhoGas=(p,g,z,TR)=>28.97*g*p/(z*R_OF*TR);
const BgFt=(z,TR,p)=>0.02829*z*TR/p,BgRB2=(z,TR,p)=>0.00504*z*TR/p;
function cgOf(p,TF,gam){const h=Math.max(1,p*1e-3),z=(q)=>gasProps(q,TF,gam).z,dz=(z(p+h)-z(p-h))/(2*h);return 1/p-dz/z(p)}
/* oil PVT (field units) */
const RsStanding=(p,API,TF,g)=>g*Math.pow((p/18.2+1.4)*Math.pow(10,0.0125*API-0.00091*TF),1/0.83);
const pbStanding=(Rs,API,TF,g)=>18.2*(Math.pow(Rs/g,0.83)*Math.pow(10,0.00091*TF-0.0125*API)-1.4);
const BoStanding=(Rs,g,API,TF)=>0.9759+0.000120*Math.pow(Rs*Math.sqrt(g/apiSG(API))+1.25*TF,1.2);
const VBc=API=>API<=30?{c1:0.0362,c2:1.0937,c3:25.7240,b1:4.677e-4,b2:1.751e-5,b3:-1.811e-8}:{c1:0.0178,c2:1.1870,c3:23.931,b1:4.670e-4,b2:1.100e-5,b3:1.337e-9};
const RsVB=(p,API,TF,g)=>{const c=VBc(API);return c.c1*g*Math.pow(p,c.c2)*Math.exp(c.c3*API/(TF+459.67))};
const pbVB=(Rs,API,TF,g)=>{const c=VBc(API);return Math.pow(Rs/(c.c1*g*Math.exp(c.c3*API/(TF+459.67))),1/c.c2)};
const BoVB=(Rs,g,API,TF)=>{const c=VBc(API);return 1+c.b1*Rs+(TF-60)*(API/g)*(c.b2+c.b3*Rs)};
const BoGlaso=(Rs,g,API,TF)=>{const b=Rs*Math.pow(g/apiSG(API),0.526)+0.968*TF,lb=Math.log10(b),al=-6.58511+2.91329*lb-0.27683*lb*lb;return 1+Math.pow(10,al)};
const pbGlaso=(Rs,API,TF,g)=>{const ps=Math.pow(Rs/g,0.816)*Math.pow(TF+0,0.172)/Math.pow(API,0.989),l=Math.log10(ps);return Math.pow(10,1.7669+1.7447*l-0.30218*l*l)};
function inv(f,target,lo,hi){for(let i=0;i<80;i++){const m=(lo+hi)/2;f(m)<target?lo=m:hi=m}return(lo+hi)/2}
const RsGlaso=(p,API,TF,g)=>inv(R=>pbGlaso(R,API,TF,g),p,0.01,5000);
const coVB=(p,Rs,TF,gs,API)=>(-1433+5*Rs+17.2*TF-1180*gs+12.61*API)/(1e5*p);
const muDeadBR=(TF,API)=>{const X=Math.pow(TF,-1.163)*Math.exp(13.108-6.591/apiSG(API));return Math.pow(10,X)-1}; // note: chapter writes SG_o in the exponent; see lab note
const muSatBR=(mud,Rs)=>10.715*Math.pow(Rs+100,-0.515)*Math.pow(mud,5.44*Math.pow(Rs+150,-0.338));
const rhoOilRes=(SGo,Rs,gsc,Bo)=>(350.44*SGo+Rs*0.0764*gsc)/(5.615*Bo);
/* water */
const cwOsif=(p,Csal,TF)=>1/(7.033*p+541.5*Csal-537.0*TF+403.3e3);
function cwMeehan(p,TF,Rsw,pctNaCl){const A=3.8546-0.000134*p,B=-0.01052+4.77e-7*p,C=3.9267e-5-8.8e-10*p;let c=(A+B*TF+C*TF*TF)*1e-6;c*=1+8.9e-3*Rsw;const S=-0.052+2.7e-4*TF-1.14e-6*TF*TF+1.121e-9*TF**3;return c*(1+S*Math.pow(pctNaCl,0.7))}
const ctOf=(cr,So,co,Sg,cg,Sw,cw)=>cr+So*co+Sg*cg+Sw*cw;
/* PVT lab */
const Yfun=(pb,p,Vrt)=>(pb-p)/(p*(Vrt-1));
const RsFromDiff=(Rsb,Rsdb,Rsd,Bob,Bodb)=>Rsb-(Rsdb-Rsd)*(Bob/Bodb);
const BoFromDiff=(Bod,Bob,Bodb)=>Bod*Bob/Bodb;
const OILPVT=[[3000,561,1.27,0.58],[2804,561,1.27,0.58],[2754,561,1.27,0.58],[2554,561,1.28,0.58],[2154,487.7,1.24,0.62],[1754,381.99,1.19,0.71],[1354,281.08,1.14,0.83],[954,186.06,1.09,1.0],[554,98.86,1.05,1.28],[254,41.06,1.02,1.62],[204,32.38,1.02,1.69]];
/* gas and liquids problem (instructor's table) */
const GL={names:['Methane','Ethane','Propane','Iso-butane','N-butane','Iso-pentane','N-pentane','Hexane','Heptane','Octane','Nitrogen','Carbon dioxide','Argon'],
 y:[80.04,3.50,3.29,1.80,1.54,1.62,1.40,1.78,0.88,0.75,1.95,1.30,0.15],MW:[16.04,30.07,44.10,58.12,58.12,72.15,72.15,86.18,100.20,114.23,28.01,44.01,39.95],
 pc:[667,706.6,615.5,527.9,550.9,490.4,488.8,436.9,396.8,360.7,492.5,1070,705.3],Tc:[343,549.6,665.6,734.1,765.2,828.7,845.5,913.5,972.6,1023.9,227.1,547.5,271.2],
 btu:[1010,1769.7,2516.2,3252,3262.4,4000.9,4008.7,4756,5502.5,6248.9,0,0,0],lhc:[0,0.35,0.90,0.55,0.48,0.59,0.51,0.73,0.40499,0.383,0,0,0]};
function glSolve(P){ // P: {loss,lhc override array optional, prices}
  const loss=P.loss==null?0.0125:P.loss,y=GL.y.map(v=>v/100),lhc=P.lhc||GL.lhc;
  const Mg=y.reduce((a,v,i)=>a+v*GL.MW[i],0),gam=Mg/28.97;
  const c7=(lhc[8]+lhc[9])*1000/42,ngl=[2,3,4,5,6,7].reduce((a,i)=>a+lhc[i],0),nglP=ngl*(1-loss)*1000/42;
  const sales=(y[0]+y[1])*(1-loss),btu=(y[0]*1010+y[1]*1769.7)/(y[0]+y[1]),pg=P.pg==null?3.19:P.pg,gasPrice=pg*btu/1000;
    return{Mg,gam,c7,ngl,nglP,sales,btu,gasPrice,gasRev:sales*gasPrice}}
