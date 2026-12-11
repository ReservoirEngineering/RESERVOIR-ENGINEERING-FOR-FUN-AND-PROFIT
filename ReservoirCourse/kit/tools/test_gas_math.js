const L=require('./lib_hy.js');
const T=659.67;
for(const p of [100,500,1000,2000,3000,5000,8000,10000]) console.log(p,L.zFactor(p,T).toFixed(3),L.muGas(p,T).toFixed(4));
// lab2 errors
const tb=L.mpTable(T,1e4,400);
const mv=p=>{const dp=tb.p[1]-tb.p[0],i=Math.min(tb.p.length-2,Math.floor(p/dp)),fr=(p-tb.p[i])/dp;return tb.m[i]+fr*(tb.m[i+1]-tb.m[i])};
const mz=p=>L.muGas(p,T)*L.zFactor(p,T);
for(const [p1,p2] of [[5000,4000],[1500,500],[3500,1500],[8000,6000],[2500,1500]]){
 const ex=mv(p1)-mv(p2),pb=(p1+p2)/2;
 const a2=(p1*p1-p2*p2)/mz(pb), a1=2*p1/mz(p1)*(p1-p2);
 console.log(p1,p2,'p2 err',((a2/ex-1)*100).toFixed(1),'p err',((a1/ex-1)*100).toFixed(1));
}
// lab8 defaults
const N=1000,PI=5000,RC=30,tc=600;
for(const [name,pw] of [['step',n=>n<205?2500:1000],['ramp',n=>n<205?2500:2500+(1000-2500)*Math.min(1,(n-205)/200)],['const',()=>2500],['step small',n=>n<205?2500:2100],['ramp 400',n=>n<205?2500:2500+(1000-2500)*Math.min(1,(n-205)/400)]]){
 const q=L.simulateWell(PI,pw,N,tc,RC),b=L.blasingame(q,PI,pw,N);console.log(name,b.mono,q[204].toFixed(2),q[206].toFixed(2));}
