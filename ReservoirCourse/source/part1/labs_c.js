/* ============ LABS 11-17 ============ */
function lab11(root){
  const{ctl,plots}=shell(root,'Lab 11','Gas properties versus pressure');plots.classList.add('two');
  const S={gam:0.70,T:200,pmax:8000,p:3000};const out=h('div',{class:'out'});
  const mk=(t,yl,o={})=>new Plot(plots,Object.assign({title:t,xmin:0,xmax:8000,xl:'pressure (psia)',yl},o));
  const pz=mk('z-factor','z',{ymin:0.5,ymax:1.6}),pb=mk('Formation volume factor B_g','B_g (RB/scf)',{ylog:1,ymin:1e-4,ymax:1e-1,xmin:50}),pc=mk('Compressibility c_g','c_g (10⁻⁶ psi⁻¹)',{ylog:1,ymin:10,ymax:2e5,xmin:50}),pm=mk('Viscosity μ_g','μ_g (cP)',{ymin:0,ymax:0.08});
  function upd(){
    const ps=linspace3(50,S.pmax,50),G=ps.map(p=>gasProps(p,S.T,S.gam)),TR=S.T+459.67;
    [pz,pb,pc,pm].forEach(p=>p.set({xmax:S.pmax}));
    pz.reset().hline(1,{c:'ink2',dash:'4 3'}).line(ps.map((p,i)=>[p,G[i].z]),{c:'accent',w:2.4}).vline(S.p,{c:'ink2'}).draw();
    pb.reset().line(ps.map((p,i)=>[p,BgRB2(G[i].z,TR,p)]),{c:'accent',w:2.4}).line(ps.map(p=>[p,BgRB2(1,TR,p)]),{c:'ink2',dash:'4 3'}).vline(S.p,{c:'ink2'}).draw();
    const cg=ps.map(p=>cgOf(p,S.T,S.gam));
    pc.reset().line(ps.map((p,i)=>[p,cg[i]*1e6]),{c:'accent',w:2.4}).line(ps.map(p=>[p,1e6/p]),{c:'ink2',dash:'4 3'}).vline(S.p,{c:'ink2'}).legend([{c:'accent',l:'real gas'},{c:'ink2',l:'ideal 1/p',dash:'4 3'}]).draw();
    pm.reset().line(ps.map((p,i)=>[p,G[i].mu]),{c:'accent',w:2.4}).vline(S.p,{c:'ink2'}).draw();
    const g=gasProps(S.p,S.T,S.gam);
    out.innerHTML=`at ${S.p.toFixed(0)} psia: z = <b>${g.z.toFixed(4)}</b> · ρ = <b>${rhoGas(S.p,S.gam,g.z,TR).toFixed(2)}</b> lbm/ft³ · B<sub>g</sub> = <b>${BgFt(g.z,TR,S.p).toExponential(3)}</b> ft³/scf (${BgRB2(g.z,TR,S.p).toExponential(3)} RB/scf) · expansion = <b>${(1/BgFt(g.z,TR,S.p)).toFixed(0)}</b> scf/ft³<br>c<sub>g</sub> = <b>${(cgOf(S.p,S.T,S.gam)*1e6).toFixed(1)}</b> ×10⁻⁶ psi⁻¹ (ideal ${(1e6/S.p).toFixed(1)}) · μ<sub>g</sub> = <b>${g.mu.toFixed(4)}</b> cP · gradient = <b>${gGas(S.gam,S.p,g.z,TR).toFixed(4)}</b> psi/ft<br><span class="note">Sutton pseudocriticals with Hall–Yarborough z and the Lee–Gonzalez–Eakin viscosity.</span>`;
  }
  addSlider(ctl,S,'gam',{label:'Gas gravity γ_g',min:0.55,max:1.2,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'T',{label:'Temperature',min:80,max:350,step:1,fmt:v=>v.toFixed(0)+' °F'},upd);
  addSlider(ctl,S,'pmax',{label:'Pressure axis maximum',min:2000,max:15000,step:500,fmt:v=>v.toFixed(0)+' psia'},upd);
  addSlider(ctl,S,'p',{label:'Evaluate at pressure',min:50,max:15000,step:10,fmt:v=>v.toFixed(0)+' psia'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: at 150 °F, find the pressure of minimum z. Then compare c_g with 1/p at 6,000 psia: why does the real value drop below the ideal one?'));
  upd();
}
function lab12(root){
  const{ctl,plots}=shell(root,'Lab 12','Pseudocritical mixing rules and acid-gas corrections');plots.classList.add('two');
  const S={N2:0.02,CO2:0.05,H2S:0.00,p:4000,T:200};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'z-factor from each route',xmin:0,xmax:10000,ymin:0.5,ymax:1.8,xl:'pressure (psia)',yl:'z'});
  const base=GL.y.slice(0,10),sb=base.reduce((a,b)=>a+b,0);
  function comp(){const nh=1-S.N2-S.CO2-S.H2S,y=base.map(v=>v/sb*nh).concat([S.N2,S.CO2,S.H2S]);
    return{y,Tc:GL.Tc.slice(0,10).concat([227.1,547.5,672.4]),pc:GL.pc.slice(0,10).concat([492.5,1070,1300]),MW:GL.MW.slice(0,10).concat([28.01,44.01,34.08])}}
  function routes(){
    const c=comp(),T=S.T+459.67,gam=c.y.reduce((a,v,i)=>a+v*c.MW[i],0)/28.97,R={};
    const st={T:TpcStanding(gam),p:ppcStanding(gam)},su=sutton(gam),ky=kay(c.y,c.Tc,c.pc),sv=sbv(c.y,c.Tc,c.pc);
    R['Standing (γ_g)']=st;R['Sutton (γ_g)']={T:su.Tpc,p:su.ppc};R['Kay']=ky;R['SBV']=sv;
    const wa=(r)=>{const w=wichertAziz(r.T,r.p,S.CO2,S.H2S);return{T:w.T,p:w.p}};
    R['Kay + Wichert–Aziz']=wa(ky);R['SBV + Wichert–Aziz']=wa(sv);
    R['Kay + CKB']=(()=>{const k=ckb(ky.T,ky.p,S.CO2,S.H2S,S.N2);return{T:k.T,p:k.p}})();
    return{R,gam};
  }
  function upd(){
    const{R,gam}=routes(),T=S.T+459.67,zf=(r,p)=>zHY(p/r.p,T/r.T),cols=['accent','oil','wat','warn'],keys=Object.keys(R);
    const show=['Standing (γ_g)','Kay','SBV + Wichert–Aziz','Kay + CKB'];
    pA.reset();show.forEach((k,i)=>pA.line(linspace3(100,10000,45).map(p=>[p,zf(R[k],p)]),{c:cols[i],w:2.2}));
    pA.legend(show.map((k,i)=>({c:cols[i],l:k}))).vline(S.p,{c:'ink2'}).draw();
    let rows=keys.map(k=>`<tr><td>${k}</td><td>${R[k].T.toFixed(1)}</td><td>${R[k].p.toFixed(1)}</td><td><b>${zf(R[k],S.p).toFixed(4)}</b></td></tr>`).join('');
    const zs=keys.map(k=>zf(R[k],S.p)),spread=(Math.max(...zs)-Math.min(...zs))/Math.min(...zs)*100;
    out.innerHTML=`γ<sub>g</sub> = <b>${gam.toFixed(3)}</b> · z spread across routes at ${S.p.toFixed(0)} psia: <b>${spread.toFixed(1)}%</b><table class="t" style="margin-top:8px"><thead><tr><th>Route</th><th>T<sub>pc</sub> (°R)</th><th>p<sub>pc</sub> (psia)</th><th>z</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  addSlider(ctl,S,'CO2',{label:'CO₂ mole fraction',min:0,max:0.35,step:0.005,fmt:v=>(v*100).toFixed(1)+'%'},upd);
  addSlider(ctl,S,'H2S',{label:'H₂S mole fraction',min:0,max:0.30,step:0.005,fmt:v=>(v*100).toFixed(1)+'%'},upd);
  addSlider(ctl,S,'N2',{label:'N₂ mole fraction',min:0,max:0.35,step:0.005,fmt:v=>(v*100).toFixed(1)+'%'},upd);
  addSlider(ctl,S,'p',{label:'Pressure',min:200,max:10000,step:50,fmt:v=>v.toFixed(0)+' psia'},upd);
  addSlider(ctl,S,'T',{label:'Temperature',min:100,max:350,step:1,fmt:v=>v.toFixed(0)+' °F'},upd);
  ctl.append(out,h('p',{class:'note'},'The hydrocarbon part is a ten-component table (methane to octane), rescaled to fit the acid-gas and nitrogen fractions you choose. Try this: raise CO₂ to 25% and H₂S to 10% and compare Kay with and without the correction.'));
  upd();
}
function lab13(root){
  const{ctl,plots}=shell(root,'Lab 13','Gas-and-liquids revenue');plots.classList.add('two');
  const S={loss:1.25,pg:3.19,mult:1,ic4:0.59};const out=h('div',{class:'out'}),bars=h('div');
  const price=[0,0,32.55,40.51,40.51,41.55,41.55,41.55,44,44];
  const pA=new Plot(plots,{title:'Revenue per Mscf produced versus gas price',xmin:1,xmax:10,ymin:0,ymax:14,xl:'gas price ($/MMBtu)',yl:'$ per Mscf produced'});
  plots.append(h('div',{class:'plot'},h('div',{class:'pt'},'NGL revenue by component ($/Mscf produced)'),bars));
  function calc(){
    const lhc=GL.lhc.slice();lhc[3]=S.ic4;const loss=S.loss/100,g=glSolve({loss,lhc,pg:S.pg});
    const rev=[];let ngl=0;for(let i=2;i<=9;i++){const bbl=lhc[i]*(i<=7?(1-loss):1)*1000/42,r=bbl*price[i]*S.mult/1000;rev.push([GL.names[i],r,bbl]);ngl+=r}
    return{g,rev,ngl,lhc}}
  function upd(){
    const c=calc(),g=c.g;
    pA.reset().line(linspace3(1,10,19).map(p=>{const gg=glSolve({loss:S.loss/100,lhc:c.lhc,pg:p});return[p,gg.gasRev]}),{c:'oil',w:2.4}).hline(c.ngl,{c:'wat',w:2.4,label:'NGL revenue'}).line(linspace3(1,10,19).map(p=>{const gg=glSolve({loss:S.loss/100,lhc:c.lhc,pg:p});return[p,gg.gasRev+c.ngl]}),{c:'accent',w:2.4}).vline(S.pg,{c:'ink2'}).legend([{c:'oil',l:'sales gas'},{c:'wat',l:'NGL + C7+'},{c:'accent',l:'total'}]).draw();
    const mx=Math.max(...c.rev.map(r=>r[1]));
    bars.innerHTML=svgEl(320,8*22+8,c.rev.map((r,i)=>`<text x="2" y="${18+i*22}" style="font-size:11px">${r[0]}</text><rect x="86" y="${6+i*22}" width="${(r[1]/mx*180).toFixed(1)}" height="14" style="fill:var(--accent);opacity:.8"/><text x="${90+r[1]/mx*180}" y="${18+i*22}" style="font-size:11px">$${r[1].toFixed(2)}</text>`).join(''));
    out.innerHTML=`(1) γ<sub>g</sub> = <b>${g.gam.toFixed(3)}</b> · (2) C₇₊ = <b>${g.c7.toFixed(1)}</b> bbl/MMscf · (3) plant NGL = <b>${(c.lhc.slice(2,8).reduce((a,b)=>a+b,0)*(1-S.loss/100)*1000/42).toFixed(1)}</b> bbl/MMscf<br>(4) sales gas = <b>${(g.sales*100).toFixed(1)}%</b> of produced (shrinkage <b>${((1-g.sales)*100).toFixed(1)}%</b>) · (5) <b>${g.btu.toFixed(0)}</b> Btu/scf · (6) gas price <b>$${g.gasPrice.toFixed(2)}</b>/Mscf<br>(7) NGL revenue <b>$${c.ngl.toFixed(2)}</b> · gas revenue <b>$${g.gasRev.toFixed(2)}</b> · (8) total <b>$${(c.ngl+g.gasRev).toFixed(2)}</b> per Mscf produced`;
  }
  addSlider(ctl,S,'loss',{label:'Gathering loss',min:0,max:5,step:0.05,fmt:v=>v.toFixed(2)+'%'},upd);
  addSlider(ctl,S,'pg',{label:'Gas price',min:1,max:10,step:0.01,fmt:v=>v.toFixed(2)+' $/MMBtu'},upd);
  addSlider(ctl,S,'mult',{label:'NGL price multiplier',min:0.2,max:2,step:0.05,fmt:v=>v.toFixed(2)+'×'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: find the gas price at which the sales gas earns as much as the liquids, and see why drillers chase liquids-rich acreage.'));
  upd();
}
function lab14(root){
  const{ctl,plots}=shell(root,'Lab 16','Oil correlations: Standing, Vasquez–Beggs and Glasø');plots.classList.add('two');
  const S={api:32.04,gam:0.8946,T:236.6,Rsi:355,pmax:3000};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Solution GOR versus pressure',xmin:0,xmax:3000,ymin:0,ymax:400,xl:'pressure (psia)',yl:'R_s (scf/STB)'});
  const pB=new Plot(plots,{title:'Oil formation volume factor versus pressure',xmin:0,xmax:3000,ymin:1,ymax:1.4,xl:'pressure (psia)',yl:'B_o (RB/STB)'});
  const C={Standing:{c:'accent',Rs:RsStanding,pb:pbStanding,Bo:BoStanding},'Vasquez–Beggs':{c:'oil',Rs:RsVB,pb:pbVB,Bo:BoVB},'Glasø':{c:'wat',Rs:RsGlaso,pb:pbGlaso,Bo:BoGlaso}};
  const K=()=>-1433+5*S.Rsi+17.2*S.T-1180*S.gam+12.61*S.api;
  function curves(k){const c=C[k],pb=c.pb(S.Rsi,S.api,S.T,S.gam),Bob=c.Bo(S.Rsi,S.gam,S.api,S.T),ex=K()/1e5;
    const ps=linspace3(20,S.pmax,45),Rs=ps.map(p=>[p,p<pb?Math.min(S.Rsi,c.Rs(p,S.api,S.T,S.gam)):S.Rsi]),Bo=ps.map(p=>[p,p<pb?c.Bo(Math.min(S.Rsi,c.Rs(p,S.api,S.T,S.gam)),S.gam,S.api,S.T):Bob*Math.pow(p/pb,-ex)]);
    return{pb,Bob,Rs,Bo}}
  function upd(){
    const R={};Object.keys(C).forEach(k=>R[k]=curves(k));
    pA.set({xmax:S.pmax,ymax:Math.ceil(S.Rsi*1.15/50)*50}).reset();pB.set({xmax:S.pmax}).reset();
    const ys=[];Object.keys(C).forEach(k=>{pA.line(R[k].Rs,{c:C[k].c,w:2.4}).vline(R[k].pb,{c:C[k].c,op:.45,dash:'3 4'});pB.line(R[k].Bo,{c:C[k].c,w:2.4});R[k].Bo.forEach(r=>ys.push(r[1]))});
    const lo=Math.min(...ys),hi=Math.max(...ys);pB.set({ymin:Math.floor(lo*50)/50,ymax:Math.ceil(hi*50)/50});
    pA.legend(Object.keys(C).map(k=>({c:C[k].c,l:k}))).draw();pB.draw();
    out.innerHTML=`<table class="t"><thead><tr><th>Correlation</th><th>p<sub>b</sub> (psia)</th><th>B<sub>ob</sub> (RB/STB)</th></tr></thead><tbody>${Object.keys(C).map(k=>`<tr><td>${k}</td><td><b>${R[k].pb.toFixed(0)}</b></td><td><b>${R[k].Bob.toFixed(4)}</b></td></tr>`).join('')}</tbody></table>spread in p<sub>b</sub>: <b>${(100*(Math.max(...Object.keys(C).map(k=>R[k].pb))/Math.min(...Object.keys(C).map(k=>R[k].pb))-1)).toFixed(0)}%</b> · above p<sub>b</sub> the oil compresses with the Vasquez–Beggs c<sub>o</sub> = ${(K()/1e5/Math.max(1,R['Vasquez–Beggs'].pb)).toExponential(2)} psi⁻¹ at p<sub>b</sub>`;
  }
  const sl={};
  sl.api=addSlider(ctl,S,'api',{label:'Stock-tank oil gravity',min:15,max:55,step:0.01,fmt:v=>v.toFixed(2)+' °API'},upd);
  sl.gam=addSlider(ctl,S,'gam',{label:'Gas gravity γ_g',min:0.55,max:1.2,step:0.0001,fmt:v=>v.toFixed(3)},upd);
  sl.T=addSlider(ctl,S,'T',{label:'Temperature',min:100,max:300,step:0.1,fmt:v=>v.toFixed(1)+' °F'},upd);
  sl.Rsi=addSlider(ctl,S,'Rsi',{label:'Initial solution GOR R_si',min:50,max:1500,step:5,fmt:v=>v.toFixed(0)+' scf/STB'},upd);
  sl.pmax=addSlider(ctl,S,'pmax',{label:'Pressure axis maximum',min:1500,max:8000,step:100,fmt:v=>v.toFixed(0)+' psia'},upd);
  addPresets(ctl,[{name:'Medium crude (32 °API)',o:{api:32.04,gam:0.8946,T:236.6,Rsi:355}},{name:'Heavier gas (γ_g = 0.989)',o:{api:32,gam:0.989,T:237,Rsi:355}},{name:'Light oil',o:{api:42,gam:0.75,T:220,Rsi:900}}],p=>{for(const k in p.o){sl[k].set(p.o[k])}upd()});
  ctl.append(out,h('p',{class:'note'},'Medium crude: 32 °API, 237 °F, R_si = 355 scf/STB and γ_g near 0.895. A heavier gas (γ_g = 0.989) lowers Standing\'s bubble point because the same R_si is spread over a heavier gas. Compare presets 1 and 2. The Vasquez–Beggs and Glasø coefficients are the standard published ones.'));
  upd();
}
function lab15(root){
  const{ctl,plots}=shell(root,'Lab 17','Oil viscosity, density and total compressibility');plots.classList.add('two');
  const S={api:32,gam:0.8946,T:237,Rsi:355,m:0.25,Sw:0.25,Sg:0.10,cr:5e-6,Csal:100,pmax:4000};const out=h('div',{class:'out'});
  const mk=(t,yl,o)=>new Plot(plots,Object.assign({title:t,xmin:0,xmax:4000,xl:'pressure (psia)',yl},o));
  const pm=mk('Oil viscosity','μ_o (cP)',{ymin:0,ymax:3}),pr=mk('In-situ oil density','ρ_o (lbm/ft³)',{ymin:35,ymax:55}),pt=mk('Total compressibility','c_t (10⁻⁶ psi⁻¹)',{ylog:1,ymin:5,ymax:5000}),pw=mk('Water compressibility','c_w (10⁻⁶ psi⁻¹)',{ymin:1,ymax:6});
  function model(){
    const pb=pbVB(S.Rsi,S.api,S.T,S.gam),Bob=BoVB(S.Rsi,S.gam,S.api,S.T),ex=(-1433+5*S.Rsi+17.2*S.T-1180*S.gam+12.61*S.api)/1e5,SG=apiSG(S.api);
    const Rs=p=>p<pb?Math.min(S.Rsi,RsVB(p,S.api,S.T,S.gam)):S.Rsi;
    const Bo=p=>p<pb?BoVB(Rs(p),S.gam,S.api,S.T):Bob*Math.pow(p/pb,-ex);
    const mud=muDeadBR(S.T,S.api),mub=muSatBR(mud,S.Rsi);
    const mu=p=>p<pb?muSatBR(mud,Rs(p)):muSatBR(mud,S.Rsi)*Math.pow(p/pb,S.m);
    const rho=p=>rhoOilRes(SG,Rs(p),S.gam,Bo(p));
    return{pb,Bob,Rs,Bo,mu,rho,mud,mub,ex,SG};
  }
  function upd(){
    const M=model(),ps=linspace3(30,S.pmax,50);
    [pm,pr,pt,pw].forEach(p=>p.set({xmax:S.pmax}));
    const So=1-S.Sw;
    pm.set({ymax:Math.max(1,Math.ceil(Math.max(...ps.map(M.mu))*1.2))}).reset().line(ps.map(p=>[p,M.mu(p)]),{c:'accent',w:2.4}).vline(M.pb,{c:'warn',label:'p_b'}).hline(M.mud,{c:'ink2',dash:'4 3',label:'dead oil'}).draw();
    const rs=ps.map(M.rho);pr.set({ymin:Math.floor(Math.min(...rs)-1),ymax:Math.ceil(Math.max(...rs)+1)}).reset().line(ps.map(p=>[p,M.rho(p)]),{c:'accent',w:2.4}).vline(M.pb,{c:'warn'}).draw();
    const TR=S.T+459.67,ctOil=p=>{const co=p>=M.pb?M.ex/p:(()=>{const h=Math.max(1,p*0.01);return-(M.Bo(p+h)-M.Bo(p-h))/(2*h)/M.Bo(p)})(),cw=cwOsif(p,S.Csal,S.T);return{co,cw}};
    const naive=p=>{const c=ctOil(p);return S.cr+So*c.co+S.Sw*c.cw},full=p=>{if(p>=M.pb)return naive(p);const h=Math.max(1,p*0.01),dRs=(M.Rs(p+h)-M.Rs(p-h))/(2*h),g=gasProps(p,S.T,S.gam),Bg=BgRB2(g.z,TR,p),c=ctOil(p),So2=1-S.Sw-S.Sg;return S.cr+S.Sw*c.cw+So2*(c.co+Bg/M.Bo(p)*dRs)+S.Sg*cgOf(p,S.T,S.gam)};
    pt.reset().line(ps.map(p=>[p,Math.max(1,naive(p)*1e6)]),{c:'ink2',w:2,dash:'5 4'}).line(ps.map(p=>[p,Math.max(1,full(p)*1e6)]),{c:'accent',w:2.4}).vline(M.pb,{c:'warn'}).legend([{c:'ink2',l:'liquid terms only',dash:'5 4'},{c:'accent',l:'with gas evolution'}]).draw();
    pw.reset().line(ps.map(p=>[p,cwOsif(p,S.Csal,S.T)*1e6]),{c:'wat',w:2.4}).line(ps.map(p=>[p,cwOsif(p,0,S.T)*1e6]),{c:'ink2',dash:'4 3'}).legend([{c:'wat',l:'brine'},{c:'ink2',l:'fresh',dash:'4 3'}]).draw();
    out.innerHTML=`p<sub>b</sub> = <b>${M.pb.toFixed(0)}</b> psia · B<sub>ob</sub> = <b>${M.Bob.toFixed(3)}</b> · μ<sub>od</sub> = <b>${M.mud.toFixed(2)}</b> cP · μ<sub>ob</sub> = <b>${M.mub.toFixed(2)}</b> cP (minimum)<br>c<sub>o</sub> at p<sub>b</sub> = <b>${(M.ex/M.pb*1e6).toFixed(1)}</b> ×10⁻⁶ psi⁻¹ · c<sub>w</sub> = <b>${(cwOsif(M.pb,S.Csal,S.T)*1e6).toFixed(2)}</b> ×10⁻⁶ · c<sub>t</sub> just above p<sub>b</sub> = <b>${(naive(M.pb*1.01)*1e6).toFixed(1)}</b> ×10⁻⁶ psi⁻¹<br><span class="note">Oil properties use Vasquez–Beggs and Beggs–Robinson; c<sub>w</sub> is the Osif relation; the gas-evolution term is the standard (B<sub>g</sub>/B<sub>o</sub>)dR<sub>s</sub>/dp, with constant S<sub>g</sub>.</span>`;
  }
  addSlider(ctl,S,'api',{label:'API gravity',min:15,max:50,step:0.5,fmt:v=>v.toFixed(1)+' °API'},upd);
  addSlider(ctl,S,'gam',{label:'Gas gravity',min:0.6,max:1.1,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'T',{label:'Temperature',min:100,max:300,step:1,fmt:v=>v.toFixed(0)+' °F'},upd);
  addSlider(ctl,S,'Rsi',{label:'Initial R_s',min:50,max:1000,step:5,fmt:v=>v.toFixed(0)+' scf/STB'},upd);
  addSlider(ctl,S,'m',{label:'Undersaturated viscosity exponent m',min:0.1,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Sw',{label:'Water saturation',min:0.05,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Sg',{label:'Free-gas saturation (below p_b)',min:0,max:0.3,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Csal',{label:'Brine salinity',min:0,max:250,step:5,fmt:v=>v.toFixed(0)+' g/L'},upd);
  addSlider(ctl,S,'pmax',{label:'Pressure axis maximum',min:2000,max:8000,step:250,fmt:v=>v.toFixed(0)+' psia'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: raise the free-gas saturation to 0.15 and watch c_t jump below the bubble point. Then check why the density rises toward p_b from low pressure and viscosity bottoms out at p_b. Osif is quoted for 200 to 270 °F and 1,000 to 20,000 psi; outside that, treat the values as trends.'));
  upd();
}
function lab16(root){
  const{ctl,plots}=shell(root,'Lab 18','CCE Y-function and DLE conversion');plots.classList.add('two');
  const S={pb:2550,co:1.4e-5,a:0.9,b:1.2e-4,noise:1.0,Rsb:520,Bob:1.24};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'CCE: relative volume',xmin:500,xmax:4000,ymin:0.98,ymax:1.4,xl:'pressure (psia)',yl:'V_rt'});
  const pB=new Plot(plots,{title:'CCE: Y-function',xmin:500,xmax:4000,ymin:0,ymax:5,xl:'pressure (psia)',yl:'Y'});
  const pC=new Plot(plots,{title:'DLE to stock-tank basis: R_s',xmin:0,xmax:3000,ymin:0,ymax:650,xl:'pressure (psia)',yl:'R_s (scf/STB)'});
  const pD=new Plot(plots,{title:'DLE to stock-tank basis: B_o',xmin:0,xmax:3000,ymin:1,ymax:1.4,xl:'pressure (psia)',yl:'B_o (RB/STB)'});
  const nz=i=>Math.sin(i*12.9898+4.1)*0.5+Math.sin(i*78.233)*0.5;
  const Vtrue=p=>p>=S.pb?Math.exp(S.co*(S.pb-p)):1+(S.pb-p)/(p*(S.a+S.b*p));
  function upd(){
    const pa=[3800,3500,3200,2900,2700].filter(p=>p>S.pb),pbl=[2400,2200,1900,1600,1300,1000,700,500].filter(p=>p<S.pb),all=pa.concat(pbl),d=all.map((p,i)=>[p,Vtrue(p)*(1+S.noise/100*0.6*nz(i+1)*(p<S.pb?1:0.2))]);
    const below=d.filter(r=>r[0]<S.pb),Y=below.map(r=>[r[0],Yfun(S.pb,r[0],r[1])]),f=linfit(Y.map(r=>r[0]),Y.map(r=>r[1]));
    const Vs=p=>1+(S.pb-p)/(p*(f.c+f.m*p));
    pA.reset().line(linspace3(500,4000,80).map(p=>[p,Vtrue(p)]),{c:'ink2',w:1.6,dash:'4 3'}).dots(d,{c:'accent',r:4}).line(linspace3(500,S.pb-1,50).map(p=>[p,Vs(p)]),{c:'oil',w:2.2}).vline(S.pb,{c:'warn',label:'p_b',bottom:true}).legend([{c:'ink2',l:'true (no noise)',dash:'4 3'},{c:'accent',l:'noisy data'},{c:'oil',l:'Y-smoothed'}]).draw();
    const ym=Math.max(...Y.map(r=>r[1]),1);
    pB.set({ymax:ym*1.2}).reset().dots(Y,{c:'accent',r:4}).line([[500,f.c+f.m*500],[S.pb,f.c+f.m*S.pb]],{c:'oil',w:2.2}).draw();
    const rows=OILPVT.map(r=>({p:r[0],Rsd:r[1],Bod:r[2]})),bub=rows[3];
    const conv=rows.map(r=>({p:r.p,Rs:S.Rsb-(bub.Rsd-r.Rsd)*(S.Bob/bub.Bod),Bo:r.Bod*S.Bob/bub.Bod}));
    pC.reset().line(rows.map(r=>[r.p,r.Rsd]),{c:'ink2',w:2,dash:'4 3'}).line(conv.map(r=>[r.p,r.Rs]),{c:'accent',w:2.4}).dots(conv.map(r=>[r.p,r.Rs]),{r:3}).legend([{c:'ink2',l:'differential R_sd',dash:'4 3'},{c:'accent',l:'stock-tank R_s'}]).draw();
    pD.reset().line(rows.map(r=>[r.p,r.Bod]),{c:'ink2',w:2,dash:'4 3'}).line(conv.map(r=>[r.p,r.Bo]),{c:'accent',w:2.4}).dots(conv.map(r=>[r.p,r.Bo]),{r:3}).draw();
    const rms=a=>Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length),eN=below.map(r=>(r[1]-Vtrue(r[0]))/Vtrue(r[0])),eS=below.map(r=>(Vs(r[0])-Vtrue(r[0]))/Vtrue(r[0]));
    out.innerHTML=`Y-fit: intercept ${f.c.toFixed(3)}, slope ${f.m.toExponential(2)}, R² = <b>${f.r2.toFixed(4)}</b> · RMS error in V<sub>rt</sub> below p<sub>b</sub>: noisy data <b>${(100*rms(eN)).toFixed(2)}%</b>, Y-smoothed <b>${(100*rms(eS)).toFixed(2)}%</b><br>DLE (tabulated data): R<sub>sd,b</sub> = ${bub.Rsd}, B<sub>odb</sub> = ${bub.Bod} → at 1,354 psia R<sub>s</sub> = <b>${conv.find(r=>r.p===1354).Rs.toFixed(0)}</b>, B<sub>o</sub> = <b>${conv.find(r=>r.p===1354).Bo.toFixed(3)}</b> (ratio B<sub>ob</sub>/B<sub>odb</sub> = ${(S.Bob/bub.Bod).toFixed(3)})`;
  }
  addSlider(ctl,S,'pb',{label:'True bubble point',min:1500,max:3200,step:50,fmt:v=>v.toFixed(0)+' psia'},upd);
  addSlider(ctl,S,'co',{label:'Undersaturated c_o',min:5e-6,max:3e-5,step:1e-6,fmt:v=>(v*1e6).toFixed(0)+'×10⁻⁶ psi⁻¹'},upd);
  addSlider(ctl,S,'noise',{label:'Volume reading noise',min:0,max:3,step:0.1,fmt:v=>v.toFixed(1)+'%'},upd);
  addSlider(ctl,S,'Rsb',{label:'Separator-test R_sb',min:300,max:620,step:5,fmt:v=>v.toFixed(0)+' scf/STB'},upd);
  addSlider(ctl,S,'Bob',{label:'Separator-test B_ob',min:1.1,max:1.35,step:0.005,fmt:v=>v.toFixed(3)},upd);
  ctl.append(out,h('p',{class:'note'},'The CCE data are synthetic: they follow a linear Y-function with noise, so you can see smoothing work. The DLE panels use a tabulated data set; R_sb and B_ob stand in for separator-test values, and the bubble point row is taken at 2,554 psia. Try this: set the noise to 3% and compare the two errors.'));
  upd();
}
function lab17(root){
  const{ctl,plots}=shell(root,'Lab 19','Slimtube MMP and the swell test');plots.classList.add('two');
  const S={mmp:3000,plat:92,slope:3.2,noise:1.0,p0:1800,a:2200,b:900};let gas='CO2';const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Slimtube: recovery at 1.2 PVI',xmin:1500,xmax:4500,ymin:30,ymax:100,xl:'test pressure (psia)',yl:'oil recovery (%)'});
  const pB=new Plot(plots,{title:'Swell test: saturation pressure',xmin:0,xmax:1.5,ymin:1000,ymax:6000,xl:'relative moles injected (RMI)',yl:'saturation pressure (psia)'});
  const GAS={CO2:{a:2200,b:900},N2:{a:3800,b:1600},CH4:{a:2800,b:700}};
  const nz=i=>Math.sin(i*12.9898+1.3)*0.5+Math.sin(i*78.233+2)*0.5;
  function upd(){
    const ps=[0.70,0.82,0.94,1.02,1.12,1.25].map(f=>S.mmp*f),R=p=>p>=S.mmp?S.plat:S.plat-S.slope*(S.mmp-p)/100,d=ps.map((p,i)=>[p,Math.min(99,R(p)+S.noise*nz(i+1))]);
    let best=null;for(let c=Math.min(...ps);c<=Math.max(...ps);c+=10){const f=linfit(d.map(r=>Math.min(r[0],c)),d.map(r=>r[1])),sse=d.reduce((s,r)=>s+(r[1]-(f.c+f.m*Math.min(r[0],c)))**2,0);if(!best||sse<best.sse)best={sse,c,f}}
    pA.reset().line(linspace3(1500,4500,60).map(p=>[p,R(p)]),{c:'ink2',w:1.6,dash:'4 3'}).dots(d,{c:'accent',r:5}).line(linspace3(1500,4500,60).map(p=>{const x=Math.min(p,best.c);return[p,best.f.c+best.f.m*x]}),{c:'oil',w:2.2}).vline(S.mmp,{c:'ink2',label:'true MMP',dash:'3 3'}).vline(best.c,{c:'warn',label:'fitted MMP',bottom:true,anchor:'end',dy:28}).draw();
    const g=GAS[gas],ps2=linspace3(0,1.5,31).map(r=>[r,S.p0+g.a*r+g.b*r*r*0.3*(gas==='CH4'?1:1)]);
    pB.set({ymin:Math.floor(S.p0/500)*500-500,ymax:Math.ceil(ps2[ps2.length-1][1]/500)*500+500}).reset().line(ps2,{c:'accent',w:2.4}).dots([[0,S.p0]],{c:'wat',r:5}).draw();
    out.innerHTML=`slimtube: true MMP <b>${S.mmp.toFixed(0)}</b> psia · bilinear fit <b>${best.c.toFixed(0)}</b> psia (error ${(best.c-S.mmp).toFixed(0)}) from six tests<br>swell: bubble point rises from ${S.p0.toFixed(0)} to <b>${ps2[ps2.length-1][1].toFixed(0)}</b> psia at RMI 1.5 (${gas}); F<sub>inj</sub> at RMI 1 = ${(1/2).toFixed(2)}<br><span class="note">Both curves are illustrative models, not data.</span>`;
  }
  addSlider(ctl,S,'mmp',{label:'True MMP',min:2000,max:3800,step:50,fmt:v=>v.toFixed(0)+' psia'},upd);
  addSlider(ctl,S,'plat',{label:'Plateau recovery',min:85,max:98,step:0.5,fmt:v=>v.toFixed(1)+'%'},upd);
  addSlider(ctl,S,'slope',{label:'Immiscible slope (% per 100 psi)',min:0.5,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'noise',{label:'Measurement noise',min:0,max:3,step:0.1,fmt:v=>v.toFixed(1)+'%'},upd);
  addSelect(ctl,'l17g','Injection gas (swell test)',[['CO2','CO₂'],['N2','N₂'],['CH4','CH₄']],'CO2',v=>{gas=v;upd()});
  addSlider(ctl,S,'p0',{label:'Original bubble point',min:1000,max:3500,step:50,fmt:v=>v.toFixed(0)+' psia'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: add 3% noise and a gentle slope, then see how far the fitted MMP can drift from the truth with only six pressures. Why is it standard practice to run four to six pressures bracketing the expected MMP?'));
  upd();
}
