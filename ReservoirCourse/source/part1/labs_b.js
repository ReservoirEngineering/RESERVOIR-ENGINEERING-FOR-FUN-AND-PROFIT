/* ============ LABS 6-10 ============ */
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Pore compressibility and compaction');plots.classList.add('two');
  const S={phi:0.20,dp:3000,Vp:100,mult:1};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Pore compressibility versus porosity',xmin:0.02,xmax:0.40,ymin:0,ymax:12,xl:'porosity φ',yl:'c_r (10⁻⁶ psi⁻¹)'});
  const pB=new Plot(plots,{title:'Pore-volume loss versus pressure drop',xmin:0,xmax:8000,ymin:0,ymax:10,xl:'pore-pressure drop Δp (psi)',yl:'ΔV_p / V_p (%)'});
  function upd(){
    const ph=linspace3(0.02,0.40,60),cH=crHall(S.phi)*S.mult,cS=crNewSand(S.phi)*S.mult,cL=crNewLime(S.phi)*S.mult;
    pA.reset().line(ph.map(p=>[p,crHall(p)*S.mult*1e6]),{c:'gas',w:2.4}).line(ph.map(p=>[p,crNewSand(p)*S.mult*1e6]),{c:'oil',w:2.4}).line(ph.map(p=>[p,crNewLime(p)*S.mult*1e6]),{c:'wat',w:2.4}).legend([{c:'gas',l:'Hall'},{c:'oil',l:'Newman sandstone'},{c:'wat',l:'Newman limestone'}]).vline(S.phi,{c:'ink2'}).dots([[S.phi,cH*1e6],[S.phi,cS*1e6],[S.phi,cL*1e6]],{r:4}).draw();
    pB.reset().line(linspace3(0,8000,30).map(d=>[d,100*(1-Math.exp(-cH*d))]),{c:'gas',w:2.4}).line(linspace3(0,8000,30).map(d=>[d,100*(1-Math.exp(-cS*d))]),{c:'oil',w:2.4}).vline(S.dp,{c:'ink2'}).draw();
    const lossH=100*(1-Math.exp(-cH*S.dp));
    out.innerHTML=`Hall: <b>${(cH*1e6).toFixed(2)}</b> · Newman sandstone: <b>${(cS*1e6).toFixed(2)}</b> · Newman limestone: <b>${(cL*1e6).toFixed(2)}</b> ×10⁻⁶ psi⁻¹<br>pore-volume loss over ${S.dp.toFixed(0)} psi (Hall): <b>${lossH.toFixed(3)}%</b> = <b>${(S.Vp*1e6*lossH/100/1000).toFixed(1)}</b> thousand bbl from a ${S.Vp.toFixed(0)} MMbbl pore volume`;
  }
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.02,max:0.40,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'dp',{label:'Pressure drop Δp',min:100,max:8000,step:100,fmt:v=>v.toFixed(0)+' psi'},upd);
  addSlider(ctl,S,'Vp',{label:'Pore volume',min:1,max:1000,log:1,fmt:v=>v.toFixed(0)+' MMbbl'},upd);
  addSlider(ctl,S,'mult',{label:'Unconsolidated multiplier (illustration)',min:1,max:20,log:1,fmt:v=>v.toFixed(1)+'×'},upd);
  ctl.append(out,h('p',{class:'note'},'The multiplier is not a correlation. It shows the scale of error if an unconsolidated sand is 10× more compressible than the consolidated datasets behind Hall and Newman. Rock compressibility is usually small next to gas, but not next to a compacting reservoir.'));
  upd();
}
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Pressure–depth chart, FWL and FOL');plots.classList.add('two');
  const S={z1:8106,p1:3892.5,z2:6804,p2:3388,z3:6051,p3:3250,gw:1.109,api:40,gam:0.78,zg:0.836,two:0,z2b:8440,p2b:3931.5};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Pressure versus depth',xmin:3000,xmax:4100,ymin:-8400,ymax:-5800,xl:'pressure (psia)',yl:'depth (ft)',yf:v=>fmtTick(-v)});
  const sl={};
  const set=o=>{Object.assign(S,o);for(const k in o)if(sl[k])sl[k].set(o[k]);};
  function upd(){
    const gw=gradW(S.gw),go=gradW(apiSG(S.api)),TR=70+0.014*S.z3+459.67,gg=gGas(S.gam,S.p3,S.zg,TR);
    const fwl=zFWL(S.p1,S.z1,gw,S.p2,S.z2,go),fol=zFOL(S.p2,S.z2,go,S.p3,S.z3,gg);
    const pw=z=>S.p1+gw*(z-S.z1),po=z=>S.p2+go*(z-S.z2),pg=z=>S.p3+gg*(z-S.z3);
    const zmax=Math.max(S.z1,fwl)+150,zmin=Math.min(S.z3,fol)-150;
    const pAll=[S.p1,S.p2,S.p3,pw(zmax),pg(zmin)];
    pA.set({xmin:Math.floor((Math.min(...pAll)-80)/50)*50,xmax:Math.ceil((Math.max(...pAll)+80)/50)*50,ymin:-zmax,ymax:-zmin}).reset();
    pA.line([[pw(zmin),-zmin],[pw(zmax),-zmax]],{c:'wat',w:2,dash:'6 4'}).line([[po(fol),-fol],[po(fwl),-fwl]],{c:'oil',w:2.6}).line([[pg(zmin),-zmin],[pg(fol),-fol]],{c:'warn',w:2.6})
      .hline(-fwl,{c:'ink2',dash:'4 3',label:'FWL'}).hline(-fol,{c:'ink2',dash:'4 3',label:'FOL',anchor:'end'}).dots([[S.p1,-S.z1]],{c:'wat',r:6}).dots([[S.p2,-S.z2]],{c:'oil',r:6}).dots([[S.p3,-S.z3]],{c:'warn',r:6});
    let extra='';
    if(S.two){const f2=zFWL(S.p1,S.z1,gw,S.p2b,S.z2b,go);pA.line([[S.p2b+go*(fol-S.z2b),-fol],[S.p2b+go*(f2-S.z2b),-f2]],{c:'oil',w:2,dash:'2 3'}).dots([[S.p2b,-S.z2b]],{c:'oil',r:6}).hline(-f2,{c:'warn',dash:'4 3',label:'FWL 2'});
      const d=Math.abs(f2-fwl);extra=`<br>second oil well: FWL<sub>2</sub> = <b>${f2.toFixed(0)}</b> ft, difference <b>${d.toFixed(0)}</b> ft${d>50?' <span class="w">Two different FWLs: likely two compartments.</span>':' (consistent with one contact)'}`}
    pA.draw();
    out.innerHTML=`g<sub>w</sub> = <b>${gw.toFixed(4)}</b> · g<sub>o</sub> = <b>${go.toFixed(4)}</b> · g<sub>g</sub> = <b>${gg.toFixed(4)}</b> psi/ft<br>FWL = <b>${fwl.toFixed(0)}</b> ft (${po(fwl).toFixed(0)} psia) · FOL = <b>${fol.toFixed(0)}</b> ft (${po(fol).toFixed(0)} psia) · oil column = <b>${(fwl-fol).toFixed(0)}</b> ft`+extra+((gw<=go)?'<br><span class="w">Water must be denser than oil.</span>':'');
  }
  const mk=(k,label,min,max,step,fmt)=>{sl[k]=addSlider(ctl,S,k,{label,min,max,step,fmt},upd)};
  addPresets(ctl,[{name:'Three wells, one reservoir',o:{z1:8106,p1:3892.5,z2:6804,p2:3388,z3:6051,p3:3250,gw:1.109,api:40,gam:0.78,zg:0.836,two:0}},{name:'Two compartments',o:{z1:9113,p1:4237.5,z2:8520,p2:3988.8,z3:7800,p3:3754,gw:1.074,api:35.5,gam:0.72,zg:0.85,two:1,z2b:8440,p2b:3931.5}}],p=>{set(p.o);upd()});
  mk('p1','Water point pressure',3000,4500,0.5,v=>v.toFixed(1)+' psia');mk('z1','Water point depth',5000,10000,1,v=>v.toFixed(0)+' ft');
  mk('p2','Oil point pressure',3000,4500,0.5,v=>v.toFixed(1)+' psia');mk('z2','Oil point depth',5000,10000,1,v=>v.toFixed(0)+' ft');
  mk('p3','Gas point pressure',3000,4500,0.5,v=>v.toFixed(1)+' psia');mk('z3','Gas point depth',5000,10000,1,v=>v.toFixed(0)+' ft');
  mk('gw','Water specific gravity',1.0,1.2,0.001,v=>v.toFixed(3));mk('api','Oil API',20,55,0.5,v=>v.toFixed(1));mk('gam','Gas gravity',0.55,1.0,0.01,v=>v.toFixed(2));mk('zg','Gas z-factor basis',0.7,1.0,0.001,v=>v.toFixed(3));
  addCheck(ctl,'l7two','Show second oil well',false,v=>{S.two=v?1:0;upd()});
  ctl.append(out,h('p',{class:'note'},'Try this: change the gas z-factor from 0.836 to 0.95 and watch the FOL move. Then load the two-well example and read the two FWLs. That example has no gas point, so the gas values shown are placeholders and do not affect the water–oil FWL.'));
  upd();
}
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Overburden, pore pressure and the drilling window');plots.classList.add('two');
  const S={rho:2.35,onset:6000,grad:0.80,alpha:0.85,nu:0.25,zmax:14000,pw:0.465};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Stress and pressure versus depth',xmin:0,xmax:14000,ymin:-14000,ymax:0,xl:'pressure or stress (psi)',yl:'depth (ft)',yf:v=>fmtTick(-v)});
  const pB=new Plot(plots,{title:'Effective stress and drilling window',xmin:0,xmax:10000,ymin:-14000,ymax:0,xl:'effective stress (psi)',yl:'depth (ft)',yf:v=>fmtTick(-v)});
  function prof(z){const sv=0.4335*S.rho*z,ph=S.pw*z,pp=z<=S.onset?ph:S.pw*S.onset+S.grad*(z-S.onset),pf=pp+S.nu/(1-S.nu)*(sv-pp);return{sv,ph,pp,pf}}
  function upd(){
    const zs=linspace3(100,S.zmax,50),P=zs.map(prof);
    pA.set({xmax:Math.ceil(Math.max(...P.map(p=>p.sv))/2000)*2000,ymin:-S.zmax}).reset().line(zs.map((z,i)=>[P[i].sv,-z]),{c:'ink2',w:2.4}).line(zs.map((z,i)=>[P[i].ph,-z]),{c:'wat',w:2,dash:'6 4'}).line(zs.map((z,i)=>[P[i].pp,-z]),{c:'warn',w:2.6}).line(zs.map((z,i)=>[P[i].pf,-z]),{c:'oil',w:2}).legend([{c:'ink2',l:'overburden σ_v'},{c:'wat',l:'hydrostatic'},{c:'warn',l:'pore pressure'},{c:'oil',l:'fracture (Eaton)'}]).draw();
    pB.set({ymin:-S.zmax}).reset().line(zs.map((z,i)=>[P[i].sv-S.alpha*P[i].pp,-z]),{c:'accent',w:2.6}).line(zs.map((z,i)=>[P[i].sv-S.alpha*P[i].ph,-z]),{c:'wat',w:2,dash:'6 4'}).legend([{c:'accent',l:'effective stress (actual)'},{c:'wat',l:'if normally pressured'}]).draw();
    const t=prof(S.zmax),win=(t.pf-t.pp)/(0.052*S.zmax),mw=t.pp/(0.052*S.zmax);
    out.innerHTML=`at ${S.zmax.toFixed(0)} ft: σ<sub>v</sub> = <b>${t.sv.toFixed(0)}</b> psi (${(t.sv/S.zmax).toFixed(2)} psi/ft) · p = <b>${t.pp.toFixed(0)}</b> psi (${(t.pp/S.zmax).toFixed(3)} psi/ft) = <b>${mw.toFixed(1)}</b> ppg<br>p/σ<sub>v</sub> = <b>${(t.pp/t.sv).toFixed(2)}</b> · overpressure vs hydrostatic = <b>${(t.pp-t.ph).toFixed(0)}</b> psi · effective stress = <b>${(t.sv-S.alpha*t.pp).toFixed(0)}</b> psi<br>mud-weight window to fracture: <b>${win.toFixed(2)}</b> ppg${win<0.7?' <span class="w">Narrow window: kick and loss risk.</span>':''}`;
  }
  addSlider(ctl,S,'zmax',{label:'Depth shown',min:6000,max:20000,step:500,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'rho',{label:'Average rock density',min:2.0,max:2.7,step:0.01,fmt:v=>v.toFixed(2)+' g/cm³'},upd);
  addSlider(ctl,S,'onset',{label:'Depth of top of overpressure',min:2000,max:14000,step:250,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'grad',{label:'Gradient below the top of overpressure',min:0.40,max:0.95,step:0.005,fmt:v=>v.toFixed(3)+' psi/ft'},upd);
  addSlider(ctl,S,'alpha',{label:'Biot coefficient α',min:0.4,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'nu',{label:'Poisson ratio ν (Eaton)',min:0.15,max:0.40,step:0.01,fmt:v=>v.toFixed(2)},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: set the gradient to 0.465 (normal) and then to 0.85. Watch the effective stress fall with depth and the drilling window collapse. The Eaton fracture estimate is a standard teaching model; the numbers are illustrative.'));
  upd();
}
function lab9(root){
  const{ctl,plots}=shell(root,'Lab 9','Phase envelope and isothermal depletion');
  const S={T:230,p:3000};let fl='black',showM=0,showQ=1;const out=h('div',{class:'out'});
  const FL={black:{n:'Black oil envelope',d:PH.black,tag:'black oil'},retro:{n:'Retrograde-gas envelope',d:PH.retro,tag:'retrograde gas',q:PH.ql},dry:{n:'Dry-gas envelope (0, 50, 100% liquid lines)',d:PH.dry,tag:'dry gas',v:[PH.v50,PH.v100]},gasB:{n:'Fourth mixture (z8)',d:PH.gasB,tag:'mixture'}};
  const pA=new Plot(plots,{title:'Pressure–temperature phase envelope',xmin:-300,xmax:600,ymin:0,ymax:3000,xl:'temperature (°F)',yl:'pressure (psia)'});
  function cross(d,T){const r=[];for(let i=0;i<d.length-1;i++){const[a,b]=[d[i],d[i+1]];if((a[0]-T)*(b[0]-T)<0||a[0]===T){const f=(T-a[0])/(b[0]-a[0]);if(isFinite(f)&&f>=0&&f<=1)r.push({p:a[1]+f*(b[1]-a[1]),i})}}return r.sort((x,y)=>y.p-x.p)}
  function upd(){
    const f=FL[fl],d=f.d,cb=d.reduce((m,r)=>r[1]>m[1]?r:m,d[0]),ct=d.reduce((m,r)=>r[0]>m[0]?r:m,d[0]);
    const xs=[...d.map(r=>r[0])],ys=d.map(r=>r[1]);if(showM)PH.meth.forEach(r=>xs.push(r[0]));
    pA.set({xmin:Math.floor((Math.min(...xs)-20)/50)*50,xmax:Math.ceil((Math.max(...xs)+30)/50)*50,ymin:0,ymax:Math.ceil(Math.max(...ys,S.p)*1.05/250)*250}).reset();
    if(f.q&&showQ)f.q.forEach(q=>pA.line(q,{c:'ink2',w:1,op:.6}));
    if(f.v&&showQ)f.v.forEach(q=>pA.line(q,{c:'ink2',w:1,op:.7,dash:'4 3'}));
    pA.line(d,{c:'accent',w:2.8});if(showM)pA.line(PH.meth,{c:'warn',w:2});
    const C=cross(d,S.T),pEnd=14.7;
    pA.dots([[cb[0],cb[1]]],{c:'oil',r:5}).text(cb[0]+8,cb[1]+(cb[1]*0.02),'cricondenbar',{c:'oil'}).dots([[ct[0],ct[1]]],{c:'gas',r:5}).text(ct[0]-8,ct[1]+60,'cricondentherm',{c:'gas',anchor:'end'});
    pA.line([[S.T,S.p],[S.T,pEnd]],{c:'wat',w:2.4}).dots([[S.T,S.p]],{c:'wat',r:6}).dots(C.map(c=>[S.T,c.p]),{c:'warn',r:5});
    pA.draw();
    let txt;
    if(S.T<Math.min(...d.map(r=>r[0]))) txt='This temperature is left of the plotted envelope. Raise it.';
    else if(!C.length) txt=`The ${S.T.toFixed(0)} °F path never crosses the envelope: <b>single-phase fluid through depletion</b>. At the surface the fluid cools below the cricondentherm (${ct[0].toFixed(0)} °F) and may produce liquid there (wet gas) or none (dry gas).`;
    else if(S.T<=cb[0]) txt=`The path crosses the envelope once, at <b>${C[0].p.toFixed(0)} psia</b>, on the bubble-point side (temperature below the cricondenbar temperature, ${cb[0].toFixed(0)} °F): <b>${S.p>C[0].p?'undersaturated oil with a bubble point':'initially two-phase: a gas cap or saturated oil'}</b>. Below ${C[0].p.toFixed(0)} psia free gas appears.`;
    else if(C.length>=2) txt=`The path crosses the envelope twice: <b>retrograde condensation</b>. Liquid first drops out at the upper dew point, <b>${C[0].p.toFixed(0)} psia</b>, and re-vaporizes below <b>${C[1].p.toFixed(0)} psia</b>. ${S.p>C[0].p?'The fluid starts as single-phase gas.':S.p>C[1].p?'<span class="w">It starts inside the two-phase region.</span>':'It starts below the lower dew point.'}`;
    else txt=`The path crosses the envelope once at <b>${C[0].p.toFixed(0)} psia</b> (dew point side).`;
    out.innerHTML=`cricondenbar ≈ <b>${cb[1].toFixed(0)}</b> psia at ${cb[0].toFixed(0)} °F · cricondentherm ≈ <b>${ct[0].toFixed(0)}</b> °F at ${ct[1].toFixed(0)} psia<br>${txt}`;
  }
  addSelect(ctl,'l9f','Fluid',Object.entries(FL).map(([k,v])=>[k,v.n]),'black',v=>{fl=v;upd()});
  addSlider(ctl,S,'T',{label:'Reservoir temperature',min:-100,max:600,step:1,fmt:v=>v.toFixed(0)+' °F'},upd);
  addSlider(ctl,S,'p',{label:'Initial pressure',min:50,max:4000,step:10,fmt:v=>v.toFixed(0)+' psia'},upd);
  addCheck(ctl,'l9m','Overlay methane vapor-pressure curve',false,v=>{showM=v?1:0;upd()});
  addCheck(ctl,'l9q','Show liquid-volume (quality) lines where the data set has them',true,v=>{showQ=v?1:0;upd()});
  ctl.append(out,h('p',{class:'note'},'Try this: pick the retrograde envelope and slide the temperature from 100 °F up past 330 °F. Count the crossings. The blue vertical line is the isothermal depletion path, the orange dots are where it crosses the envelope. A typical initial condition is 230 °F and 3,000 psia. The quality lines show the shape only; their liquid-volume percentages are not labeled.'));
  upd();
}
function lab10(root){
  const{ctl,plots}=shell(root,'Lab 10','Ideal gas versus van der Waals');plots.classList.add('two');
  const S={nb:0.00151,an2:0.04075};const out=h('div',{class:'out'});const nRT=VDW[0][1];
  const pA=new Plot(plots,{title:'Pressure versus volume at T = 624.7 °R',xlog:1,ylog:1,xmin:0.002,xmax:1,ymin:10,ymax:8000,xl:'volume V (data units)',yl:'pressure (psia)'});
  const pB=new Plot(plots,{title:'z = pV/(nRT) from van der Waals',xmin:0,xmax:6000,ymin:0.5,ymax:1.6,xl:'pressure (psia)',yl:'z'});
  function upd(){
    const Vs=logspace(0.0025,1,80),pm=VDW.map(r=>[r[0],r[2]]),pi=VDW.map(r=>[r[0],r[1]]);
    pA.reset().line(Vs.map(v=>[v,nRT/v]),{c:'ink2',w:1.6,dash:'5 4'}).dots(pm,{c:'oil',r:4}).line(Vs.map(v=>[v,pVDW(nRT,S.nb,S.an2,v)]),{c:'accent',w:2.4}).legend([{c:'ink2',l:'ideal gas'},{c:'oil',l:'tabulated data (vdW)'},{c:'accent',l:'your a, b'}]).draw();
    const zz=Vs.map(v=>{const p=pVDW(nRT,S.nb,S.an2,v);return[p,p*v/nRT]}).filter(r=>r[0]>0&&r[0]<6000);
    pB.reset().hline(1,{c:'ink2',dash:'4 3'}).line(zz,{c:'accent',w:2.4}).draw();
    let s=0,n=0;VDW.forEach(r=>{const p=pVDW(nRT,S.nb,S.an2,r[0]);if(isFinite(p)&&p>0){s+=((p-r[2])/r[2])**2;n++}});
    out.innerHTML=`RMS relative error against the data: <b>${(100*Math.sqrt(s/n)).toFixed(2)}%</b> · b-term (nb) = ${S.nb.toFixed(5)} · a-term (an²) = ${S.an2.toFixed(4)}${Math.sqrt(s/n)<0.005?' <span class="w">Excellent fit: this is the least-squares answer.</span>':''}`;
  }
  addSlider(ctl,S,'nb',{label:'Excluded volume nb',min:0,max:0.004,step:0.00001,fmt:v=>v.toFixed(5)},upd);
  addSlider(ctl,S,'an2',{label:'Attraction a n²',min:0,max:0.15,step:0.0005,fmt:v=>v.toFixed(4)},upd);
  addPresets(ctl,[{name:'Ideal (a = b = 0)',nb:0,an2:0},{name:'Best fit to data',nb:0.00151,an2:0.04075},{name:'Attraction only',nb:0,an2:0.08},{name:'Size only',nb:0.002,an2:0}],p=>{ctl.querySelectorAll('input[type=range]').forEach((el,i)=>{el.value=i?p.an2:p.nb;el.dispatchEvent(new Event('input',{bubbles:true}))})});
  ctl.append(out,h('p',{class:'note'},'Try this: set a n² to zero and see z rise above 1 at every pressure (size only). Set nb to zero and see z fall (attraction only). The real fit needs both. The data are a table of pressures from the ideal and van der Waals equations. Volumes are in the units of that table.'));
  upd();
}
