/* ============ LABS 1-5 ============ */
const linspace3=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','API gravity, density and barrels');plots.classList.add('two');
  const S={api:36.5};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'API gravity versus density',xmin:0.65,xmax:1.1,ymin:0,ymax:90,xl:'density at 60 °F (g/cm³)',yl:'°API'});
  const pB=new Plot(plots,{title:'Barrels per tonne versus API',xmin:5,xmax:70,ymin:5.5,ymax:8.6,xl:'°API',yl:'bbl per tonne'});
  const bpt=a=>1000/(apiSG(a)*158.987);
  function upd(){
    const g=apiSG(S.api),ppg=ppgOf(S.api);
    pA.reset().line(linspace3(0.65,1.1,60).map(r=>[r,141.5/r-131.5]),{c:'accent',w:2.4}).hline(10,{c:'ink2',label:'fresh water, 10 °API',anchor:'end'}).dots([[g,S.api]],{r:6}).draw();
    pB.reset().line(linspace3(5,70,60).map(a=>[a,bpt(a)]),{c:'accent',w:2.4}).hline(7.33,{c:'oil',label:'BP / IEA 7.33',dash:'4 3'}).hline(7.49,{c:'gas',label:'NPD 7.49',dash:'4 3',anchor:'end'}).dots([[S.api,bpt(S.api)]],{r:6}).draw();
    out.innerHTML=`γ<sub>o</sub> = <b>${g.toFixed(4)}</b> · ρ = <b>${(g*62.4).toFixed(2)}</b> lbm/ft³ = <b>${(g*1000).toFixed(0)}</b> kg/m³<br><b>${ppg.toFixed(2)}</b> ppg · <b>${(ppg*42).toFixed(1)}</b> ppb · barrel mass <b>${(g*158.987).toFixed(1)}</b> kg<br><b>${bpt(S.api).toFixed(2)}</b> bbl per tonne` + (S.api<10?'<br><span class="w">Below 10 °API: this oil is denser than fresh water and sinks.</span>':'');
  }
  addSlider(ctl,S,'api',{label:'API gravity',min:5,max:70,step:0.5,fmt:v=>v.toFixed(1)+' °API'},upd);
  addPresets(ctl,[{name:'Heavy 20 °API',a:20},{name:'36.5 °API (example)',a:36.5},{name:'WTI 40 °API',a:40},{name:'Condensate 60 °API',a:60}],p=>{S.api=p.a;ctl.querySelector('input[type=range]').value=p.a;ctl.querySelector('output').textContent=p.a.toFixed(1)+' °API';upd()});
  ctl.append(out,h('p',{class:'note'},'Try this: find the API at which a barrel weighs exactly 300 lbm (a rollable barrel), then see what BP and the NPD would say about that oil.'));
  upd();
}
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Packing, density-log and neutron-log porosity');plots.classList.add('two');
  const S={phi:0.20,rhoma:2.65,rhof:1.0,Sg:0.3};const out=h('div',{class:'out'});
  const HIg=0.3,rhog=0.2;
  const pA=new Plot(plots,{title:'Log porosity versus gas saturation',xmin:0,xmax:1,ymin:0,ymax:0.5,xl:'gas saturation in the flushed zone',yl:'porosity (fraction)'});
  const pB=h('div');plots.append(h('div',{class:'plot'},h('div',{class:'pt'},'Ideal packings'),pB));
  function logs(Sg){const rf=S.rhof*(1-Sg)+rhog*Sg,rb=(1-S.phi)*S.rhoma+S.phi*rf,phD=(S.rhoma-rb)/(S.rhoma-S.rhof),phN=S.phi*((1-Sg)+HIg*Sg);return{rb,phD,phN}}
  function upd(){
    const L=logs(S.Sg);
    pA.reset().line(linspace3(0,1,30).map(s=>[s,logs(s).phD]),{c:'gas',w:2.4}).line(linspace3(0,1,30).map(s=>[s,logs(s).phN]),{c:'wat',w:2.4}).hline(S.phi,{c:'ink2',label:'true porosity',dash:'4 3',anchor:'end'}).dots([[S.Sg,L.phD],[S.Sg,L.phN]],{r:5}).legend([{c:'gas',l:'density porosity'},{c:'wat',l:'neutron porosity'}]).draw();
    const bars=[['Cubic',phiCubic()],['3 in cylinder',phiCyl3()],['FCC / HCP',phiFCC()]];
    pB.innerHTML=svgEl(300,150,bars.map((b,i)=>{const w=b[1]*250;return `<text x="4" y="${26+i*40}" style="font-size:11px">${b[0]}</text><rect x="86" y="${12+i*40}" width="${w*0.8}" height="20" style="fill:var(--accent);opacity:.8"/><text x="${90+w*0.8}" y="${27+i*40}" style="font-size:11px">${b[1].toFixed(3)}</text>`}).join('')+`<text x="4" y="146" style="font-size:10px;fill:var(--ink2)">ideal packings of equal spheres, independent of radius</text>`);
    out.innerHTML=`bulk density <b>${L.rb.toFixed(3)}</b> g/cm³ · density porosity <b>${L.phD.toFixed(3)}</b> · neutron porosity <b>${L.phN.toFixed(3)}</b><br>crossover (density − neutron) = <b>${(L.phD-L.phN).toFixed(3)}</b>${S.Sg>0.05?' <span class="w">Gas indicator: density reads high, neutron reads low.</span>':''}`;
  }
  addSlider(ctl,S,'phi',{label:'True porosity φ',min:0.02,max:0.40,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'Sg',{label:'Gas saturation (flushed zone)',min:0,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSelect(ctl,'l2m','Matrix',[['2.65','Sandstone 2.65'],['2.71','Limestone 2.71'],['2.87','Dolomite 2.87']],'2.65',v=>{S.rhoma=+v;upd()});
  addSlider(ctl,S,'rhof',{label:'Liquid density ρ_f',min:0.7,max:1.2,step:0.01,fmt:v=>v.toFixed(2)+' g/cm³'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: set gas saturation to 0 and see that both logs read the true porosity. Then raise it. The model uses a gas density of 0.2 g/cm³ and a hydrogen index of 0.3 (teaching values).'));
  upd();
}
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Klinkenberg correction');plots.classList.add('two');
  const S={pm:100};let cur='A';const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Apparent gas permeability versus 1/p_m',xmin:0,xmax:0.055,ymin:0,ymax:500,xl:'1/p_m (1/psi)',yl:'k_g (nD)',xf:v=>v.toFixed(3)});
  const pB=new Plot(plots,{title:'Gas overestimate versus mean pressure',xlog:1,xmin:10,xmax:3000,ymin:1,ymax:20,ylog:1,xl:'mean pressure p_m (psi)',yl:'k_g / k_L'});
  const PSI=6894.757,MD=9.869233e-16;
  function upd(){
    const d=KLK[cur],xs=KLK.x.map(v=>v*PSI),ys=d.map(v=>v/MD*1e6),f=linfit(xs,ys),kL=f.c,b=f.m/f.c;
    const kg=kL*(1+b/S.pm);
    pA.set({ymax:Math.max(...ys)*1.25,xmax:Math.max(...xs)*1.2}).reset().dots(xs.map((x,i)=>[x,ys[i]]),{c:'accent',r:4}).line([[0,kL],[Math.max(...xs)*1.2,kL+f.m*Math.max(...xs)*1.2]],{c:'oil',w:2}).hline(kL,{c:'ink2',dash:'4 3',label:'k_L (infinite pressure)'}).dots([[1/S.pm,kg]],{c:'gas',r:6}).draw();
    pB.reset().line(logspace(10,3000,60).map(p=>[p,1+b/p]),{c:'accent',w:2.4}).hline(1,{c:'ink2',dash:'4 3'}).dots([[S.pm,1+b/S.pm]],{r:6}).draw();
    out.innerHTML=`k<sub>L</sub> = <b>${fmtPerm(kL*1e-6)}</b> (${(kL*1e-6*MD).toExponential(2)} m²) · b<sub>K</sub> = <b>${b.toFixed(0)}</b> psi · R² = ${f.r2.toFixed(4)}<br>at p<sub>m</sub> = ${S.pm.toFixed(0)} psi: k<sub>g</sub> = <b>${fmtPerm(kg*1e-6)}</b>, i.e. <b>${(kg/kL).toFixed(2)}×</b> the liquid value`;
  }
  addSelect(ctl,'l3s','Data series (three cores)',[['A','Series A (tightest)'],['B','Series B'],['C','Series C']],'A',v=>{cur=v;upd()});
  addSlider(ctl,S,'pm',{label:'Mean pressure p_m',min:10,max:3000,log:1,fmt:v=>v.toFixed(0)+' psi'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: drop the mean pressure to 20 psi on series A. How large is the error if you report the gas value as the liquid permeability? The data are six pressures per core.'));
  upd();
}
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Forchheimer inertia and apparent permeability');plots.classList.add('two');
  const S={k:100,beta:1e8,u:1e-3};let fl='gas';const out=h('div',{class:'out'});
  const F={gas:{rho:150,mu:2.2e-5,n:'Gas (150 kg/m³, 0.022 cP)'},oil:{rho:800,mu:2e-3,n:'Oil (800 kg/m³, 2 cP)'},wat:{rho:1000,mu:1e-3,n:'Water (1000 kg/m³, 1 cP)'}};
  const pA=new Plot(plots,{title:'k_app / k versus velocity',xlog:1,xmin:1e-6,xmax:1,ymin:0,ymax:1.05,xl:'Darcy velocity u (m/s)',yl:'k_app / k'});
  const pB=new Plot(plots,{title:'1/k_app versus ρ|u|/μ (the Forchheimer line)',xmin:0,xmax:1,ymin:0,ymax:1,xl:'ρ|u|/μ (s/m²)',yl:'1/k_app (1/m²)',xf:v=>v.toExponential(0),yf:v=>v.toExponential(0)});
  function upd(){
    const f=F[fl],k=S.k*MD_M2,r=v=>1/(1+k*S.beta*f.rho*v/f.mu),uc=f.mu/(k*S.beta*f.rho);
    pA.reset().line(logspace(1e-6,1,80).map(u=>[u,r(u)]),{c:'accent',w:2.4}).vline(uc,{c:'warn',label:'u* (inertia = viscous)',anchor:'end'}).hline(0.5,{c:'ink2',dash:'3 3'}).dots([[S.u,r(S.u)]],{r:6}).draw();
    const xm=f.rho*Math.max(S.u,uc*3)/f.mu*1.1,ym=(1/k)*(1+k*S.beta*xm);
    pB.set({xmax:xm,ymax:ym*1.05,ymin:0}).reset().line([[0,1/k],[xm,1/k+S.beta*xm]],{c:'accent',w:2.4}).dots([[f.rho*S.u/f.mu,1/k+S.beta*f.rho*S.u/f.mu]],{r:6}).hline(1/k,{c:'ink2',dash:'4 3',label:'intercept 1/k'}).draw();
    out.innerHTML=`k<sub>app</sub>/k = <b>${r(S.u).toFixed(3)}</b> at u = ${S.u.toExponential(2)} m/s (${(S.u*86400/0.3048).toExponential(2)} ft/d)<br>velocity at which inertia equals viscous drag: u* = <b>${uc.toExponential(2)}</b> m/s${S.u>uc?' <span class="w">You are past u*: Darcy underestimates the pressure drop.</span>':''}`;
  }
  addSelect(ctl,'l4f','Fluid',Object.entries(F).map(([k,v])=>[k,v.n]),'gas',v=>{fl=v;upd()});
  addSlider(ctl,S,'k',{label:'Permeability k',min:0.01,max:5000,log:1,fmt:v=>fmtPerm(v)},upd);
  addSlider(ctl,S,'beta',{label:'Non-Darcy coefficient β',min:1e6,max:1e11,log:1,fmt:v=>v.toExponential(1)+' 1/m'},upd);
  addSlider(ctl,S,'u',{label:'Darcy velocity u',min:1e-6,max:1,log:1,fmt:v=>v.toExponential(1)+' m/s'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: gas at 5 mD with β = 10¹⁰ 1/m, then raise the permeability to 1 D. Which one becomes non-Darcy at a lower velocity?'));
  upd();
}
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Anisotropy: drainage shape and effective well length');plots.classList.add('two');
  const S={kx:10,ky:0.1,L:5000,rw:0.35};const out=h('div',{class:'out'});
  const geo=h('div');plots.append(h('div',{class:'plot'},h('div',{class:'pt'},'Drainage area: real space and transformed space'),geo));
  const pB=new Plot(plots,{title:'Effective horizontal-well length versus k_x/k_y',xlog:1,xmin:0.01,xmax:100,ymin:0.1,ymax:10,ylog:1,xl:'k_x / k_y',yl:"L' / L"});
  function upd(){
    const kb=kbar2(S.kx,S.ky),a=Math.pow(S.ky/S.kx,0.25),ra=Math.sqrt(S.kx/S.ky),ell=Math.min(70,Math.max(14,60*Math.pow(S.kx/S.ky,0.25)));
    const rx=Math.min(120,50*Math.sqrt(Math.sqrt(S.kx/S.ky))),ry=Math.min(120,50/Math.sqrt(Math.sqrt(S.kx/S.ky)));
    geo.innerHTML=svgEl(420,190,`<g transform="translate(105 95)"><ellipse rx="${rx.toFixed(1)}" ry="${Math.max(8,ry).toFixed(1)}" style="fill:var(--accent);opacity:.18;stroke:var(--accent);stroke-width:1.5"/><circle r="3" style="fill:var(--ink)"/><text y="${Math.max(8,ry)+16}" text-anchor="middle" style="font-size:11px">real space (k_x/k_y = ${(S.kx/S.ky).toPrecision(3)})</text></g><g transform="translate(315 95)"><circle r="${Math.sqrt(rx*Math.max(8,ry)).toFixed(1)}" style="fill:var(--oil);opacity:.18;stroke:var(--oil);stroke-width:1.5"/><circle r="3" style="fill:var(--ink)"/><text y="${Math.sqrt(rx*Math.max(8,ry))+16}" text-anchor="middle" style="font-size:11px">transformed: circle, k = k̄</text></g><text x="210" y="100" text-anchor="middle" style="font-size:20px">→</text>`);
    pB.reset().line(logspace(0.01,100,60).map(r=>[r,Math.sqrt(Math.sqrt(r))]),{c:'accent',w:2.4}).line(logspace(0.01,100,60).map(r=>[r,1/Math.sqrt(Math.sqrt(r))]),{c:'oil',w:2.4}).legend([{c:'accent',l:'along y (normal to x-fractures)'},{c:'oil',l:'along x (parallel)'}]).hline(1,{c:'ink2',dash:'4 3'}).vline(S.kx/S.ky,{c:'warn'}).draw();
    out.innerHTML=`k̄ = √(k<sub>x</sub>k<sub>y</sub>) = <b>${kb.toPrecision(3)}</b> mD · x′ = x·${a.toFixed(3)} · y′ = y·${(1/a).toFixed(3)} (area preserved)<br>effective well radius r<sub>w</sub>′ = <b>${rwEff(S.rw,S.kx,S.ky).toFixed(3)}</b> ft (${(rwEff(S.rw,S.kx,S.ky)/S.rw).toFixed(2)}× r<sub>w</sub>)<br>well of ${S.L.toFixed(0)} ft along <b>x</b>: L′ = <b>${Lprime(S.L,kb,S.kx).toFixed(0)}</b> ft · along <b>y</b>: L′ = <b>${Lprime(S.L,kb,S.ky).toFixed(0)}</b> ft (ratio ${(Lprime(S.L,kb,S.ky)/Lprime(S.L,kb,S.kx)).toFixed(1)})`;
  }
  addSlider(ctl,S,'kx',{label:'k_x',min:0.001,max:1000,log:1,fmt:fmtPerm},upd);
  addSlider(ctl,S,'ky',{label:'k_y',min:0.001,max:1000,log:1,fmt:fmtPerm},upd);
  addSlider(ctl,S,'L',{label:'Horizontal well length L',min:500,max:15000,step:100,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'rw',{label:'Wellbore radius r_w',min:0.1,max:0.6,step:0.01,fmt:v=>v.toFixed(2)+' ft'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: reproduce the example above (k_x = 10, k_y = 0.1 mD, L = 5,000 ft) and read the two effective lengths, 1,581 and 15,811 ft.'));
  upd();
}
