/* ============ LABS 6-9 ============ */
const uFmt=u=>sci(u,2)+' m/s ('+sci(u*283465,2)+' ft/d)';
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Where Darcy stops: Reynolds, Forchheimer and Klinkenberg');plots.classList.add('two');
  const S={rho:800,mu:1,d:100,k:100,beta:1e7,u:1e-4,b:20,p:500,kk:1};
  const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Grain Reynolds number versus Darcy velocity',xlog:1,ylog:1,xmin:1e-8,xmax:1e-1,ymin:1e-8,ymax:1e3,xl:'Darcy velocity u (m/s)',yl:'Re'});
  const pB=new Plot(plots,{title:'Apparent permeability loss from inertia',xlog:1,xmin:1e-8,xmax:1e-1,ymin:0,ymax:1.05,xl:'Darcy velocity u (m/s)',yl:'k_app / k = 1/(1+ε)'});
  const pC=new Plot(plots,{title:'Klinkenberg slip: gas permeability versus pressure',xlog:1,xmin:10,xmax:1e4,ymin:1,ymax:3,xl:'mean pressure p (psi)',yl:'k_gas / k_∞'});
  function upd(){
    const k=S.k*MD_M2,mu=S.mu*1e-3,eps=u=>S.beta*S.rho*u*k/mu,Re=u=>Re_(S.rho,u,S.d*1e-6,mu);
    const us=logspace(1e-8,1e-1,90),uc=0.1*mu/(S.beta*S.rho*k);
    pA.reset().band(null,null,1e-8,1,{c:'wat',op:.08}).band(null,null,1,10,{c:'gas',op:.08}).band(null,null,10,1e3,{c:'warn',op:.08})
      .line(us.map(u=>[u,Re(u)]),{c:'accent',w:2.4}).dots([[S.u,Re(S.u)]],{r:6}).text(2e-8,3e-7,'creeping (Darcy)',{c:'wat'}).text(2e-8,3,'transition',{c:'gas'}).text(2e-8,30,'inertial',{c:'warn'}).draw();
    pB.reset().hline(0.9,{c:'ink2',label:'10% loss'}).vline(uc,{c:'warn',label:'u_c',dy:26}).line(us.map(u=>[u,1/(1+eps(u))]),{c:'accent',w:2.4}).dots([[S.u,1/(1+eps(S.u))]],{r:6}).draw();
    const ps=logspace(10,1e4,60),kg=(1+S.b/S.p);
    pC.reset().line(ps.map(p=>[p,1+S.b/p]),{c:'gas',w:2.4}).hline(1,{c:'ink2'}).dots([[S.p,kg]],{r:6}).vline(S.b,{c:'ink2',label:'p = b'}).draw();
    out.innerHTML=`at u = <b>${uFmt(S.u)}</b>: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>R</mi><msub><mi>e</mi><mi>d</mi></msub></mrow></math></span> = <b>${sci(Re(S.u),2)}</b>, inertial/viscous ratio <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>ε</mi></mrow></math></span> = <b>${sci(eps(S.u),2)}</b>${eps(S.u)>0.1?'  <span class="w">Darcy is off by more than 10%</span>':''}<br>10% departure at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>u</mi><mi>c</mi></msub></mrow></math></span> = <b>${uFmt(uc)}</b>`;
    out2.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>k</mi><mrow><mi>g</mi><mi>a</mi><mi>s</mi></mrow></msub><mi mathvariant="normal">/</mi><msub><mi>k</mi><mi mathvariant="normal">∞</mi></msub><mo>=</mo><mn>1</mn><mo>+</mo><mi>b</mi><mi mathvariant="normal">/</mi><mi>p</mi></mrow></math></span> = <b>${kg.toFixed(2)}</b> at ${S.p.toFixed(0)} psi (b = ${S.b.toFixed(0)} psi)`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Fluid and rock'));
  addPresets(ctl,[{name:'Oil, 100 mD',rho:800,mu:1,k:100,d:100,beta:1e7},{name:'Gas near well, 10 mD',rho:150,mu:0.02,k:10,d:60,beta:1e8},{name:'Shale, 100 nD',rho:700,mu:1,k:1e-4,d:2,beta:1e10}],p=>{['rho','mu','k','d','beta'].forEach(x=>sl[x].set(p[x]));upd()});
  const sl={};
  sl.u=addSlider(ctl,S,'u',{label:'Darcy velocity u',min:1e-8,max:1e-1,log:1,fmt:v=>sci(v,2)+' m/s'},upd);
  sl.rho=addSlider(ctl,S,'rho',{label:'Density ρ',min:50,max:1100,log:1,fmt:v=>v.toFixed(0)+' kg/m³'},upd);
  sl.mu=addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.01,max:100,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  sl.d=addSlider(ctl,S,'d',{label:'Pore / grain length d',min:0.5,max:1000,log:1,fmt:v=>v.toPrecision(2)+' µm'},upd);
  sl.k=addSlider(ctl,S,'k',{label:'Permeability k',min:1e-5,max:1e4,log:1,fmt:v=>fmtPerm(v)},upd);
  sl.beta=addSlider(ctl,S,'beta',{label:'Inertial coefficient β',min:1e4,max:1e11,log:1,fmt:v=>sci(v,1)+' 1/m'},upd);
  ctl.append(out,h('p',{class:'note',style:'margin:8px 0 0'},'Klinkenberg'));
  addSlider(ctl,S,'b',{label:'Slip factor b',min:1,max:2000,log:1,fmt:v=>v.toPrecision(2)+' psi'},upd);
  addSlider(ctl,S,'p',{label:'Mean pressure p',min:10,max:1e4,log:1,fmt:v=>v.toPrecision(3)+' psi'},upd);
  ctl.append(out2,h('p',{class:'note'},'Parameters are illustrative. β is an empirical, rock-specific constant that should come from tests.'));
  upd();
}
function lab7(root){
  const{ctl,plots}=shell(root,'Lab 7','Poiseuille profile, capillary bundle and Kozeny–Carman');plots.classList.add('two');
  const S={r:10,dp:1,mu:1,phi:0.2,d:100,C:5};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Velocity profile across the tube',xmin:-1,xmax:1,ymin:0,ymax:1,xl:'s / r (radial position)',yl:'u(s) (mm/s)'});
  const pB=new Plot(plots,{title:'Bundle permeability k = φr²/8',xlog:1,ylog:1,xmin:0.001,xmax:100,ymin:1e-9,ymax:1e5,xl:'tube radius r (µm)',yl:'k (mD)'});
  const pC=new Plot(plots,{title:'Kozeny–Carman permeability (spheres)',xlog:1,ylog:1,xmin:0.1,xmax:1000,ymin:1e-7,ymax:1e6,xl:'grain diameter d (µm)',yl:'k (mD)'});
  function upd(){
    const r=S.r*1e-6,dpdx=S.dp*PSI_PA/0.3048,mu=S.mu*1e-3,um=dpdx*r*r/(4*mu);
    pA.set({ymax:um*1e3*1.1}).reset().area(linspace(-1,1,101).map(t=>[t,poiU(t*r,r,dpdx,mu)*1e3]),0,{c:'wat',op:.18}).line(linspace(-1,1,101).map(t=>[t,poiU(t*r,r,dpdx,mu)*1e3]),{c:'accent',w:2.4})
      .hline(um*1e3/2,{c:'gas',label:'mean = half of max',dy:0}).draw();
    const kb=kBundle(S.phi,r)/MD_M2,rs=logspace(0.001,100,60);
    pB.reset().line(rs.map(x=>[x,kBundle(S.phi,x*1e-6)/MD_M2]),{c:'accent',w:2.4}).dots([[S.r,kb]],{r:6}).band(null,null,1e-9,1e-3,{c:'warn',op:.07}).band(null,null,1e-3,1,{c:'gas',op:.07}).draw();
    const kc=kKC(S.phi,S.d*1e-6,S.C)/MD_M2,ds=logspace(0.1,1000,60);
    pC.reset().line(ds.map(x=>[x,kKC(S.phi,x*1e-6,S.C)/MD_M2]),{c:'oil',w:2.4}).dots([[S.d,kc]],{r:6}).draw();
    out.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>u</mi><mrow><mi>m</mi><mi>a</mi><mi>x</mi></mrow></msub></mrow></math></span> = <b>${sci(um*1e3,3)} mm/s</b>, mean <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mover accent="true"><mi>u</mi><mo>ˉ</mo></mover><mo>=</mo><msub><mi>u</mi><mrow><mi>m</mi><mi>a</mi><mi>x</mi></mrow></msub><mi mathvariant="normal">/</mi><mn>2</mn></mrow></math></span> = ${sci(um*500,3)} mm/s<br>flow per tube <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>q</mi><mo>=</mo><mi>π</mi><msup><mi>r</mi><mn>4</mn></msup><mi mathvariant="normal">Δ</mi><mi>p</mi><mi mathvariant="normal">/</mi><mo stretchy="false">(</mo><mn>8</mn><mi>μ</mi><mi>L</mi><mo stretchy="false">)</mo></mrow></math></span> = <b>${sci(poiQ(r,dpdx,mu,1),3)} m³/s</b><br>bundle <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>k</mi></mrow></math></span> = <b>${fmtPerm(kb)}</b>; Kozeny–Carman <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>k</mi></mrow></math></span> = <b>${fmtPerm(kc)}</b><br>Doubling <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>r</mi></mrow></math></span> multiplies <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>q</mi></mrow></math></span> by 16 and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>k</mi></mrow></math></span> by 4.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Tube'));
  addSlider(ctl,S,'r',{label:'Tube radius r',min:0.001,max:100,log:1,fmt:v=>v.toPrecision(2)+' µm'},upd);
  addSlider(ctl,S,'dp',{label:'Pressure gradient',min:0.01,max:100,log:1,fmt:v=>v.toPrecision(2)+' psi/ft'},upd);
  addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.01,max:100,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.02,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'d',{label:'Grain diameter d',min:0.1,max:1000,log:1,fmt:v=>v.toPrecision(2)+' µm'},upd);
  addSlider(ctl,S,'C',{label:'Kozeny constant C',min:2,max:10,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);upd();
}
function lab8(root){
  const{ctl,plots}=shell(root,'Lab 8','Steady radial flow with skin (Example 3 defaults)');plots.classList.add('two');
  const S={k:10,h:40,mu:3.2,B:1.31,pe:2100,pwf:400,re:833,rw:0.365,s:1.46,useH:false,ks:0.3,rs:3};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Pressure profile p(r)',xlog:1,xmin:0.1,xmax:1000,ymin:0,ymax:2500,xl:'radius r (ft)',yl:'pressure (psia)'});
  const pB=new Plot(plots,{title:'Share of the formation drawdown inside radius r',xlog:1,xmin:0.1,xmax:1000,ymin:0,ymax:100,xl:'radius r (ft)',yl:'% of formation drawdown'});
  const pC=new Plot(plots,{title:'Rate versus skin at this drawdown',xmin:-4,xmax:30,ymin:0,ymax:300,xl:'skin factor s',yl:'q (STB/d)'});
  const sl={};
  function upd(){
    const s=S.useH?hawkins(S.k,S.k*S.ks,S.rs,S.rw):S.s;if(S.useH&&sl.s)sl.s.set(+s.toFixed(2));
    const dp=S.pe-S.pwf,q=rad_q(S.k,S.h,dp,S.mu,S.B,S.re,S.rw,s),A=rad_A(q,S.mu,S.B,S.k,S.h),lg=Math.log(S.re/S.rw);
    const rs=logspace(S.rw,S.re,120),pf=r=>rad_p(S.pe,A,S.re,r),pj=pf(S.rw);
    pA.set({xmin:Math.min(0.1,S.rw*0.8),ymin:Math.min(S.pwf,pj)*0.9,ymax:S.pe*1.03}).reset().line(rs.map(r=>[r,pf(r)]),{c:'accent',w:2.4}).line([[S.rw,S.pwf],[S.rw,pj]],{c:'warn',w:4}).dots([[S.rw,S.pwf],[S.rw,pj]],{c:'warn',r:4}).text(S.rw*1.4,(S.pwf+pj)/2,'skin drop',{c:'warn'}).hline(S.pe,{c:'ink2',label:'p_e'}).draw();
    pB.set({xmin:Math.min(0.1,S.rw*0.8)}).reset().line(rs.map(r=>[r,100*Math.log(r/S.rw)/lg]),{c:'oil',w:2.4}).vline(10,{c:'ink2',label:'10 ft'}).hline(100*Math.log(10/S.rw)/lg,{c:'ink2',dash:'2 3'}).draw();
    const qs=linspace(-4,30,70).map(x=>[x,rad_q(S.k,S.h,dp,S.mu,S.B,S.re,S.rw,x)]);
    pC.set({ymax:Math.max(...qs.map(a=>a[1]))*1.1}).reset().line(qs,{c:'gas',w:2.4}).dots([[clamp(s,-4,30),q]],{r:6}).draw();
    const ideal=rad_q(S.k,S.h,dp,S.mu,S.B,S.re,S.rw,0);
    out.innerHTML=`skin <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>s</mi></mrow></math></span> = <b>${s.toFixed(2)}</b>${S.useH?` (Hawkins: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mo stretchy="false">(</mo><mi>k</mi><mi mathvariant="normal">/</mi><msub><mi>k</mi><mi>s</mi></msub><mo>−</mo><mn>1</mn><mo stretchy="false">)</mo><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><msub><mi>r</mi><mi>s</mi></msub><mi mathvariant="normal">/</mi><msub><mi>r</mi><mi>w</mi></msub><mo stretchy="false">)</mo></mrow></math></span>)`:''}<br><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>q</mi></mrow></math></span> = <b>${q.toFixed(1)} STB/d</b> (undamaged ${ideal.toFixed(1)}, flow efficiency ${(100*q/ideal).toFixed(0)}%)<br>skin pressure drop <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi mathvariant="normal">Δ</mi><msub><mi>p</mi><mi>s</mi></msub><mo>=</mo><mi>A</mi><mi>s</mi></mrow></math></span> = <b>${(A*s).toFixed(0)} psi</b>; <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>p</mi><mo stretchy="false">(</mo><msubsup><mi>r</mi><mi>w</mi><mo>+</mo></msubsup><mo stretchy="false">)</mo></mrow></math></span> = ${pj.toFixed(0)} psia<br>inside 10 ft: <b>${(100*Math.log(10/S.rw)/lg).toFixed(0)}%</b> of the formation drawdown`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Reservoir, fluid and well'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:0.1,max:1000,log:1,fmt:v=>v.toPrecision(3)+' mD'},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:5,max:200,log:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.2,max:50,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  addSlider(ctl,S,'B',{label:'Formation volume factor B',min:1,max:2,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'pe',{label:'Boundary pressure p_e',min:1000,max:5000,step:10,fmt:v=>v+' psia'},()=>{if(S.pwf>S.pe-50){S.pwf=S.pe-50;sl.pwf.set(S.pwf)}upd()});
  sl.pwf=addSlider(ctl,S,'pwf',{label:'Flowing pressure p_wf',min:100,max:4900,step:10,fmt:v=>v+' psia'},()=>{if(S.pwf>S.pe-50){S.pwf=S.pe-50;sl.pwf.set(S.pwf)}upd()});
  addSlider(ctl,S,'re',{label:'Drainage radius r_e',min:100,max:3000,log:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'rw',{label:'Wellbore radius r_w',min:0.1,max:1,step:0.005,fmt:v=>v.toFixed(3)+' ft'},upd);
  sl.s=addSlider(ctl,S,'s',{label:'Skin factor s',min:-4,max:30,step:0.01,fmt:v=>v.toFixed(2)},()=>{S.useH=false;chk.checked=false;upd()});
  const chk=addCheck(ctl,'l8h','Compute skin from a damaged zone (Hawkins)',false,v=>{S.useH=v;upd()});
  addSlider(ctl,S,'ks',{label:'Damaged k_s / k',min:0.02,max:3,log:1,fmt:v=>v.toPrecision(2)},upd);
  addSlider(ctl,S,'rs',{label:'Damage radius r_s',min:0.4,max:30,log:1,fmt:v=>v.toPrecision(2)+' ft'},upd);
  ctl.append(out,h('p',{class:'note'},'Defaults give the rate of Example 3 (125 STB/d). Try ks/k = 0.2 with rs = 3 ft, then see what a stimulation (negative s) buys.'));
  upd();
  /* unit-conversion chain for 141.2 */
  const uc=document.getElementById('unitChain');
  if(uc){
    const kc=MD_M2,ft=FT_M,psi=PSI_PA,cp=CP_PAS,bbl=BBL_M3,day=DAY_S;
    const rows=[['Start (SI)','q = 2π k h Δp / [μ ln(re/rw)]','1'],
      ['k: mD → m²','× 9.869233×10⁻¹⁶',sci(kc,4)],['h: ft → m','× 0.3048',sci(ft,4)],['Δp: psi → Pa','× 6894.757',sci(psi,4)],
      ['μ: cP → Pa·s','÷ 10⁻³',sci(1/cp,4)],['q: m³/s → bbl/d','× 86400 ÷ 0.158987',sci(day/bbl,4)]];
    const f=2*Math.PI*kc*ft*psi/cp*day/bbl;
    let t='<table class="tbl"><thead><tr><th>Step</th><th>Operation</th><th>Factor</th></tr></thead><tbody>'+rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('')+`</tbody><tfoot><tr><th colspan="2">Net coefficient with 2π</th><th>${f.toFixed(6)}</th></tr><tr><th colspan="2">Inverse (the 141.2)</th><th>${(1/f).toFixed(2)}</th></tr></tfoot></table>`;
    uc.innerHTML=t;
  }
}
function lab9a(root){
  const{ctl,plots}=shell(root,'Lab 9a','Inclined slab: potential, pressure and flow direction');plots.classList.add('two');
  const S={th:15,p1:1650,p0:1400,k:25,mu:1.4,api:42};
  const out=h('div',{class:'out'}),sch=h('div');
  const pA=new Plot(plots,{title:'Pressure and potential along the slab',xmin:0,xmax:1000,ymin:1000,ymax:2000,xl:'distance along dip x (ft)',yl:'psi'});
  const pB=new Plot(plots,{title:'Rate versus right-end pressure',xmin:800,xmax:2500,ymin:-200,ymax:200,xl:'p₁ at right end (psia)',yl:'q_x (STB/d)'});
  plots.insertBefore(sch,plots.firstChild);
  function upd(){
    const P={api:S.api,L:1000,h:30,w:400,p0:S.p0,p1:S.p1,k:S.k,mu:S.mu,Bo:1,phi:0.125,th:S.th},R=incl(P);
    const Phi=x=>R.Phi0+(R.Phi1-R.Phi0)*x/1000,pp=x=>Phi(x)-R.gam*x*Math.sin(S.th*Math.PI/180),xs=linspace(0,1000,50);
    const lo=Math.min(...xs.map(pp),...xs.map(Phi))-80,hi=Math.max(...xs.map(pp),...xs.map(Phi))+80;
    pA.set({ymin:lo,ymax:hi}).reset().line(xs.map(x=>[x,Phi(x)]),{c:'gas',w:2.4}).line(xs.map(x=>[x,pp(x)]),{c:'accent',w:2.4}).legend([{c:'gas',l:'potential Φ'},{c:'accent',l:'pressure p'}]).draw();
    const qs=linspace(800,2500,60).map(x=>[x,incl({...P,p1:x}).qx]),m=Math.max(...qs.map(a=>Math.abs(a[1])))*1.1;
    pB.set({ymin:-m,ymax:m}).reset().hline(0,{c:'ink2',dash:'2 3'}).line(qs,{c:'accent',w:2.4}).vline(R.p1thr,{c:'warn',label:'no flow',dy:14}).dots([[S.p1,R.qx]],{r:6}).draw();
    const ang=-S.th*Math.PI/180,cx=150,cy=90,Lg=210,dx=Lg*Math.cos(ang),dy=Lg*Math.sin(ang);
    const dir=R.qx>0?1:-1,ax=cx+dir*dx*0.28,ay=cy+dir*dy*0.28;
    sch.innerHTML=svgEl(300,150,`<g transform="rotate(${-S.th} ${cx} ${cy})"><rect class="f1" x="${cx-Lg/2}" y="${cy-14}" width="${Lg}" height="28"/><path class="s2" d="M${cx-dir*50} ${cy} h${dir*100}" marker-end="url(#ah)"/></g><line class="s1" x1="30" y1="130" x2="270" y2="130"/><text x="34" y="124">datum (z = 0)</text><text x="${cx-Lg/2*Math.cos(ang)-26}" y="${cy-dy/2*(-1)+34}">p₀</text><text x="${cx+dx/2-6}" y="${cy+dy/2-22}">p₁</text><text x="150" y="146" text-anchor="middle">dip ${S.th}°, flow ${R.qx>0?'left → right':R.qx<0?'right → left':'none'}</text><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="var(--accent)"/></marker></defs>`);
    out.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>γ</mi><mi>o</mi></msub><mi mathvariant="normal">Δ</mi><mi>z</mi></mrow></math></span> = ${R.gam.toFixed(3)}×${R.z1.toFixed(1)} = <b>${(R.gam*R.z1).toFixed(1)} psi</b> of head<br><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi mathvariant="normal">Φ</mi><mn>1</mn></msub><mo>−</mo><msub><mi mathvariant="normal">Φ</mi><mn>0</mn></msub></mrow></math></span> = <b>${(R.Phi1-R.Phi0).toFixed(1)} psi</b> → <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>q</mi><mi>x</mi></msub></mrow></math></span> = <b>${R.qx.toFixed(1)} STB/d</b><br>superficial <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>u</mi></mrow></math></span> = ${R.u.toFixed(4)} ft/d, interstitial <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>v</mi></mrow></math></span> = <b>${R.v.toFixed(4)} ft/d</b><br>flow stops at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mn>1</mn></msub></mrow></math></span> = <b>${R.p1thr.toFixed(1)} psia</b>`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Example 4 values by default'));
  addSlider(ctl,S,'th',{label:'Dip angle θ (up to right)',min:-30,max:45,step:1,fmt:v=>v+'°'},upd);
  addSlider(ctl,S,'p1',{label:'Pressure at right end p₁',min:800,max:2500,step:5,fmt:v=>v+' psia'},upd);
  addSlider(ctl,S,'p0',{label:'Pressure at left end p₀',min:800,max:2500,step:5,fmt:v=>v+' psia'},upd);
  addSlider(ctl,S,'k',{label:'Permeability k',min:1,max:500,log:1,fmt:v=>v.toPrecision(3)+' mD'},upd);
  addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.3,max:20,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  addSlider(ctl,S,'api',{label:'Oil gravity',min:10,max:50,step:1,fmt:v=>v+' °API'},upd);
  ctl.append(out);upd();
}
function lab9b(root){
  const{ctl,plots}=shell(root,'Lab 9b','Geometry: how fast the drawdown is spent, and how long until boundaries');plots.classList.add('two');
  const S={k:50,h:30,mu:1.5,B:1.2,dp:100,rw:0.365,re:500,phi:0.15,ct:1e-5,L:1000};
  const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Share of the drawdown used up inside r',xlog:1,xmin:1,xmax:1000,ymin:0,ymax:100,xl:'r / r_w',yl:'% of total drawdown'});
  const pB=new Plot(plots,{title:'Rate versus outer radius (same Δp)',xlog:1,ylog:1,xmin:2,xmax:5000,ymin:0.1,ymax:1e3,xl:'drainage radius r_e (ft)',yl:'q (STB/d)'});
  function upd(){
    const R=S.re/S.rw,rs=logspace(1,R,120),lg=Math.log(R);
    pA.set({xmax:Math.max(10,R)}).reset()
      .line(rs.map(x=>[x,100*(x-1)/(R-1)]),{c:'wat',w:2.4}).line(rs.map(x=>[x,100*Math.log(x)/lg]),{c:'accent',w:2.4}).line(rs.map(x=>[x,100*(1-1/x)/(1-1/R)]),{c:'gas',w:2.4})
      .legend([{c:'wat',l:'linear'},{c:'accent',l:'radial'},{c:'gas',l:'spherical'}]).draw();
    const res=logspace(2,5000,60);
    const qr=re=>rad_q(S.k,S.h,S.dp,S.mu,S.B,re,S.rw,0),qs=re=>sph_q(S.k,S.dp,S.mu,S.B,S.rw,re);
    pB.reset().line(res.map(x=>[x,qr(x)]),{c:'accent',w:2.4}).line(res.map(x=>[x,qs(x)]),{c:'gas',w:2.4}).dots([[S.re,qr(S.re)],[S.re,qs(S.re)]],{r:5}).legend([{c:'accent',l:'radial'},{c:'gas',l:'spherical'}]).draw();
    const gr=Math.log(10*S.rw/S.rw)/lg,gs=(1-1/10)/(1-1/R);
    out.innerHTML=`inside <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>r</mi><mo>=</mo><mn>10</mn><msub><mi>r</mi><mi>w</mi></msub></mrow></math></span>: radial <b>${(100*gr).toFixed(0)}%</b>, spherical <b>${(100*gs).toFixed(0)}%</b>, linear ${(100*9/(R-1)).toFixed(1)}% of the drawdown<br><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>q</mi><mrow><mi>r</mi><mi>a</mi><mi>d</mi></mrow></msub></mrow></math></span> = <b>${qr(S.re).toFixed(1)}</b> STB/d, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>q</mi><mrow><mi>s</mi><mi>p</mi><mi>h</mi></mrow></msub></mrow></math></span> = <b>${qs(S.re).toFixed(1)}</b> STB/d<br>Spherical rate hardly changes with <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>r</mi><mi>e</mi></msub></mrow></math></span> because <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mn>1</mn><mi mathvariant="normal">/</mi><msub><mi>r</mi><mi>e</mi></msub></mrow></math></span> is small next to <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mn>1</mn><mi mathvariant="normal">/</mi><msub><mi>r</mi><mi>w</mi></msub></mrow></math></span>.`;
    const t=tpss(S.re,S.phi,S.mu,S.ct,S.k);
    out2.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>t</mi><mrow><mi>p</mi><mi>s</mi><mi>s</mi></mrow></msub><mo>≈</mo><mn>1200</mn><msubsup><mi>r</mi><mi>e</mi><mn>2</mn></msubsup><mi>ϕ</mi><mi>μ</mi><msub><mi>c</mi><mi>t</mi></msub><mi mathvariant="normal">/</mi><mi>k</mi></mrow></math></span> = <b>${fmtDur(t)}</b> (${sci(t,3)} hr)`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Reservoir and well'));
  addSlider(ctl,S,'k',{label:'Permeability k',min:1e-4,max:1000,log:1,fmt:v=>fmtPerm(v)},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:5,max:200,log:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'mu',{label:'Viscosity μ',min:0.02,max:50,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  addSlider(ctl,S,'dp',{label:'Drawdown Δp',min:10,max:2000,log:1,fmt:v=>v.toFixed(0)+' psi'},upd);
  addSlider(ctl,S,'rw',{label:'Wellbore radius r_w',min:0.1,max:1,step:0.005,fmt:v=>v.toFixed(3)+' ft'},upd);
  addSlider(ctl,S,'re',{label:'Outer radius r_e',min:20,max:5000,log:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  ctl.append(out,h('p',{class:'note',style:'margin:8px 0 0'},'Time to pseudosteady state'));
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.02,max:0.35,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'ct',{label:'Total compressibility c_t',min:1e-7,max:1e-3,log:1,fmt:v=>sci(v,1)+' /psi'},upd);
  ctl.append(out2,h('p',{class:'note'},'Try this: drop k from 50 mD to 100 nD and read the time to pseudosteady state in years.'));
  upd();
}
function lab9c(root){
  const{ctl,plots}=shell(root,'Lab 9c','Volume and density versus pressure for three fluid classes');plots.classList.add('two');
  const S={pR:3000,c:1e-5,T:180,gam:0.7};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Volume of a fixed mass, V / V_R',ylog:1,xmin:100,xmax:6000,ymin:0.5,ymax:50,xl:'pressure p (psia)',yl:'V / V_R'});
  const pB=new Plot(plots,{title:'Density, ρ / ρ_R',xmin:100,xmax:6000,ymin:0,ymax:2.2,xl:'pressure p (psia)',yl:'ρ / ρ_R'});
  function upd(){
    const ps=linspace(100,6000,80),zR=gasProps(S.pR,S.T,S.gam).z;
    const Vg=p=>(gasProps(p,S.T,S.gam).z/zR)*(S.pR/p),Vs=p=>Math.exp(S.c*(S.pR-p));
    pA.reset().hline(1,{c:'ink2',dash:'2 3'}).line(ps.map(p=>[p,1]),{c:'wat',w:2.4}).line(ps.map(p=>[p,Vs(p)]),{c:'oil',w:2.4}).line(ps.map(p=>[p,Vg(p)]),{c:'gas',w:2.4}).vline(S.pR,{c:'ink2',label:'p_R'})
      .legend([{c:'wat',l:'incompressible'},{c:'oil',l:'slightly compressible'},{c:'gas',l:'gas'}]).draw();
    pB.reset().hline(1,{c:'ink2',dash:'2 3'}).line(ps.map(p=>[p,1]),{c:'wat',w:2.4}).line(ps.map(p=>[p,1/Vs(p)]),{c:'oil',w:2.4}).line(ps.map(p=>[p,1/Vg(p)]),{c:'gas',w:2.4}).vline(S.pR,{c:'ink2'}).draw();
    out.innerHTML=`from <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>R</mi></msub></mrow></math></span> to 500 psia: liquid expands <b>${((Vs(500)-1)*100).toFixed(2)}%</b>, gas <b>${(Vg(500)).toFixed(1)}×</b><br>gas <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>z</mi><mo stretchy="false">(</mo><msub><mi>p</mi><mi>R</mi></msub><mo stretchy="false">)</mo></mrow></math></span> = ${zR.toFixed(3)}; <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>c</mi><mi>g</mi></msub><mo>≈</mo><mn>1</mn><mi mathvariant="normal">/</mi><mi>p</mi></mrow></math></span> = ${sci(1/S.pR,2)} /psi, versus liquid <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>c</mi></mrow></math></span> = ${sci(S.c,1)} /psi`;
  }
  addSlider(ctl,S,'pR',{label:'Reference pressure p_R',min:500,max:5500,step:50,fmt:v=>v+' psia'},upd);
  addSlider(ctl,S,'c',{label:'Liquid compressibility c',min:1e-6,max:2e-4,log:1,fmt:v=>sci(v,1)+' /psi'},upd);
  addSlider(ctl,S,'T',{label:'Gas temperature',min:80,max:350,step:5,fmt:v=>v+' °F'},upd);
  addSlider(ctl,S,'gam',{label:'Gas gravity',min:0.55,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},upd);
  ctl.append(out);upd();
}

