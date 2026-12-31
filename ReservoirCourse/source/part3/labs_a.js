/* ============ LABS 1-5 ============ */
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const fz=v=>(v<0?'−':'')+f0(Math.abs(v),1)+' ft';
const MM=(v,d=3)=>f0(v/1e6,d)+' MMSTB';
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Two pressure gradients and the free-water level');plots.classList.add('two');
  const S={po:3394.5,pw:3475.4,go:0.320,gw:0.465},ZO=-7272,ZW=-7474,LKO=-7285,HKW=-7463;
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil and water pressure lines versus depth',xmin:3300,xmax:3600,ymin:-7560,ymax:-7200,xl:'pressure (psia)',yl:'depth z (ft subsea)'});
  const pB=new Plot(plots,{title:'Water minus oil pressure (the capillary pressure the interface must carry)',xmin:-60,xmax:60,ymin:-7560,ymax:-7200,xl:'p_w − p_o (psi)',yl:'depth z (ft subsea)'});
  function upd(){
    const c=contacts({z:ZO,p:S.po},{z:ZW,p:S.pw},S.go,S.gw);
    const zs=[-7560,-7200],po=z=>pAt(S.po,ZO,S.go,z),pw=z=>pAt(S.pw,ZW,S.gw,z);
    pA.reset().hline(c.zFWL,{c:'warn',label:'FWL'}).hline(LKO,{c:'oil',dash:'3 3',label:'LKO',anchor:'end'}).hline(HKW,{c:'wat',dash:'3 3',label:'HKW',anchor:'end'})
      .line(zs.map(z=>[po(z),z]),{c:'oil',w:2.4}).line(zs.map(z=>[pw(z),z]),{c:'wat',w:2.4})
      .dots([[S.po,ZO]],{c:'oil',r:5}).dots([[S.pw,ZW]],{c:'wat',r:5}).dots([[c.pFWL,c.zFWL]],{c:'warn',r:6})
      .legend([{c:'oil',l:'oil line'},{c:'wat',l:'water line'}]).draw();
    pB.reset().vline(0,{c:'ink2',dash:'2 3'}).hline(c.zFWL,{c:'warn',label:'FWL'})
      .line(zs.map(z=>[pw(z)-po(z),z]),{c:'accent',w:2.4}).dots([[0,c.zFWL]],{c:'warn',r:6})
      .text(8,-7240,'oil pressure higher',{c:'oil'}).text(-58,-7520,'water pressure higher',{c:'wat'}).draw();
    out.innerHTML=`FWL at <b>${fz(c.zFWL)}</b>, <b>${f0(c.pFWL,1)} psia</b>. Lowest known oil (LKO) ${fz(LKO)} is <b>${f0(LKO-c.zFWL,1)} ft</b> above it; highest known water (HKW) ${fz(HKW)} is <b>${f0(c.zFWL-HKW,1)} ft</b> below it.<br>Oil leg gradient ⟦\\gamma_o=${S.go.toFixed(3)}⟧, water gradient ⟦\\gamma_w=${S.gw.toFixed(3)}⟧ psi/ft.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Pressures measured in two wells'));
  addSlider(ctl,S,'po',{label:'Oil-well pressure at −7,272 ft',min:3350,max:3450,step:0.1,fmt:v=>v.toFixed(1)+' psia'},upd);
  addSlider(ctl,S,'pw',{label:'Water-well pressure at −7,474 ft',min:3430,max:3520,step:0.1,fmt:v=>v.toFixed(1)+' psia'},upd);
  addSlider(ctl,S,'go',{label:'Oil gradient γ_o',min:0.25,max:0.40,step:0.001,fmt:v=>v.toFixed(3)+' psi/ft'},upd);
  addSlider(ctl,S,'gw',{label:'Water gradient γ_w',min:0.43,max:0.50,step:0.001,fmt:v=>v.toFixed(3)+' psi/ft'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: raise the oil-well pressure by 5 psi and watch the FWL move. Then lower γ_o to 0.30.'));
  upd();root._u=upd;
}
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Capillary transition zone above the free-water level');plots.classList.add('two');
  const S={pe:2.0,lam:2.0,Swi:0.25,go:0.320,th:0,cut:0.5};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Water saturation versus height above the FWL',xmin:0,xmax:1,ymin:0,ymax:100,xl:'water saturation S_w',yl:'height above FWL (ft)'});
  const pB=new Plot(plots,{title:'Capillary pressure curve and the pressure the fluids impose',xmin:0,xmax:1,ymin:0,ymax:10,xl:'water saturation S_w',yl:'p_c (psi)'});
  const gw=0.465;
  const peE=()=>S.pe*Math.cos(S.th*Math.PI/180);
  const Sw=(h_)=>{const dg=gw-S.go,pc=dg*h_,pe=peE();return pc<=pe?1:S.Swi+(1-S.Swi)*Math.pow(pe/pc,S.lam)};
  const hAt=(sw,pe)=>{const se=(sw-S.Swi)/(1-S.Swi);return pe*Math.pow(se,-1/S.lam)/(gw-S.go)};
  function upd(){
    const cut=Math.max(S.cut,S.Swi+0.02),dg=gw-S.go,pe=peE(),he=pe/dg,hc=hAt(cut,pe),hc0=hAt(cut,S.pe);
    const ymax=Math.max(60,Math.ceil(hc*1.6/10)*10),H=linspace(0,ymax,160);
    pA.set({ymax}).reset().band(0,1,0,he,{c:'wat',op:.12}).hline(0,{c:'warn',label:'FWL'}).hline(he,{c:'wat',dash:'3 3',label:'100% water level',anchor:'end'})
      .vline(cut,{c:'ink2',dash:'2 3',label:'cut-off'}).line(H.map(x=>[Sw(x),x]),{c:'accent',w:2.4}).dots([[cut,hc]],{c:'gas',r:6}).draw();
    const pm=Math.max(10,Math.ceil(dg*ymax/2)*2),SW=linspace(S.Swi+0.003,1,140);
    pB.set({ymax:pm}).reset().line(SW.map(s=>[s,Math.min(pm,pe*Math.pow((s-S.Swi)/(1-S.Swi),-1/S.lam))]),{c:'accent',w:2.4}).hline(pe,{c:'wat',dash:'3 3',label:'entry pressure'})
      .dots([[cut,Math.min(pm,pe*Math.pow((cut-S.Swi)/(1-S.Swi),-1/S.lam))]],{c:'gas',r:6}).draw();
    out.innerHTML=`⟦\\Delta\\gamma=${dg.toFixed(3)}⟧ psi/ft. Entry pressure ${f0(pe,2)} psi puts the 100%-water level <b>${f0(he,1)} ft</b> above the FWL. ⟦S_w=${cut.toFixed(2)}⟧ occurs <b>${f0(hc,1)} ft</b> above the FWL (${f0(hc0,1)} ft for a water-wet rock at θ = 0°). Transition zone from ${f0(he,1)} ft up to ${f0(hAt(S.Swi+0.05*(1-S.Swi),pe),1)} ft (where ⟦S_w\\approx S_{wi}+0.05(1-S_{wi})⟧).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Rock and fluid'));
  addSlider(ctl,S,'pe',{label:'Entry pressure p_e (θ = 0°)',min:0.5,max:10,step:0.1,fmt:v=>v.toFixed(1)+' psi'},upd);
  addSlider(ctl,S,'lam',{label:'Pore-size index λ',min:0.5,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'Swi',{label:'Irreducible water S_wi',min:0.05,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'go',{label:'Oil gradient γ_o',min:0.25,max:0.40,step:0.001,fmt:v=>v.toFixed(3)+' psi/ft'},upd);
  addSlider(ctl,S,'th',{label:'Contact angle θ',min:0,max:80,step:1,fmt:v=>v.toFixed(0)+'°'},upd);
  addSlider(ctl,S,'cut',{label:'Contact defined at S_w =',min:0.3,max:0.9,step:0.01,fmt:v=>v.toFixed(2)},upd);
  ctl.append(out);upd();root._u=upd;
}
const AREAS=[204.9570,177.4171,169.2282,163.0796,157.7738,152.7044,147.6981,142.5788,136.5757,123.8950,105.4897,84.3637,60.6612,31.4980,6.6406,0.0000];
const HGT=AREAS.map((a,i)=>2*i);
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Gross rock volume and original oil in place');plots.classList.add('two');
  const S={phi:0.185,ntg:0.87,Swi:0.305,Boi:1.36,hc:0,rule:'trap'};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Contour area versus height above the contact',xmin:0,xmax:30,ymin:0,ymax:220,xl:'height above contact h (ft)',yl:'contour area (acres)'});
  const pB=new Plot(plots,{title:'Volume above a chosen contact height',xmin:0,xmax:30,ymin:0,ymax:4000,xl:'contact moved up by (ft)',yl:'gross rock volume (acre-ft)'});
  const vol=(hc,rule)=>{const i=hc/2,h_=HGT.slice(i),a=AREAS.slice(i);return rule==='trap'?trap(h_,a):simpsonHybrid(h_,a)};
  function upd(){
    const V=vol(S.hc,S.rule),Vt=vol(S.hc,'trap'),Vs=vol(S.hc,'simp'),N=OOIP(V,S.phi,S.ntg,S.Swi,S.Boi),N2=7758.4*516.55*(1-S.Swi)/S.Boi;
    const sub=HGT.map((x,i)=>[x,AREAS[i]]).filter(p=>p[0]>=S.hc);
    pA.reset().area(sub,0,{c:'accent',op:.18}).line(HGT.map((x,i)=>[x,AREAS[i]]),{c:'accent',w:2.2}).dots(HGT.map((x,i)=>[x,AREAS[i]]),{c:'accent',r:3}).vline(S.hc,{c:'warn',label:'contact'}).draw();
    const cs=[];for(let hc=0;hc<=28;hc+=2)cs.push([hc,vol(hc,S.rule)]);
    pB.reset().line(cs,{c:'accent',w:2.4}).dots([[S.hc,V]],{c:'gas',r:6}).draw();
    out.innerHTML=`Gross rock volume (${S.rule==='trap'?'trapezoidal':'Simpson with trapezoid tip'}): <b>${f0(V,2)} acre-ft</b>. Trapezoidal ${f0(Vt,2)}, Simpson ${f0(Vs,2)} (${f0((Vs-Vt)/Vt*100,2)}%).<br>⟦N=\\dfrac{7758.4\\,V\\phi\\,(N/G)(1-S_{wi})}{B_{oi}}⟧ = <b>${f0(N,0)} STB</b> (${MM(N)}). With the net pore volume of 516.55 acre-ft instead: ${f0(N2,0)} STB.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Reservoir properties and rule'));
  addSlider(ctl,S,'phi',{label:'Porosity φ',min:0.05,max:0.30,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'ntg',{label:'Net-to-gross',min:0.3,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Swi',{label:'Water saturation S_wi',min:0.1,max:0.5,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addSlider(ctl,S,'Boi',{label:'Oil FVF B_oi',min:1.0,max:2.0,step:0.005,fmt:v=>v.toFixed(3)+' RB/STB'},upd);
  addSlider(ctl,S,'hc',{label:'Contact moved up by',min:0,max:28,step:2,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSelect(ctl,'l3rule','Integration rule',[['trap','Trapezoidal'],['simp','Simpson (hybrid)']],'trap',v=>{S.rule=v;upd();fillCalc(root)});
  ctl.append(out);upd();root._u=upd;
}
const KYLE={pi:3767,Boi:1.2435,np:[190922,541939,751615],p:[3667,3501,3402],bo:[1.2446,1.2464,1.2476]};
function kyleN(cf,cw,Swi,inc){
  const k=(cw*Swi+cf)/(1-Swi);let sEF=0,sEE=0;const X=[],Y=[];
  KYLE.np.forEach((np,i)=>{const F=np*KYLE.bo[i],E=(KYLE.bo[i]-KYLE.Boi)+(inc?KYLE.Boi*k*(KYLE.pi-KYLE.p[i]):0);sEF+=E*F;sEE+=E*E;X.push(E);Y.push(F)});
  return{N:sEF/sEE,X,Y,k}}
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Undersaturated oil: Kyle Field above the bubble point');plots.classList.add('two');
  const S={cf:4.5e-6,cw:3.2e-6,Swi:0.335,inc:true};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Underground withdrawal F versus expansion E (line through the origin)',xmin:0,xmax:0.006,ymin:0,ymax:1.2e6,xl:'expansion E_o + E_fw (10⁻³ RB/STB)',yl:'F (RB)',xf:v=>(+(v*1000).toFixed(2)).toString(),yf:v=>(v/1e6).toFixed(1)+'M'});
  const pB=new Plot(plots,{title:'Estimated N versus rock compressibility',xmin:0,xmax:1.5e-5,ymin:0,ymax:300,xl:'formation compressibility c_f (1/psi)',yl:'N (MMSTB)',xf:v=>(v*1e6).toFixed(0)+'e-6'});
  function upd(){
    const r=kyleN(S.cf,S.cw,S.Swi,S.inc),Nn=kyleN(S.cf,S.cw,S.Swi,false).N,xm=Math.max(...r.X)*1.2;
    pA.set({xmax:Math.max(0.006,Math.ceil(xm*1000)/1000),ymax:1.2e6}).reset().line([[0,0],[xm,r.N*xm]],{c:'accent',w:2.2}).dots(r.X.map((x,i)=>[x,r.Y[i]]),{c:'gas',r:6}).draw();
    const cs=linspace(0,1.5e-5,60).map(c=>[c,kyleN(c,S.cw,S.Swi,S.inc).N/1e6]);
    pB.reset().line(cs,{c:'accent',w:2.4}).dots([[S.cf,r.N/1e6]],{c:'gas',r:6}).draw();
    const last=2,Eo=KYLE.bo[last]-KYLE.Boi,Efw=KYLE.Boi*r.k*(KYLE.pi-KYLE.p[last]);
    out.innerHTML=`⟦\\hat N=\\sum EF/\\sum E^2⟧ = <b>${f0(r.N/1e6,1)} MMSTB</b> ${S.inc?'(rock and connate water included)':'(oil expansion only)'}. Oil expansion only: ${f0(Nn/1e6,1)} MMSTB.<br>⟦(S_{wi}c_w+c_f)/(1-S_{wi})=${sci(r.k,4)}⟧ 1/psi. At the last point ⟦E_o=${Eo.toFixed(4)}⟧ and ⟦E_{fw}=${Efw.toFixed(4)}⟧ RB/STB, so rock and water supply <b>${f0(Efw/(Eo+Efw)*100,0)}%</b> of the expansion. Recovery ${f0(KYLE.np[last]/r.N*100,2)}% of ⟦\\hat N⟧.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Compressibilities and connate water'));
  addSlider(ctl,S,'cf',{label:'Formation compressibility c_f',min:0,max:1.5e-5,step:1e-7,fmt:v=>(v*1e6).toFixed(1)+' e-6 1/psi'},upd);
  addSlider(ctl,S,'cw',{label:'Water compressibility c_w',min:2e-6,max:5e-6,step:1e-7,fmt:v=>(v*1e6).toFixed(1)+' e-6 1/psi'},upd);
  addSlider(ctl,S,'Swi',{label:'Connate water S_wi',min:0.1,max:0.5,step:0.005,fmt:v=>v.toFixed(3)},upd);
  addCheck(ctl,'l4inc','Include rock and water expansion E_fw',true,v=>{S.inc=v;upd();fillCalc(root)});
  ctl.append(out);upd();root._u=upd;
}
const GC={Np:1.0,Gp:1100,Wp:50,Bo:1.655,Boi:1.45,Rs:1040,Rsi:1040,Bg:0.001584,Bgi:0.001187,Bw:1};
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','General oil balance: gas cap, solution gas and water influx');plots.classList.add('two');
  const S={m:0.25,We:0.411281,Np:1.0,Gp:1100,Wp:50};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil in place from the balance versus gas-cap ratio',xmin:0,xmax:0.6,ymin:0,ymax:10,xl:'gas-cap ratio m',yl:'N (MMSTB)'});
  const pB=new Plot(plots,{title:'Drive indices versus water influx',xmin:0,xmax:1.5,ymin:0,ymax:1,xl:'water influx W_e (MMRB)',yl:'fraction of F'});
  const calc=(m,We)=>{const F=mbeF(S.Np*1e6,GC.Bo,S.Gp*1e6/(S.Np*1e6),GC.Rs,GC.Bg,S.Wp*1e3,GC.Bw),Eo=mbeEo(GC.Bo,GC.Boi,GC.Rsi,GC.Rs,GC.Bg),Eg=mbeEg(GC.Boi,GC.Bg,GC.Bgi),N=(F-We*1e6)/(Eo+m*Eg);return{F,Eo,Eg,N}};
  function upd(){
    const c=calc(S.m,S.We),ok=c.N>0;
    const ms=linspace(0,0.6,61).map(m=>[m,Math.max(calc(m,S.We).N/1e6,0)]);
    const ymax=Math.max(2,Math.ceil(Math.max(...ms.map(p=>p[1]))*1.1));
    pA.set({ymax}).reset().line(ms,{c:'accent',w:2.4}).dots(ok?[[S.m,c.N/1e6]]:[],{c:'gas',r:6}).draw();
    const W=linspace(0,1.5,40),D=[],G=[],Wd=[];
    W.forEach(w=>{const k=calc(S.m,w);if(k.N>0){D.push([w,k.N*k.Eo/k.F]);G.push([w,k.N*S.m*k.Eg/k.F]);Wd.push([w,w*1e6/k.F])}});
    pB.reset().line(D,{c:'oil',w:2.2}).line(G,{c:'gas',w:2.2}).line(Wd,{c:'wat',w:2.2}).vline(S.We,{c:'ink2',dash:'2 3'}).legend([{c:'oil',l:'solution gas / oil'},{c:'gas',l:'gas cap'},{c:'wat',l:'water influx'}]).draw();
    out.innerHTML=ok?`⟦F=N_p[B_o+(R_p-R_s)B_g]+W_pB_w⟧ = <b>${f0(c.F,0)} RB</b>. ⟦E_o=${c.Eo.toFixed(4)}⟧, ⟦E_g=${c.Eg.toFixed(4)}⟧ RB/STB, so ⟦E_o+mE_g=${(c.Eo+S.m*c.Eg).toFixed(5)}⟧.<br>⟦N=(F-W_e)/(E_o+mE_g)⟧ = <b>${f0(c.N,0)} STB</b> (${f0(c.N/1e6,3)} MMSTB). Indices: oil ${f0(c.N*c.Eo/c.F*100,1)}%, gas cap ${f0(c.N*S.m*c.Eg/c.F*100,1)}%, water ${f0(S.We*1e6/c.F*100,1)}%.`:`Water influx of ${f0(S.We*1e6,0)} RB exceeds the underground withdrawal of ${f0(c.F,0)} RB. The balance gives no positive N, so reduce W_e or raise the production.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Production and reservoir'));
  addSlider(ctl,S,'m',{label:'Gas-cap ratio m',min:0,max:0.6,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'We',{label:'Water influx W_e',min:0,max:1.5,step:0.001,fmt:v=>v.toFixed(3)+' MMRB'},upd);
  addSlider(ctl,S,'Np',{label:'Oil produced N_p',min:0.2,max:2,step:0.01,fmt:v=>v.toFixed(2)+' MMSTB'},upd);
  addSlider(ctl,S,'Gp',{label:'Gas produced G_p',min:200,max:2500,step:10,fmt:v=>v.toFixed(0)+' MMscf'},upd);
  addSlider(ctl,S,'Wp',{label:'Water produced W_p',min:0,max:200,step:1,fmt:v=>v.toFixed(0)+' MSTB'},upd);
  ctl.append(out,h('p',{class:'note',html:'Fixed fluid properties: two-phase ⟦B_t=1.655⟧, ⟦B_{ti}=1.45⟧ RB/STB, ⟦R_{si}=1040⟧ scf/STB, ⟦B_g=0.001584⟧, ⟦B_{gi}=0.001187⟧ RB/scf.'}));
  upd();root._u=upd;
}
