/* ============ LABS 1-5 ============ */
const fmtP=p=>Math.abs(p)>=1e4?(p/1e3).toFixed(1)+'k':Math.abs(p)>=100?p.toFixed(0):p.toFixed(1);
const nmFmt=v=>v>=1e3?(v/1e3).toPrecision(3)+' µm':v.toPrecision(3)+' nm';
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Pressure, pore size and capillary rise');plots.classList.add('two');
  const S={r:1000,sig:72,th:0,drho:1000};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Capillary pressure versus throat radius',xlog:1,ylog:1,xmin:1,xmax:1e5,ymin:0.01,ymax:1e6,xl:'throat radius r (nm)',yl:'|p_c| (psi)'});
  const pB=new Plot(plots,{title:'Capillary pressure versus contact angle (at this r)',xmin:0,xmax:180,ymin:-1,ymax:1,xl:'contact angle θ (deg)',yl:'p_c (psi)'});
  function upd(){
    const r=S.r*1e-9,pc=pcYL(S.sig/1000,S.th,r)/PSI_PA,hm=riseH(S.sig/1000,S.th,S.drho,r);
    const pts=logspace(1,1e5,80).map(x=>[x,Math.abs(pcYL(S.sig/1000,S.th,x*1e-9)/PSI_PA)]);
    pA.reset().band(1,100,null,null,{c:'warn',op:.10}).band(100,1000,null,null,{c:'gas',op:.10}).band(1000,1e5,null,null,{c:'oil',op:.10})
      .text(2,2e5,'shale',{c:'warn'}).text(150,2e5,'tight',{c:'gas'}).text(2500,2e5,'conventional',{c:'oil'})
      .line(pts,{c:'accent',w:2.4}).dots([[S.r,Math.abs(pc)||1e-9]],{r:6}).draw();
    const mx=Math.max(1,Math.abs(pcYL(S.sig/1000,0,r)/PSI_PA)*1.15);
    pB.set({ymin:-mx,ymax:mx}).reset().band(0,75,null,null,{c:'wat',op:.10}).band(105,180,null,null,{c:'gas',op:.12}).hline(0,{c:'ink2',dash:'2 3'})
      .line(linspace(0,180,91).map(t=>[t,pcYL(S.sig/1000,t,r)/PSI_PA]),{c:'accent',w:2.4}).dots([[S.th,pc]],{r:6}).text(8,mx*.85,'water-wet',{c:'wat'}).text(110,mx*.85,'oil-wet',{c:'gas'}).draw();
    const big=Math.abs(hm)>914;
    out.innerHTML=`radius <b>${nmFmt(S.r)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>c</mi></msub></mrow></math></span> = <b>${sci(pc,3)} psi</b> (${sci(pc*6.894757,3)} kPa)<br>rise <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>h</mi></mrow></math></span> = <b>${sci(hm,3)} m</b> = ${sci(hm/0.3048,3)} ft${S.th>90?' (negative: depression, the fluid is pushed out)':''}`+(big?`<br><span class="w">That column exceeds about 3000 ft. Capillarity, not gravity, would hold this fluid in place.</span>`:'');
  }
  const fl=[{name:'Water / air',sig:72,th:0,drho:1000},{name:'Oil / water',sig:26,th:0,drho:200},{name:'Gas / water (res.)',sig:50,th:0,drho:700},{name:'Mercury / air',sig:480,th:140,drho:13600}];
  const sl={};
  ctl.append(h('p',{class:'note',style:'margin:0'},'Fluid pair presets'));
  addPresets(ctl,fl,p=>{['sig','th','drho'].forEach(k=>sl[k].set(p[k]));upd()});
  sl.r=addSlider(ctl,S,'r',{label:'Throat radius r',min:1,max:1e5,log:1,fmt:nmFmt},upd);
  sl.sig=addSlider(ctl,S,'sig',{label:'Interfacial tension σ',min:1,max:500,log:1,fmt:v=>v.toPrecision(3)+' mN/m'},upd);
  sl.th=addSlider(ctl,S,'th',{label:'Contact angle θ',min:0,max:180,step:1,fmt:v=>v.toFixed(0)+'°'},upd);
  sl.drho=addSlider(ctl,S,'drho',{label:'Density difference Δρ',min:50,max:14000,log:1,fmt:v=>v.toFixed(0)+' kg/m³'},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: slide r from 100 µm down to 10 nm while watching the readout. Then set θ above 90°.'));
  upd();root._u=upd;
}
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Capillary-pressure loop and Land trapping');plots.classList.add('two');
  const S={Swc:0.20,Sor:0.25,pe:3,lam:2,ww:0.7,a:1.2,Sgtmax:0.30,Sgimax:0.80,Sgi:0.50};
  const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Drainage and imbibition (illustrative)',xmin:0,xmax:1,ymin:-30,ymax:30,xl:'water saturation S_w',yl:'p_c (psi)'});
  const pB=new Plot(plots,{title:'Land: trapped versus initial gas saturation',xmin:0,xmax:1,ymin:0,ymax:1,xl:'initial gas saturation S_gi',yl:'trapped S_gt'});
  const drain=Sw=>pcBC(Se_(Sw,S.Swc,0),S.pe,S.lam);
  const imb=Sw=>pcSkj(Sw,{Swr:S.Swc,Sor:S.Sor,cw:S.ww*S.pe*2,co:(1-S.ww)*S.pe*2,aw:S.a,ao:S.a});
  function upd(){
    const pm=S.pe*8,Sw1=1-S.Sor;
    const D=linspace(S.Swc+0.004,1,120).map(s=>[s,Math.min(drain(s),pm)]);
    const I=linspace(S.Swc+0.004,Sw1-0.004,160).map(s=>[s,clamp(imb(s),-pm,pm)]);
    let lo=S.Swc+0.003,hi=Sw1-0.003;for(let i=0;i<60;i++){const m=(lo+hi)/2;imb(m)>0?lo=m:hi=m}const S0=(lo+hi)/2;
    const Iw=(S0-S.Swc)/(Sw1-S.Swc);
    pA.set({ymin:-pm,ymax:pm}).reset().band(S.Swc,S0,0,pm,{c:'wat',op:.08}).band(S0,Sw1,-pm,0,{c:'gas',op:.08}).hline(0,{c:'ink2',dash:'2 3'})
      .line(D,{c:'accent',w:2.4}).line(I,{c:'oil',w:2.4}).vline(S.Swc,{c:'ink2',label:'S_wc'}).vline(Sw1,{c:'ink2',label:'1−S_or',anchor:'end'}).vline(S0,{c:'gas',label:'p_c=0',dy:30})
      .legend([{c:'accent',l:'drainage'},{c:'oil',l:'imbibition'}]).draw();
    out.innerHTML=`spontaneous imbibition from <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>w</mi><mi>c</mi></mrow></msub></mrow></math></span> = ${S.Swc.toFixed(2)} to <b>${S0.toFixed(3)}</b>; forced from there to ${Sw1.toFixed(2)}<br>Amott-type water index ≈ <b>${Iw.toFixed(2)}</b> (fraction of the movable range that imbibes spontaneously)`;
    const C=landC(S.Sgtmax,S.Sgimax),G=linspace(0.001,S.Sgimax,60).map(g=>[g,landT(g,C)]),gt=landT(S.Sgi,C);
    pB.reset().line([[0,0],[1,1]],{c:'ink2',dash:'3 3',w:1}).line(G,{c:'accent',w:2.4}).dots([[S.Sgi,gt]],{r:6}).vline(S.Sgi,{c:'gas'}).hline(gt,{c:'gas'}).draw();
    out2.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>C</mi></mrow></math></span> = <b>${C.toFixed(3)}</b>; reversal at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>g</mi><mi>i</mi></mrow></msub></mrow></math></span> = ${S.Sgi.toFixed(2)} traps <b>${gt.toFixed(3)}</b> (${(100*gt/S.Sgi).toFixed(0)}% of the invaded gas)`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Capillary-pressure loop'));
  addSlider(ctl,S,'Swc',{label:'Irreducible water S_wc',min:0.05,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Sor',{label:'Residual oil S_or',min:0.05,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'pe',{label:'Entry pressure p_e',min:0.5,max:10,step:0.1,fmt:v=>v.toFixed(1)+' psi'},upd);
  addSlider(ctl,S,'lam',{label:'Pore-size index λ',min:0.5,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'ww',{label:'Water-wetness',min:0.05,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'a',{label:'Imbibition curvature a',min:0.5,max:3,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);
  ctl.append(h('p',{class:'note',style:'margin:8px 0 0'},'Land trapping'));
  addSlider(ctl,S,'Sgtmax',{label:'Max trapped S_gt,max',min:0.05,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},()=>{if(S.Sgtmax>S.Sgimax*0.95)S.Sgtmax=S.Sgimax*0.95;upd()});
  addSlider(ctl,S,'Sgimax',{label:'Max initial S_gi,max',min:0.4,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Sgi',{label:'Reversal point S_gi',min:0.05,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},()=>{if(S.Sgi>S.Sgimax)S.Sgi=S.Sgimax;upd()});
  ctl.append(out2);
  upd();
}
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Contact angle, Amott–Harvey and USBM');plots.classList.add('two');
  const S={th:30,sig:26,r:1000,dsw1:0.20,dsw2:0.10,dso1:0.05,dso2:0.25,A1:3.2,A2:0.8};
  const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'p_c versus contact angle',xmin:0,xmax:180,ymin:-1,ymax:1,xl:'θ through water (deg)',yl:'p_c (psi)'});
  const pB=new Plot(plots,{title:'Wettability index scale',noy:1,xmin:-1,xmax:1,ymin:0,ymax:1,xl:'index (−1 oil-wet to +1 water-wet)',h:150,b:44});
  const cls=t=>t<75?'water-wet':t<=105?'intermediate':'oil-wet';
  function upd(){
    const r=S.r*1e-9,pc=pcYL(S.sig/1000,S.th,r)/PSI_PA,mx=pcYL(S.sig/1000,0,r)/PSI_PA*1.1;
    pA.set({ymin:-mx,ymax:mx}).reset().band(0,75,null,null,{c:'wat',op:.10}).band(75,105,null,null,{c:'ink2',op:.08}).band(105,180,null,null,{c:'gas',op:.12}).hline(0,{c:'ink2',dash:'2 3'})
      .line(linspace(0,180,91).map(t=>[t,pcYL(S.sig/1000,t,r)/PSI_PA]),{c:'accent',w:2.4}).dots([[S.th,pc]],{r:6}).text(6,mx*.86,'water-wet',{c:'wat'}).text(78,mx*.86,'intermediate',{c:'ink2'}).text(118,mx*.86,'oil-wet',{c:'gas'}).draw();
    const Iw=S.dsw1/(S.dsw1+S.dsw2||1),Io=S.dso1/(S.dso1+S.dso2||1),IAH=Iw-Io,us=Math.log10(S.A1/S.A2);
    pB.reset().band(-1,-0.3,0,1,{c:'gas',op:.12}).band(-0.3,0.3,0,1,{c:'ink2',op:.08}).band(0.3,1,0,1,{c:'wat',op:.12})
      .vline(IAH,{c:'accent',w:3,dash:'1 0',label:'Amott–Harvey',dy:14}).vline(clamp(us,-1,1),{c:'oil',w:3,dash:'1 0',label:'USBM',dy:28,anchor:'end'}).draw();
    out.innerHTML=`θ = <b>${S.th}°</b>: ${cls(S.th)}; <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>c</mi></msub></mrow></math></span> = <b>${sci(pc,3)} psi</b>${pc<0?' (negative: water must be forced in)':''}`;
    out2.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>I</mi><mi>w</mi></msub></mrow></math></span> = ${S.dsw1.toFixed(2)}/${(S.dsw1+S.dsw2).toFixed(2)} = <b>${Iw.toFixed(2)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>I</mi><mi>o</mi></msub></mrow></math></span> = <b>${Io.toFixed(2)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>I</mi><mrow><mi>A</mi><mi>H</mi></mrow></msub></mrow></math></span> = <b>${IAH.toFixed(2)}</b> (${IAH>0.3?'water-wet':IAH<-0.3?'oil-wet':'neutral / mixed'})<br>USBM <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mrow><mi>log</mi><mo>⁡</mo></mrow><mn>10</mn></msub><mo stretchy="false">(</mo><msub><mi>A</mi><mn>1</mn></msub><mi mathvariant="normal">/</mi><msub><mi>A</mi><mn>2</mn></msub><mo stretchy="false">)</mo></mrow></math></span> = <b>${us.toFixed(2)}</b> (${us>0.3?'water-wet':us<-0.3?'oil-wet':'near neutral'})`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Contact angle'));
  addSlider(ctl,S,'th',{label:'Contact angle θ',min:0,max:180,step:1,fmt:v=>v+'°'},upd);
  addSlider(ctl,S,'sig',{label:'IFT σ',min:1,max:72,step:1,fmt:v=>v+' mN/m'},upd);
  addSlider(ctl,S,'r',{label:'Throat radius',min:10,max:1e4,log:1,fmt:nmFmt},upd);
  ctl.append(out,h('p',{class:'note',style:'margin:8px 0 0'},'Amott test (pore volumes) and USBM areas'));
  addSlider(ctl,S,'dsw1',{label:'Water imbibes spontaneously',min:0,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'dsw2',{label:'Water forced in',min:0,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'dso1',{label:'Oil imbibes spontaneously',min:0,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'dso2',{label:'Oil forced in',min:0,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'A1',{label:'USBM area A₁',min:0.1,max:10,log:1,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'A2',{label:'USBM area A₂',min:0.1,max:10,log:1,fmt:v=>v.toFixed(2)},upd);
  plots.append(out2);upd();
}
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Capillary-pressure model workbench');plots.classList.add('two');
  const S={Swr:0.20,Snr:0.05,pe:4,lamBC:2,ps:6,lamBA:2,alpha:0.15,n:3,show:{bc:1,ba:1,vg:1},
    pd1:100,G1:0.6,V1:0.6,pd2:3000,G2:0.3,V2:0.35,k:0.001,sig:72};
  const out=h('div',{class:'out'}),out2=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'p_c versus S_w (log scale)',ylog:1,xmin:0,xmax:1,ymin:0.1,ymax:1000,xl:'water saturation S_w',yl:'p_c (psi)'});
  const pB=new Plot(plots,{title:'Thomeer MICP: two pore systems',xlog:1,xmin:1,xmax:1e5,ymin:0,ymax:1,xl:'mercury pressure p_c (psi)',yl:'V_b / bulk volume (fraction)'});
  const pC=new Plot(plots,{title:'TKT threshold versus permeability',xlog:1,ylog:1,xmin:1e-4,xmax:100,ymin:1,ymax:1e4,xl:'permeability k (mD)',yl:'threshold p (psi)'});
  const cols={bc:'accent',ba:'oil',vg:'gas'};
  function upd(){
    const Ss=linspace(S.Swr+0.003,1-S.Snr,160);
    pA.reset().vline(S.Swr,{c:'ink2',label:'S_wr'}).vline(1-S.Snr,{c:'ink2',label:'1−S_nr',anchor:'end'});
    const lg=[];
    if(S.show.bc){pA.line(Ss.map(s=>[s,pcBC(Se_(s,S.Swr,S.Snr),S.pe,S.lamBC)]),{c:cols.bc,w:2.4});lg.push({c:cols.bc,l:'Brooks–Corey'})}
    if(S.show.ba){pA.line(Ss.map(s=>[s,pcBA(Se_(s,S.Swr,S.Snr),S.ps,S.lamBA)]),{c:cols.ba,w:2.4});lg.push({c:cols.ba,l:'Bentsen–Anli'})}
    if(S.show.vg){pA.line(Ss.map(s=>[s,pcVG(Se_(s,S.Swr,S.Snr),S.alpha,S.n)]),{c:cols.vg,w:2.4});lg.push({c:cols.vg,l:'van Genuchten'})}
    pA.legend(lg).draw();
    const ps=logspace(1,1e5,160);
    pB.set({ymax:Math.max(0.2,(S.V1+S.V2)*1.1)}).reset().line(ps.map(p=>[p,thomeer(p,S.pd1,S.G1,S.V1)+thomeer(p,S.pd2,S.G2,S.V2)]),{c:'accent',w:2.6})
      .line(ps.map(p=>[p,thomeer(p,S.pd1,S.G1,S.V1)]),{c:'oil',dash:'4 3'}).line(ps.map(p=>[p,thomeer(p,S.pd2,S.G2,S.V2)]),{c:'gas',dash:'4 3'})
      .vline(S.pd1,{c:'oil',label:'p_d1'}).vline(S.pd2,{c:'gas',label:'p_d2'}).legend([{c:'accent',l:'total'},{c:'oil',l:'system 1'},{c:'gas',l:'system 2'}]).draw();
    const ks=logspace(1e-4,100,40);
    pC.reset().line(ks.map(k=>[k,tkt(S.sig,k)]),{c:'accent',w:2.4}).line(ks.map(k=>[k,tkt(26,k)]),{c:'ink2',dash:'4 3'}).dots([[S.k,tkt(S.sig,S.k)]],{r:6}).legend([{c:'accent',l:'σ = slider'},{c:'ink2',l:'σ = 26'}]).draw();
    out.innerHTML=`BC slope on a log–log plot: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mo>−</mo><mn>1</mn><mi mathvariant="normal">/</mi><mi>λ</mi></mrow></math></span> = <b>${(-1/S.lamBC).toFixed(2)}</b>; van Genuchten <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>m</mi><mi>n</mi></mrow></math></span> ≈ <b>${((1-1/S.n)*S.n).toFixed(2)}</b> (compare with <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>λ</mi></mrow></math></span>)<br>BA: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>c</mi></msub><mo stretchy="false">(</mo><msub><mi>S</mi><mi>e</mi></msub><mo lspace="0em" rspace="0em">=</mo><mn>1</mn><mo stretchy="false">)</mo></mrow></math></span> = 0, slope at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>e</mi></msub><mo>=</mo><mn>1</mn></mrow></math></span> = <b>${(-S.ps/S.lamBA).toFixed(2)}</b> psi`;
    out2.innerHTML=`TKT threshold at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>k</mi></mrow></math></span> = ${S.k.toPrecision(2)} mD, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>σ</mi></mrow></math></span> = ${S.sig.toFixed(0)} dyn/cm: <b>${sci(tkt(S.sig,S.k),3)} psi</b>`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Saturation endpoints and models'));
  const chips=h('div',{class:'chipset'});[['bc','Brooks–Corey'],['ba','Bentsen–Anli'],['vg','van Genuchten']].forEach(([k,n])=>{const c=h('input',{type:'checkbox'});c.checked=true;c.addEventListener('change',()=>{S.show[k]=c.checked?1:0;upd()});chips.append(h('label',{},c,h('i',{style:'background:'+col(cols[k])}),n))});ctl.append(chips);
  addSlider(ctl,S,'Swr',{label:'S_wr',min:0,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Snr',{label:'S_nr',min:0,max:0.3,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'pe',{label:'BC p_e',min:0.5,max:50,log:1,fmt:v=>v.toPrecision(2)+' psi'},upd);
  addSlider(ctl,S,'lamBC',{label:'BC λ',min:0.3,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'ps',{label:'BA p*',min:0.5,max:50,log:1,fmt:v=>v.toPrecision(2)+' psi'},upd);
  addSlider(ctl,S,'lamBA',{label:'BA λ',min:0.3,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'alpha',{label:'vG α',min:0.01,max:2,log:1,fmt:v=>v.toPrecision(2)+' /psi'},upd);
  addSlider(ctl,S,'n',{label:'vG n',min:1.2,max:8,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out,h('p',{class:'note',style:'margin:8px 0 0'},'Thomeer and TKT'));
  addSlider(ctl,S,'pd1',{label:'Thomeer p_d1',min:5,max:1000,log:1,fmt:v=>v.toPrecision(3)+' psi'},upd);
  addSlider(ctl,S,'G1',{label:'Thomeer G₁',min:0.05,max:3,log:1,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'pd2',{label:'Thomeer p_d2',min:100,max:5e4,log:1,fmt:v=>v.toPrecision(3)+' psi'},upd);
  addSlider(ctl,S,'G2',{label:'Thomeer G₂',min:0.05,max:3,log:1,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'k',{label:'TKT k',min:1e-4,max:100,log:1,fmt:v=>v.toPrecision(2)+' mD'},upd);
  addSlider(ctl,S,'sig',{label:'TKT σ',min:10,max:72,step:1,fmt:v=>v+' dyn/cm'},upd);
  plots.append(out,out2);upd();
}
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','Leverett J-function: lab to field (Example 1 data)');plots.classList.add('two');
  const S={k:24,phi:0.135,sig:26,cos:1,Swr:0.10,fit:false};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Capillary pressure: lab and estimated field',xmin:0,xmax:1,ymin:0,ymax:250,xl:'water saturation S_w',yl:'p_c (psi)'});
  const pB=new Plot(plots,{title:'Dimensionless J(S_w)',xmin:0,xmax:1,ymin:0,ymax:26,xl:'water saturation S_w',yl:'J'});
  const Sw=LEV.Sw,J=LEV.pc.map(p=>Jfun(p,37,0.15,26));
  function bcFit(){ // ln J = ln je - (1/lam) ln Se, linear LS
    const xs=[],ys=[];Sw.forEach((s,i)=>{const Se=(s-S.Swr)/(1-S.Swr);if(Se>0){xs.push(Math.log(Se));ys.push(Math.log(J[i]))}});
    const n=xs.length,mx=xs.reduce((a,b)=>a+b,0)/n,my=ys.reduce((a,b)=>a+b,0)/n;let sxy=0,sxx=0;xs.forEach((x,i)=>{sxy+=(x-mx)*(ys[i]-my);sxx+=(x-mx)**2});
    const sl=sxy/sxx,ic=my-sl*mx;let sse=0;xs.forEach((x,i)=>{sse+=(ys[i]-(ic+sl*x))**2});return{je:Math.exp(ic),lam:-1/sl,sse};
  }
  function upd(){
    const fld=LEV.pc.map((p,i)=>pcFromJ(J[i],S.k,S.phi,S.sig,S.cos));
    const pmax=Math.max(250,Math.max(...fld)*1.1);
    pA.set({ymax:pmax}).reset().line(Sw.map((s,i)=>[s,LEV.pc[i]]),{c:'ink2',w:2}).dots(Sw.map((s,i)=>[s,LEV.pc[i]]),{c:'ink2',r:3.5}).line(Sw.map((s,i)=>[s,fld[i]]),{c:'accent',w:2.4,dash:'6 3'}).dots(Sw.map((s,i)=>[s,fld[i]]),{c:'accent',r:3.5});
    pB.reset().line(Sw.map((s,i)=>[s,J[i]]),{c:'oil',w:2.4}).dots(Sw.map((s,i)=>[s,J[i]]),{c:'oil',r:3.5});
    const lg=[{c:'ink2',l:'laboratory'},{c:'accent',l:'field (scaled)',dash:'6 3'}];
    let fitTxt='';
    if(S.fit){const f=bcFit(),sg=linspace(S.Swr+0.01,0.99,80),peLab=f.je*S.sig*1/(JOF*Math.sqrt(37/0.15)),peFld=f.je*S.sig*S.cos/(JOF*Math.sqrt(S.k/S.phi));
      pB.line(sg.map(s=>[s,f.je*Math.pow((s-S.Swr)/(1-S.Swr),-1/f.lam)]),{c:'gas',w:2});
      pA.line(sg.map(s=>[s,peLab*Math.pow((s-S.Swr)/(1-S.Swr),-1/f.lam)]),{c:'gas',w:2});lg.push({c:'gas',l:'Brooks–Corey fit (lab)'});
      fitTxt=`<br>Brooks–Corey fit (<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>w</mi><mi>r</mi></mrow></msub></mrow></math></span> = ${S.Swr.toFixed(2)}): <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>λ</mi></mrow></math></span> = <b>${f.lam.toFixed(2)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>J</mi><mi>e</mi></msub></mrow></math></span> = ${f.je.toFixed(2)}, lab <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>e</mi></msub></mrow></math></span> = <b>${peLab.toFixed(1)}</b> psi, field <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>p</mi><mi>e</mi></msub></mrow></math></span> = <b>${peFld.toFixed(1)}</b> psi; log misfit ${f.sse.toFixed(3)}`}
    pA.legend(lg).draw();pB.draw();
    const fac=Math.sqrt(37/0.15)/Math.sqrt(S.k/S.phi)*(S.sig*S.cos)/26;
    out.innerHTML=`field <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msqrt><mrow><mi>k</mi><mi mathvariant="normal">/</mi><mi>ϕ</mi></mrow></msqrt></mrow></math></span> = <b>${Math.sqrt(S.k/S.phi).toFixed(2)}</b> (lab 15.71)<br>field p_c = lab p_c × <b>${fac.toFixed(3)}</b><br>at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>w</mi></msub></mrow></math></span> = 0.146: <b>${fld[0].toFixed(1)}</b> psi (lab ${LEV.pc[0].toFixed(1)}); at 0.791: <b>${fld[7].toFixed(2)}</b> psi`+fitTxt;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Reservoir properties (the lab core is fixed at k = 37 mD, φ = 0.15, σ cos θ = 26)'));
  addPresets(ctl,[{name:'Field layer',k:24,phi:0.135,sig:26,cos:1},{name:'Same as lab',k:37,phi:0.15,sig:26,cos:1},{name:'Tight',k:2,phi:0.08,sig:26,cos:1}],p=>{sl.k.set(p.k);sl.phi.set(p.phi);sl.sig.set(p.sig);sl.cos.set(p.cos);upd()});
  const sl={};
  sl.k=addSlider(ctl,S,'k',{label:'Field permeability',min:0.1,max:1000,log:1,fmt:v=>v.toPrecision(3)+' mD'},upd);
  sl.phi=addSlider(ctl,S,'phi',{label:'Field porosity',min:0.03,max:0.35,step:0.005,fmt:v=>v.toFixed(3)},upd);
  sl.sig=addSlider(ctl,S,'sig',{label:'Field IFT σ',min:1,max:72,step:1,fmt:v=>v+' dyn/cm'},upd);
  sl.cos=addSlider(ctl,S,'cos',{label:'cos θ',min:0.1,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addCheck(ctl,'l5fit','Fit Brooks–Corey to J',false,v=>{S.fit=v;upd()});
  addSlider(ctl,S,'Swr',{label:'Fit S_wr (data stop at 0.146)',min:0,max:0.14,step:0.005,fmt:v=>v.toFixed(3)},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: set σ cos θ to 13 and permeability to 6 mD, then predict the field p_c at S_w = 0.3 before reading the output.'));
  upd();
}

