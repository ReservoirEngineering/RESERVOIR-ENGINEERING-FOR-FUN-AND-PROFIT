/* ============ LABS 10-12 ============ */
function lab10(root){
  const{ctl,plots}=shell(root,'Lab 10','Pseudopressure builder and gas IPR (Example 5 defaults)');plots.classList.add('two');
  const S={T:218,gam:0.78,pe:3000,pwf:1000,k:0.1,h:50,re:1500,rw:0.365,s:0,pmax:7000};
  const out=h('div',{class:'out'}),tb=h('div');
  const pA=new Plot(plots,{title:'Integrand 2p/(μz) and the two shortcuts',xmin:0,xmax:7000,ymin:0,ymax:4e5,xl:'pressure p (psia)',yl:'2p/(μ z)  (psi/cp)'});
  const pB=new Plot(plots,{title:'Pseudopressure m(p)',xmin:0,xmax:7000,ymin:0,ymax:2.2e9,xl:'pressure p (psia)',yl:'m(p) (psi²/cp)',yf:v=>(v/1e9).toFixed(1)+'G'});
  const pC=new Plot(plots,{title:'Inflow performance: three methods',xmin:0,xmax:3000,ymin:0,ymax:1,xl:'flowing pressure p_wf (psia)',yl:'q (Mscf/d)'});
  function upd(){
    const T=mTable(S.T,S.gam,S.pmax,350),TR=S.T+459.67,gp=p=>gasProps(p,S.T,S.gam),lg=Math.log(S.re/S.rw)-0.75+S.s;
    const qm=pw=>S.k*S.h*(mAt(T,S.pe)-mAt(T,pw))/(1422*TR*lg);
    const pbar=pw=>(S.pe+pw)/2,gb=pw=>gp(pbar(pw));
    const q2=pw=>{const g=gb(pw);return S.k*S.h*(S.pe**2-pw**2)/(1422*TR*lg*g.mu*g.z)};
    const ql=pw=>{const g=gp(S.pe);return S.k*S.h*2*S.pe/(g.mu*g.z)*(S.pe-pw)/(1422*TR*lg)};
    const gmax=Math.max(...T.g)*1.1,ps=T.p;
    const lin0=gb(S.pwf),gl=gp(S.pe).g,gq=lin0.g;
    pA.set({xmax:S.pmax,ymax:gmax}).reset().area(ps.filter(p=>p>=S.pwf&&p<=S.pe).map(p=>[p,gp(p).g]),0,{c:'accent',op:.18}).line(ps.map((p,i)=>[p,T.g[i]]),{c:'accent',w:2.4})
      .line(ps.map(p=>[p,gq*p/pbar(S.pwf)]),{c:'oil',dash:'4 3',w:1.6}).line(ps.map(p=>[p,p*p*0+gl]),{c:'gas',dash:'6 3',w:1.6}).vline(S.pwf,{c:'ink2',label:'p_wf'}).vline(S.pe,{c:'ink2',label:'p_e',anchor:'end'})
      .legend([{c:'accent',l:'your calculation'},{c:'gas',l:'linear: μz held at p_e'},{c:'oil',l:'p²: μz held at mean p'}]).draw();
    pB.set({xmax:S.pmax,ymax:T.m[T.m.length-1]*1.05}).reset().line(ps.map((p,i)=>[p,T.m[i]]),{c:'accent',w:2.4})
      .dots([[S.pe,mAt(T,S.pe)],[S.pwf,mAt(T,S.pwf)]],{c:'gas',r:5}).legend([{c:'accent',l:'your calculation'}]).draw();
    const pws=linspace(14.7,S.pe,50),qa=pws.map(p=>[p,qm(p)]),qmax=qa[0][1]*1.05;
    pC.set({xmax:S.pe,ymax:qmax}).reset().line(qa,{c:'accent',w:2.6}).line(pws.map(p=>[p,q2(p)]),{c:'oil',w:2,dash:'5 3'}).line(pws.map(p=>[p,ql(p)]),{c:'gas',w:2,dash:'2 3'}).dots([[S.pwf,qm(S.pwf)]],{r:6})
      .legend([{c:'accent',l:'pseudopressure'},{c:'oil',l:'p²'},{c:'gas',l:'linear Δp'}]).draw();
    const a=qm(S.pwf),b=q2(S.pwf),c=ql(S.pwf),e=x=>(100*(x-a)/a).toFixed(1)+'%';
    tb.innerHTML='<table class="tbl"><thead><tr><th>Method</th><th>q (Mscf/d)</th><th>error vs m(p)</th></tr></thead><tbody>'+
      `<tr><td>Pseudopressure</td><td>${a.toFixed(1)}</td><td>reference</td></tr><tr><td>p² (μz at mean p)</td><td>${b.toFixed(1)}</td><td>${e(b)}</td></tr><tr><td>Linear Δp (μz at p_e)</td><td>${c.toFixed(1)}</td><td>${e(c)}</td></tr></tbody></table>`;
    const m3=mAt(mTable(218,0.78,7000,350),3000);
    out.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>m</mi><mo stretchy="false">(</mo><msub><mi>p</mi><mi>e</mi></msub><mo stretchy="false">)</mo></mrow></math></span> = <b>${sci(mAt(T,S.pe),4)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>m</mi><mo stretchy="false">(</mo><msub><mi>p</mi><mrow><mi>w</mi><mi>f</mi></mrow></msub><mo stretchy="false">)</mo></mrow></math></span> = <b>${sci(mAt(T,S.pwf),4)}</b> psi²/cp<br>z(p̄) = ${gb(S.pwf).z.toFixed(3)}, μ(p̄) = ${gb(S.pwf).mu.toFixed(4)} cP<br>At 3000 psia, 218°F, γ = 0.78: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>m</mi></mrow></math></span> = ${sci(m3,3)} psi²/cp.`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Gas and reservoir'));
  addSlider(ctl,S,'T',{label:'Temperature',min:100,max:350,step:1,fmt:v=>v+' °F'},upd);
  addSlider(ctl,S,'gam',{label:'Gas gravity γ_g',min:0.55,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'pe',{label:'Boundary pressure p_e',min:500,max:7000,step:50,fmt:v=>v+' psia'},()=>{if(S.pwf>S.pe-100){S.pwf=S.pe-100;sl.pwf.set(S.pwf)}upd()});
  const sl={};sl.pwf=addSlider(ctl,S,'pwf',{label:'Flowing pressure p_wf',min:100,max:6900,step:50,fmt:v=>v+' psia'},()=>{if(S.pwf>S.pe-100){S.pwf=S.pe-100;sl.pwf.set(S.pwf)}upd()});
  addSlider(ctl,S,'k',{label:'Permeability k',min:0.0001,max:100,log:1,fmt:v=>fmtPerm(v)},upd);
  addSlider(ctl,S,'h',{label:'Thickness h',min:5,max:300,log:1,fmt:v=>v.toFixed(0)+' ft'},upd);
  addSlider(ctl,S,'s',{label:'Skin s',min:-4,max:30,step:0.5,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out);plots.append(tb);upd();
}
const MODELS={corey:{n:'Corey',c:'accent',f:coreyW},bcb:{n:'Brooks–Corey/Burdine',c:'oil',f:bcb},chi:{n:'Chierici',c:'gas',f:chierici},vgm:{n:'van Genuchten–Mualem',c:'warn',f:vgm}};
function coreyW(P,Sw){return corey(P,Sw)}
function lab11a(root){
  const{ctl,plots}=shell(root,'Lab 11a','Relative-permeability model workbench');plots.classList.add('two');
  const S={Swir:0.25,Sorw:0.30,kro0:0.85,krw0:0.25,nw:2.6,no:2.1,lam:2,Aw:0.6,Bw:0.8,Ao:0.5,Bo:0.9,n:3,muw:0.5,muo:2,show:{corey:1,bcb:1,chi:0,vgm:0}};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Relative permeability (linear)',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'k_r'});
  const pB=new Plot(plots,{title:'Relative permeability (semilog)',ylog:1,xmin:0,xmax:1,ymin:1e-4,ymax:1,xl:'water saturation S_w',yl:'k_r'});
  const pC=new Plot(plots,{title:'Fractional flow of water',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'f_w'});
  function upd(){
    const Ss=linspace(S.Swir,1-S.Sorw,120);pA.reset();pB.reset();pC.reset();const lg=[],txt=[];
    Object.entries(MODELS).forEach(([k,m])=>{if(!S.show[k])return;const ev=s=>m.f(S,s);
      pA.line(Ss.map(s=>[s,ev(s).krw]),{c:m.c,w:2.4}).line(Ss.map(s=>[s,ev(s).kro]),{c:m.c,w:2.4,dash:'6 3'});
      pB.line(Ss.map(s=>[s,ev(s).krw]),{c:m.c,w:2.4}).line(Ss.map(s=>[s,ev(s).kro]),{c:m.c,w:2.4,dash:'6 3'});
      pC.line(Ss.map(s=>[s,fw(ev(s).krw,ev(s).kro,S.muw,S.muo)]),{c:m.c,w:2.4});lg.push({c:m.c,l:m.n});
      let lo=S.Swir+0.001,hi=1-S.Sorw-0.001;for(let i=0;i<50;i++){const mid=(lo+hi)/2;ev(mid).krw<ev(mid).kro?lo=mid:hi=mid}txt.push(`${m.n}: crossover <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>w</mi></msub></mrow></math></span> = <b>${((lo+hi)/2).toFixed(3)}</b>`)});
    pA.legend(lg.concat([{c:'ink2',l:'solid k_rw, dashed k_ro',dash:'6 3'}])).draw();pB.draw();pC.draw();
    const M=(S.krw0/S.muw)/(S.kro0/S.muo);
    out.innerHTML=txt.join('<br>')+`<br>endpoint mobility ratio <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>M</mi></mrow></math></span> = (<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msubsup><mi>k</mi><mrow><mi>r</mi><mi>w</mi></mrow><mn>0</mn></msubsup><mi mathvariant="normal">/</mi><msub><mi>μ</mi><mi>w</mi></msub></mrow></math></span>)/(<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msubsup><mi>k</mi><mrow><mi>r</mi><mi>o</mi></mrow><mn>0</mn></msubsup><mi mathvariant="normal">/</mi><msub><mi>μ</mi><mi>o</mi></msub></mrow></math></span>) = <b>${M.toFixed(2)}</b> (${M>1?'unfavorable':'favorable'})`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Models shown'));
  const chips=h('div',{class:'chipset'});Object.entries(MODELS).forEach(([k,m])=>{const c=h('input',{type:'checkbox'});c.checked=!!S.show[k];c.addEventListener('change',()=>{S.show[k]=c.checked?1:0;upd()});chips.append(h('label',{},c,h('i',{style:'background:'+col(m.c)}),m.n))});ctl.append(chips);
  addSlider(ctl,S,'Swir',{label:'S_wir',min:0.05,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Sorw',{label:'S_orw',min:0.05,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'kro0',{label:'k_ro⁰',min:0.3,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'krw0',{label:'k_rw⁰',min:0.05,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'nw',{label:'Corey n_w',min:1,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'no',{label:'Corey n_o',min:1,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'lam',{label:'Brooks–Corey λ',min:0.3,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'Aw',{label:'Chierici A_w',min:0.1,max:3,step:0.05,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Bw',{label:'Chierici B_w',min:0.2,max:3,step:0.05,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Ao',{label:'Chierici A_o',min:0.1,max:3,step:0.05,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Bo',{label:'Chierici B_o',min:0.2,max:3,step:0.05,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'n',{label:'van Genuchten n',min:1.3,max:8,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'muw',{label:'Water viscosity',min:0.2,max:2,step:0.05,fmt:v=>v.toFixed(2)+' cP'},upd);
  addSlider(ctl,S,'muo',{label:'Oil viscosity',min:0.3,max:100,log:1,fmt:v=>v.toPrecision(2)+' cP'},upd);
  ctl.append(out);plots.append();upd();
}
function lab11b(root){
  const{ctl,plots}=shell(root,'Lab 11b','Fitting Corey exponents to SCAL data (Example 8)');plots.classList.add('two');
  const S={nw:2,no:2};const use=[1,1,1,1,1,1];
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Data and fitted curves',xmin:0.25,xmax:0.7,ymin:0,ymax:1,xl:'water saturation S_w',yl:'k_r'});
  const pB=new Plot(plots,{title:'Log-log view: ln(k_r/k_r⁰) versus ln of normalized saturation',xmin:-4,xmax:0,ymin:-9,ymax:1,xl:'ln S_wn (water)  or  ln(1−S_wn) (oil)',yl:'ln(k_r / k_r⁰)'});
  const sl={};
  function upd(){
    const D=SCAL,fit=coreyFit(D,use),P={Swir:D.Swir,Sorw:D.Sorw,kro0:D.kro0,krw0:D.krw0,nw:S.nw,no:S.no},Ss=linspace(D.Swir,1-D.Sorw,100);
    pA.reset().line(Ss.map(s=>[s,corey(P,s).krw]),{c:'accent',w:2.4}).line(Ss.map(s=>[s,corey(P,s).kro]),{c:'gas',w:2.4}).dots(D.Sw.map((s,i)=>[s,D.krw[i]]),{c:'accent',r:4.5}).dots(D.Sw.map((s,i)=>[s,D.kro[i]]),{c:'gas',r:4.5})
      .legend([{c:'accent',l:'water'},{c:'gas',l:'oil'}]).draw();
    const wp=[],op=[];let sw=0,so=0;fit.rows.forEach((r,i)=>{if(r.okw){wp.push([r.xw,r.yw]);sw+=(r.yw-S.nw*r.xw)**2}if(r.oko){op.push([r.xo,r.yo]);so+=(r.yo-S.no*r.xo)**2}});
    pB.reset().line([[-4,-4*S.nw],[0,0]],{c:'accent',w:2}).line([[-4,-4*S.no],[0,0]],{c:'gas',w:2}).dots(wp,{c:'accent',r:5}).dots(op,{c:'gas',r:5}).hline(0,{c:'ink2',dash:'2 3'}).draw();
    out.innerHTML=`using ${use.filter(Boolean).length} of 6 points<br>manual: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>n</mi><mi>w</mi></msub></mrow></math></span> = ${S.nw.toFixed(2)} (SSE ${sw.toFixed(3)}), <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>n</mi><mi>o</mi></msub></mrow></math></span> = ${S.no.toFixed(2)} (SSE ${so.toFixed(3)})<br>least squares (through the origin): <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>n</mi><mi>w</mi></msub></mrow></math></span> = <b>${fit.nw.toFixed(3)}</b>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>n</mi><mi>o</mi></msub></mrow></math></span> = <b>${fit.no.toFixed(3)}</b>`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Points to include in the fit (S_w values)'));
  const chips=h('div',{class:'chipset'});SCAL.Sw.forEach((s,i)=>{const c=h('input',{type:'checkbox'});c.checked=true;c.addEventListener('change',()=>{use[i]=c.checked?1:0;upd()});chips.append(h('label',{},c,s.toFixed(3)))});ctl.append(chips);
  sl.nw=addSlider(ctl,S,'nw',{label:'Manual n_w',min:1,max:5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  sl.no=addSlider(ctl,S,'no',{label:'Manual n_o',min:1,max:5,step:0.01,fmt:v=>v.toFixed(2)},upd);
  ctl.append(h('button',{type:'button',class:'btn',onclick:()=>{const f=coreyFit(SCAL,use);if(isFinite(f.nw))sl.nw.set(+f.nw.toFixed(2));if(isFinite(f.no))sl.no.set(+f.no.toFixed(2));upd()}},'Set to least-squares fit'),out,
    h('p',{class:'note'},'Try this: uncheck the last point (S_w = 0.680) and watch n_w. Then uncheck the first point and see which exponent is more sensitive.'));
  upd();
}
/* three-phase kr helpers */
function s3params(S){
  const Swc=S.Swc,Som=S.Som,Sgr=0,Dw=1-Swc-Som;
  return{Swc,Som,kro0:1,krw0:S.krw0,krg0:S.krg0,
    row:Sw=>Math.pow(clamp01(1-(Sw-Swc)/Dw),S.now),rw:Sw=>S.krw0*Math.pow(clamp01((Sw-Swc)/Dw),S.nw),
    rog:Sg=>Math.pow(clamp01(1-Sg/Dw),S.nog),rg:Sg=>S.krg0*Math.pow(clamp01(Sg/Dw),S.ng)};
}
function lab12a(root){
  const{ctl,plots}=shell(root,'Lab 12a','Stone I and Stone II: three-phase oil relative permeability');plots.classList.add('two');
  const S={Swc:0.2,Som:0.2,krw0:0.3,krg0:0.5,now:2.5,nw:2,nog:2.5,ng:2,Swfix:0.4,mode:'I'};
  const out=h('div',{class:'out'}),tri=h('div',{class:'plot'});
  plots.append(tri);
  const pB=new Plot(plots,{title:'k_ro along a line of constant S_w',xmin:0,xmax:0.8,ymin:0,ymax:1,xl:'gas saturation S_g',yl:'k_ro'});
  function upd(){
    const P=s3params(S),N=40,sz=300/N;let cells='';
    const X=(Sg,So)=>40+(Sg+So/2)*320,Y=So=>330-So*277;
    for(let i=0;i<=N;i++)for(let j=0;j<=N-i;j++){const Sg=i/N,So=j/N,Sw=1-Sg-So;if(Sw<-1e-9)continue;
      let v=stone(P,Sw,Sg,S.mode==='diff'?'I':S.mode);if(S.mode==='diff')v=Math.abs(v-stone(P,Sw,Sg,'II'));
      const op=S.mode==='diff'?Math.min(1,v*4):v;cells+=`<circle cx="${X(Sg,So).toFixed(1)}" cy="${Y(So).toFixed(1)}" r="${(sz*0.62).toFixed(1)}" style="fill:${S.mode==='diff'?'var(--warn)':'var(--accent)'};opacity:${(0.06+0.94*op).toFixed(3)}"/>`}
    const lab=`<text x="40" y="350">S_w = 1</text><text x="318" y="350">S_g = 1</text><text x="172" y="42">S_o = 1</text>`;
    tri.innerHTML=`<div class="pt">Ternary map: ${S.mode==='I'?'Stone I':S.mode==='II'?'Stone II':'|Stone I − Stone II|'}</div><svg viewBox="0 0 400 360" role="img" aria-label="Ternary relative permeability map"><polygon points="40,330 360,330 200,53" style="fill:none;stroke:var(--ink2)"/>${cells}${lab.replace(/<text /g,'<text style="fill:var(--ink2);font:11px var(--f-mono)" ')}</svg>`;
    const Sgs=linspace(0,1-S.Swfix-0.0001,80);
    pB.set({xmax:1-S.Swfix}).reset().line(Sgs.map(g=>[g,stone(P,S.Swfix,g,'I')]),{c:'accent',w:2.4}).line(Sgs.map(g=>[g,stone(P,S.Swfix,g,'II')]),{c:'gas',w:2.4,dash:'6 3'}).legend([{c:'accent',l:'Stone I'},{c:'gas',l:'Stone II'}]).draw();
    const a1=stone(P,0.5,0,'I'),a2=stone(P,0.5,0,'II'),b1=stone(P,S.Swc,0.4,'I'),b2=stone(P,S.Swc,0.4,'II');
    out.innerHTML=`Edge check 1 (no gas, S_w = 0.5): oil–water <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>k</mi><mrow><mi>r</mi><mi>o</mi><mi>w</mi></mrow></msub></mrow></math></span> = ${P.row(0.5).toFixed(4)}; Stone I ${a1.toFixed(4)}; Stone II ${a2.toFixed(4)}<br>Edge check 2 (S_w = S_wc, S_g = 0.4): oil–gas <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>k</mi><mrow><mi>r</mi><mi>o</mi><mi>g</mi></mrow></msub></mrow></math></span> = ${P.rog(0.4).toFixed(4)}; Stone I ${b1.toFixed(4)}; Stone II ${b2.toFixed(4)}<br>At <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>w</mi></msub></mrow></math></span> = ${S.Swfix.toFixed(2)}, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>g</mi></msub></mrow></math></span> = 0.2: Stone I ${stone(P,S.Swfix,0.2,'I').toFixed(4)}, Stone II ${stone(P,S.Swfix,0.2,'II').toFixed(4)} (Stone II can go to zero by subtraction).`;
  }
  ctl.append(h('p',{class:'note',style:'margin:0'},'Map'));
  addSelect(ctl,'l12mode','Show',[['I','Stone I'],['II','Stone II'],['diff','Difference']],'I',v=>{S.mode=v;upd()});
  addSlider(ctl,S,'Swc',{label:'S_wc',min:0.05,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Som',{label:'Residual oil S_om',min:0.05,max:0.4,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'now',{label:'n (oil–water)',min:1,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'nog',{label:'n (oil–gas)',min:1,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'nw',{label:'n_w',min:1,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'ng',{label:'n_g',min:1,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'krw0',{label:'k_rw⁰',min:0.05,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'krg0',{label:'k_rg⁰',min:0.05,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'Swfix',{label:'Slice at S_w',min:0.2,max:0.8,step:0.01,fmt:v=>v.toFixed(2)},()=>{if(S.Swfix<S.Swc+0.01)S.Swfix=S.Swc+0.01;upd()});
  ctl.append(out);upd();
}
function lab12b(root){
  const{ctl,plots}=shell(root,'Lab 12b','Gas hysteresis: Land trapping and a Killough scanning curve');plots.classList.add('two');
  const S={Sgmax:0.8,Sgtmax:0.3,krg0:0.6,ngd:2.2,ngi:3.5,Sgi:0.5};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Gas relative permeability with hysteresis',xmin:0,xmax:1,ymin:0,ymax:1,xl:'gas saturation S_g',yl:'k_rg'});
  function upd(){
    const Cl=landC(S.Sgtmax,S.Sgmax),Sgtb=landT(S.Sgmax,Cl),Sgi=Math.min(S.Sgi,S.Sgmax*0.98);
    const drain=g=>S.krg0*Math.pow(clamp01(g/S.Sgmax),S.ngd),imb=g=>g<=Sgtb?0:S.krg0*Math.pow(clamp01((g-Sgtb)/(S.Sgmax-Sgtb)),S.ngi);
    const P={Sgtmax:S.Sgtmax,Sgmax:S.Sgmax,Cl,drain,imb},Sgt=landT(Sgi,Cl);
    const dr=linspace(0,S.Sgmax,100),im=linspace(Sgtb,S.Sgmax,80),sc=linspace(Sgt,Sgi,60);
    pA.set({xmax:Math.min(1,S.Sgmax*1.15),ymax:S.krg0*1.15}).reset().line(dr.map(g=>[g,drain(g)]),{c:'accent',w:2.4}).line(im.map(g=>[g,imb(g)]),{c:'oil',w:2.4,dash:'6 3'}).line(sc.map(g=>[g,killough(P,g,Sgi)]),{c:'gas',w:2.8})
      .dots([[Sgi,drain(Sgi)]],{c:'gas',r:6}).vline(Sgt,{c:'warn',label:'S_gt',dy:14}).vline(Sgtb,{c:'ink2',label:'S_gt,max',dy:28,anchor:'end'}).legend([{c:'accent',l:'drainage'},{c:'oil',l:'bounding imbibition',dash:'6 3'},{c:'gas',l:'scanning (Killough)'}]).draw();
    out.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>C</mi></mrow></math></span> = <b>${Cl.toFixed(3)}</b>; reversal at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>g</mi><mi>i</mi></mrow></msub></mrow></math></span> = ${Sgi.toFixed(2)} traps <b>${Sgt.toFixed(3)}</b><br>flowing gas stops at <b>${Sgt.toFixed(3)}</b>; at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>g</mi></msub></mrow></math></span> = ${(Sgt+Sgi)/2>0?((Sgt+Sgi)/2).toFixed(3):''} the scanning <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>k</mi><mrow><mi>r</mi><mi>g</mi></mrow></msub></mrow></math></span> = <b>${killough(P,(Sgt+Sgi)/2,Sgi).toFixed(4)}</b> (drainage would give ${drain((Sgt+Sgi)/2).toFixed(4)})`;
  }
  addSlider(ctl,S,'Sgmax',{label:'Max gas S_g,max',min:0.4,max:0.95,step:0.01,fmt:v=>v.toFixed(2)},()=>{if(S.Sgtmax>S.Sgmax*0.9)S.Sgtmax=S.Sgmax*0.9;upd()});
  addSlider(ctl,S,'Sgtmax',{label:'Max trapped S_gt,max',min:0.05,max:0.5,step:0.01,fmt:v=>v.toFixed(2)},()=>{if(S.Sgtmax>S.Sgmax*0.9)S.Sgtmax=S.Sgmax*0.9;upd()});
  addSlider(ctl,S,'Sgi',{label:'Reversal S_gi',min:0.1,max:0.9,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'krg0',{label:'k_rg⁰',min:0.1,max:1,step:0.01,fmt:v=>v.toFixed(2)},upd);
  addSlider(ctl,S,'ngd',{label:'Drainage exponent',min:1,max:5,step:0.1,fmt:v=>v.toFixed(1)},upd);
  addSlider(ctl,S,'ngi',{label:'Imbibition exponent',min:1,max:6,step:0.1,fmt:v=>v.toFixed(1)},upd);
  ctl.append(out,h('p',{class:'note'},'Try this: move the reversal point toward S_g,max, then back toward zero. The scanning curve collapses onto the drainage curve, then flattens and closes.'));
  upd();
}
const WET={
  ww:{n:'Strongly water-wet',Swir:0.22,Sorw:0.22,krw0:0.12,kro0:0.9,nw:4,no:1.6},
  mix:{n:'Mixed-wet',Swir:0.15,Sorw:0.18,krw0:0.35,kro0:0.9,nw:2.5,no:2.5},
  ow:{n:'Strongly oil-wet',Swir:0.10,Sorw:0.08,krw0:0.7,kro0:0.8,nw:1.6,no:4}
};
function lab12c(root){
  const{ctl,plots}=shell(root,'Lab 12c','Wettability and interfacial tension (supplementary, qualitative)');plots.classList.add('two');
  const S={type:'ww',sig:30};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Relative permeability',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'k_r'});
  const pB=new Plot(plots,{title:'Fractional flow (μ_o/μ_w = 4)',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'f_w'});
  const PM=type=>{const W=WET[type],f=clamp(Math.log10(30/S.sig)/3,0,1);
    return{Swir:W.Swir*(1-0.5*f),Sorw:W.Sorw*(1-f),krw0:W.krw0+(0.95-W.krw0)*0.6*f,kro0:W.kro0+(1-W.kro0)*0.6*f,nw:1+(W.nw-1)*(1-f),no:1+(W.no-1)*(1-f)}};
  function cross(P){let lo=P.Swir+1e-3,hi=1-P.Sorw-1e-3;for(let i=0;i<50;i++){const m=(lo+hi)/2;corey(P,m).krw<corey(P,m).kro?lo=m:hi=m}return(lo+hi)/2}
  function upd(){
    pA.reset();pB.reset();const lg=[],cols={ww:'wat',mix:'gas',ow:'oil'},txt=[];
    Object.keys(WET).forEach(t=>{const P=PM(t),Ss=linspace(P.Swir,1-P.Sorw,100),on=t===S.type,w=on?3:1.4,op=on?1:0.45;
      pA.line(Ss.map(s=>[s,corey(P,s).krw]),{c:cols[t],w,op}).line(Ss.map(s=>[s,corey(P,s).kro]),{c:cols[t],w,dash:'6 3',op});
      pB.line(Ss.map(s=>[s,fw(corey(P,s).krw,corey(P,s).kro,1,4)]),{c:cols[t],w,op});lg.push({c:cols[t],l:WET[t].n});
      txt.push(`${on?'<b>':''}${WET[t].n}: <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>w</mi><mi>i</mi><mi>r</mi></mrow></msub></mrow></math></span> ${P.Swir.toFixed(2)}, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mrow><mi>o</mi><mi>r</mi><mi>w</mi></mrow></msub></mrow></math></span> ${P.Sorw.toFixed(2)}, crossover <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msub><mi>S</mi><mi>w</mi></msub></mrow></math></span> = ${cross(P).toFixed(2)}${on?'</b>':''}`)});
    pA.legend(lg).draw();pB.draw();
    out.innerHTML=txt.join('<br>')+`<br>σ = ${S.sig.toFixed(S.sig<1?3:1)} mN/m (${S.sig<1?'strong capillary-number effect':'conventional waterflood'})`;
  }
  addSelect(ctl,'l12wet','Highlight',Object.keys(WET).map(k=>[k,WET[k].n]),'ww',v=>{S.type=v;upd()});
  addSlider(ctl,S,'sig',{label:'Interfacial tension σ',min:0.01,max:50,log:1,fmt:v=>v.toPrecision(2)+' mN/m'},upd);
  ctl.append(out,h('p',{class:'note'},'Curves are generic Corey-type illustrations of the usual trends: wetting phase kr is low and curved, the crossover moves right in water-wet rock and left in oil-wet rock, and low IFT straightens the curves and shrinks the residual. Use measured data for any real field.'));
  upd();
}
function lab12d(root){
  const{ctl,plots}=shell(root,'Lab 12d','Layered media: arithmetic versus harmonic averaging (Example 7 defaults)');plots.classList.add('two');
  const S={k1:1,k2:0.1,k3:20,k4:5,h1:20,h2:10,h3:30,h4:10};
  const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Layer stack (width = permeability)',xlog:1,xmin:0.05,xmax:50,ymin:0,ymax:70,xl:'permeability (mD)',yl:'depth (m)'});
  const pB=new Plot(plots,{title:'Flow capacity (Lorenz) curve',xmin:0,xmax:1,ymin:0,ymax:1,xl:'cumulative thickness fraction',yl:'cumulative kh fraction'});
  function upd(){
    const k=[S.k1,S.k2,S.k3,S.k4],hh=[S.h1,S.h2,S.h3,S.h4],L=laminated(k,hh);let z=0;pA.set({ymax:L.H});
    pA.reset();const cs=['wat','gas','oil','accent'];k.forEach((ki,i)=>{pA.band(0.05,ki,z,z+hh[i],{c:cs[i],op:.35}).text(0.06,z+hh[i]/2,`layer ${i+1}: ${ki} mD, ${hh[i]} m`,{c:'ink'});z+=hh[i]});
    pA.vline(L.par,{c:'accent',label:'k∥',dy:14}).vline(L.perp,{c:'warn',label:'k⊥',dy:28}).draw();
    const ord=k.map((ki,i)=>i).sort((a,b)=>k[b]-k[a]);let ch=0,ck=0;const tot=k.reduce((a,ki,i)=>a+ki*hh[i],0),pts=[[0,0]];ord.forEach(i=>{ch+=hh[i]/L.H;ck+=k[i]*hh[i]/tot;pts.push([ch,ck])});
    pB.reset().line([[0,0],[1,1]],{c:'ink2',dash:'3 3'}).line(pts,{c:'accent',w:2.4}).dots(pts,{r:4}).draw();
    out.innerHTML=`<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>H</mi></mrow></math></span> = ${L.H.toFixed(0)} m<br><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msup><mi>k</mi><mo lspace="0em" rspace="0em">∥</mo></msup></mrow></math></span> = <b>${L.par.toFixed(2)} mD</b> (arithmetic), <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msup><mi>k</mi><mo lspace="0em" rspace="0em">⊥</mo></msup></mrow></math></span> = <b>${L.perp.toFixed(2)} mD</b> (harmonic)<br>anisotropy <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><msup><mi>k</mi><mo lspace="0em" rspace="0em">∥</mo></msup><mi mathvariant="normal">/</mi><msup><mi>k</mi><mo lspace="0em" rspace="0em">⊥</mo></msup></mrow></math></span> = <b>${(L.par/L.perp).toFixed(1)}</b>; the best layer holds ${(100*20*30/tot).toFixed(0)}% of the flow capacity at the defaults`;
  }
  [1,2,3,4].forEach(i=>{addSlider(ctl,S,'k'+i,{label:`Layer ${i} permeability`,min:0.01,max:100,log:1,fmt:v=>v.toPrecision(2)+' mD'},upd);addSlider(ctl,S,'h'+i,{label:`Layer ${i} thickness`,min:1,max:50,step:1,fmt:v=>v+' m'},upd)});
  ctl.append(out,h('p',{class:'note'},'Try this: raise layer 2 from 0.1 to 1 mD. Which average moves a lot, and which barely moves?'));
  upd();
}

