/* ============ LABS 1-4 ============ */
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3),f4=v=>f0(v,4);
const pc0=v=>f0(100*v,0)+'%',pc1=v=>f0(100*v,1)+'%';
const WFPRE={
  table:{name:'Table case',v:{Swi:0.2,Sor:0.2,nw:1.5,no:1.5,krwm:1,krom:1,muw:1,muo:2.01,alpha:0}},
  appx:{name:'End points 0.4 and 0.9',v:{Swi:0.2,Sor:0.2,nw:1.5,no:1.5,krwm:0.4,krom:0.9,muw:1,muo:2.01,alpha:0}},
  heavy:{name:'Viscous oil (50 cp)',v:{Swi:0.2,Sor:0.2,nw:1.5,no:1.5,krwm:1,krom:1,muw:1,muo:50,alpha:0}},
  noshock:{name:'No shock (M < 1, straight kr)',v:{Swi:0.2,Sor:0.2,nw:1,no:1,krwm:0.5,krom:1,muw:1,muo:2.01,alpha:0}}
};
/* standard displacement controls shared by labs 2 to 4; opts.grav adds dip, rate and permeability */
function wfControls(ctl,S,upd,opts={}){
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.Swi=sl('Swi',{label:'Initial water saturation S_wi',min:0.05,max:0.4,step:0.01,fmt:v=>f2(v)});
  hs.Sor=sl('Sor',{label:'Residual oil saturation S_or',min:0.05,max:0.4,step:0.01,fmt:v=>f2(v)});
  hs.nw=sl('nw',{label:'Water exponent n_w',min:1,max:4,step:0.1,fmt:v=>f1(v)});
  hs.no=sl('no',{label:'Oil exponent n_o',min:1,max:4,step:0.1,fmt:v=>f1(v)});
  hs.krwm=sl('krwm',{label:'Water end-point k_rw max',min:0.1,max:1,step:0.01,fmt:v=>f2(v)});
  hs.krom=sl('krom',{label:'Oil end-point k_ro max',min:0.1,max:1,step:0.01,fmt:v=>f2(v)});
  hs.muo=sl('muo',{label:'Oil viscosity μ_o',min:0.2,max:200,log:1,fmt:v=>(+v.toPrecision(3))+' cp'});
  hs.muw=sl('muw',{label:'Water viscosity μ_w',min:0.3,max:30,log:1,fmt:v=>(+v.toPrecision(3))+' cp'});
  if(opts.grav){
    hs.alpha=sl('alpha',{label:'Dip angle α (positive = displacement updip)',min:-30,max:30,step:1,fmt:v=>f0(v)+' °'});
    hs.qw=sl('qw',{label:'Injection rate',min:100,max:5000,log:1,fmt:v=>f0(v)+' STB/D'});
    hs.k=sl('k',{label:'Permeability k',min:5,max:2000,log:1,fmt:v=>f0(v)+' md'});
    hs.dg=sl('dg',{label:'Density contrast Δγ',min:0,max:0.4,step:0.01,fmt:v=>f2(v)});
  }
  const pres=Object.values(WFPRE).filter(p=>!opts.skip||!opts.skip.includes(p.name));
  addPresets(ctl,pres,p=>{Object.assign(S,p.v);Object.entries(hs).forEach(([k,c])=>c&&c.set(S[k]));upd()});
  return hs;
}
const wfNote=P=>Mend(P)<=1?' The end-point mobility ratio is below 1, so the displacement is favourable.':' The end-point mobility ratio is above 1, so the displacement is unfavourable.';
/* ---- Lab 1: recovery accounting ---- */
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Where the oil goes: displacement, area and thickness',{nopin:1});
  const S={Swi:0.2,Sor:0.2,Ed:0.6,EA:0.7,EV:0.65};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil in place and where it ends up (40 acres, 20 ft, porosity 0.22, B_o 1.25: illustrative)',xmin:0,xmax:3,ymin:0,ymax:1,noy:0,xl:'',yl:'fraction of oil in place',xf:()=>'',l:60});
  const N=()=>7758*40*20*0.22*(1-S.Swi)/1.25;
  function upd(){
    const Edmax=(1-S.Sor-S.Swi)/(1-S.Swi);if(S.Ed>Edmax){S.Ed=Edmax;ed.set(Edmax)}
    const ER=S.Ed*S.EA*S.EV,vol=S.EA*S.EV,byp=1-vol,res=vol*(1-S.Ed),n=N();
    pA.reset();
    pA.band(0.35,1.35,0,1,{c:'oil',op:0.85});pA.text(0.85,0.5,'Oil in place',{anchor:'middle',c:'#0c1319',size:12});
    pA.band(1.65,2.65,0,ER,{c:'ok',op:0.9});pA.band(1.65,2.65,ER,ER+res,{c:'gas',op:0.9});pA.band(1.65,2.65,ER+res,1,{c:'warn',op:0.8});
    pA.text(2.15,ER/2,ER>0.07?'Produced '+pc0(ER):'',{anchor:'middle',c:'#0c1319',size:12});
    pA.text(2.15,ER+res/2,res>0.07?'Left '+pc0(res):'',{anchor:'middle',c:'#0c1319',size:11});
    pA.text(2.15,ER+res+byp/2,byp>0.07?'Unswept '+pc0(byp):'',{anchor:'middle',c:'#0c1319',size:11});
    pA.draw();
    out.innerHTML=`Displacement ceiling <b>${f3(Edmax)}</b> (piston-like). Volumetric sweep ⟦E_AE_V=${f3(vol)}⟧. Recovery ⟦E_R=${f3(S.Ed)}\\times${f3(S.EA)}\\times${f3(S.EV)}=${f3(ER)}⟧, which is <b>${f0(N()*ER)}</b> STB of the ${f0(n)} STB in place.`;
  }
  addSlider(ctl,S,'Swi',{label:'Initial water saturation S_wi',min:0.05,max:0.4,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'Sor',{label:'Residual oil saturation S_or',min:0.05,max:0.4,step:0.01,fmt:v=>f2(v)},upd);
  const ed=addSlider(ctl,S,'Ed',{label:'Displacement efficiency E_d reached',min:0.05,max:0.9,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'EA',{label:'Areal sweep E_A',min:0.2,max:1,step:0.01,fmt:v=>f2(v)},upd);
  addSlider(ctl,S,'EV',{label:'Vertical sweep E_V',min:0.2,max:1,step:0.01,fmt:v=>f2(v)},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 2: fractional flow ---- */
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Fractional flow, relative permeability and dip');plots.classList.add('two');
  const S={...WF0,...WFPRE.table.v};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Water fractional flow',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'f_w'});
  const pB=new Plot(plots,{title:'Relative permeability',xmin:0,xmax:1,ymin:0,ymax:1,xl:'water saturation S_w',yl:'k_r'});
  function upd(){
    const a=S.Swi,b=1-S.Sor,T=linspace(a,b,120),P0={...S,alpha:0};
    pA.reset().line([[0,0],[a,0],...T.map(s=>[s,fw(s,P0)]),[b,1],[1,1]],{c:'ink2',w:1.6,dash:'5 4',noPin:1})
      .line([[0,0],[a,0],...T.map(s=>[s,fw(s,S)]),[b,1],[1,1]],{c:'accent',w:2.6}).vline(a,{c:'ink2',dash:'2 3',w:1}).vline(b,{c:'ink2',dash:'2 3',w:1})
      .legend([{c:'accent',l:'with dip'},{c:'ink2',l:'horizontal',dash:'5 4'}]).draw();
    pB.reset().line(T.map(s=>[s,corey(s,S).krw]),{c:'accent',w:2.4}).line(T.map(s=>[s,corey(s,S).kro]),{c:'oil',w:2.4}).text(a+0.1,0.96,'k_ro',{c:'oil',size:12,anchor:'start'}).text(b-0.1,0.96,'k_rw',{c:'accent',size:12,anchor:'end'}).draw();
    const mid=0.5*(a+b),c=corey(mid,S);let s50=null;for(const s of T)if(s50==null&&fw(s,S)>=0.5)s50=s;
    out.innerHTML=`At ⟦S_w=${f2(mid)}⟧: ⟦k_{rw}=${f3(c.krw)}⟧, ⟦k_{ro}=${f3(c.kro)}⟧, mobility ratio ⟦M=${f2(c.krw*S.muo/(c.kro*S.muw))}⟧, ⟦f_w=${f3(fw(mid,S))}⟧ (horizontal ${f3(fw(mid,P0))}). Water carries half the flow at ⟦S_w≈${s50==null?'n/a':f3(s50)}⟧. End-point mobility ratio ⟦M^0=${f2(Mend(S))}⟧.${S.alpha&&fw(mid,S)<=0?' Gravity holds all the water back at this saturation: the flow would be only oil.':''}`;
  }
  wfControls(ctl,S,upd,{grav:1});ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 3: Welge tangent ---- */
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','The Welge tangent');plots.classList.add('two');
  const S={...WF0,...WFPRE.table.v};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Fractional flow and the tangent from (S_wi, 0)',xmin:0,xmax:1,ymin:0,ymax:1.05,xl:'water saturation S_w',yl:'f_w',lgb:1});
  const pB=new Plot(plots,{title:'Speed of each saturation, df_w/dS_w',xmin:0,xmax:1,ymin:0,ymax:5,xl:'water saturation S_w',yl:'df_w / dS_w'});
  function upd(){
    const a=S.Swi,b=1-S.Sor,T=linspace(a,b,140),w=welge(S),D=T.map(s=>dfw(s,S));
    const dmax=Math.max(1.2,...D),yt=Math.ceil(dmax*1.1);pB.set({ymax:yt});
    pA.reset().line([[0,0],[a,0],...T.map(s=>[s,fw(s,S)]),[b,1],[1,1]],{c:'accent',w:2.6})
      .line([[a,0],[Math.min(1,a+1.05/w.m),1.05]],{c:'warn',w:2,dash:'6 4'}).dots([[a,0]],{c:'ink2',r:4}).dots([[w.Sf,w.fwf]],{c:'warn',r:5.5})
      .text(w.Sf-0.03,w.fwf+0.09,w.shock?`S_w* = ${f3(w.Sf)}`:'no sharp front',{c:'warn',size:11,anchor:'end'})
      .text(Math.min(0.97,b+0.04),0.3,'f_w curve',{c:'accent',size:11,anchor:'end'}).text(0.97,0.4,'tangent, slope '+f3(w.m),{c:'warn',size:11,anchor:'end'}).draw();
    pB.reset().line(T.map((s,i)=>[s,D[i]]),{c:'accent',w:2.6}).hline(w.m,{c:'warn',dash:'6 4',label:'front speed '+f3(w.m),anchor:'end'}).vline(w.Sf,{c:'warn',dash:'3 3',w:1.2}).draw();
    out.innerHTML=w.shock?`The chord from the start point has its largest slope, <b>${f3(w.m)}</b>, at ⟦S_w^*=${f3(w.Sf)}⟧, where ⟦f_w^*=${f3(w.fwf)}⟧. Breakthrough comes after ⟦t_{D,bt}=1/${f3(w.m)}=${f3(w.tDbt)}⟧ pore volumes. The average saturation behind the front is ⟦\\bar S_w=S_{wi}+t_{D,bt}=${f3(w.Savg)}⟧. ${wfNote(S)}`:`The tangent point is at the very start of the curve, so there is no sharp front: the saturation spreads out gradually.${wfNote(S)}`;
  }
  wfControls(ctl,S,upd);ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 4: breakthrough and after ---- */
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Profile and production as water is injected');plots.classList.add('two');
  const S={...WF0,...WFPRE.table.v,tD:0.3};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Water saturation along the bed',xmin:0,xmax:1,ymin:0,ymax:1,xl:'distance from injector, x_D',yl:'S_w'});
  const pB=new Plot(plots,{title:'Recovery and water cut against water injected',xmin:0,xmax:4,ymin:0,ymax:1,xl:'pore volumes injected, t_D',yl:'fraction',lgb:1});
  const pC=new Plot(plots,{title:'Production rates against time',xmin:0,xmax:3000,ymin:0,ymax:1200,xl:'time, days',yl:'rate, STB/D',lgb:1});
  const pD=new Plot(plots,{title:'Cumulative oil and water against time',xmin:0,xmax:3000,ymin:0,ymax:400,xl:'time, days',yl:'volume, MSTB'});
  function upd(){
    const P=S,w=welge(P),fc=floodCurve(P),pr=profile(P,S.tD),V=fc.V,tmax=4;
    pA.reset().line(pr.pts,{c:'accent',w:2.6}).hline(1-P.Sor,{c:'ink2',dash:'3 3',w:1}).hline(P.Swi,{c:'ink2',dash:'3 3',w:1})
      .vline(Math.min(1,pr.xf),{c:'warn',dash:'4 3',label:pr.bt?'producer':'front',anchor:'end'}).draw();
    const N=fc.pts.filter(p=>p.WiD<=tmax),rf=N.map(p=>[p.WiD,p.RF]),wc=[[0,0],[w.tDbt,0],...N.filter(p=>p.WiD>=w.tDbt).map(p=>[p.WiD,p.fw])];
    const np=npdAt(P,S.tD,fc),wcNow=S.tD<w.tDbt?0:fw(pr.Sout,P);
    pB.reset().line([[0,0],...rf],{c:'oil',w:2.6}).line(wc,{c:'accent',w:2.6}).vline(w.tDbt,{c:'ink2',dash:'4 3'}).text(w.tDbt+0.1,0.4,'breakthrough',{c:'ink2',size:11}).vline(S.tD,{c:'warn',w:1.6,dash:'2 2'})
      .legend([{c:'oil',l:'oil recovered / OOIP'},{c:'accent',l:'water cut f_w'}]).draw();
    const t=S.tD*V.PV/V.qin,Npo=np*V.PV/P.Bo,wor=wcNow>=1?Infinity:(wcNow/P.Bw)/((1-wcNow)/P.Bo);
    out.innerHTML=`Injected <b>${f2(S.tD)}</b> pore volumes (<b>${f0(S.tD*V.PV/P.Bw)}</b> STB, day <b>${f0(t)}</b>). Breakthrough is at ⟦t_D=${f3(w.tDbt)}⟧ (day ${f0(w.tDbt*V.PV/V.qin)}). Oil produced <b>${f0(Npo)}</b> STB = <b>${pc1(np/(1-P.Swi))}</b> of ${f0(V.ooip)} STB in place. Producer water cut <b>${pc1(wcNow)}</b>, surface WOR <b>${isFinite(wor)?f2(wor):'very high'}</b>.${S.tD<w.tDbt?'':` Saturation at the producer: ⟦S_{w2}=${f3(pr.Sout)}⟧.`}`;
    const tEnd=tmax*V.PV/V.qin,qo0=V.qin/P.Bo,qwi=V.qin/P.Bw,tb=w.tDbt*V.PV/V.qin,Z=fc.pts.filter(p=>p.WiD>=w.tDbt&&p.WiD<=tmax);
    pC.set({xmax:tEnd,ymax:Math.ceil(Math.max(qo0,qwi)*1.15/100)*100});
    pC.reset().line([[0,qwi],[tEnd,qwi]],{c:'ink2',w:1.6,dash:'5 4',noPin:1}).line([[0,qo0],[tb,qo0],...Z.map(p=>[p.t,(1-p.fw)*qo0])],{c:'oil',w:2.6})
      .line([[0,0],[tb,0],...Z.map(p=>[p.t,p.fw*qwi])],{c:'accent',w:2.6}).vline(S.tD*V.PV/V.qin,{c:'warn',w:1.6,dash:'2 2'})
      .text(tEnd*0.97,qwi+pC.o.ymax*0.04,'water injected',{c:'ink2',size:11,anchor:'end'}).text(tb*0.5,qo0*0.88,'oil',{c:'oil',size:12,anchor:'middle'}).text(tEnd*0.8,qwi*0.8,'water produced',{c:'accent',size:11,anchor:'end'}).draw();
    const Cn=fc.pts.filter(p=>p.WiD<=tmax),wpOf=p=>Math.max(0,(p.Wi-p.Np*P.Bo/P.Bw)),ymaxD=Math.ceil(Math.max(...Cn.map(p=>Math.max(p.Np,wpOf(p))))/1000/50)*50;
    pD.set({xmax:tEnd,ymax:Math.max(50,ymaxD)});
    pD.reset().line(Cn.map(p=>[p.t,p.Np/1000]),{c:'oil',w:2.6}).line(Cn.map(p=>[p.t,wpOf(p)/1000]),{c:'accent',w:2.6}).vline(S.tD*V.PV/V.qin,{c:'warn',w:1.6,dash:'2 2'})
      .text(tEnd*0.97,Cn[Cn.length-1].Np/1000+(Math.max(50,ymaxD))*0.07,'oil',{c:'oil',size:12,anchor:'end'}).text(tEnd*0.6,wpOf(Cn[Math.round(Cn.length*0.6)])/1000+Math.max(50,ymaxD)*0.06,'water',{c:'accent',size:12,anchor:'end'}).draw();
    root._last={w,np,wcNow};
  }
  wfControls(ctl,S,upd);
  addSlider(ctl,S,'tD',{label:'Water injected (pore volumes)',min:0.02,max:3.5,step:0.01,fmt:v=>f2(v)},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
