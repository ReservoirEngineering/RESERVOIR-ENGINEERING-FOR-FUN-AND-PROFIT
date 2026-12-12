/* ============ LABS 1-3: responsible charge, shading a type curve, barriers ============ */
const setAll=(S,hs,p)=>{Object.assign(S,p);Object.entries(hs).forEach(([k,c])=>c&&c.set&&c.set(S[k]))};
/* bars at integer x, height v, one colour per bar */
function barItems(plot,vals,colFn,w=0.38){vals.forEach((v,i)=>{if(v>0)plot.band(i+1-w,i+1+w,0,v,{c:colFn(i,v),op:0.85})})}
/* ---- Lab 1: responsible charge ---- */
const L1D={product:2,reg:false,met:[true,true,true,true,false,false,false,false]};
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Which duties does this work engage?',{nopin:true});
  const S={product:L1D.product,reg:L1D.reg,met:[...L1D.met]};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'The eight duties: met, open or not engaged',xmin:0.5,xmax:8.5,ymin:0,ymax:1.25,xticks:[1,2,3,4,5,6,7,8],noy:1,xl:'duty number (listed below the plot)',yl:''});
  function upd(){
    const e=dutyEngaged(S.product,S.reg),n=e.reduce((a,x)=>a+x,0),m=e.filter((x,i)=>x&&S.met[i]).length,open=[];
    e.forEach((x,i)=>{if(x&&!S.met[i])open.push(i+1)});
    pA.reset();
    barItems(pA,e.map(x=>x?1:0.18),(i)=>!e[i]?'ink2':(S.met[i]?'ok':'warn'));
    pA.text(0.6,1.15,'green: met   red: engaged and open   grey: not engaged',{c:'ink2',size:11}).draw();
    const ready=open.length===0;
    out.innerHTML=`<b>${n}</b> of the 8 duties are engaged by this work, and <b>${m}</b> of them are met. `+(ready?'<b>Nothing is open: the work can be released on these terms.</b>':`Open: ${open.map(i=>'duty '+i).join(', ')}. Do not release the work until they are closed.`);
  }
  const hs={};
  hs.product=addSelect(ctl,'l1p','Work product',[['0','Internal analysis for the team'],['1','Public filing or reserves report'],['2','Sealed or certified design']],String(S.product),v=>{S.product=+v;upd()});
  hs.reg=addSelect(ctl,'l1r','Setting',[['0','Licensing exemption applies'],['1','Regulated: licence required']],S.reg?'1':'0',v=>{S.reg=v==='1';upd()});
  ctl.append(h('p',{class:'note',style:'margin:8px 0 2px'},'Mark each duty you have actually carried out:'));
  const chk=[];
  DUTIES.forEach((d,i)=>{chk[i]=addCheck(ctl,'l1d'+i,(i+1)+'. '+d,S.met[i],v=>{S.met[i]=v;upd()})});
  addPresets(ctl,[{name:'Reset: sealed design, four duties met',v:{product:2,reg:false,met:[true,true,true,true,false,false,false,false]}},{name:'Internal analysis, all met',v:{product:0,reg:false,met:[true,true,true,true,false,false,false,false]}},{name:'Sealed, regulated, all met',v:{product:2,reg:true,met:[true,true,true,true,true,true,true,true]}}],p=>{S.product=p.v.product;S.reg=p.v.reg;S.met=[...p.v.met];hs.product.value=String(S.product);hs.reg.value=S.reg?'1':'0';chk.forEach((c,i)=>c.checked=S.met[i]);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 2: shading a type curve ---- */
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','How a few small choices inflate a forecast (synthetic type curve)');plots.classList.add('two');
  const S={...EUR0.bk};const sup=EUR0.sup;const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil rate against time',xmin:0,xmax:30,ymin:5,ymax:1000,ylog:1,xl:'time, years',yl:'oil rate, bbl/D'});
  const pB=new Plot(plots,{title:'Cumulative oil against time',xmin:0,xmax:30,ymin:0,ymax:1,xl:'time, years',yl:'cumulative oil, Mbbl',lgb:1});
  function upd(){
    const ts=linspace(0,30,121),eS=eurHyp(sup.qi,sup.Di,sup.b,sup.qel),eB=eurHyp(S.qi,S.Di,S.b,S.qel);
    const tS=lifeCap(sup.qi,sup.Di,sup.b,sup.qel),tB=lifeCap(S.qi,S.Di,S.b,S.qel);
    const rs=ts.filter(t=>t<=tS).map(t=>[t,rateAt(sup.qi,sup.Di,sup.b,t)]),rb=ts.filter(t=>t<=tB).map(t=>[t,rateAt(S.qi,S.Di,S.b,t)]);
    pA.reset().line(rs,{c:'oil',w:2.6}).line(rb,{c:'gas',w:2.6}).hline(sup.qel,{c:'oil',dash:'3 3',w:1}).hline(S.qel,{c:'gas',dash:'3 3',w:1})
      .text(29.5,560,'Supported case',{c:'oil',anchor:'end',size:12}).text(29.5,320,'Case as booked',{c:'gas',anchor:'end',size:12}).draw();
    const top=Math.max(eS,eB)*1.1/1000;pB.set({ymax:Math.ceil(top/50)*50});
    const cs=ts.filter(t=>t<=tS).map(t=>[t,cumHyp(sup.qi,sup.Di,sup.b,t)/1000]),cb=ts.filter(t=>t<=tB).map(t=>[t,cumHyp(S.qi,S.Di,S.b,t)/1000]);
    pB.reset().line(cs,{c:'oil',w:2.6}).line(cb,{c:'gas',w:2.6}).hline(eS/1000,{c:'oil',dash:'4 3',w:1}).hline(eB/1000,{c:'gas',dash:'4 3',w:1}).legend([{l:'Supported case',c:'oil'},{l:'Case as booked',c:'gas'}]).draw();
    out.innerHTML=`Supported case: <b>${f0(eS/1000)} Mbbl</b> over ${f1(tS)} years. Booked case: <b>${f0(eB/1000)} Mbbl</b> over ${f1(tB)} years. The booked case is <b>${eB>=eS?'+':'−'}${f0(100*Math.abs(eB/eS-1))}%</b> ${eB>=eS?'above':'below'} the supported case.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  ctl.append(h('p',{class:'note',style:'margin:0 0 6px'},`Supported case, a synthetic fit to the first 18 months of data: ${sup.qi} bbl/D, Di ${f2(sup.Di)} per year, b ${f2(sup.b)}, economic limit ${sup.qel} bbl/D, forecast capped at ${TCAP} years.`));
  hs.qi=sl('qi',{label:'Initial rate, as booked',min:400,max:1200,step:5,fmt:v=>f0(v)+' bbl/D'});
  hs.Di=sl('Di',{label:'Initial decline, as booked',min:0.3,max:2,step:0.01,fmt:v=>f2(v)+' per year'});
  hs.b=sl('b',{label:'Hyperbolic exponent b, as booked',min:0.2,max:0.95,step:0.01,fmt:v=>f2(v)});
  hs.qel=sl('qel',{label:'Economic limit, as booked',min:5,max:40,step:0.5,fmt:v=>f1(v)+' bbl/D'});
  addPresets(ctl,Object.values(EURPRE),p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 3: barriers ---- */
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Barriers, common causes and what one more barrier is worth (synthetic)');plots.classList.add('two');
  const S={...BAR0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Event frequency after each barrier',xmin:-0.5,xmax:4.5,ymin:1e-6,ymax:1,ylog:1,xticks:[0,1,2,3,4],xl:'barriers in place (4 = with the new barrier)',yl:'events per year'});
  const pB=new Plot(plots,{title:'Expected loss avoided by the new barrier',xmin:0.001,xmax:1,ymin:0,ymax:1,xlog:1,xl:'failure chance of the new barrier on demand',yl:'loss avoided, $ million'});
  function upd(){
    const r=barRun(S),st=[...r.stage,r.evN];
    pA.reset().line(st.slice(0,4).map((y,i)=>[i,y]),{c:'accent',w:2.6}).dots(st.slice(0,4).map((y,i)=>[i,y]),{c:'accent',r:5})
      .line([[3,r.evB],[4,r.evN]],{c:'gas',w:2.6,dash:'5 4'}).dots([[4,r.evN]],{c:'gas',r:5})
      ;const fl=S.f*S.beta*Math.min(S.p1,S.p2,S.p3);if(fl>1e-6)pA.hline(fl,{c:'warn',dash:'4 3',w:1.2,label:'common-cause floor',anchor:'end'});pA.draw();
    const P=linspace(Math.log10(0.001),0,60).map(x=>Math.pow(10,x)),av=P.map(p=>{const q=allFail([S.p1,S.p2,S.p3,p],S.beta);return[p,(r.eloss-S.f*q*S.C)*S.N]});
    const top=Math.max(...av.map(a=>a[1]),S.cost)*1.15;pB.set({ymax:Math.max(top,0.1)});
    pB.reset().line(av,{c:'ok',w:2.6}).hline(S.cost,{c:'warn',dash:'4 3',w:1.4,label:'cost of the barrier'}).dots([[S.pNew,r.avoided]],{c:'ok',r:6}).draw();
    out.innerHTML=`Chance that every barrier fails: <b>${f4(r.fr)}</b>, or <b>${f4(r.fn)}</b> with the new one. Events per year: <b>${f4(r.evB)}</b> now, <b>${f4(r.evN)}</b> with it. Expected loss: <b>${f3(r.eloss)}</b> $ million per year now. Over ${S.N} years the new barrier avoids <b>${f2(r.avoided)}</b> $ million of expected loss for a cost of <b>${f2(S.cost)}</b> $ million, a ratio of <b>${f2(r.ratio)}</b>.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.f=sl('f',{label:'Hazard demands per year',min:0.01,max:2,step:0.01,fmt:v=>f2(v)+' per year'});
  hs.p1=sl('p1',{label:'Barrier 1 fails on demand',min:0.001,max:1,step:0.001,fmt:v=>f3(v)});
  hs.p2=sl('p2',{label:'Barrier 2 fails on demand',min:0.001,max:1,step:0.001,fmt:v=>f3(v)});
  hs.p3=sl('p3',{label:'Barrier 3 fails on demand',min:0.001,max:1,step:0.001,fmt:v=>f3(v)});
  hs.beta=sl('beta',{label:'Share of failures with a common cause',min:0,max:0.5,step:0.005,fmt:v=>f3(v)});
  hs.C=sl('C',{label:'Cost of the event',min:1,max:1000,step:1,fmt:v=>f0(v)+' $ million'});
  hs.N=sl('N',{label:'Years of operation',min:1,max:40,step:1,fmt:v=>f0(v)+' years'});
  hs.pNew=sl('pNew',{label:'New barrier fails on demand',min:0.001,max:1,step:0.001,fmt:v=>f3(v)});
  hs.cost=sl('cost',{label:'Cost of the new barrier',min:0.05,max:20,step:0.05,fmt:v=>f2(v)+' $ million'});
  addPresets(ctl,[{name:'Base case',v:{...BAR0}},{name:'No common cause',v:{beta:0}},{name:'Strong common cause, 0.30',v:{beta:0.3}},{name:'Costly barrier, $3 million',v:{cost:3}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
