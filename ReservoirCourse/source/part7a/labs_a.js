/* ============ LABS 1-4: payout, discounting, price decks, NPV profiles ============ */
const niceMax=(v,steps=[1,2,2.5,5,10])=>{if(!(v>0))return 1;const m=Math.pow(10,Math.floor(Math.log10(v))),r=v/m;for(const s of steps)if(r<=s+1e-9)return s*m;return 10*m};
const setAll=(S,hs,p)=>{Object.assign(S,p);Object.entries(hs).forEach(([k,c])=>c&&c.set&&c.set(S[k]))};
/* ---- Lab 1: payout, profitability index and the economic limit ---- */
const L1D={...SPEE0};
function lab1(root){
  const{ctl,plots}=shell(root,'Lab 1','Payout, NTIR and the economic limit (SPEE-type example)');plots.classList.add('two');
  const S={...L1D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Cumulative net cash flow',xmin:0,xmax:24,ymin:-1.2,ymax:2,xl:'time, months',yl:'cumulative net cash flow, $ million'});
  const pB=new Plot(plots,{title:'Oil rate and the economic limit',xmin:0,xmax:60,ymin:1,ymax:1000,ylog:1,xl:'time, years',yl:'oil rate, STB/D'});
  function upd(){
    const r=speeEcon(S),n=r.months,T=Math.min(60,Math.max(12,Math.ceil((r.payout||24)*2.2)));
    const pts=r.cum.slice(0,T+1).map((c,k)=>[k,c/1e6]),lo=Math.min(...pts.map(p=>p[1])),hi=Math.max(...pts.map(p=>p[1]));
    pA.set({xmax:T,ymin:Math.floor(lo*5-0.01)/5,ymax:Math.max(0.2,Math.ceil(hi*5+0.01)/5)});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'}).line(pts,{c:'accent',w:2.6});
    if(r.payout!==null&&r.payout<=T)pA.vline(r.payout,{c:'warn',dash:'4 3'}).dots([[r.payout,0]],{c:'warn',r:5}).text(Math.min(r.payout+T*0.03,T*0.8),pA.o.ymin*0.25,'payout '+f1(r.payout)+' months',{c:'warn',size:11});
    pA.draw();
    const ty=Math.min(60,Math.max(5,r.tel*1.1)),Y=linspace(0,ty,70);
    pB.set({xmax:ty,ymin:Math.pow(10,Math.floor(Math.log10(Math.max(0.1,r.qelD*0.5)))),ymax:Math.pow(10,Math.ceil(Math.log10(S.qi*1.2)))});
    pB.reset().line(Y.map(t=>[t,hypQ(S.qi,S.Di,S.b,t)]),{c:'accent',w:2.6}).hline(r.qelD,{c:'warn',label:'limit '+f2(r.qelD)+' STB/D',anchor:'end'}).vline(Math.min(r.tel,ty),{c:'warn',dash:'4 3'}).draw();
    out.innerHTML=`The investment of ${usd(S.inv)} is recovered after <b>${r.payout===null?'no time (never)':f2(r.payout)+' months'}</b>. Total positive cash flow is ${usd(r.sum)}, so ⟦\\text{NTIR}=${f2(r.ntir)}⟧ and the net cash flow is ${usd(r.net)}. The discounted payout at ${pc0(S.disc)} is ${r.dpay===null?'never':f2(r.dpay)+' months'}. The economic limit is ⟦q_{el}=${f2(r.qelD)}⟧ STB/D (${f1(r.qel)} STB/month), reached after ${f1(r.tel)} years. NPV at ${pc0(S.disc)} is ${usd(r.npv)}.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.price=sl('price',{label:'Oil price',min:5,max:120,step:0.5,fmt:v=>'$'+f1(v)+'/bbl'});
  hs.qi=sl('qi',{label:'Initial rate q_i',min:20,max:1000,step:1,fmt:v=>f0(v)+' STB/D'});
  hs.inv=sl('inv',{label:'Investment',min:2e5,max:3e6,step:1e4,fmt:v=>'$'+f0(v)});
  hs.nri=sl('nri',{label:'Net revenue interest',min:0.5,max:1,step:0.01,fmt:v=>f2(v)});
  hs.sev=sl('sev',{label:'Severance tax',min:0,max:0.2,step:0.005,fmt:v=>f1(100*v)+' %'});
  hs.opex=sl('opex',{label:'Operating cost',min:500,max:8000,step:50,fmt:v=>'$'+f0(v)+'/month'});
  hs.disc=sl('disc',{label:'Discount rate (annual)',min:0,max:0.5,step:0.01,fmt:v=>f0(100*v)+' %'});
  addPresets(ctl,[{name:'Base case',v:{...L1D}},{name:'Low price, $12',v:{price:12}},{name:'Higher cost, $4,000/month',v:{opex:4000}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 2: discounting methods ---- */
const L2D={i:0.10};
function lab2(root){
  const{ctl,plots}=shell(root,'Lab 2','Discounting: annual, monthly and mid-period methods');plots.classList.add('two');
  const S={...L2D};const out=h('div',{class:'out'});
  const stream=speeEcon(SPEE0).cf;
  const pA=new Plot(plots,{title:'Discount factor for a cash flow at month m',xmin:0,xmax:120,ymin:0,ymax:1,xl:'time, months',yl:'discount factor'});
  const pB=new Plot(plots,{title:'Value of the same project under each method, against Method C (end of month)',xmin:0,xmax:50,ymin:-1,ymax:15,xl:'annual discount rate, %',yl:'NPV difference, %'});
  function methods(i){
    const base=npvM(stream,i,'C');
    return[['C: effective monthly, end of month',base],['A: non-integer year, end of month',npvM(stream,i,'A')],['B: nominal i/12, end of month',npvM(stream,i,'B')],['C: effective monthly, mid-month',npvM(stream,i,'C',true)],['Continuous',npvCont(stream,i)]];
  }
  function upd(){
    const M=linspace(0,120,61),i=S.i;
    pA.reset().line(M.map(m=>[m,dfm(i,m,'A')]),{c:'accent',w:2.6}).line(M.map(m=>[m,dfm(i,m,'B')]),{c:'warn',w:1.8,dash:'5 4',noPin:1}).line(M.map(m=>[m,dfm(i,m-0.5,'A')]),{c:'ink2',w:1.4,dash:'2 3',noPin:1})
     .text(118,dfm(i,118,'A')+0.13,'solid: A and C, dashed: B',{c:'ink2',size:10.5,anchor:'end'}).text(118,dfm(i,118,'A')+0.06,'dotted: mid-month',{c:'ink2',size:10.5,anchor:'end'}).draw();
    const R=linspace(0.01,0.5,50),line=f=>R.map(r=>{const b=npvM(stream,r,'C');return[100*r,100*(f(r)-b)/Math.abs(b)]});
    const L=[line(r=>npvM(stream,r,'B')),line(r=>npvM(stream,r,'C',true)),line(r=>npvCont(stream,r))];
    const all=[].concat(...L).map(p=>p[1]);pB.set({ymin:Math.floor(Math.min(0,...all)-0.5),ymax:Math.ceil(Math.max(...all)+0.5)});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).line(L[0],{c:'warn',w:2,noPin:1}).line(L[1],{c:'accent',w:2.4}).line(L[2],{c:'ink2',w:1.6,dash:'5 4',noPin:1}).dots([[100*i,100*(npvM(stream,i,'C',true)-npvM(stream,i,'C'))/Math.abs(npvM(stream,i,'C'))]],{c:'accent',r:5})
     .text(49,L[1][L[1].length-1][1]*0.93,'mid-month',{c:'accent',size:11,anchor:'end'}).text(49,L[0][L[0].length-1][1]-0.8,'B, nominal i/12',{c:'warn',size:11,anchor:'end'}).draw();
    const m=methods(i),w=effM(i),ex=[-1000,300,300,300,300,300],eop=npvY(ex,i),bad=-1000/(1+i)+[1,2,3,4,5].map(k=>300/Math.pow(1+i,k+1)).reduce((a,b)=>a+b,0),mp=npvY(ex,i,true);
    out.innerHTML=`Annual rate ⟦${pc1(i)}⟧ gives an effective monthly rate ⟦(1+i)^{1/12}-1=${f4(w)}⟧ (<b>${pc2(w)}</b> per month) and a nominal APR rate of ${f4(i/12)} per month. The project is the SPEE-type example of Lab 1, ${stream.length-1} monthly cash flows.<table class="cmp">${m.map(x=>`<tr><td>${x[0]}</td><td><b>${usd(x[1])}</b></td><td>${f0(100*(x[1]/m[0][1]-1),2)}%</td></tr>`).join('')}</table>
     A five-year annual series of ⟦-1000,\\;300\\times5⟧ at ${pc0(i)}: correct end-of-period NPV <b>${f2(eop)}</b>; the spreadsheet NPV function applied to the whole column, including the time-zero value, gives <b>${f2(bad)}</b>; mid-year timing gives <b>${f2(mp)}</b>.`;
  }
  addSlider(ctl,S,'i',{label:'Annual discount rate',min:0.01,max:0.5,step:0.005,fmt:v=>f1(100*v)+' %'},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 3: price decks ---- */
const L3D={...WELL0,oilP:52,gasP:2.25,btu:1040,escO:0.025,escG:0.025,capO:100,capG:5,opexMo:8500,opexBbl:2.5,sevO:0.046,sevG:0.075,roy:0.175,drill:5.6e6,fac:0,qi:1400,Di:3.7,b:0.4,qab:4,aMin:0.001,maxLife:480,gor:450,escC:0,infl:0.025};
function lab3(root){
  const{ctl,plots}=shell(root,'Lab 3','Constant price and escalated price decks (single well, illustrative gas-oil ratio)');plots.classList.add('two');
  const S={...L3D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Oil price deck',xmin:0,xmax:30,ymin:0,ymax:120,xl:'time, years',yl:'oil price, $/bbl'});
  const pB=new Plot(plots,{title:'Cumulative discounted cash flow',xmin:0,xmax:30,ymin:-6,ymax:10,xl:'time, years',yl:'cumulative PV, $ million'});
  const cumPV=(cf,i)=>{let c=0;return cf.map((x,k)=>(c+=x*dfm(i,k,'C')))};
  function upd(){
    const flat=wellEcon({...S,escO:0,escG:0,escC:0}),esc=wellEcon(S),T=Math.max(2,Math.min(30,Math.ceil(Math.max(flat.last,esc.last)/12+1))),Y=linspace(0,T,61);
    pA.set({xmax:T,ymax:Math.ceil(Math.max(S.capO,S.oilP)*1.1/20)*20});
    pA.reset().line(Y.map(t=>[t,S.oilP]),{c:'ink2',w:2,dash:'5 4',noPin:1}).line(Y.map(t=>[t,Math.min(S.oilP*Math.pow(1+S.escO,t),S.capO)]),{c:'accent',w:2.6}).hline(S.capO,{c:'warn',dash:'2 3',label:'cap',anchor:'end'}).text(T*0.02,S.oilP*0.86,'constant',{c:'ink2',size:11}).draw();
    const a=cumPV(flat.cf,S.disc).map((c,k)=>[k/12,c/1e6]).filter(p=>p[0]<=T),b=cumPV(esc.cf,S.disc).map((c,k)=>[k/12,c/1e6]).filter(p=>p[0]<=T),all=a.concat(b).map(p=>p[1]);
    pB.set({xmax:T,ymin:Math.floor(Math.min(...all)-0.5),ymax:Math.ceil(Math.max(...all)+0.5)});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'}).line(a,{c:'ink2',w:2,dash:'5 4',noPin:1}).line(b,{c:'accent',w:2.6}).draw();
    const nf=flat.npv(S.disc),ne=esc.npv(S.disc),re=realRate(S.disc,S.infl);
    out.innerHTML=`Constant-price case: NPV${f0(100*S.disc)} = <b>${usd(nf)}</b>, IRR ${flat.irr.length?pc1(flat.irr[0]):'none'}, payout ${flat.payout===null?'never':f1(flat.payout)+' months'}, life ${f1(flat.last/12)} years. Escalated case: NPV = <b>${usd(ne)}</b>, IRR ${esc.irr.length?pc1(esc.irr[0]):'none'}, life ${f1(esc.last/12)} years. Escalation adds ${usd(ne-nf)}, which is ${pc0((ne-nf)/Math.abs(nf))} of the constant-price value. A nominal discount rate of ⟦${pc1(S.disc)}⟧ with ${pc1(S.infl)} inflation is a real rate of ⟦\\dfrac{1+${f3(S.disc)}}{1+${f3(S.infl)}}-1=${pc2(re)}⟧; constant-dollar cash flows at that real rate give NPV <b>${usd(flat.npv(re))}</b>.`;
  }
  const sl=(k,o)=>addSlider(ctl,S,k,o,upd),hs={};
  hs.oilP=sl('oilP',{label:'Oil price (today)',min:20,max:120,step:1,fmt:v=>'$'+f0(v)+'/bbl'});
  hs.escO=sl('escO',{label:'Price escalation',min:0,max:0.08,step:0.0025,fmt:v=>f2(100*v)+' %/yr'});
  hs.capO=sl('capO',{label:'Price cap',min:40,max:150,step:1,fmt:v=>'$'+f0(v)+'/bbl'});
  hs.escC=sl('escC',{label:'Operating-cost escalation',min:0,max:0.08,step:0.0025,fmt:v=>f2(100*v)+' %/yr'});
  hs.gor=sl('gor',{label:'Gas-oil ratio (illustrative)',min:0,max:2000,step:10,fmt:v=>f0(v)+' scf/STB'});
  hs.disc=sl('disc',{label:'Discount rate (nominal)',min:0.02,max:0.3,step:0.005,fmt:v=>f1(100*v)+' %'});
  hs.infl=sl('infl',{label:'Expected inflation',min:0,max:0.08,step:0.0025,fmt:v=>f2(100*v)+' %'});
  addPresets(ctl,[{name:'Base case, 2.5% escalation',v:{oilP:52,escO:0.025,capO:100,escC:0,disc:0.1,infl:0.025}},{name:'Costs rise with prices',v:{escC:0.025}},{name:'Prices cap early, $60',v:{capO:60}}],p=>{setAll(S,hs,p.v);upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 4: NPV profiles, IRR and project ranking ---- */
const L4D={r:0.10,set:'ABCD',m1:500,m2:-600};
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','NPV profiles and internal rate of return');plots.classList.add('two');
  const S={...L4D};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'NPV against discount rate',xmin:0,xmax:1,ymin:-4000,ymax:12000,xl:'discount rate, %',yl:'NPV, $'});
  const pB=new Plot(plots,{title:'Cumulative cash flow (undiscounted)',xmin:0,xmax:8,ymin:-20000,ymax:20000,xl:'year',yl:'cumulative net cash flow, $'});
  const cols={A:'accent',B:'warn',C:'oil',D:'ink2',M:'accent'};
  function upd(){
    const sets=S.set==='ABCD'?['A','B','C','D']:['M'],P=Object.assign({},PROJ,{M:[-100,S.m1,S.m2]}),R=linspace(0,S.set==='ABCD'?1:3,80);
    const lines=sets.map(k=>[k,R.map(r=>[100*r,npvY(P[k],r)])]),all=[].concat(...lines.map(l=>l[1].map(p=>p[1])));
    const rmax=S.set==='ABCD'?100:300;
    pA.set({xmax:rmax,ymin:S.set==='ABCD'?-4000:Math.max(-400,Math.min(...all)),ymax:S.set==='ABCD'?12000:Math.min(400,Math.max(...all))});
    pA.reset().hline(0,{c:'ink2',dash:'4 3'}).vline(100*S.r,{c:'warn',dash:'4 3'});
    lines.forEach(([k,pts])=>pA.line(pts.filter(p=>p[1]>=pA.o.ymin-1&&p[1]<=pA.o.ymax+1),{c:cols[k],w:k==='M'?2.6:2.2,noPin:k!=='M'&&k!=='A'}));
    if(S.set==='ABCD')lines.forEach(([k,pts])=>{const e=pts.filter(p=>p[1]>=-3800&&p[1]<=11500),q=e[Math.min(e.length-1,Math.max(0,Math.round(e.length*(k==='D'?0.06:0.3))))];if(q)pA.text(q[0]+3,q[1],k,{c:cols[k],size:12})});
    else irrY(P.M).forEach(r=>pA.dots([[100*r,0]],{c:'warn',r:5}));
    pA.draw();
    const yrs=P[sets[0]].length-1;pB.set({xmax:Math.max(2,yrs)});
    const cl=sets.map(k=>{let c=0;return[k,P[k].map((x,i)=>[i,(c+=x)])]}),av=[].concat(...cl.map(l=>l[1].map(p=>p[1])));
    pB.set({ymin:Math.floor(Math.min(...av)/1000-0.2)*1000,ymax:Math.ceil(Math.max(...av)/1000+0.2)*1000});
    pB.reset().hline(0,{c:'ink2',dash:'4 3'});cl.forEach(([k,pts])=>pB.line(pts,{c:cols[k],w:2.2,noPin:k!=='A'&&k!=='M'}));pB.draw();
    out.innerHTML='<div style="overflow-x:auto"><table class="cmp" style="font-size:10.5px"><tr><td>Project</td><td>NPV</td><td>IRR</td><td>NTIR</td><td>PVR</td></tr>'+sets.map(k=>{const c=P[k],i=irrY(c),po=payoutIdx(c),inv=-c[0],npv=npvY(c,S.r);return`<tr><td><b>${k==='M'?'Case':k}</b></td><td>${f2(npv)}</td><td>${i.length?i.map(x=>pc1(x)).join(' and '):'none'}</td><td>${f2(ntir(c,inv))}</td><td>${f3(npv/inv)}</td></tr>`}).join('')+`</table></div>Discount rate ${pc0(S.r)}, annual end-of-period cash flows.`+(S.set==='M'?` The case has the cash flows ⟦-100,\\;${f0(S.m1)},\\;${f0(S.m2)}⟧: two sign changes, so the NPV profile can cross zero twice.`:'');
  }
  addSlider(ctl,S,'r',{label:'Discount rate',min:0,max:1,step:0.005,fmt:v=>f1(100*v)+' %'},upd);
  const sel=addSelect(ctl,'l4set','Project set',[['ABCD','Projects A to D'],['M','Case with two sign changes']],S.set,v=>{S.set=v;box2.hidden=v==='ABCD';upd()});
  const box2=h('div',{});ctl.append(box2);box2.hidden=true;
  addSlider(box2,S,'m1',{label:'Year-1 cash flow',min:50,max:900,step:5,fmt:v=>f0(v)},upd);
  addSlider(box2,S,'m2',{label:'Year-2 cash flow (outlay)',min:-1200,max:-50,step:5,fmt:v=>f0(v)},upd);
  ctl.append(out);upd();root._u=upd;root._S=S;
}
