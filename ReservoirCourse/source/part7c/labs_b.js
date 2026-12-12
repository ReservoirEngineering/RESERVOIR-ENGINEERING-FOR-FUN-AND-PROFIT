/* ============ LABS 4-6: third-party red flags, AI-assisted design, the SPE Code ============ */
/* ---- Lab 4 ---- */
const L4D={on:{gov:true,val:false,own:false,cash:false,succ:false,appr:false,cont:false},fee:100};
function lab4(root){
  const{ctl,plots}=shell(root,'Lab 4','Red flags on a third party (a teaching rule)',{nopin:true});
  const S={on:{...L4D.on},fee:L4D.fee};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Red flags raised against the three response bands',xmin:-0.5,xmax:8.5,ymin:0,ymax:1,xticks:[0,1,2,3,4,5,6,7,8],noy:1,xl:'number of red flags raised',yl:''});
  function upd(){
    const r=flagRun(S.on,S.fee);
    pA.reset().band(-0.5,0.5,0,1,{c:'ok',op:0.22}).band(0.5,2.5,0,1,{c:'gas',op:0.25}).band(2.5,8.5,0,1,{c:'warn',op:0.22})
      .text(-0.4,0.9,'proceed',{c:'ink2',size:11}).text(0.6,0.9,'pause',{c:'ink2',size:11}).text(2.6,0.9,'stop',{c:'ink2',size:11})
      .line([[r.n,0],[r.n,0.8]],{c:'accent',w:3,noPin:1}).dots([[r.n,0.8]],{c:'accent',r:7}).draw();
    const lv=['Proceed','Pause and review','Stop and escalate'][r.level];
    out.innerHTML=`Red flags raised: <b>${r.n}</b> of 8${r.stops?`, including <b>${r.stops}</b> that ${r.stops>1?'are':'is'} an automatic stop`:''}. Response: <b>${lv}.</b> ${FLAGACT[r.level]}<p class="note" style="margin:8px 0 0">This is a study rule built from the checklist in the text. It is not a legal test. The law, the company policy and the Code decide a real case.</p>`;
  }
  const hs={};
  hs.fee=addSlider(ctl,S,'fee',{label:'Fee as a share of the market benchmark',min:50,max:400,step:5,fmt:v=>f0(v)+' %'},upd);
  FLAGS.filter(f=>!f.auto).forEach(f=>{addCheck(ctl,'l4'+f.id,f.t+(f.stop?' (automatic stop)':''),S.on[f.id],v=>{S.on[f.id]=v;upd()})});
  ctl.append(h('p',{class:'note',style:'margin:6px 0'},`The fee flag is raised when the fee is above ${FEE_LIMIT}% of the benchmark. That threshold is a teaching choice.`));
  addPresets(ctl,[{name:'Routine vendor',v:{on:{},fee:100}},{name:'Permit expediter, success fee',v:{on:{gov:true,succ:true,appr:true},fee:100}},{name:'Cash to an offshore account',v:{on:{cash:true},fee:100}}],p=>{
    S.fee=p.v.fee;hs.fee.set(S.fee);FLAGS.filter(f=>!f.auto).forEach(f=>{S.on[f.id]=!!p.v.on[f.id];const c=document.getElementById('l4'+f.id);if(c)c.checked=S.on[f.id]});upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 5 ---- */
function lab5(root){
  const{ctl,plots}=shell(root,'Lab 5','AI-assisted storage design: what is still open? (synthetic case)',{nopin:true});
  const S={...AI0};const out=h('div',{class:'out'});
  const pA=new Plot(plots,{title:'Open items by kind',xmin:0.5,xmax:5.5,ymin:0,ymax:4.6,xticks:[1,2,3,4,5],xl:'1 data, 2 design checks, 3 references, 4 review, 5 disclosure',yl:'open items (references: 1 if any)'});
  function upd(){
    const r=aiRun(S);
    pA.reset();barItems(pA,[r.conf,r.gaps,r.unver>0?1:0,r.needReview,r.discl],(i,v)=>'warn');
    pA.text(0.6,4.3,'open items in total: '+r.open,{c:'ink2',size:12}).draw();
    out.innerHTML=`<b>${r.open}</b> items open. <ul class="small"><li><b>Confidentiality.</b> ${r.conft}</li><li><b>Responsible charge.</b> ${r.charge} ${r.gaps?`(${r.gaps} of the 4 design checks are missing.)`:''}</li><li><b>References.</b> ${r.cit}</li><li><b>Disclosure.</b> ${r.dis}</li></ul>`;
  }
  const hs={};
  hs.tool=addSelect(ctl,'l5t','AI tool used',[['public','Public model with no retention controls'],['ent','Enterprise model with retention controls and audit logs']],S.tool,v=>{S.tool=v;upd()});
  const c1=addCheck(ctl,'l5a','Nonpublic site data were pasted into the tool',S.pasted,v=>{S.pasted=v;upd()});
  const c2=addCheck(ctl,'l5b','The client authorized external processing',S.auth,v=>{S.auth=v;upd()});
  hs.pctv=addSlider(ctl,S,'pctv',{label:`References confirmed (of ${NREF})`,min:0,max:1,step:0.025,fmt:v=>f0(100*v)+' %'},upd);
  hs.checks=addSlider(ctl,S,'checks',{label:'Design checks completed (of 4)',min:0,max:4,step:1,fmt:v=>f0(v)+' of 4'},upd);
  const c3=addCheck(ctl,'l5c','The deliverable is sealed or permit-facing',S.sealed,v=>{S.sealed=v;upd()});
  const c4=addCheck(ctl,'l5d','An independent technical review was done before sealing',S.indep,v=>{S.indep=v;upd()});
  const c5=addCheck(ctl,'l5e','A methods note says where AI was used',S.note,v=>{S.note=v;upd()});
  const c6=addCheck(ctl,'l5f','A contract, policy or regulator requires disclosure',S.reqd,v=>{S.reqd=v;upd()});
  ctl.append(h('p',{class:'note',style:'margin:6px 0'},'The four design checks: '+AICHK.map((x,i)=>(i+1)+') '+x.toLowerCase()).join('; ')+'.'));
  const sync=()=>{hs.tool.value=S.tool;c1.checked=S.pasted;c2.checked=S.auth;c3.checked=S.sealed;c4.checked=S.indep;c5.checked=S.note;c6.checked=S.reqd;hs.pctv.set(S.pctv);hs.checks.set(S.checks)};
  addPresets(ctl,[{name:'As first issued',v:{...AI0}},{name:'Enterprise tool, controlled',v:{tool:'ent',pasted:true,auth:true,pctv:0.7,checks:1,indep:false,note:false,sealed:true,reqd:false}},{name:'Corrected and ready',v:{tool:'ent',pasted:false,auth:true,pctv:1,checks:4,indep:true,note:true,sealed:true,reqd:false}}],p=>{Object.assign(S,p.v);sync();upd()});
  ctl.append(out);upd();root._u=upd;root._S=S;
}
/* ---- Lab 6 ---- */
function renderCode(box){
  box.innerHTML='';
  box.append(h('p',{},h('b',{},'SPE Code of Conduct for Members')),h('p',{},CODE_PRE),h('p',{},CODE_LEAD));
  const ol=h('ol',{});CODE.forEach((c,i)=>ol.append(h('li',{id:'code'+(i+1)},h('b',{},c[0]+': '),c[1])));box.append(ol);
  CODE_VIOL.forEach(t=>box.append(h('p',{},t)));
  box.append(h('p',{class:'hist'},...CODE_HIST.flatMap((t,i)=>i?[h('br'),'— '+t]:['— '+t])));
}
function lab6(root){
  const{ctl,plots}=shell(root,'Lab 6','Match each situation to the Code (situations invented for teaching)',{nopin:true});
  const S={sit:0,pick:0,right:0,tried:0,seen:{}};const out=h('div',{class:'out'});
  const W=codeWords(),T=W.reduce((a,b)=>a+b,0);
  const pA=new Plot(plots,{title:'Where the Code spends its words (the 14 items)',xmin:0.5,xmax:14.5,ymin:0,ymax:90,xticks:[1,2,3,4,5,6,7,8,9,10,11,12,13,14],xl:'Code item number',yl:'words in the item text'});
  function draw(){pA.reset();barItems(pA,W,(i)=>(i===S.pick-1&&S.pick?'accent':'oil'),0.4);
    pA.text(0.7,84,`item ${S.pick||'–'}: ${S.pick?W[S.pick-1]:'–'} words, ${S.pick?pc1(W[S.pick-1]/T):'–'} of ${T}`,{c:'ink2',size:11}).draw()}
  function show(res){
    const sit=SITS[S.sit];
    out.innerHTML=(res?res:'Choose the item that fits best, then press Check match.')+`<p class="note" style="margin:8px 0 0">Items matched on the first try: <b>${S.right}</b> of <b>${S.tried}</b> tried.</p>`;
  }
  const sitSel=addSelect(ctl,'l6s','Situation',SITS.map((s,i)=>[String(i),(i+1)+'. '+s[0]]),'0',v=>{S.sit=+v;sit.textContent=SITS[S.sit][0];show('')});
  const sit=h('p',{class:'note',style:'margin:6px 0',id:'l6sit'},SITS[0][0]);ctl.append(sit);
  const pickSel=addSelect(ctl,'l6p','Code item',CODE.map((c,i)=>[String(i+1),(i+1)+'. '+c[0]]),'1',v=>{S.pick=+v;draw()});
  S.pick=1;
  const btn=h('button',{class:'btn pri',type:'button',onclick:()=>{
    const s=SITS[S.sit],ok=S.pick===s[1],key=S.sit;
    if(!S.seen[key]){S.seen[key]=true;S.tried++;if(ok)S.right++}
    show(ok?`<b>Yes, item ${s[1]}: ${CODE[s[1]-1][0]}.</b> ${s[2]}`:`<b>Not the best fit.</b> Item ${S.pick} is about ${CODE[S.pick-1][0].toLowerCase()}. Reread the situation and look at which duty it breaches. The text of item ${S.pick} is: “${CODE[S.pick-1][1]}”`);draw()}},'Check match');
  ctl.append(h('div',{class:'row'},btn));
  ctl.append(out);draw();show('');root._u=draw;root._S=S;
}
