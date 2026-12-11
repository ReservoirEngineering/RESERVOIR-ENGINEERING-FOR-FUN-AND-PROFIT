function fillCalc(root){
  const det=root._calc;if(!det||!det.open)return;const b=det.querySelector('.calc-b'),wn=WN[root.id]||{},o=root.querySelector('.out');
  b.innerHTML=(wn.eq?'<p class="note" style="margin:0 0 8px">'+wn.eq+'</p>':'')+(root._in.length?'<table class="cmp">'+root._in.map(i=>'<tr><td>'+esc(i.label)+'</td><td><b>'+esc(i.fmt(i.S[i.key]))+'</b></td></tr>').join('')+'</table>':'')+(o?'<div class="out" style="margin-top:8px">'+o.innerHTML+'</div>':'');
}
function shell(root,label,title,opt={}){
  const hd=h('div',{class:'lab-h'},h('b',{},label),h('span',{},title));
  root._pl=[];root._in=[];
  if(!opt.nopin){
    const pin=h('button',{class:'mini',type:'button',title:'Keep the current curves as faint dotted lines so the next run can be compared'},'Pin this run'),clr=h('button',{class:'mini',type:'button'},'Clear pins');
    const upd=()=>{const n=root._pl.length?root._pl[0].pins.length:0;pin.textContent=n?'Pin this run ('+n+')':'Pin this run';clr.hidden=!n};
    pin.onclick=()=>{root._pl.forEach(p=>p.pin());upd()};clr.onclick=()=>{root._pl.forEach(p=>p.unpin());upd()};upd();
    hd.append(h('span',{class:'lh-r'},pin,clr));
  }
  root.append(hd);
  const wn=WN[root.id];
  if(wn)root.append(h('details',{class:'wn',open:''},h('summary',{},'What to notice'),h('ul',{},wn.notice.map(t=>h('li',{},t)))));
  const ctl=h('div',{class:'ctl',id:(root.id||'lab')+'-ctl'}),plots=h('div',{class:'plots'});
  root.append(h('div',{class:'lab-b'},ctl,plots));
  const det=h('details',{class:'calc'},h('summary',{},'Show the calculation'),h('div',{class:'calc-b'}));
  det.addEventListener('toggle',()=>fillCalc(root));root._calc=det;root.append(det);
  return{ctl,plots};
}
const UNITMUL={nd:1e-6,'µd':1e-3,ud:1e-3,md:1};
function splitVal(t){const m=String(t).match(/^\s*([-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?)\s*(.*)$/i);return m?{n:m[1].replace(/,/g,''),u:m[2].trim()}:null}
function addSlider(box,S,key,o,cb){
  const id=`s-${box.id||'x'}-${key}`,tp=v=>o.log?Math.log10(v):v,fp=p=>o.log?Math.pow(10,p):p,lab=box.closest('.lab');
  const inp=h('input',{type:'range',id,min:tp(o.min),max:tp(o.max),step:o.log?0.01:(o.step||'any'),'aria-label':o.label});
  const has=!!splitVal(o.fmt(S[key])),num=has?h('input',{type:'text',inputmode:'decimal',class:'ni',id:id+'-n','aria-label':o.label+', type a value'}):null,unit=h('span',{class:'u'}),out=h('output',{for:id,class:has?'sr':''});
  const show=()=>{const s=splitVal(o.fmt(S[key]));if(num&&s){num.value=s.n;unit.textContent=s.u}out.textContent=o.fmt(S[key])};
  const done=k=>{show();cb&&cb(k);if(lab)fillCalc(lab)};
  inp.value=tp(S[key]);show();
  inp.addEventListener('input',()=>{let v=fp(+inp.value);if(o.step&&!o.log)v=Math.round(v/o.step)*o.step;S[key]=v;done(key)});
  if(num){
    const apply=()=>{
      const m=String(num.value).trim().match(/^([-+]?[\d,]*\.?\d+(?:e[-+]?\d+)?)\s*(.*)$/i);if(!m){show();return}
      let n=parseFloat(m[1].replace(/,/g,'')),tu=m[2].trim().toLowerCase(),cu=(splitVal(o.fmt(S[key]))||{u:''}).u.toLowerCase(),v=n;
      const ukey=tu||cu;
      if(UNITMUL[ukey]!=null&&UNITMUL[cu]!=null)v=n*UNITMUL[ukey];
      else if(cu==='%')v=n/100;
      v=clamp(v,o.min,o.max);if(o.step&&!o.log)v=Math.round(v/o.step)*o.step;
      S[key]=v;inp.value=tp(v);done(key)};
    num.addEventListener('change',apply);num.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();apply()}});
  }
  box.append(h('div',{class:'sl'},h('label',{for:num?num.id:id},h('span',{},o.label),h('span',{class:'val'},num||'',unit,out)),inp));
  if(lab)lab._in.push({label:o.label,S,key,fmt:o.fmt});
  return{set(v){S[key]=v;inp.value=tp(v);show()}};
}
function addPresets(box,list,fn){
  const w=h('div',{class:'presets'}),lab=box.closest('.lab');list.forEach(p=>w.append(h('button',{type:'button',onclick:()=>{fn(p);if(lab)fillCalc(lab)}},p.name)));box.append(w);
}
function addSelect(box,id,label,opts,val,fn){
  const s=h('select',{id});opts.forEach(o=>s.append(h('option',{value:o[0]},o[1])));s.value=val;s.addEventListener('change',()=>fn(s.value));
  box.append(h('div',{class:'sl'},h('label',{for:id},h('span',{},label)),s));return s;
}
function addCheck(box,id,label,val,fn){
  const c=h('input',{type:'checkbox',id});c.checked=val;c.addEventListener('change',()=>fn(c.checked));
  box.append(h('label',{for:id,style:'display:flex;gap:8px;align-items:center;font-size:14px;cursor:pointer'},c,label));return c;
}
const debounce=(f,ms)=>{let t;return(...a)=>{clearTimeout(t);t=setTimeout(()=>f(...a),ms)}};

/* ---------- checkpoints ---------- */
const MCQ=(mod,tag,q,opts,ans,why)=>({mod,tag,type:'mcq',q,opts,ans,why});
const MS=(mod,q,opts,why)=>({mod,tag:'Select all',type:'multi',q,opts,why});
const NUM=(mod,q,unit,ans,tol,hint,why)=>({mod,tag:'Check',type:'num',q,unit,ans,tol,hint,why});
