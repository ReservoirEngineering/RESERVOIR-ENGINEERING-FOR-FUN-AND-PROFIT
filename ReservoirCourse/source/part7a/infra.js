const MODULE={storageKey:'ucrl-p7a-v1'};
/* ============ UI INFRASTRUCTURE ============ */
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
function h(tag,a={},...kids){const e=document.createElement(tag);for(const[k,v]of Object.entries(a)){if(k==='class')e.className=v;else if(k==='html')e.innerHTML=v;else if(k.startsWith('on'))e.addEventListener(k.slice(2),v);else if(v!==false&&v!=null)e.setAttribute(k,v)}for(const c of kids.flat())if(c!=null)e.append(c.nodeType?c:document.createTextNode(String(c)));return e}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const ST={d:{},load(){try{this.d=JSON.parse(localStorage.getItem(MODULE.storageKey)||'{}')||{}}catch(e){this.d={}}},save(){try{localStorage.setItem(MODULE.storageKey,JSON.stringify(this.d))}catch(e){}}};
ST.load();ST.d.ck=ST.d.ck||{};ST.d.rate=ST.d.rate||{};ST.d.game=ST.d.game||[];

/* ---------- formatting ---------- */
function fmtPerm(mD){if(mD<1e-3)return+(mD*1e6).toPrecision(3)+' nD';if(mD<1)return+(mD*1e3).toPrecision(3)+' µD';return+mD.toPrecision(3)+' mD'}
function fmtDur(hr){const d=hr/24;if(hr<1)return(hr*60).toFixed(0)+' min';if(hr<48)return hr.toFixed(1)+' hours';if(d<60)return d.toFixed(1)+' days';if(d<730)return(d/30.44).toFixed(1)+' months';const y=d/365.25;return(y>=1000?Math.round(y).toLocaleString():y.toFixed(1))+' years'}
function fmtTick(v){const a=Math.abs(v);if(a===0)return'0';if(a>=1e6)return+(v/1e6).toPrecision(3)+'M';if(a>=1e4)return+(v/1e3).toPrecision(3)+'k';if(a>=1)return String(+v.toPrecision(3));if(a>=0.001)return String(+v.toPrecision(2));return v.toExponential(0)}
const sci=(v,d=2)=>v===0?'0':(Math.abs(v)>=1e4||Math.abs(v)<1e-2?v.toExponential(d):String(+v.toPrecision(4)));
const col=c=>String(c).startsWith('#')?c:`var(--${c})`;

/* ---------- charts ---------- */
let _pid=0;
function niceTicks(min,max,log){
  if(log){const a=Math.floor(Math.log10(min)+1e-9),b=Math.ceil(Math.log10(max)-1e-9),M=[],m=[];
    for(let e=a;e<=b;e++){M.push(Math.pow(10,e));for(let k=2;k<10;k++)m.push(k*Math.pow(10,e))}
    return{major:M.filter(v=>v>=min*0.9999&&v<=max*1.0001),minor:m.filter(v=>v>min&&v<max)}}
  const raw=(max-min)/6,mag=Math.pow(10,Math.floor(Math.log10(raw))),r=raw/mag,step=(r<1.5?1:r<3?2:r<7?5:10)*mag,o=[];
  for(let v=Math.ceil(min/step-1e-9)*step;v<=max+1e-9;v+=step)o.push(Math.abs(v)<Math.abs(step)*1e-6?0:+v.toPrecision(12));
  return{major:o,minor:[]};
}
class Plot{
  constructor(box,o){
    this.o=Object.assign({w:640,h:330,l:58,r:14,t:12,b:44,xlog:0,ylog:0,xrev:0,xmin:0,xmax:1,ymin:0,ymax:1,xl:'',yl:'',xf:null,yf:null,noy:0,title:''},o);
    this.wrap=h('div',{class:'plot'});if(this.o.title)this.wrap.append(h('div',{class:'pt'},this.o.title));
    this.host=h('div');this.wrap.append(this.host);box.append(this.wrap);this.id='pc'+(++_pid);this.it=[];this.lg=[];this.last=0;this.drawn=false;this.pins=[];{const _l=box.closest&&box.closest('.lab');if(_l&&_l._pl)_l._pl.push(this)}
    if(window.ResizeObserver)new ResizeObserver(()=>{const w=Math.round(this.host.getBoundingClientRect().width);if(this.drawn&&w>150&&Math.abs(w-this.last)>6)this.draw()}).observe(this.host);
  }
  set(o){Object.assign(this.o,o);return this}
  reset(){this.it=[];this.lg=[];return this}
  pin(){const ls=this.it.filter(i=>i.k==='line'&&!i.noPin).map(i=>({k:'line',pts:i.pts,c:i.c,w:1.4,op:.4,dash:'2 3'}));if(ls.length){this.pins.push(ls);if(this.pins.length>3)this.pins.shift();this.draw()}}
  unpin(){this.pins=[];this.draw()}
  hover(){
    const o=this.o,svg=this.host.firstChild;if(!svg)return;
    if(!this.rd){this.rd=h('div',{class:'rd','aria-hidden':'true'},'Hover or touch the plot to read values');this.wrap.append(this.rd)}
    const ns='http://www.w3.org/2000/svg',mk=()=>{const l=document.createElementNS(ns,'line');l.setAttribute('class','xh');l.style.display='none';svg.append(l);return l},vx=mk(),hy=mk();
    const inv=(f,a,b,lg)=>lg?Math.pow(10,Math.log10(a)+f*(Math.log10(b)-Math.log10(a))):a+f*(b-a);
    const move=e=>{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*o.w,py=(e.clientY-r.top)/r.height*o.h,L=o.l,R=o.w-o.r,T=o.t,B=o.h-o.b;
      if(px<L||px>R||py<T||py>B){vx.style.display=hy.style.display='none';return}
      let fx=(px-L)/(R-L);if(o.xrev)fx=1-fx;const x=inv(fx,o.xmin,o.xmax,o.xlog),y=inv((B-py)/(B-T),o.ymin,o.ymax,o.ylog);
      vx.setAttribute('x1',px);vx.setAttribute('x2',px);vx.setAttribute('y1',T);vx.setAttribute('y2',B);
      hy.setAttribute('x1',L);hy.setAttribute('x2',R);hy.setAttribute('y1',py);hy.setAttribute('y2',py);vx.style.display=hy.style.display='';
      this.rd.textContent='x = '+sci(x,3)+(o.noy?'':'    y = '+sci(y,3))};
    svg.addEventListener('pointermove',move);svg.addEventListener('pointerdown',move);
    svg.addEventListener('pointerleave',()=>{vx.style.display=hy.style.display='none'});
  }
  fx(v){const o=this.o;let f=o.xlog?(Math.log10(v)-Math.log10(o.xmin))/(Math.log10(o.xmax)-Math.log10(o.xmin)):(v-o.xmin)/(o.xmax-o.xmin);if(o.xrev)f=1-f;return o.l+f*(o.w-o.l-o.r)}
  fy(v){const o=this.o;const f=o.ylog?(Math.log10(v)-Math.log10(o.ymin))/(Math.log10(o.ymax)-Math.log10(o.ymin)):(v-o.ymin)/(o.ymax-o.ymin);return o.h-o.b-f*(o.h-o.t-o.b)}
  ok(x,y){const o=this.o;return isFinite(x)&&isFinite(y)&&(!o.xlog||x>0)&&(!o.ylog||y>0)}
  line(pts,s={}){this.it.push({k:'line',pts,...s});return this}
  dots(pts,s={}){this.it.push({k:'dots',pts,...s});return this}
  band(x0,x1,y0,y1,s={}){this.it.push({k:'band',x0,x1,y0,y1,...s});return this}
  area(pts,y0,s={}){this.it.push({k:'area',pts,y0,...s});return this}
  vline(x,s={}){this.it.push({k:'vline',x,...s});return this}
  hline(y,s={}){this.it.push({k:'hline',y,...s});return this}
  text(x,y,t,s={}){this.it.push({k:'text',x,y,t,...s});return this}
  legend(l){this.lg=l;return this}
  /* collision-safe labels: nudge annotation text down (or up) until it clears everything already placed; hide it if there is no room */
  dodge(T,B){
    const svg=this.host.querySelector('svg');if(!svg)return;
    const all=[...svg.querySelectorAll('text')];const ok=[];
    const box=t=>{try{const b=t.getBBox();return b.width>0?{x:b.x,y:b.y,w:b.width,h:b.height}:null}catch(e){return null}};
    const hit=(a,b)=>a.x<b.x+b.w-1&&b.x<a.x+a.w-1&&a.y<b.y+b.h-1&&b.y<a.y+a.h-1;
    for(const t of all){
      if(!t.getAttribute('style')&&!t.classList.contains('in')){const b=box(t);if(b)ok.push(b);continue}
      if(t.classList.contains('lbl')||t.classList.contains('in')){const b=box(t);if(b)ok.push(b);continue}
    }
    for(const t of all){
      if(!(t.getAttribute('style')&&!t.classList.contains('lbl')&&!t.classList.contains('in')))continue;
      let b=box(t);if(!b)continue;
      const y0=+t.getAttribute('y');let tries=0;
      const clash=()=>ok.find(o=>hit(b,o));
      let c=clash();
      while(c&&tries<14){const dy=c.y+c.h-b.y+1;t.setAttribute('y',(+t.getAttribute('y'))+dy);b=box(t);tries++;c=clash();if(b&&b.y+b.h>B)break}
      if(c||!b||b.y+b.h>B+2){t.setAttribute('y',y0);tries=0;
        b=box(t);c=clash();
        while(c&&tries<14){const dy=c.y-(b.y+b.h)-1;t.setAttribute('y',(+t.getAttribute('y'))+dy);b=box(t);tries++;c=clash();if(b&&b.y<T)break}
        if(c||!b||b.y<T-2){t.setAttribute('y',y0);t.style.opacity=0;continue}}
      ok.push(b);
    }
  }
  draw(){
    const o=this.o,cw=Math.round(this.host.getBoundingClientRect().width);
    if(cw>150){o.w=cw;o.h=Math.max(230,Math.round(cw*(o.hr||0.56)));this.last=cw}
    const L=o.l,R=o.w-o.r,T=o.t,B=o.h-o.b;
    const xt=o.xticks?{major:o.xticks.filter(v=>v>=o.xmin&&v<=o.xmax),minor:[]}:niceTicks(o.xmin,o.xmax,o.xlog),yt=niceTicks(o.ymin,o.ymax,o.ylog);
    let s=`<svg viewBox="0 0 ${o.w} ${o.h}" role="img" aria-label="${esc(o.title||o.yl)}"><defs><clipPath id="${this.id}"><rect x="${L}" y="${T}" width="${R-L}" height="${B-T}"/></clipPath></defs>`;
    xt.minor.forEach(v=>{const x=this.fx(v);s+=`<line class="grid" style="opacity:.35" x1="${x}" y1="${T}" x2="${x}" y2="${B}"/>`});
    yt.minor.forEach(v=>{const y=this.fy(v);s+=`<line class="grid" style="opacity:.35" x1="${L}" y1="${y}" x2="${R}" y2="${y}"/>`});
    xt.major.forEach(v=>{const x=this.fx(v);s+=`<line class="grid" x1="${x}" y1="${T}" x2="${x}" y2="${B}"/><text x="${x}" y="${B+15}" text-anchor="middle">${esc((o.xf||fmtTick)(v))}</text>`});
    if(!o.noy)yt.major.forEach(v=>{const y=this.fy(v);s+=`<line class="grid" x1="${L}" y1="${y}" x2="${R}" y2="${y}"/><text x="${L-6}" y="${y+3.5}" text-anchor="end">${esc((o.yf||fmtTick)(v))}</text>`});
    s+=`<g clip-path="url(#${this.id})">`;
    for(const i of [...this.pins.flat(),...this.it]){
      const c=col(i.c||'accent'),op=i.op==null?1:i.op;
      if(i.k==='band'){const x0=i.x0==null?o.xmin:i.x0,x1=i.x1==null?o.xmax:i.x1,y0=i.y0==null?o.ymin:i.y0,y1=i.y1==null?o.ymax:i.y1;
        const a=this.fx(x0),b=this.fx(x1),p=this.fy(y0),q=this.fy(y1);
        s+=`<rect x="${Math.min(a,b)}" y="${Math.min(p,q)}" width="${Math.abs(b-a)}" height="${Math.abs(q-p)}" style="fill:${c};opacity:${op}"/>`}
      else if(i.k==='area'){const P=i.pts.filter(p=>this.ok(p[0],p[1]));if(P.length>1){let d=P.map((p,j)=>(j?'L':'M')+this.fx(p[0]).toFixed(1)+','+this.fy(p[1]).toFixed(1)).join('');
        d+=`L${this.fx(P[P.length-1][0]).toFixed(1)},${this.fy(i.y0)}L${this.fx(P[0][0]).toFixed(1)},${this.fy(i.y0)}Z`;s+=`<path d="${d}" style="fill:${c};opacity:${op}"/>`}}
      else if(i.k==='line'){let d='',pen=false;for(const p of i.pts){if(this.ok(p[0],p[1])){d+=(pen?'L':'M')+this.fx(p[0]).toFixed(1)+','+this.fy(p[1]).toFixed(1);pen=true}else pen=false}
        if(d)s+=`<path d="${d}" style="fill:none;stroke:${c};stroke-width:${i.w||2};opacity:${op};${i.dash?'stroke-dasharray:'+i.dash+';':''}stroke-linejoin:round"/>`}
      else if(i.k==='dots'){for(const p of i.pts)if(this.ok(p[0],p[1]))s+=`<circle cx="${this.fx(p[0]).toFixed(1)}" cy="${this.fy(p[1]).toFixed(1)}" r="${i.r||3}" style="fill:${c};opacity:${op}"/>`}
      else if(i.k==='vline'){const x=this.fx(i.x);s+=`<line x1="${x}" y1="${T}" x2="${x}" y2="${B}" style="stroke:${c};stroke-width:${i.w||1.4};opacity:${op};stroke-dasharray:${i.dash||'5 4'}"/>`;
        if(i.label)s+=`<text x="${x+(i.anchor==='end'?-4:4)}" y="${i.bottom?B-6:T+(i.dy||12)}" text-anchor="${i.anchor||'start'}" style="fill:${c}">${esc(i.label)}</text>`}
      else if(i.k==='hline'){const y=this.fy(i.y);s+=`<line x1="${L}" y1="${y}" x2="${R}" y2="${y}" style="stroke:${c};stroke-width:${i.w||1.4};opacity:${op};stroke-dasharray:${i.dash||'5 4'}"/>`;
        if(i.label)s+=`<text x="${i.anchor==='end'?R-4:L+4}" y="${y-4}" text-anchor="${i.anchor||'start'}" style="fill:${c}">${esc(i.label)}</text>`}
      else if(i.k==='text'){if(this.ok(i.x,i.y))s+=`<text x="${this.fx(i.x)}" y="${this.fy(i.y)}" text-anchor="${i.anchor||'start'}" style="fill:${c};font-size:${i.size||11}px">${esc(i.t)}</text>`}
    }
    s+='</g>';
    s+=`<line class="axis" x1="${L}" y1="${B}" x2="${R}" y2="${B}"/>`;if(!o.noy)s+=`<line class="axis" x1="${L}" y1="${T}" x2="${L}" y2="${B}"/>`;
    s+=`<text class="lbl" x="${(L+R)/2}" y="${o.h-6}" text-anchor="middle">${esc(o.xl)}</text>`;
    if(o.yl&&!o.noy)s+=`<text class="lbl" transform="translate(13 ${(T+B)/2}) rotate(-90)" text-anchor="middle">${esc(o.yl)}</text>`;
    const cols=o.w>560?3:o.w>400?2:1;
    const rows=Math.ceil(this.lg.length/cols),lx=o.lgb&&cols===1?Math.max(L+10,R-200):L+10,lw=o.lgb&&cols===1?R-lx-10:R-L-20;
    this.lg.forEach((g,j)=>{const x=lx+(j%cols)*(lw/cols),y=(o.lgb?B-8-(rows-1)*14:T+12)+Math.floor(j/cols)*14;
      s+=`<line x1="${x}" y1="${y-3.5}" x2="${x+16}" y2="${y-3.5}" style="stroke:${col(g.c)};stroke-width:2.4;${g.dash?'stroke-dasharray:'+g.dash:''}"/><text class="in" x="${x+20}" y="${y}">${esc(g.l)}</text>`});
    s+='</svg>';this.host.innerHTML=s;this.drawn=true;this.dodge(T,B);this.hover();return this;
  }
}

/* ---------- controls ---------- */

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
  if(wn)root.append(h('details',{class:'wn',open:''},h('summary',{},'What to notice'),h('ul',{},wn.notice.map(t=>h('li',{html:t})))));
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

