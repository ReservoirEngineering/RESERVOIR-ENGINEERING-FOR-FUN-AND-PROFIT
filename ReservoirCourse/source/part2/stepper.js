/* ---------- step-through mode (one idea per page) ---------- */
function initStepper(){
  const secs=$$('main > section[data-nav]'),S={};
  secs.forEach(sec=>{
    const split=p=>{const k=[...p.children].findIndex((el,i)=>i>0&&el.tagName==='H3');if(k<0)return;const np=h('div',{class:'prose'});[...p.children].slice(k).forEach(x=>np.append(x));p.after(np);split(np)};
    $$('.prose',sec).forEach(p=>{if(p.parentElement===sec)split(p)});
    const act=el=>el.matches('.lab,[data-check],[data-worked],[data-review],.hook');
    const groups=[];let cur=null;
    [...sec.children].forEach(el=>{
      if(!cur){cur={els:[el],act:act(el)};groups.push(cur);return}
      if(act(el)){cur={els:[el],act:true};groups.push(cur)}
      else if(cur.act||el.tagName==='H3'||(el.classList.contains('prose')&&el.firstElementChild&&el.firstElementChild.tagName==='H3')){cur={els:[el],act:false};groups.push(cur)}
      else cur.els.push(el);
    });
    S[sec.id]=groups.map((g,i)=>{const w=h('div',{class:'stp','data-i':i});g.els[0].before(w);g.els.forEach(e=>w.append(e));return w});
  });
  const ids=secs.map(s=>s.id),bar=h('div',{class:'stp-bar',role:'navigation','aria-label':'Step controls'});
  const back=h('button',{class:'btn',type:'button'},'◀ Back'),next=h('button',{class:'btn pri',type:'button'},'Next ▶'),lbl=h('span',{class:'stp-l'}),dots=h('span',{class:'stp-d'});
  bar.append(back,h('div',{class:'stp-m'},lbl,dots),next);$('main').append(bar);
  const st=()=>ST.d.step||(ST.d.step={m:'start',i:0});
  const on=()=>document.body.classList.contains('stepping');
  function go(m,i,noscroll){
    const n=S[m].length;i=Math.max(0,Math.min(n-1,i));ST.d.step={m,i};ST.save();
    secs.forEach(s=>s.classList.toggle('cur-mod',s.id===m));
    S[m].forEach((w,k)=>w.classList.toggle('cur-stp',k===i));
    $$('#nav a').forEach(a=>a.classList.toggle('cur',a.dataset.mod===m));
    refreshBar();const ca=$('#nav a.cur');if(window.innerWidth<=900&&ca&&ca.scrollIntoView)ca.scrollIntoView({block:'nearest',inline:'center'});if(!noscroll)window.scrollTo({top:0,behavior:'instant'});
    window.dispatchEvent(new Event('resize'));
  }
  function refreshBar(){
    const{m,i}=st(),n=S[m].length,mi=ids.indexOf(m),last=i===n-1,nm=ids[mi+1];
    lbl.textContent=secs[mi].dataset.nav+' · step '+(i+1)+' of '+n;
    dots.innerHTML='';S[m].forEach((w,k)=>dots.append(h('i',{class:k===i?'on':k<i?'past':''})));
    back.disabled=mi===0&&i===0;
    next.textContent=last?(nm?'Next module ▶':'End'):'Next ▶';next.disabled=last&&!nm;
  }
  window.refreshStep=()=>{if(on())refreshBar()};
  window.stepGo=go;
  back.addEventListener('click',()=>{const{m,i}=st();if(i>0)go(m,i-1);else{const mi=ids.indexOf(m);if(mi>0)go(ids[mi-1],S[ids[mi-1]].length-1)}});
  next.addEventListener('click',()=>{const{m,i}=st();if(i<S[m].length-1)go(m,i+1);else{const mi=ids.indexOf(m);if(ids[mi+1])go(ids[mi+1],0)}});
  document.addEventListener('keydown',e=>{if(!on()||e.target.closest('input,textarea,select,button,[contenteditable]'))return;if(e.key==='ArrowRight')next.click();if(e.key==='ArrowLeft')back.click()});
  $('#nav').addEventListener('click',e=>{const a=e.target.closest('a[data-mod]');if(a&&on()){e.preventDefault();go(a.dataset.mod,0)}});
  document.addEventListener('click',e=>{const a=e.target.closest('a[data-ck]');if(!a||!on())return;const el=document.getElementById('ck-'+a.dataset.ck);if(!el)return;e.preventDefault();
    const w=el.closest('.stp'),sec=el.closest('section');if(w&&sec)go(sec.id,+w.dataset.i,true),el.scrollIntoView({block:'center'})});
  const btn=$('#bStep');
  const set=v=>{ST.d.stepmode=v;ST.save();document.body.classList.toggle('stepping',v);btn.textContent=v?'Switch to show-all view':'Switch to step-by-step view';if(v){const s=st();go(s.m,s.i)}else{secs.forEach(s=>s.classList.remove('cur-mod'));}};
  btn.addEventListener('click',()=>set(!on()));
  const start=ST.d.stepmode!==false;set(start);
}
