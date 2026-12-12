const {chromium}=require('playwright');const path=require('path');const URL='file://'+path.resolve('index.html');
(async()=>{const b=await chromium.launch();const errs=[];
 // storage blocked
 let c=await b.newContext({viewport:{width:1360,height:900}});await c.addInitScript(()=>{Object.defineProperty(window,'localStorage',{get(){throw new Error('blocked')}})});
 let p=await c.newPage();p.on('pageerror',e=>errs.push('NOSTORE '+e.message));await p.goto(URL);await p.waitForTimeout(600);
 console.log('storage-blocked labs ok',await p.evaluate(()=>document.querySelectorAll('.lab svg').length>20));await c.close();
 c=await b.newContext({viewport:{width:1360,height:900}});await c.addInitScript(()=>{try{localStorage.setItem('ucrl-p5a-v1',JSON.stringify({stepmode:false}));}catch(e){}});p=await c.newPage();p.on('pageerror',e=>errs.push(e.message));
 await p.goto(URL);await p.waitForTimeout(600);
 // images
 await p.evaluate(async()=>{for(let y=0;y<document.body.scrollHeight;y+=700){window.scrollTo(0,y);await new Promise(r=>setTimeout(r,40))}});await p.waitForTimeout(500);
 console.log('broken images',await p.evaluate(()=>[...document.images].filter(i=>!i.complete||i.naturalWidth===0).length),'of',await p.evaluate(()=>document.images.length));
 // shuffle between reloads
 const o1=await p.evaluate(()=>document.querySelector('#ck-m1q1').innerText);await p.reload();await p.waitForTimeout(400);const o2=await p.evaluate(()=>document.querySelector('#ck-m1q1').innerText);
 await p.reload();await p.waitForTimeout(400);const o3=await p.evaluate(()=>document.querySelector('#ck-m1q1').innerText);console.log('shuffled between reloads',!(o1===o2&&o2===o3));
 // sidebar progress first/last
 console.log('nav',await p.evaluate(()=>[...document.querySelectorAll('#nav a')].map(a=>a.textContent.slice(-8)).join(' | ')));
 // label overlap in plots at 3 settings
 const ov=await p.evaluate(async()=>{const res=[];for(const lab of document.querySelectorAll('.lab')){const sl=[...lab.querySelectorAll('input[type=range]')];for(const pass of [0,0.5,1]){sl.forEach(s=>{s.value=+s.min+pass*(+s.max-+s.min);s.dispatchEvent(new Event('input',{bubbles:true}))});
  for(const svg of lab.querySelectorAll('.plot svg')){const T=[...svg.querySelectorAll('text')].filter(t=>t.textContent.trim()&&!t.closest('defs')).map(t=>({t:t.textContent,r:t.getBoundingClientRect()})).filter(x=>x.r.width>0);
   for(let i=0;i<T.length;i++)for(let j=i+1;j<T.length;j++){const a=T[i].r,b=T[j].r;const ox=Math.min(a.right,b.right)-Math.max(a.left,b.left),oy=Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top);if(ox>3&&oy>3)res.push(lab.id+' p'+pass+': "'+T[i].t.slice(0,18)+'" x "'+T[j].t.slice(0,18)+'"')}}}}return [...new Set(res)]});
 console.log('overlaps',ov.length);ov.slice(0,25).forEach(x=>console.log(' ',x));
 // screenshots of labs
 await p.reload();await p.waitForTimeout(500);
 for(const id of ['lab2','lab4','lab10','lab12b','lab12d']){const el=await p.$('#'+id);await el.scrollIntoViewIfNeeded();await el.screenshot({path:'qa_'+id+'.png'})}
 console.log('errs',errs);await b.close()})();
