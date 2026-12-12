const {chromium}=require('playwright');const path=require('path');
const URL='file://'+path.resolve(process.argv[2]||'index.html');
(async()=>{
 const b=await chromium.launch();const errs=[];
 const ctx=await b.newContext({viewport:{width:1280,height:900}});await ctx.addInitScript(()=>{Math.random=()=>0.9999999;try{localStorage.setItem('ucrl-p5b-v1',JSON.stringify({stepmode:false}));}catch(e){}});const pg=await ctx.newPage();
 pg.on('pageerror',e=>errs.push('PAGEERR '+e.message));pg.on('console',m=>{if(m.type()==='error'&&!/fonts|ERR_|403|Failed to load resource/.test(m.text()))errs.push('CONSOLE '+m.text())});
 await pg.goto(URL);await pg.waitForTimeout(800);
 // labs
 const labInfo=await pg.evaluate(()=>[...document.querySelectorAll('.lab')].map(l=>({id:l.id,kids:l.children.length,wn:!!l.querySelector('details.wn'),calc:!!l.querySelector('details.calc'),pin:!!l.querySelector('.lh-r'),sliders:l.querySelectorAll('input[type=range]').length,typed:l.querySelectorAll('input.ni').length,plots:l.querySelectorAll('.plot').length})));
 console.log('labs',labInfo.length);labInfo.forEach(l=>{if(!l.wn||!l.calc||!l.pin||!l.sliders&&l.id!=='lab9'||l.plots===0)console.log(' LAB ISSUE',JSON.stringify(l))});
 // exercise sliders: min, max
 let nan=[];
 for(const l of labInfo){
   const n=await pg.evaluate(async(id)=>{const lab=document.getElementById(id),bad=[];const txt=()=>lab.innerText;
     const sl=[...lab.querySelectorAll('input[type=range]')];
     for(const pass of ['min','max','mid']){for(const s of sl){const mn=+s.min,mx=+s.max;s.value=pass==='min'?mn:pass==='max'?mx:(mn+mx)/2;s.dispatchEvent(new Event('input',{bubbles:true}))}
       if(/NaN|undefined|Infinity/.test(txt()+lab.innerHTML.replace(/<[^>]+>/g,'')))bad.push(pass)}
     // sliders restored to mid then default presets? leave.
     return bad},l.id);
   if(n.length)nan.push(l.id+':'+n.join(','));
 }
 console.log('NaN/undefined in labs:',nan);
 // pins
 const pinOK=await pg.evaluate(()=>{const lab=document.getElementById('lab3');const b=lab.querySelector('.lh-r button');if(b)b.click();return lab.querySelectorAll('svg path[style*="2 3"]').length});
 console.log('pins drawn lab1',pinOK);
 // typed value
 const typed=await pg.evaluate(()=>{const lab=document.getElementById('lab1');const ni=lab.querySelector('input.ni');if(!ni)return 'no typed';ni.value='40';ni.dispatchEvent(new Event('change'));const s=lab.querySelector('input[type=range]');return s.value});
 console.log('typed value ->slider',typed);
 // checks
 await pg.reload();await pg.waitForTimeout(600);
 const res=await pg.evaluate(()=>{const out=[];
   for(const id of Object.keys(CK)){const c=CK[id],card=document.getElementById('ck-'+id);if(!card){out.push(id+' MISSING');continue}
     const btn=card.querySelector('.btn.pri'),fb=card.querySelector('.fb');
     if(c.type==='mcq'){const labs=[...card.querySelectorAll('label.o')];let ok=0,bad=0;const order=[...labs.keys()].filter(i=>i!==c.ans).concat([c.ans]);
       order.forEach(i=>{labs[i].querySelector('input').checked=true;btn.click();if(fb.classList.contains('good'))ok++;else if(fb.classList.contains('bad'))bad++});
       if(ok!==1||bad!==3)out.push(id+' mcq ok='+ok+' bad='+bad);
       if(card.querySelectorAll('details.why li').length!==3)out.push(id+' why-count '+card.querySelectorAll('details.why li').length);
     }else if(c.type==='multi'){const labs=[...card.querySelectorAll('label.o')];
       labs.forEach(l=>l.querySelector('input').checked=true);btn.click();const allBad=fb.classList.contains('bad');
       labs.forEach((l,i)=>{l.querySelector('input').checked=!!c.opts[i][1]});btn.click();
       if(!allBad||!fb.classList.contains('good'))out.push(id+' multi allBad='+allBad+' good='+fb.classList.contains('good'));
     }else{const inp=card.querySelector('input[type=text]');inp.value=String(c.ans);btn.click();if(!fb.classList.contains('good'))out.push(id+' num FAIL');}
   }
   for(const id of Object.keys(WK)){const card=document.getElementById('ck-'+id);if(!card){out.push(id+' MISSING');continue}
     const w=WK[id];const sol=card.querySelector('.sol');
     const hidden0=!sol.classList.contains('on');
     const ins=[...card.querySelectorAll('input')];
     // two wrong tries unlock
     ins.forEach(i=>i.value='0');card.querySelector('.btn.pri').click();const lock1=[...card.querySelectorAll('.btn')].find(b=>b.textContent==='Show worked solution').disabled;
     card.querySelector('.btn.pri').click();const lock2=[...card.querySelectorAll('.btn')].find(b=>b.textContent==='Show worked solution').disabled;
     w.inputs.forEach((x,k)=>ins[k].value=String(x.ans));card.querySelector('.btn.pri').click();
     if(!hidden0||!lock1||lock2||!card.querySelector('.fb').classList.contains('good'))out.push(id+' worked rule: hidden0='+hidden0+' lock1='+lock1+' lock2='+lock2+' good='+card.querySelector('.fb').classList.contains('good'));
   }
   return out});
 console.log('check problems:',res);
 console.log('progress',await pg.innerText('#plabel'));
 const rv=await pg.evaluate(()=>[...document.querySelectorAll('.review')].map(r=>r.innerText.slice(0,70).replace(/\n/g,' | ')));console.log('reviews',rv.length);
 // overflow and NaN text at desktop + phone, light + dark
 for(const [w,h,theme] of [[1280,900,'light'],[390,844,'light'],[390,844,'dark'],[1280,900,'dark']]){
   const c2=await b.newContext({viewport:{width:w,height:h},colorScheme:theme});await c2.addInitScript(()=>{try{localStorage.setItem('ucrl-p5b-v1',JSON.stringify({stepmode:false}));}catch(e){}});const p=await c2.newPage();p.on('pageerror',e=>errs.push('PAGEERR '+e.message));
   await p.goto(URL);await p.waitForTimeout(700);
   const r=await p.evaluate(()=>{const de=document.documentElement;const over=[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.right>de.clientWidth+1&&r.width>0&&!e.closest('.wide,.tbl,pre,.eq,.sheetwrap,table,.dtab,.scroll,svg')}).slice(0,6).map(e=>e.tagName+'.'+e.className+' '+Math.round(e.getBoundingClientRect().right));
     const txt=document.body.innerText;return{sw:de.scrollWidth,cw:de.clientWidth,over,nan:/\bNaN\b|undefined|\[object/.test(txt),bg:getComputedStyle(document.body).backgroundColor}});
   console.log(w+'px',theme,JSON.stringify(r));
   if(w===390&&theme==='light'){await p.screenshot({path:'qa_390_light.png'});}
   if(w===1280&&theme==='dark'){await p.evaluate(()=>document.getElementById('lab3').scrollIntoView());await p.screenshot({path:'qa_desk_dark_lab3.png'});}
   await c2.close();
 }
 console.log('errs',errs);
 await b.close();
})();
