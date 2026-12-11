const {chromium}=require('playwright');
(async()=>{
 const b=await chromium.launch();const pg=await (await b.newContext({viewport:{width:1280,height:900}})).newPage();
 const errs=[];pg.on('pageerror',e=>errs.push('PAGEERR '+e.message));
 await pg.goto('file://'+require('path').resolve(process.argv[2]||'dist/unconventional.html'));await pg.waitForTimeout(500);
 await pg.click('#bStep'); // show all
 const res=await pg.evaluate(()=>{
   const out=[];
   for(const id of Object.keys(CK)){
     const c=CK[id],card=document.getElementById('ck-'+id);if(!card){out.push(id+' MISSING');continue}
     const btn=card.querySelector('.btn.pri'),fb=card.querySelector('.fb');
     if(c.type==='mcq'){
       const labs=[...card.querySelectorAll('label.o')];let okc=0,badc=0;
       labs.forEach((l,i)=>{l.querySelector('input').checked=true;btn.click();if(fb.classList.contains('good'))okc++;else if(fb.classList.contains('bad'))badc++});
       // reset
       out.push(id+' mcq good='+okc+' bad='+badc);
     }else if(c.type==='multi'){
       const labs=[...card.querySelectorAll('label.o')];
       // pick all -> bad
       labs.forEach(l=>l.querySelector('input').checked=true);btn.click();const allBad=fb.classList.contains('bad');
       // pick correct only by text
       labs.forEach(l=>{const t=l.innerText.trim();const o=c.opts.find(o=>o[0]===t);l.querySelector('input').checked=!!(o&&o[1])});btn.click();
       out.push(id+' multi allBad='+allBad+' correct='+fb.classList.contains('good'));
     }else{
       const inp=card.querySelector('input[type=text]');inp.value=String(c.ans);btn.click();out.push(id+' num '+(fb.classList.contains('good')?'ok':'FAIL'));
     }
   }
   for(const id of Object.keys(WK)){const card=document.getElementById('ck-'+id);if(!card){out.push(id+' MISSING');continue}
     const ins=[...card.querySelectorAll('input')];WK[id].inputs.forEach((x,k)=>ins[k].value=String(x.ans));card.querySelector('.btn.pri').click();out.push(id+' worked '+card.querySelector('.fb').className)}
   return out;
 });
 console.log(res.join('\n'));
 console.log('progress',await pg.innerText('#plabel'));
 console.log('errs',errs);
 await b.close();
})();
