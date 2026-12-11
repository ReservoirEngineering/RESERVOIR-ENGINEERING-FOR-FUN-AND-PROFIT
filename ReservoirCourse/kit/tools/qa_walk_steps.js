const {chromium}=require('playwright');
(async()=>{
 const b=await chromium.launch();const ctx=await b.newContext({viewport:{width:1280,height:900}});const pg=await ctx.newPage();
 const errs=[];pg.on('pageerror',e=>errs.push('PAGEERR '+e.message));
 await pg.goto('file://'+require('path').resolve(process.argv[2]||'dist/unconventional.html'));await pg.waitForTimeout(600);
 // walk all steps
 const report=[];
 for(let k=0;k<200;k++){
   const info=await pg.evaluate(()=>{const l=document.querySelector('.stp-l').textContent;const o=document.documentElement.scrollWidth>document.documentElement.clientWidth;const nan=/NaN|undefined|Infinity/.test(document.querySelector('.cur-stp').innerText);return{l,o,nan,svgs:document.querySelectorAll('.cur-stp svg').length}});
   report.push(info);
   if(info.o||info.nan)console.log('PROBLEM',JSON.stringify(info));
   const disabled=await pg.evaluate(()=>document.querySelector('.stp-bar .btn.pri').disabled);
   if(disabled)break;
   await pg.click('.stp-bar .btn.pri');await pg.waitForTimeout(60);
 }
 console.log('steps walked',report.length,report[report.length-1].l);
 console.log('errs',errs);
 await b.close();
})();
