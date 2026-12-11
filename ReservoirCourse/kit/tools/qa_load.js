const {chromium}=require('playwright');
(async()=>{
 const b=await chromium.launch();const pg=await b.newPage({viewport:{width:1280,height:900}});
 const errs=[];pg.on('pageerror',e=>errs.push('PAGEERR '+e.message));pg.on('console',m=>{if(m.type()==='error')errs.push('CONSOLE '+m.text())});
 await pg.goto('file://'+require('path').resolve(process.argv[2]||'dist/unconventional.html'));await pg.waitForTimeout(800);
 console.log('errs',errs);
 console.log(await pg.evaluate(()=>({cur:document.querySelector('.cur-mod')&&document.querySelector('.cur-mod').id,stp:document.querySelectorAll('.stp').length,labs:[...document.querySelectorAll('.lab')].map(l=>l.id+':'+l.children.length).join(' '),bar:document.querySelector('.stp-l').textContent})));
 await pg.screenshot({path:'s_start.png'});
 await b.close();
})();
