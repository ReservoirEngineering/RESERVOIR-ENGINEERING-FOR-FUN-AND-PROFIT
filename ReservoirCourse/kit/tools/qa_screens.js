const {chromium}=require('playwright');
(async()=>{
 const b=await chromium.launch();
 for(const [name,vp,scheme] of [['desk',{width:1280,height:900},'light'],['mob',{width:390,height:800},'light'],['dark',{width:1280,height:900},'dark']]){
 const ctx=await b.newContext({viewport:vp,colorScheme:scheme,deviceScaleFactor:1});const pg=await ctx.newPage();
 await pg.goto('file://'+require('path').resolve(process.argv[2]||'dist/unconventional.html'));await pg.waitForTimeout(500);
 const go=async(id,idx)=>{await pg.evaluate(([id,idx])=>window.stepGo(id,idx),[id,idx]);await pg.waitForTimeout(150)};
 await go('start',0);await pg.screenshot({path:`q_${name}_start.png`});
 await go('m5',2);await pg.screenshot({path:`q_${name}_m5chk.png`});
 await go('m3',3);await pg.screenshot({path:`q_${name}_m3.png`});
 // overflow check on all steps for mobile
 if(name==='mob'){let bad=0;for(let k=0;k<80;k++){const o=await pg.evaluate(()=>({o:document.documentElement.scrollWidth>document.documentElement.clientWidth+1,l:document.querySelector('.stp-l').textContent,dis:document.querySelector('.stp-bar .btn.pri').disabled}));if(o.o){bad++;console.log('MOB OVERFLOW',o.l)}if(o.dis)break;await pg.click('.stp-bar .btn.pri');await pg.waitForTimeout(40)}console.log('mobile overflow count',bad)}
 await ctx.close();}
 await b.close();
})();
