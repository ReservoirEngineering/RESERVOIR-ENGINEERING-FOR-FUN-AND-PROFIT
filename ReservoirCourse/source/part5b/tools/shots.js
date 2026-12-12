const {chromium}=require('playwright');const path=require('path');
(async()=>{const b=await chromium.launch();
for(const [w,theme] of [[1360,'light'],[390,'dark']]){const c=await b.newContext({viewport:{width:w,height:900},colorScheme:theme,deviceScaleFactor:1});const p=await c.newPage();
await c.addInitScript(()=>{try{localStorage.setItem('ucrl-p5b-v1',JSON.stringify({stepmode:false}))}catch(e){}});
await p.goto('file://'+path.resolve('index.html'));await p.waitForTimeout(700);
for(const id of ['lab1','lab2','lab3','lab4','lab5','lab6','lab7','lab8','lab9','lab10','lab11','lab12','lab13','lab14']){const el=await p.$('#'+id);await el.scrollIntoViewIfNeeded();await p.waitForTimeout(150);await el.screenshot({path:`/tmp/s_${id}_${w}.png`})}
await c.close()}
await b.close()})()
