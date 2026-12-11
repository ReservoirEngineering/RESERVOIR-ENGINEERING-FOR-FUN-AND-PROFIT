const {chromium}=require('playwright');
(async()=>{
 const b=await chromium.launch();const ctx=await b.newContext({viewport:{width:1280,height:900},deviceScaleFactor:1});const pg=await ctx.newPage();
 const errs=[];pg.on('pageerror',e=>errs.push('PAGEERR '+e.message));
 await pg.goto('file://'+require('path').resolve(process.argv[2]||'dist/unconventional.html'));await pg.waitForTimeout(500);
 const showLab=async id=>{await pg.evaluate(id=>{const s=document.getElementById(id).closest('section'),w=document.getElementById(id).closest('.stp');window.stepGo(s.id,+w.dataset.i)},id);await pg.waitForTimeout(150)};
 // lab5
 await showLab('lab5');
 await pg.click('#lab5 .presets button:nth-child(1)');
 await pg.fill('#s-lab5-ctl-pi-n','2000');await pg.press('#s-lab5-ctl-pi-n','Enter');await pg.waitForTimeout(100);
 console.log('LAB5 stiff/2000:',await pg.innerText('#lab5 .out'));
 await pg.click('#lab5 .presets button:nth-child(2)');console.log('LAB5 typical:',(await pg.innerText('#lab5 .out')).split('\n')[0]);
 // pin + hover
 await pg.click('#lab5 .lh-r button:first-child');await pg.fill('#s-lab5-ctl-g-n','2e-4');await pg.press('#s-lab5-ctl-g-n','Enter');
 await pg.hover('#lab5 .plot svg',{position:{x:300,y:120}});console.log('hover:',await pg.innerText('#lab5 .rd'));
 console.log('pins btn:',await pg.innerText('#lab5 .lh-r'));
 await pg.click('#lab5 details.calc summary');console.log('calc:',(await pg.innerText('#lab5 .calc-b')).slice(0,200).replace(/\n/g,' | '));
 await pg.screenshot({path:'s_lab5.png'});
 // lab1 typed perm
 await showLab('lab1');await pg.fill('#s-lab1-ctl-k-n','100 nD');await pg.press('#s-lab1-ctl-k-n','Enter');console.log('LAB1 k typed:',(await pg.innerText('#lab1 .out')).split('\n')[0],await pg.inputValue('#s-lab1-ctl-k-n'));
 await pg.screenshot({path:'s_lab1.png'});
 // lab2
 await showLab('lab2');await pg.click('#lab2 .presets button:nth-child(2)');console.log('LAB2 1500-500:',(await pg.innerText('#lab2 .out')).split('\n').slice(0,3).join(' | '));
 await pg.click('#lab2 .presets button:nth-child(4)');console.log('LAB2 8000-500:',(await pg.innerText('#lab2 .out')).split('\n').slice(0,3).join(' | '));
 await pg.fill('#s-lab2-ctl-Tf-n','200');await pg.press('#s-lab2-ctl-Tf-n','Enter');await pg.fill('#s-lab2-ctl-p1-n','10000');await pg.press('#s-lab2-ctl-p1-n','Enter');
 console.log('LAB2 z at 10000:',(await pg.innerText('#lab2 .out')).split('\n').slice(-1)[0]);
 // lab8
 await showLab('lab8');console.log('LAB8 default:',(await pg.innerText('#lab8 .out')).replace(/\n/g,' | '));
 await pg.click('#lab8 .presets button:nth-child(2)');console.log('LAB8 step:',(await pg.innerText('#lab8 .out')).replace(/\n/g,' | ').slice(0,300));
 await pg.screenshot({path:'s_lab8.png'});
 await pg.click('#lab8 .presets button:nth-child(1)');
 // lab9 handles
 await showLab('lab9');
 await pg.fill('#s-lab9-ctl-lo-n','20');await pg.press('#s-lab9-ctl-lo-n','Enter');console.log('LAB9 lo20 -> lo,hi:',await pg.inputValue('#s-lab9-ctl-lo-n'),await pg.inputValue('#s-lab9-ctl-hi-n'));
 await pg.fill('#s-lab9-ctl-lo-n','0.1');await pg.press('#s-lab9-ctl-lo-n','Enter');await pg.fill('#s-lab9-ctl-hi-n','30');await pg.press('#s-lab9-ctl-hi-n','Enter');
 console.log('LAB9 wide:',await pg.innerText('#lab9 .out >> nth=0'));
 await pg.click('#lab9 .btn.pri');await pg.waitForTimeout(100);console.log('LAB9 locked:',await pg.innerText('#lab9 .out >> nth=0'));
 console.log('nav m9 cnt:',await pg.innerText('#nav a[data-mod=m9]'));
 console.log('errs',errs);
 await b.close();
})();
