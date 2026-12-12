const {chromium}=require('playwright');const path=require('path');const URL='file://'+path.resolve(process.argv[2]||'index.html');
(async()=>{const b=await chromium.launch();const errs=[];
 for(const [w,h,theme] of [[1360,900,'light'],[390,844,'dark']]){
  const c=await b.newContext({viewport:{width:w,height:h},colorScheme:theme});const p=await c.newPage();p.on('pageerror',e=>errs.push('PAGEERR '+e.message));
  await p.goto(URL);await p.waitForTimeout(600);
  let n=0,bad=[];
  for(let k=0;k<400;k++){
    const st=await p.evaluate(()=>{const de=document.documentElement,cur=document.querySelector('.cur-stp');if(!cur)return{none:1};
      const txt=cur.innerText;const emptyPlot=[...cur.querySelectorAll('.plot svg')].some(s=>s.getBoundingClientRect().width<50);
      return{sw:de.scrollWidth,cw:de.clientWidth,nan:/\bNaN\b|undefined|\[object/.test(txt),emptyPlot,lbl:document.querySelector('.stp-l').textContent,len:txt.length}});
    if(st.none){bad.push('no cur-stp');break}
    n++;if(st.sw>st.cw+1||st.nan||st.emptyPlot||st.len<20)bad.push(JSON.stringify(st));
    const nx=await p.$('.stp-bar .btn.pri');if(await nx.isDisabled())break;await nx.click();
  }
  console.log(w,theme,'steps walked',n,'problems',bad.slice(0,6));
  await p.screenshot({path:'qa_step_'+w+'_end.png'});
  // back works, mode toggle works
  await p.click('#bStep');const shown=await p.evaluate(()=>document.body.classList.contains('stepping'));
  console.log(' toggled to show-all; stepping class =',shown);
  await c.close();
 }
 console.log('errs',errs);await b.close()})();
