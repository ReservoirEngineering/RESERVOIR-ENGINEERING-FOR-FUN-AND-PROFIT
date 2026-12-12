const {chromium}=require('playwright');const path=require('path');
(async()=>{const b=await chromium.launch();let bad=[];
for(const w of [1360,390]){const p=await b.newPage({viewport:{width:w,height:900}});await p.addInitScript(()=>{try{localStorage.setItem('ucrl-p5b-v1',JSON.stringify({stepmode:false}))}catch(e){}});await p.goto('file://'+path.resolve('index.html'));await p.waitForTimeout(500);
const chk=(id)=>p.evaluate((id)=>{const out=[];document.querySelectorAll('#'+id+' svg').forEach((sv,si)=>{const t=[...sv.querySelectorAll('text')].filter(x=>x.textContent.trim()&&!x.closest('.hov')).map(x=>({s:x.textContent.trim().slice(0,22),r:x.getBoundingClientRect()}));for(let i=0;i<t.length;i++)for(let j=i+1;j<t.length;j++){const a=t[i].r,c=t[j].r;if(a.width&&c.width&&a.left<c.right-1&&c.left<a.right-1&&a.top<c.bottom-1&&c.top<a.bottom-1)out.push(t[i].s+' / '+t[j].s)}});return out},id);
for(const id of ['lab1','lab2','lab3','lab4','lab5','lab6','lab7','lab8','lab9','lab10','lab11','lab12','lab13','lab14']){
 const sets=[{},{preset:1},{preset:2},{preset:3},{max:1}];
 for(const st of sets){
  await p.evaluate(([id,st])=>{const lab=document.getElementById(id);if(st.preset!=null){const bs=[...lab.querySelectorAll('.presets button')];if(bs[st.preset])bs[st.preset].click()}if(st.max){lab.querySelectorAll('input[type=range]').forEach(s=>{s.value=s.max;s.dispatchEvent(new Event('input',{bubbles:true}))})}},[id,st]);
  const r=await chk(id);if(r.length)bad.push(w+' '+id+' '+JSON.stringify(st)+' '+[...new Set(r)].join(' | '));
 }}
await p.close()}
console.log('overlaps',bad.length);bad.forEach(x=>console.log(x));await b.close()})()
