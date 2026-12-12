const fs=require('fs'),vm=require('vm');
const sb={console,Math,CK:{},WK:{},DER:{}};
sb.MCQ=(mod,tag,q,opts,ans,why)=>({mod,tag,type:'mcq',q,opts,ans,why});
sb.MS=(mod,q,opts,why)=>({mod,tag:'Select all',type:'multi',q,opts,why});
sb.NUM=(mod,q,unit,ans,tol,hint,why)=>({mod,tag:'Check',type:'num',q,unit,ans,tol,hint,why});
vm.createContext(sb);
for(const f of ['engine2.js']) vm.runInContext(fs.readFileSync(f,'utf8'),sb,{filename:f});
// make top-level const visible: run again with var replacement not needed since checks call functions
sb.CK=sb.CK||{};
for(const f of ['checks_a.js','M2.js','M3.js','M4.js','M5.js','M6.js','checks_b.js','worked.js','checks_c.js','M9.js','M10.js','M11.js','M12.js','quiz_add.js','quiz_new.js']){ try{vm.runInContext(fs.readFileSync(f,'utf8'),sb,{filename:f})}catch(e){console.error(f,e.message)} }
const CK=vm.runInContext('CK',sb);
module.exports=CK;
if(require.main===module){
 for(const [id,c] of Object.entries(CK)){
  if(c.type==='mcq'){
   const L=c.opts.map(o=>o[0].length);
   console.log('\n'+id,'ans='+'ABCD'[c.ans],'lens='+L.join('/'));
   console.log('Q:',c.q);
   c.opts.forEach((o,i)=>console.log(' '+'ABCD'[i]+(i===c.ans?'*':' '),o[0],' || ',o[1]));
   console.log(' WHY:',c.why);
  } else console.log('\n'+id,'NUM',c.ans,c.unit,'|',c.q.slice(0,150));
 }
}
