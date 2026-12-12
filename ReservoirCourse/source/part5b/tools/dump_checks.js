const fs=require('fs'),vm=require('vm'),path=require('path');
const dir=path.join(__dirname,'..');
const sb={console,Math};vm.createContext(sb);
const files=['engine5b.js','data5b.js','infra.js','labs_a.js','labs_b.js','labs_c.js','quiz_a.js','quiz_b.js','quiz_c.js','worked.js'];
const pre="const MCQ=(mod,tag,q,opts,ans,why)=>({mod,tag,type:'mcq',q,opts,ans,why});const MS=(mod,q,opts,why)=>({mod,tag:'Select all',type:'multi',q,opts,why});const NUM=(mod,q,unit,ans,tol,hint,why)=>({mod,tag:'Check',type:'num',q,unit,ans,tol,hint,why});const CK={},WK={},DER={};";
let code=pre+files.filter(f=>fs.existsSync(path.join(dir,f))).map(f=>fs.readFileSync(path.join(dir,f),'utf8')).join('\n')+';({CK,WK})';
const R=vm.runInContext(code,sb,{filename:'part5b'});
module.exports=R.CK;
if(require.main===module){
 for(const [id,c] of Object.entries(R.CK)){
  if(c.type==='mcq'){console.log('\n'+id,'ans='+'ABCD'[c.ans],'lens='+c.opts.map(o=>o[0].length).join('/'));console.log('Q:',c.q);c.opts.forEach((o,i)=>console.log(' '+'ABCD'[i]+(i===c.ans?'*':' '),o[0],' || ',o[1]));}
  else console.log('\n'+id,c.type,c.ans,c.unit||'','|',c.q.slice(0,140));
 }
}
