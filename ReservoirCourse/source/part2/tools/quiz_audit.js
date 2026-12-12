const CK=require('./dump_checks.js');
const rl=s=>s.replace(/⟦([^⟧]*)⟧/g,(m,x)=>x.replace(/\\\\[a-zA-Z]+/g,'x')).replace(/<[^>]+>/g,'').length;
let n=0,uniq=0,pos=[0,0,0,0],flag=[],ms=0,num=0,noexp=0;
for(const [id,c] of Object.entries(CK)){
 if(c.type==='num'){num++;continue}
 if(c.type==='multi'){ms++;continue}
 n++;pos[c.ans]++;
 const L=c.opts.map(o=>rl(o[0])),mx=Math.max(...L),mn=Math.min(...L);
 const longest=L.filter(l=>l===mx).length===1&&L[c.ans]===mx; if(longest){uniq++;flag.push(id+' longest')}
 if(mx>1.6*mn)flag.push(id+' spread '+L.join('/'));
 c.opts.forEach((o,i)=>{if(i!==c.ans&&(!o[1]||o[1].length<8))noexp++});
}
console.log({mcq:n,ms,num,pos,correctUniquelyLongest:uniq,share:(uniq/n).toFixed(2),noexp});
console.log(flag.join('\n'));
