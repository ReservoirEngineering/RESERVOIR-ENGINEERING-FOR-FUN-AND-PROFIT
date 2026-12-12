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
// extra statistics
const items=Object.entries(CK).filter(([i,c])=>c.type==='mcq');
const ratio=[];items.forEach(([id,c])=>{const L=c.opts.map(o=>rl(o[0]));const r=L[c.ans]/(L.filter((_,i)=>i!==c.ans).reduce((a,b)=>a+b,0)/(L.length-1));if(r<0.75||r>1.33)ratio.push(id+' '+r.toFixed(2))});
console.log('ratio outside 0.75-1.33:',ratio.length,ratio.join(', '));
const lab=Object.values(CK).filter(c=>c.tag==='Lab check').length;console.log('lab-linked',lab,'of',Object.keys(CK).length);
const bad=[];Object.entries(CK).forEach(([id,c])=>{const t=JSON.stringify(c.opts||'')+c.q;if(/all of the above|none of the above/i.test(t))bad.push(id+' aota');if(c.type==='mcq'&&/\b(always|never)\b/i.test(c.opts.map(o=>o[0]).join(' ')))bad.push(id+' absolute')});console.log('giveaways',bad.join(', '));
const leak=[];Object.entries(CK).forEach(([id,c])=>{if(c.type==='num'&&c.hint){const a=String(+Number(c.ans).toPrecision(4));if(c.hint.replace(/,/g,'').includes(a))leak.push(id)}});console.log('hint leaks',leak.join(', '));
console.log('MS options w/o explanation',Object.entries(CK).filter(([i,c])=>c.type==='multi').filter(([i,c])=>c.opts.some(o=>!o[2]&&!o[1])).map(x=>x[0]).join(','));
