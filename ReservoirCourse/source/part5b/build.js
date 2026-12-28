const fs=require('fs'),katex=require('/opt/npm-tools/node_modules/katex');
const rd=f=>fs.readFileSync(f,'utf8');
const imgs={};
function mml(tex,display){
  let o=katex.renderToString(tex,{output:'mathml',displayMode:display,throwOnError:true,strict:'ignore'});
  o=o.replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/g,'').replace(/<semantics>/g,'').replace(/<\/semantics>/g,'');
  if(/['\\\n`]/.test(o.replace(/<[^>]+>/g,''))&&false)throw new Error('bad char '+tex);
  return o.replace(/'/g,'&#39;').replace(/\n/g,' ');
}
function protect(x){ // replace ${expr} (balanced) by a text token so KaTeX can render the rest
  const vars=[];let o='',i=0;
  while(i<x.length){
    if(x[i]==='$'&&x[i+1]==='{'){let d=0,j=i+1;for(;j<x.length;j++){if(x[j]==='{')d++;else if(x[j]==='}'){d--;if(d===0)break}}
      vars.push(x.slice(i,j+1));o+='\\text{ZZVAR'+(vars.length-1)+'ZZ}';i=j+1}
    else{o+=x[i];i++}}
  return{x:o,vars};}
function restore(m,vars){return m.replace(/<mtext>ZZVAR(\d+)ZZ<\/mtext>/g,(a,k)=>'<mn>'+vars[+k]+'</mn>')}
function conv(t,src,js){
  const fx=x=>js?x.replace(/\\\\/g,'\\'):x;
  t=t.replace(/⟪([\s\S]*?)⟫/g,(m,x)=>{try{const p=protect(x.trim());return restore(mml(fx(p.x),true),p.vars)}catch(e){throw new Error(src+': '+x+' :: '+e.message)}});
  t=t.replace(/⟦([\s\S]*?)⟧/g,(m,x)=>{try{const p=protect(x.trim());return restore(mml(fx(p.x),false),p.vars)}catch(e){throw new Error(src+': '+x+' :: '+e.message)}});
  return t;
}
const parts=process.argv.slice(2);
const css=rd('css.html');
const body=['body_a.html','body_b.html','body_c.html'].map(f=>conv(rd(f),f)).join('\n')
  // "From the field" boxes still holding the placeholder are left out; write the story and they appear
  .replace(/^[ \t]*<div class="supp"><span class="tag s">From the field<\/span>Add your own story here.*<\/div>[ \t]*\n?/gm,'');
let js=['engine5b.js','data5b.js','infra.js','wn.js','wn_b.js','wn_c.js','ui_engine.js','derivs.js','derivs_b.js','derivs_c.js','labs_a.js','labs_b.js','labs_c.js','quiz_a.js','quiz_b.js','quiz_c.js','worked.js','worked_b.js','worked_c.js','worked_rules.js','stepper.js','wire.js'].filter(f=>fs.existsSync(f)).map(f=>'/* ---- '+f+' ---- */\n'+conv(rd(f),f,true)).join('\n');
const head=rd('head.html');
let html=head.replace('{{CSS}}',css)+'\n'+body.replace(/\{\{IMG:(\w+)\}\}/g,(m,n)=>'data:image/png;base64,'+imgs[n])+'\n<script>\n'+js+'\n</script>\n';
html=html.replace(/\{\{IMG:(\w+)\}\}/g,(m,n)=>'data:image/png;base64,'+imgs[n]);
fs.writeFileSync('index.html',html);
console.log('built',html.length);
