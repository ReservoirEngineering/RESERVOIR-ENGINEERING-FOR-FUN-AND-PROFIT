const fs=require('fs'),katex=require('/opt/npm-tools/node_modules/katex');
const rd=f=>fs.readFileSync(f,'utf8');
const imgs=JSON.parse(rd('imgs.json'));
function mml(tex,display){
  let o=katex.renderToString(tex,{output:'mathml',displayMode:display,throwOnError:true,strict:'ignore'});
  o=o.replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/g,'').replace(/<semantics>/g,'').replace(/<\/semantics>/g,'');
  if(/['\\\n`]/.test(o.replace(/<[^>]+>/g,''))&&false)throw new Error('bad char '+tex);
  return o.replace(/'/g,'&#39;').replace(/\n/g,' ');
}
function conv(t,src,js){
  const fx=x=>js?x.replace(/\\\\/g,'\\'):x;
  t=t.replace(/⟪([\s\S]*?)⟫/g,(m,x)=>{try{return mml(fx(x.trim()),true)}catch(e){throw new Error(src+': '+x+' :: '+e.message)}});
  t=t.replace(/⟦([\s\S]*?)⟧/g,(m,x)=>{try{return mml(fx(x.trim()),false)}catch(e){throw new Error(src+': '+x+' :: '+e.message)}});
  return t;
}
const parts=process.argv.slice(2);
const css=rd('css.html');
const body=['body_a.html','body_b.html','body_c.html'].map(f=>conv(rd(f),f)).join('\n');
let js=['engine2.js','engine3x.js','phdata.js','infra.js','wn.js','ui_engine.js','checks_a.js','checks_b.js','checks_c.js','labs_d.js','checks_d.js','quiz_new.js','worked_rules.js','labs_a.js','labs_b.js','labs_c.js','stepper.js','wire.js'].filter(f=>fs.existsSync(f)).map(f=>'/* ---- '+f+' ---- */\n'+conv(rd(f),f,true)).join('\n');
const head=rd('head.html');
let html=head.replace('{{CSS}}',css)+'\n'+body.replace(/\{\{IMG:(\w+)\}\}/g,(m,n)=>'data:image/png;base64,'+imgs[n])+'\n<script>\n'+js+'\n</script>\n';
html=html.replace(/\{\{IMG:(\w+)\}\}/g,(m,n)=>'data:image/png;base64,'+imgs[n]);
fs.writeFileSync('index.html',html);
console.log('built',html.length);
