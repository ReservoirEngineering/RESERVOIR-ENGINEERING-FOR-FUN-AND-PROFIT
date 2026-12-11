function boot(){
  initNav();initChecks();
  const labs={lab1,lab2,lab3,lab4,lab5,lab6,lab7a,lab7b,lab8,lab9};
  for(const[id,fn]of Object.entries(labs)){const el=document.getElementById(id);if(el){try{fn(el)}catch(err){el.append(h('p',{class:'note'},'This lab could not start: '+err.message))}}}
  initHook();initRating();initDrawer();initExport();initStepper();
  $('#nChecks').textContent=ALLIDS.length+' checkpoints';
  refreshProgress();
}
boot();
