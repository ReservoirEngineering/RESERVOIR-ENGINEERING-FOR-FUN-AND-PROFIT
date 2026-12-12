/* ============ ENGINE: reserves shading, barriers, third-party red flags, AI use review, the SPE Code ============ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const linspace=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const f0=(v,d=0)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f1=v=>f0(v,1),f2=v=>f0(v,2),f3=v=>f0(v,3),f4=v=>f0(v,4),f5=v=>Number(v).toFixed(5);
const pc0=v=>f0(100*v,0)+'%',pc1=v=>f0(100*v,1)+'%',pc2=v=>f0(100*v,2)+'%';
const usdM=v=>(v<0?'−$':'$')+f2(Math.abs(v))+' million';
/* ---------- Lab 2: hyperbolic decline and the size of a type curve (synthetic) ---------- */
/* q in bbl/D, D in 1/year, b dimensionless (0<b<1), qel economic limit in bbl/D; EUR in bbl */
const rateAt=(qi,Di,b,t)=>qi/Math.pow(1+b*Di*t,1/b);
const lifeYr=(qi,Di,b,qel)=>qel>=qi?0:(Math.pow(qi/qel,b)-1)/(b*Di);
const TCAP=30; /* years: a fixed cap on the forecast life */
const eurHyp=(qi,Di,b,qel)=>{if(qel>=qi)return 0;const t=Math.min(TCAP,lifeYr(qi,Di,b,qel)),q=rateAt(qi,Di,b,t);return 365.25*Math.pow(qi,b)/((1-b)*Di)*(Math.pow(qi,1-b)-Math.pow(q,1-b))};
const lifeCap=(qi,Di,b,qel)=>Math.min(TCAP,lifeYr(qi,Di,b,qel));
const EUR0={sup:{qi:700,Di:1.10,b:0.60,qel:15},bk:{qi:760,Di:0.95,b:0.70,qel:12}};
const EURPRE={
  sup:{name:'Supported case',v:{...EUR0.sup}},
  mod:{name:'Modest shading on every input',v:{...EUR0.bk}},
  agg:{name:'Aggressive shading',v:{qi:840,Di:0.80,b:0.85,qel:10}}
};
/* ---------- Lab 3: barriers between a hazard and its consequence (synthetic, simplified) ---------- */
/* chance that every barrier fails on demand; beta is the share of failure caused by something common to all barriers */
const allFail=(p,beta)=>(1-beta)*p.reduce((a,x)=>a*x,1)+beta*Math.min(...p);
const BAR0={f:0.50,p1:0.10,p2:0.10,p3:0.10,beta:0.05,C:250,N:10,pNew:0.10,cost:0.8};
function barRun(S){
  const base=[S.p1,S.p2,S.p3],withNew=[...base,S.pNew];
  const fr=allFail(base,S.beta),fn=allFail(withNew,S.beta);
  const evB=S.f*fr,evN=S.f*fn,eloss=evB*S.C,elossN=evN*S.C;
  const avoided=(eloss-elossN)*S.N,ratio=S.cost>0?avoided/S.cost:Infinity;
  const stage=[S.f,S.f*S.p1,S.f*S.p1*S.p2,S.f*S.p1*S.p2*S.p3];
  return{fr,fn,evB,evN,eloss,elossN,avoided,ratio,stage};
}
/* ---------- Lab 4: third-party red flags (teaching rule built from the checklist in the text) ---------- */
const FLAGS=[
 {id:'gov',t:'A government decision is pending that the work could influence',stop:false},
 {id:'val',t:'Someone asks for a value that is not in the contract or the policy',stop:false},
 {id:'own',t:'Nobody has identified who owns and controls the counterparty',stop:false},
 {id:'fee',t:'The fee is out of proportion to the service (set by the fee slider)',stop:false,auto:true},
 {id:'cash',t:'Payment is requested in cash, as an advance, or to an offshore account unrelated to the services',stop:true},
 {id:'succ',t:'Pay depends on winning a permit or contract, not on deliverables',stop:false},
 {id:'appr',t:'There is no written approval from legal or compliance',stop:false},
 {id:'cont',t:'A vendor says personal contacts will clear a permit blockage',stop:true}
];
const FEE_LIMIT=150; /* percent of the market benchmark, a teaching threshold */
function flagRun(on,fee){
  const s={...on,fee:fee>FEE_LIMIT};
  const n=FLAGS.filter(f=>s[f.id]).length,stops=FLAGS.filter(f=>f.stop&&s[f.id]).length;
  const level=(stops>0||n>=3)?2:n>=1?1:0;
  return{n,stops,level,s};
}
const FLAGACT=['Proceed under the normal controls, and record the real purpose of the payment.','Pause. Get written legal or compliance review and finish due diligence before any value changes hands.','Stop and escalate to legal or compliance. Do not pay, and plan the schedule so the work does not depend on this payment.'];
/* ---------- Lab 5: AI-assisted storage design (synthetic case) ---------- */
const AI0={tool:'public',pasted:true,auth:false,pctv:0.70,checks:1,indep:false,note:false,sealed:true,reqd:false};
const NREF=40;
const AICHK=['Pressure envelope respects the caprock fracture limit','Area of Review covers the full pressure footprint','Baseline monitoring is complete','All permit elements are present'];
function aiRun(S){
  const conf=(S.tool==='public'&&S.pasted&&!S.auth)?1:0;
  const gaps=4-S.checks,unver=Math.round(NREF*(1-S.pctv));
  const needReview=(S.sealed&&!S.indep)?1:0;
  const extern=S.pasted||S.tool==='public';
  const discl=(S.reqd||extern)&&!S.note?1:0;
  const open=conf+gaps+(unver>0?1:0)+needReview+discl;
  const charge=gaps>0?(S.sealed?'Not acceptable: rebuild with documented calculations and get an independent review before sealing.':'Draft only: label it as a draft and close the gaps before any release.'):(S.sealed&&!S.indep?'Calculations are complete. Obtain an independent technical review before sealing.':'Responsible charge is supported by the calculations and the review.');
  const conft=conf?'Not acceptable: inform the client, contain the data exposure and change the process.':'Acceptable under the stated controls: no nonpublic data went to an uncontrolled tool, or the client authorized it.';
  const dis=S.reqd?(S.note?'Disclosure is required here and is made in the methods note.':'Disclosure is required here and is missing.'):(extern?(S.note?'Not required here, and the methods note provides it.':'Not required here, but strongly advisable because client data were processed externally.'):'Not required here. A methods note is still good practice if AI shaped the content.');
  const cit=unver>0?`Verify the ${unver} unconfirmed references against the sources before release.`:'All references are confirmed.';
  return{conf,gaps,unver,needReview,discl,open,charge,conft,dis,cit};
}
/* ---------- Lab 6 and module 6: SPE Code of Conduct for Members (version of April 13, 2025), reproduced with permission ---------- */
const CODE_PRE='SPE expects its members to exhibit the highest standards of competency, honesty, integrity, and impartiality; be fair and equitable; and accept personal responsibility for adherence to applicable laws, protecting the environment, and safeguarding public welfare in their professional actions and behavior. These principles govern professional conduct in serving the interests of the public, clients, employers, colleagues, and their profession.';
const CODE_LEAD='In any activity relating to SPE or its programs, activities, or events, members shall:';
const CODE=[
 ['Professional Competence and Qualifications','Offer services only within their areas of competence and ensure the full disclosure of their qualifications.'],
 ['Integrity and Fairness','Be honest, ethical, and fair in all professional matters, communications, and statements.'],
 ['Societal Responsibility and Public Understanding','Put the safety of the general public first, consider the societal impacts of their work, and help to extend public understanding of relevant issues.'],
 ['Public Health and Safety','Advise clients/employers on any actions that may adversely affect public health and safety, taking further appropriate disclosure actions, if necessary.'],
 ['Environmental Responsibility','Recommend measures to minimize adverse environmental impacts of projects and designs, as far as practicable.'],
 ['Public Statements','Refrain from statements made on behalf of SPE, their employers, or clients without consent. All public statements, including on social media, should be done with the highest degree of respect, integrity, and honesty. When making public statements (including posting on social media), SPE members must (i) not disclose confidential SPE information; (ii) express only personal opinions; and (iii) never represent themselves as a spokesperson for SPE.'],
 ['Professional Relationships','Engage in professional relationships without discrimination with regard to any characteristic or activity protected by law. Promote the full exchange of differing perspectives and opinions, regardless of source.'],
 ['Confidentiality','Act as faithful agents or trustees for employers and clients. Maintain confidentiality of materials, not using company, confidential or proprietary material and/or resources for personal gain. Ensure that steps are taken to guard intellectual property rights, data security, privacy, and digital communications.'],
 ['Conflicts of Interest','Disclose to affected parties known or potential conflicts of interest or other circumstances which might influence—or appear to influence—judgment or impair the fairness or quality of their performance.'],
 ['Continuous Learning and Professional Development','Enhance their own professional competence; support the professional development of others.'],
 ['Accountability and Recognition','Accept responsibility for actions, seek and provide constructive criticism, and credit contributions of others appropriately.'],
 ['Legal Compliance and Ethical Practice','Comply with applicable laws, canons, and ethical standards in engineering practice. Support others to do so, and report violations.'],
 ['Anti-Bribery and Corruption','Refrain from engaging in bribery or corruption, directly or indirectly, always maintaining high professional and ethical standards.'],
 ['Civility and Non-Harassment','Refrain from engaging in any behavior that undermines the dignity and respect of other SPE members or SPE staff, including but not limited to persistent, malicious, or unwelcome mistreatment, whether verbal, physical, or otherwise, that harms, intimidates, offends, degrades, or humiliates another. SPE members must keep all interactions between and among fellow SPE members and SPE staff respectful and avoid offensive verbal, physical, virtual, or written interactions. For more information, please consult the SPE Anti-Harassment Policy.']
];
const CODE_VIOL=['Violations of the SPE Code of Conduct (even if the complainant does not consider himself or herself a victim) should be reported to SPE\'s President at president@spe.org. Reports of violations should include specific details and reference the applicable Code of Conduct item. All concerns reported in good faith will be held in confidence and investigated according to the SPE Conduct Review Committee (CRC) Procedures. The CRC will not consider member complaints against the member\'s employer or complaints regarding economic issues.',
 'The CRC Chair is the current Chairperson of the Audit Committee and the other members are the current CEO, President, President-Elect, and Immediate Past President. After due consideration, the CRC may impose no penalty, give a warning, suspend the member\'s SPE membership for a set period, or permanently expel the member from SPE membership.',
 'Violations of the SPE Code of Conduct by a holder of SPE Certification (SPEC) may result in the revocation of that certification.'];
const CODE_HIST=['Approved by the Board of Directors February 25, 1985','Revised by the Board of Directors September 26, 2004','Revised by the Board of Directors September 19, 2010','Revised by the Board of Directors September 29, 2013','Revised by the Board of Directors April 13, 2025'];
const words=s=>String(s).trim().split(/\s+/).filter(Boolean).length;
const codeWords=()=>CODE.map(c=>words(c[1]));
/* situations for the matcher in Lab 6 (invented for teaching): the item that fits best, and a note */
const SITS=[
 ['An engineer who has only worked shale wells is asked to sign the design for a sour-service well.',1,'The design is outside the engineer\'s competence. The Code asks members to offer services only within their areas of competence.'],
 ['A draft reserves report leaves out a data set that makes the result look worse.',2,'Leaving out unfavourable data is not honest or fair in a professional communication.'],
 ['A member helps a community group understand the pressure-test results for a disposal well near their homes.',3,'Helping to extend public understanding of relevant issues is part of this item.'],
 ['A member sees a change that could endanger people near a pipeline. The employer ignores her warning.',4,'The item asks members to advise on actions that may harm public health and safety, and to take further appropriate disclosure actions if necessary.'],
 ['A member recommends a vent-gas capture system to cut a project\'s emissions.',5,'Recommending measures that minimize adverse environmental impact, as far as practicable.'],
 ['A member posts that "SPE believes" a proposed regulation is wrong.',6,'A member may express only personal opinions and must never present themselves as a spokesperson for SPE.'],
 ['A project lead leaves a qualified engineer off a team because of a characteristic that the law protects.',7,'Professional relationships are to be free of discrimination on protected characteristics.'],
 ['A member takes an employer\'s proprietary reservoir model to use in a side consulting job.',8,'Company proprietary material must not be used for personal gain.'],
 ['A member\'s spouse owns shares in a service company bidding on a contract the member evaluates. The member says nothing.',9,'Known or potential conflicts, including those that only appear to influence judgment, must be disclosed to affected parties.'],
 ['A team lead cancels junior engineers\' training time every quarter to meet deadlines.',10,'Members are to support the professional development of others.'],
 ['A member publishes a method developed by a colleague without crediting the colleague.',11,'Crediting the contributions of others appropriately is part of accountability.'],
 ['A member learns that a colleague has falsified test records, and reports it.',12,'Members are to comply with ethical standards, support others to do so, and report violations.'],
 ['A member hands an inspector an envelope of cash to speed a permit.',13,'Bribery is excluded, directly or indirectly.'],
 ['A member repeatedly mocks a junior colleague at a workshop until she leaves the room.',14,'Persistent mistreatment that degrades or humiliates another member is excluded.']
];
/* cumulative oil at time t (years) for hyperbolic decline, bbl */
const cumHyp=(qi,Di,b,t)=>365.25*Math.pow(qi,b)/((1-b)*Di)*(Math.pow(qi,1-b)-Math.pow(rateAt(qi,Di,b,t),1-b));
/* ---------- Lab 1: duties engaged by a work product (a study checklist built from the duties named in the text) ---------- */
const DUTIES=[
 'Work within my area of competence',
 'Keep the data, assumptions and calculations traceable',
 'State the limits and uncertainty of the result',
 'Disclose conflicts of interest',
 'Invite an independent review',
 'Confirm the local rules on licence and scope before accepting responsibility',
 'Keep records of direct control, review and the basis for conclusions',
 'Have a licensed professional take responsible charge'
];
/* product: 0 internal analysis, 1 public filing, 2 sealed or certified design; reg: practice is regulated (licence required) */
function dutyEngaged(product,reg){
  const e=[1,1,1,1,0,0,0,0];
  if(product>=1){e[4]=1;e[5]=1}
  if(product>=2){e[6]=1;if(reg)e[7]=1}
  return e;
}
