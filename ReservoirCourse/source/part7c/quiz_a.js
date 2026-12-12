/* ============ CHECKS: modules 1-3 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
const E2=o=>eurHyp(o.qi,o.Di,o.b,o.qel)/1000;
const BRq=(o={})=>barRun({...BAR0,...o});
const ARq=(o={})=>aiRun({...AI0,...o});
/* ---------------- M1 ---------------- */
CK.m1q1=Q('m1',`Why does the law give licensed engineers a limited monopoly over certain tasks?`,
 `So the public can rely on competent service where errors are costly, with clear accountability for the work`,
 [[`To protect practitioners' incomes from competition by less experienced colleagues who charge lower fees`,`Pay is not the purpose. The limit exists to protect health, safety, property and the environment, and the public interest is the reason for it.`],
  [`To let engineers inside operating companies set aside their employers' targets whenever they disagree`,`Independence means judgment anchored to the evidence, not freedom from every business goal. Licensure does not give that general exemption.`],
  [`To replace the professional codes of conduct with statutory rules that a regulator enforces directly`,`Codes state duties beyond law or contract. They work alongside licensing and are not replaced by it.`]],2,
 `The monopoly is tied to accountability: if the law says who may do the work, it also says who answers for it.`);
CK.m1q2=Q('m1',`In Lab 1 the work product is a sealed design in a setting with a licensing exemption. You change the setting to "Regulated practice: licence required". What happens to the count of engaged duties?`,
 `It rises from ${dutyEngaged(2,false).reduce((a,b)=>a+b,0)} to ${dutyEngaged(2,true).reduce((a,b)=>a+b,0)}, because a licensed professional must now take responsible charge`,
 [[`It falls, because a licence replaces the need for an independent review of the design`,`A licence does not replace review. The duty to invite an independent review stays engaged, and the count does not fall.`],
  [`It stays at ${dutyEngaged(2,false).reduce((a,b)=>a+b,0)}, because the setting only changes the duties of internal analysis`,`The setting changes the sealed case: in a regulated practice a licensed professional takes responsible charge, which adds a duty.`],
  [`It rises by three, because each of the review, records and local-rules duties is counted a second time`,`Each duty is counted once. Only the responsible-charge duty is added by the regulated setting.`]],0,
 `The count of duties is the same list of basics plus what the work product and the setting add.`,true);
CK.m1q3=Q('m1',`Which statement best describes independence for a professional engineer?`,
 `Advice stays anchored to the evidence, even when pay or targets push toward a different answer`,
 [[`The engineer works alone and does not ask colleagues or outside reviewers to look at the work`,`Independence does not mean isolation. Independent review is one of the ways to protect judgment.`],
  [`The engineer keeps the employer's data confidential even when the data show a hazard to the public`,`Protecting confidential information goes together with refusing to conceal hazards. Confidentiality does not outrank public safety.`],
  [`The engineer's pay comes from the professional society instead of from the employer or client`,`Pay can come from an employer or client. The point is that the pay arrangement should not compromise independent judgment.`]],3,
 `Independence is about the basis of the advice, not about who pays or who else is involved.`);
CK.m1n1=LAB(NUM('m1',`In Lab 1 choose "Public filing or reserves report" and "Company practice with a licensing exemption". How many of the eight duties are engaged?`,`duties`,dutyEngaged(1,false).reduce((a,b)=>a+b,0),0.01,
 `Four basic duties apply to all work. A public filing adds two more: the independent review and the check of the local rules.`,
 `The four basic duties plus the independent review and the check of local rules give ${dutyEngaged(1,false).reduce((a,b)=>a+b,0)}. The records of direct control and responsible charge are added only for a sealed design.`));
CK.m1s=MS('m1',`Which duties apply to every piece of engineering work, including an internal analysis that never leaves the team?`,[
 [`Work within your area of competence`,true,`Competence is a basic duty for all work.`],
 [`Keep the data, assumptions and calculations traceable`,true,`Traceability lets others check and learn from the work.`],
 [`State the limits and uncertainty of the result`,true,`Others will rely on the result, so its limits must be stated.`],
 [`Disclose conflicts of interest`,true,`A conflict that might influence judgment is disclosed whatever the work product.`],
 [`Have a licensed professional take responsible charge`,false,`This duty is engaged for a sealed design in a regulated practice, not for every piece of work.`],
 [`Keep records of direct control for a seal`,false,`These records belong to a sealed design, where the engineer takes ownership of the methods and content.`],
 [`Confirm the local rules on licence and scope`,false,`This check is engaged when taking responsibility for a public filing or a sealed deliverable.`]],
 `Four basic duties apply to all work. The others come with a public filing, a seal or a regulated practice.`);
/* ---------------- M2 ---------------- */
CK.m2q1=Q('m2',`A team lead proposes a slightly higher initial rate, a slightly slower decline and a slightly higher b than the data support, because "each is within the uncertainty". What is the main problem?`,
 `Small shading on several inputs compounds into a large overstatement, and each choice needs a source in the data`,
 [[`There is none, because each input is inside its own range, so the result must also be inside the range of the data`,`The inputs act together. A result built from several favorable picks can lie well outside what the data support.`],
  [`The estimate will be conservative, since a slower decline lowers the estimated recovery`,`A slower decline raises the recovery. The shading moves the estimate up, not down.`],
  [`The change affects only the first year of production, so it is a question of timing and not of total oil`,`The late-time rate is what moves most, and the total oil changes with it. This is not only a timing effect.`]],1,
 `A reserves estimate has to be reproducible from the data. A shaded input needs a reason that a third party can check.`);
CK.m2q2=Q('m2',`In Lab 2 choose "Modest shading on every input", then move only b back to the supported value ${f2(EUR0.sup.b)}. What happens to the booked EUR?`,
 `It falls from about ${f0(E2(EUR0.bk))} to about ${f0(E2({...EUR0.bk,b:EUR0.sup.b}))} Mbbl, so much of the gap came from the exponent`,
 [[`It stays at about ${f0(E2(EUR0.bk))} Mbbl, because b changes only the first year of the forecast`,`The exponent controls the late-time rate, so it changes the total oil. The EUR moves.`],
  [`It rises above ${f0(E2(EUR0.bk))} Mbbl, because a smaller b means a slower decline and more oil`,`A smaller b gives a faster fall at late time and less oil. The EUR goes down.`],
  [`It falls to exactly ${f0(E2(EUR0.sup))} Mbbl, the supported value, because b is the only input that differs`,`The booked initial rate, decline and limit also differ from the supported case, so the EUR does not return to the supported value.`]],3,
 `Each input moves the EUR. The exponent has an especially large effect on the late-time rate.`,true);
CK.m2q3=Q('m2',`Which practice best supports an ethical reservoir engineer's estimate of reserves?`,
 `Keeping the raw data and the source of each input, so that a third party can reproduce the main conclusions`,
 [[`Choosing the single most favorable case so that management can decide quickly and with confidence`,`A single favorable number hides the range and the assumptions. The engineer presents ranges with the assumptions stated.`],
  [`Giving outside evaluators the data that support the base case, to keep their work free of confusion`,`Selective information steers the result. Outside evaluators must be allowed to work independently with the full information.`],
  [`Deleting the intermediate files once the report is signed, to protect the company's confidential material`,`Traceability needs the data lineage to be kept. Deleting it removes the means for others to check the work.`]],2,
 `An estimate that cannot be reproduced cannot be defended.`);
{const a=100*(E2(EURPRE.agg.v)/E2(EURPRE.sup.v)-1);
CK.m2n1=LAB(NUM('m2',`In Lab 2 choose "Aggressive shading". By what percentage does the booked EUR exceed the supported EUR?`,`%`,a,0.02,
 `Read both EUR values in the output. The excess is the booked EUR divided by the supported EUR, minus one, times 100.`,
 `⟦\\dfrac{${f0(E2(EURPRE.agg.v))}}{${f0(E2(EURPRE.sup.v))}}-1=${f2(a/100)}⟧, which is about ${f0(a)} percent. The forecast reaches its 30-year cap.`));}
{const a=lifeYr(500,1,0.5,10);
CK.m2n2=NUM('m2',`A hyperbolic decline has an initial rate of 500 bbl/D, an initial decline of 1.0 per year, b = 0.5 and an economic limit of 10 bbl/D. How many years does it take for the rate to fall to the limit?`,`years`,a,0.01,
 `Use life = [(q_i/q_el)^b − 1]/(b D_i), with q_i/q_el = 50.`,
 `⟦\\dfrac{(500/10)^{0.5}-1}{0.5\\times1.0}=\\dfrac{${f3(Math.sqrt(50))}-1}{0.5}=${f2(a)}⟧ years.`);}
CK.m2s=MS('m2',`Which statements fit ethical handling of data and automated models in operations?`,[
 [`Preserve the raw data and document each transformation of it`,true,`Documented lineage is how others can check the work.`],
 [`Validate a model with data held out of the fit, and watch its performance over time`,true,`A model that fit history can drift, and held-out data show how it will do on new cases.`],
 [`Keep human oversight effective where a model informs decisions that affect safety or the environment`,true,`The engineer must understand the model's limits, so oversight has to be able to catch a mistaken output.`],
 [`Treat the cybersecurity of control systems as a safety matter and work with specialists on it`,true,`A breach of a control system can have physical consequences.`],
 [`Overwrite the raw data once a cleaned version exists`,false,`Raw data are the record from which the cleaned set came, so they are kept.`],
 [`Pick the sensors whose readings give the preferred answer if the conclusion is later confirmed`,false,`Selecting data for the answer you want is cherry-picking, and a later confirmation does not repair it.`],
 [`A model that matched history needs no further monitoring`,false,`Conditions change, and performance has to be watched.`]],
 `Keep the lineage, test the model on new data, and keep a person able to catch an error.`);
/* ---------------- M3 ---------------- */
CK.m3q1=Q('m3',`In the eight-step method for deciding when duties collide, where do bow-tie analysis and ALARP reasoning belong?`,
 `Step 5, when you develop alternatives that reduce harm and respect the duties`,
 [[`Step 1, naming the tension, because they show where the pressure on the engineer comes from`,`Step 1 asks what kind of pressure is at work: authority, loyalty, a favor or a sense of duty to step in. The risk methods come later.`],
  [`Step 7, deciding and acting, as a way to record the choice after it has been made`,`Step 7 is the decision and the action. The risk methods are used earlier to build the alternatives from which you choose.`],
  [`Step 8, reflecting, as a review method to run after something has gone wrong`,`Reflection improves the process afterward. Bow-tie and ALARP reasoning look for practicable risk reduction before a decision.`]],0,
 `They help you find options that reduce harm, which is the job of step 5.`);
CK.m3q2=Q('m3',`In Lab 3 at the default settings, three barriers each fail one time in ten. What is the chance that all three fail?`,
 `About ${f3(BRq().fr)}, not 0.001, because a common cause sets a floor under the product`,
 [[`${f3(0.001)}, the product of the three one-in-ten chances, since each barrier is separate`,`That value is the answer for independent failures. A common-cause share of ${pc0(BAR0.beta)} raises it several times.`],
  [`${f3(0.1)}, because each barrier fails one time in ten and the chain is as weak as one barrier`,`The chain is stronger than one barrier, because all three must fail. The common cause adds to the product but does not make it as large as one barrier alone.`],
  [`${f3(BAR0.beta)}, the common-cause share itself, because that is how often the barriers fail together`,`The common-cause share is multiplied by the smallest failure chance, here 0.1, which gives ${f4(BAR0.beta*0.1)}. That term adds to the independent term.`]],1,
 `The result is (1 − β) times the product plus β times the smallest failure chance.`,true);
CK.m3q3=Q('m3',`Which feature of a workplace best helps people raise concerns early?`,
 `Several reporting paths, protection for people who pause work, and investigations that look for system causes`,
 [[`One reporting path through line management, so that concerns reach the person who runs the schedule`,`A single path can be blocked by the very pressure the concern is about. Several paths are needed.`],
  [`Letting each manager decide how to respond to a person who reports, so that the response fits the case`,`Retaliation has to be treated as a serious violation. Leaving the response to each manager's discretion does not protect people.`],
  [`An anonymous hotline that replaces reporting to line management, health and safety, or legal functions`,`Hotlines are one path among several. Replacing the other paths removes options people may need.`]],2,
 `People speak up when they expect to be heard and protected.`);
{const r=BRq().evB*1000;
CK.m3n1=LAB(NUM('m3',`In Lab 3 at the default settings, how many hazard events per 1,000 years does the model give with the three existing barriers?`,`events per 1,000 years`,r,0.02,
 `Events per year are the demand rate times the chance that all barriers fail, and the output reports both. Multiply by 1,000.`,
 `⟦0.50\\times${f4(BRq().fr)}=${f4(BRq().evB)}⟧ events per year, so ${f2(r)} events per 1,000 years.`));}
{const r=BRq({beta:0});
CK.m3n2=LAB(NUM('m3',`In Lab 3 choose "No common cause". What is the ratio of expected loss avoided to the cost of the new barrier?`,`ratio`,r.ratio,0.02,
 `The output gives the loss avoided over the years of operation and the cost. Divide the first by the second.`,
 `Avoided ${f3(r.avoided)} $ million over ${BAR0.N} years against a cost of ${f2(BAR0.cost)} $ million: ratio ${f2(r.ratio)}. At the base case it was ${f2(BRq().ratio)}.`));}
CK.m3s=MS('m3',`Which statements about the barrier model are correct?`,[
 [`A common cause sets a floor of β times the smallest failure chance under the chance that all barriers fail`,true,`The independent term goes to zero as barriers are added, and the common-cause term remains.`],
 [`A new barrier that shares a failure cause with the existing barriers lowers the chance that all fail by less than independence would suggest`,true,`Only the independent share is cut by the new barrier.`],
 [`A higher benefit-to-cost ratio means more expected loss is avoided for each dollar spent on the barrier`,true,`The ratio is the expected loss avoided divided by the cost.`],
 [`Where people could be hurt, a ratio below one means no further barrier is needed`,false,`The ratio is one input to the ALARP judgment. A practicable reduction can still be required.`],
 [`Multiplying the failure chances gives the correct chance that all fail whether or not the failures share a cause`,false,`The product is right only for independent failures.`],
 [`A common cause matters only when there is a single barrier`,false,`A common cause matters most when there are several barriers, because it defeats them together.`]],
 `The product of failure chances is the independent case. A common cause adds a floor, and the ratio is one aid to judgment.`);
