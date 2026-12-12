/* ============ CHECKS: modules 4-6 and review ============ */
/* ---------------- M4 ---------------- */
CK.m4q1=Q('m4',`A shipping agent says a small cash payment to a port official is the customary way to release critical equipment that is already late. What is the right response?`,
 `Stop and get legal or compliance review first, because custom and small size do not make a payment lawful`,
 [[`Pay it and book it as freight, since the amount is small and the facilitation exception covers routine customs actions`,`The U.S. exception is narrow and the U.K. Bribery Act has none. Booking it as freight would also mis-record the payment, which is a records offense on its own.`],
  [`Pay it from petty cash now and tell compliance after the equipment clears, so the delay does not grow`,`Review has to come before the value changes hands. Telling compliance afterward does not undo the payment, and an urgent request is a reason to pause.`],
  [`Have the agent pay it and add the cost to the invoice under a general heading, so that the company does not pay directly`,`Routing a payment through an agent while the company knows or should know the risk creates liability, and a vague invoice line misstates the spend.`]],3,
 `Plan the schedule so that nobody is pressed to pay an unofficial fee, and escalate when someone asks.`);
CK.m4q2=Q('m4',`In Lab 4 choose the preset "Permit expediter, success fee". What does the lab recommend?`,
 `Stop and escalate: three flags are raised (pending decision, success pay and no written approval)`,
 [[`Pause and review with two red flags raised, because only the success fee and the missing approval count`,`The pending government decision is a third flag. Three flags give "stop and escalate".`],
  [`Proceed under the normal controls, because the vendor is a registered business and the fee is not large`,`A registered business can still raise red flags. Here three flags are up, and the response is stop and escalate.`],
  [`Pause and review, because a success fee is a single flag and the other conditions are routine`,`The success fee is one flag, but the pending decision and the missing approval add two more.`]],0,
 `The score is the number of flags, and three or more calls for stop and escalate.`,true);
CK.m4q3=Q('m4',`Which contract term best reduces the risk that a third party will pay bribes on your behalf?`,
 `Pay tied to verifiable deliverables, with audit rights and an anti-corruption clause`,
 [[`A success fee that rises with each permit won, so that the agent has a strong reason to get approvals`,`Pay for winning permits or contracts is the pattern to avoid. It gives the agent a reason to use improper means.`],
  [`A flat fee paid in advance in cash, which keeps the accounting simple and leaves no payment trail to manage`,`Cash advances are a red flag. A trail of records is a control, and removing it weakens the controls.`],
  [`A broad scope without named deliverables, so that the agent is free to deal with officials as needed`,`A vague scope hides what the money buys. The contract should state a detailed scope and deliverables that can be checked.`]],1,
 `Contracts should let you verify what was done and what was paid for.`);
{const r=flagRun({gov:true,succ:true,appr:true},200);
CK.m4n1=LAB(NUM('m4',`In Lab 4 choose the preset "Permit expediter, success fee", then set the fee to 200 percent of the benchmark. How many red flags are raised?`,`red flags`,r.n,0.01,
 `Count the three flags the preset sets, then add the fee flag, which the lab raises when the fee is above ${FEE_LIMIT} percent of the benchmark.`,
 `The preset raises three flags, and a fee at 200 percent of the benchmark raises a fourth, so ${r.n}. The response stays at stop and escalate.`));}
CK.m4s=MS('m4',`Which of these are red flags that call for questions before work goes ahead?`,[
 [`A government decision is pending that the work could influence`,true,`This is a government point of contact with something to gain.`],
 [`Nobody has identified who owns and controls the counterparty`,true,`The beneficial owner has to be known. An unknown owner hides who is paid.`],
 [`The agent's pay depends on winning a permit rather than on deliverables`,true,`Success pay creates an incentive to use improper means.`],
 [`A request to pay in cash to an offshore account that has nothing to do with the services`,true,`This is a pattern that has to be refused.`],
 [`The contract has a detailed scope, audit rights and an anti-corruption clause`,false,`These are controls that reduce risk, not flags.`],
 [`Legal has approved the contact in writing and the purpose is recorded`,false,`Written approval is the control that was missing in the flagged cases.`],
 [`The fee is in line with market rates for the service`,false,`A fee in line with the market is what due diligence looks for. A fee far above it would be a flag.`]],
 `Red flags show a way for value to reach an official. Contract controls and approvals are what lower the risk.`);
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`Engineer R pasted nonpublic project data into a public AI tool without the client's authorization. Which duty does that engage most directly?`,
 `Confidentiality: sending nonpublic data to an outside system can breach a contract or policy`,
 [[`None, because only wording copied from the tool into the report counts as a disclosure of the data`,`The exposure happens when the data go into the tool, because many public models keep prompts or allow vendor access.`],
  [`Competence alone, because pasting data into a tool is a question of formatting skill and not of confidence`,`Competence is a separate issue here. The act of sending client data to an outside system engages confidentiality.`],
  [`Conflict of interest, because the tool's vendor might benefit from the data it receives`,`The vendor's benefit is not the issue. The client's data were sent outside the client's control without authorization.`]],1,
 `The question is who can see the data after you paste them, not whether you copy anything back.`);
CK.m5q2=Q('m5',`In Lab 5 choose "Enterprise tool, controlled". What does the lab show?`,
 `The confidentiality item closes, but design, reference, review and disclosure items remain (${ARq({tool:'ent',auth:true}).open} open)`,
 [[`Nothing remains open, since an enterprise tool with retention controls corrects the gaps in the design`,`A tool with controls helps with confidentiality, but it does not fill in missing design checks or verify references.`],
  [`Only the references remain open, since the design checks depend on the tool and not on the engineer`,`The design checks are the engineer's responsibility whatever tool drafted them. Three of the four are still missing.`],
  [`Confidentiality stays open, since any AI tool breaches client confidentiality whatever its controls`,`With client authorization and retention controls the confidentiality item closes in the lab. The rulings allow governed use.`]],3,
 `The tool changes the confidentiality issue. It does not change the need to verify, review and disclose.`,true);
CK.m5q3=Q('m5',`What is the best corrective step for the gaps in the AI-assisted design?`,
 `Rebuild it with documented calculations, validate it, and get an independent review before sealing`,
 [[`Ask the AI tool to regenerate the schematics until the reviewer stops finding gaps in the design`,`This repeats the original problem. The calculations and checks have to be done and documented by the engineer.`],
  [`Keep the design and change the cover note to say it is preliminary, so that the client knows to expect changes`,`A label does not repair the gaps. If the draft is used for a permit, the engineer owns its content.`],
  [`Cut the monitoring section, since the baseline is incomplete and cannot be checked until more data arrive`,`Monitoring coverage is part of the design the permit expects. The gap has to be closed, not deleted.`]],0,
 `Responsible charge is shown by calculations, validation and independent review.`);
{const r=ARq({checks:2,pctv:0.8});
CK.m5n1=LAB(NUM('m5',`In Lab 5 start from "As first issued", then set the design checks to 2 of 4 and the references confirmed to 80 percent. How many items are open in total?`,`open items`,r.open,0.01,
 `Count the open items by kind: confidentiality (1 if open), missing design checks (a number), references (1 if any are unconfirmed), review (1 if sealed and no review) and disclosure (1 if needed and missing).`,
 `Confidentiality ${r.conf} + design checks missing ${r.gaps} + references ${r.unver>0?1:0} + review ${r.needReview} + disclosure ${r.discl} = ${r.open}.`));}
CK.m5s=MS('m5',`Which statements are consistent with the rulings in the case?`,[
 [`Using AI to draft narrative can be acceptable if the engineer keeps authorship, verifies facts and cites confirmed sources`,true,`The engineer stays responsible for what the text says.`],
 [`When a draft is sealed or submitted for a permit, the engineer takes ownership of the methods and the content`,true,`That raises the standard of verification.`],
 [`Where AI shaped the work, or client data were processed outside, disclosure is strongly advisable even if no rule requires it`,true,`A short methods note settles the doubt without overstating the role of AI.`],
 [`Regulators publish a list of AI tools that engineers may use for permit submissions`,false,`Regulators do not name tools. They expect methods that are fit for purpose and reproducible.`],
 [`Marking a draft as a draft removes the duty to check the references in it`,false,`A draft label does not make a fictitious reference acceptable. The references must be verified.`],
 [`Summarizing public literature in a governed enterprise system is not acceptable under any controls`,false,`Where governance allows it, with retention controls, logs and approved data, such use can be acceptable.`]],
 `The tool is not the issue. Verification, authorship, confidentiality and disclosure are.`);
/* ---------------- M6 ---------------- */
CK.m6q1=Q('m6',`A member posts, "In my own view this proposed regulation is badly drafted." Is this consistent with the Code's item on public statements?`,
 `Yes: personal opinions are allowed, but the member must not appear to speak for SPE or an employer`,
 [[`No, because members may not post any opinion about a regulation in any public forum while they hold SPE membership`,`The Code asks for respect, integrity and honesty in public statements. It allows personal opinions.`],
  [`No, because every public statement about the industry has to be approved by SPE before posting it`,`The Code does not require approval of personal opinions. It excludes statements made on behalf of SPE without consent.`],
  [`Yes, but only if the post names SPE so readers know where the opinion comes from`,`Naming SPE as the source would suggest it speaks for the Society. The Code says members must not do that.`]],2,
 `The key words are "express only personal opinions" and never represent themselves as a spokesperson for SPE.`);
CK.m6q2=Q('m6',`In Lab 6 choose situation 9, where a member's spouse owns shares in a service company bidding on a contract the member evaluates and the member says nothing. Which item fits best?`,
 `Item 9, Conflicts of Interest: possible conflicts, even ones that only appear to matter, are disclosed`,
 [[`Item 8, Confidentiality, because the spouse's shares are confidential information that the member must protect`,`Item 8 concerns the confidentiality of employer and client material. The issue here is a circumstance that might influence judgment.`],
  [`Item 2, Integrity and Fairness, because staying silent is dishonest in any professional matter`,`Silence is related to honesty, but the Code names the duty to disclose conflicts directly in item 9, which fits best.`],
  [`Item 11, Accountability and Recognition, because the member must accept responsibility for actions`,`Item 11 covers responsibility, criticism and credit. The specific duty here is disclosure of the conflict.`]],1,
 `Look for the item that names the specific duty breached.`,true);
CK.m6q3=Q('m6',`Who investigates a reported violation of the Code, and what does the Code say the group will not consider?`,
 `The Conduct Review Committee, which excludes complaints against the employer and economic issues`,
 [[`SPE's President acting alone, who may expel a member without any further procedure`,`Reports go to the President, but they are investigated under the Conduct Review Committee procedures.`],
  [`The member's employer, which reports its findings to SPE, and SPE then confirms the penalty`,`The Code does not give the employer that role. It excludes complaints against the employer from the Committee's consideration.`],
  [`A court appointed by SPE, which may award damages to a member who was harmed by the violation of the Code`,`The Code describes a committee that can give no penalty, a warning, a suspension or an expulsion. It does not describe damages.`]],3,
 `The Code states who is on the Committee and the range of outcomes in full.`);
{const w=codeWords(),T=w.reduce((a,b)=>a+b,0),p=100*(w[2]+w[3]+w[4])/T;
CK.m6n1=LAB(NUM('m6',`In Lab 6 the bar plot shows the words in each item. What percentage of the ${T} words of the 14 items are in items 3, 4 and 5 (the items on public safety, public health and the environment)?`,`%`,p,0.03,
 `Add the words of items 3, 4 and 5 from the plot, then divide by the total of all 14 items.`,
 `⟦\\dfrac{${w[2]}+${w[3]}+${w[4]}}{${T}}=\\dfrac{${w[2]+w[3]+w[4]}}{${T}}=${f3(p/100)}⟧, or ${f1(p)} percent.`));}
CK.m6s=MS('m6',`Which statements does the Code of Conduct make?`,[
 [`It applies to any activity relating to SPE or its programs, activities, or events`,true,`The introduction to the list of items says so.`],
 [`Violations should be reported to SPE's President, with specific details and the item that applies`,true,`The Code asks for details and a reference to the applicable item.`],
 [`A violation by a holder of SPE Certification may lead to the revocation of that certification`,true,`The Code states this separately for certificate holders.`],
 [`The Conduct Review Committee may fine a member for a violation`,false,`The outcomes listed are no penalty, a warning, a suspension for a set period, or permanent expulsion.`],
 [`A report is considered only if the complainant sees himself or herself as a victim`,false,`The Code says violations should be reported even if the complainant does not consider himself or herself a victim.`],
 [`Reports of violations are published so that members can see them`,false,`Concerns reported in good faith are held in confidence and investigated under the Committee procedures.`]],
 `The Code gives the scope, the reporting route, the process and the possible outcomes.`);
/* ---------------- Review ---------------- */
CK.rev1=Q('rev',`A manager asks you to sign a public reserves filing that rests on a model you reviewed only at a high level. Which duties are engaged?`,
 `Independent review, traceable records, stated limits, and a check of the local rules`,
 [[`Only the duty of competence, since the model was built by someone else and the signature is a formality`,`Signing a public filing means taking responsibility for it. Review, records and stated limits are all engaged, not only competence.`],
  [`Only the duty to follow the manager, since the company's targets set the scope of the work`,`Loyalty to an employer does not override the duty to the public and the profession. The engineer's judgment has to stay independent.`],
  [`No new duties, since a high-level review of a model meets the standard for every type of document`,`A public filing engages more duties than an internal analysis. A high-level review does not meet the standard of care for a signature.`]],0,
 `A signature is a statement of ownership, so the work behind it has to support it.`);
CK.rev2=Q('rev',`A study multiplies the failure chances of four barriers and reports one chance in ten thousand that all fail. A reviewer finds that all four rely on one power supply. What is the best response?`,
 `Model the shared power supply as a common cause that sets a floor, and redo the estimate`,
 [[`Accept the result, since four barriers are more than three and more barriers lower the chance`,`With a shared cause, extra barriers of the same kind do not move the floor. The number was built on independence.`],
  [`Add a fifth barrier of the same type, since each added barrier cuts the chance by its own failure chance`,`The independent term falls, but the common-cause floor does not. A barrier with a different cause is what helps.`],
  [`Round the chance up to one in a thousand, which is a typical value for most safety systems`,`A typical value is not a calculation. The shared cause has to be modeled and its share estimated from the system.`]],3,
 `Ask whether the failures are independent before multiplying.`);
CK.rev3=Q('rev',`A contractor asks for a retainer for "expediting" and wants payment to a company in another country that does no work for you. What do you do?`,
 `Stop and escalate to legal or compliance, and plan so the work does not depend on the payment`,
 [[`Pay half now and half at completion, which limits the exposure if the expediting does not work out`,`Splitting the payment does not change what it is. A payment to an unrelated offshore company is a pattern to refuse.`],
  [`Pay it as a consulting fee, since the contractor says the arrangement is common in that country`,`Custom does not make a payment lawful, and describing it as consulting would misstate the spend in the books.`],
  [`Ask the contractor for a written promise that no official will receive any of the money`,`A promise does not replace due diligence. The structure itself raises the flags and has to go to legal or compliance.`]],1,
 `A payment with no matching service is the kind of request that stops the work until it has been reviewed.`);
CK.rev4=Q('rev',`A member includes a colleague's method in a conference paper without crediting the colleague. Which Code item fits best?`,
 `Item 11, Accountability and Recognition, which asks members to credit the work of others appropriately`,
 [[`Item 3, Societal Responsibility and Public Understanding, since the paper may reach the public`,`Item 3 is about public safety and understanding. The duty here is to give credit.`],
  [`Item 10, Continuous Learning and Professional Development, since the member is sharing new methods`,`Item 10 is about the member's own competence and the development of others, not about credit.`],
  [`Item 13, Anti-Bribery and Corruption, since an unearned benefit was gained from the colleague`,`The Code item on bribery is about corrupt payments or inducements. The failure here is a failure to credit.`]],2,
 `Look for the item whose wording names the duty that was not done.`);
{const a=eurHyp(400,1.2,0.4,8)/1000;
CK.rev5=NUM('rev',`A hyperbolic decline has q_i = 400 bbl/D, D_i = 1.2 per year, b = 0.4 and an economic limit of 8 bbl/D. The life is under the 30-year cap. What is the estimated ultimate recovery, in Mbbl (thousand barrels)?`,`Mbbl`,a,0.01,
 `Use N_p = 365.25 q_i^b [q_i^(1−b) − q_el^(1−b)] / [(1 − b) D_i]. Compute the two powers of the rates first, and divide by 1,000 at the end.`,
 `Life ${f1(lifeYr(400,1.2,0.4,8))} years. ⟦N_p=\\dfrac{365.25\\times400^{0.4}}{0.6\\times1.2}\\left[400^{0.6}-8^{0.6}\\right]=${f0(a)}⟧ Mbbl.`);}
CK.rev6=MS('rev',`Which actions reduce the risk that a reserves forecast is shaded?`,[
 [`Record the source of every input and keep the raw data`,true,`A third party can then check the inputs.`],
 [`Report a range with the assumptions stated, not a single favorable case`,true,`The range shows what the estimate depends on.`],
 [`Let outside evaluators work independently, with the full set of data`,true,`Independent evaluation is a check on the incentive to shade.`],
 [`Choose the case the manager prefers, so that the team speaks with one voice`,false,`Choosing the preferred answer is the pressure that independence is meant to resist.`],
 [`Round each decline parameter in the favorable direction, since each change is small`,false,`Small shading on several inputs compounds into a large overstatement.`],
 [`Share only the data that support the base case with outside evaluators`,false,`Selective information steers the evaluation.`]],
 `Sources, ranges and independent review keep a forecast honest.`);
