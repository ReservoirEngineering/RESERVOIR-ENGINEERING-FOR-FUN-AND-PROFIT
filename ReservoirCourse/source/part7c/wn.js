/* ---------- what to notice, calculation notes and key points (numbers computed from the engine when each lab opens) ---------- */
const WN={};
(function(){const def=(k,g)=>Object.defineProperty(WN,k,{get:g,enumerable:true});
const nEng=(p,r)=>dutyEngaged(p,r).reduce((a,x)=>a+x,0);
const E2=(o)=>eurHyp(o.qi,o.Di,o.b,o.qel)/1000;
const BR=(o={})=>barRun({...BAR0,...o});
def('lab1',()=>({notice:[
 `At the defaults the work is a sealed design in a setting with a licensing exemption. ${nEng(2,false)} duties are engaged and four are met, so three stay open: the review, the records of direct control, and the check of local rules.`,
 `Switch the setting to "Regulated practice". The count rises from ${nEng(2,false)} to ${nEng(2,true)}, because a licensed professional must now take responsible charge of a sealed design.`,
 `Change the work product to "Internal analysis". Only ${nEng(0,false)} duties are engaged. The same four basics apply to every piece of work, and a public filing or a seal adds to them.`],
 eq:`Duties engaged = the four basic duties, plus review and a check of local rules for a public filing, plus records of direct control for a sealed design, plus responsible charge where practice is regulated.`}));
def('lab2',()=>({notice:[
 `At the defaults the booked case gives ${f0(E2(EURPRE.mod.v))} Mbbl against ${f0(E2(EURPRE.sup.v))} Mbbl for the supported case, ${f0(100*(E2(EURPRE.mod.v)/E2(EURPRE.sup.v)-1))}% more. Each input was moved only a little.`,
 `Move only b, back to ${f2(EUR0.sup.b)}, and leave the other three as booked. The booked EUR falls to ${f0(E2({...EUR0.bk,b:EUR0.sup.b}))} Mbbl. Most of the gap comes from the exponent, which controls how slowly the late rate falls.`,
 `Choose "Aggressive shading". The forecast reaches the ${TCAP}-year cap at ${f0(E2(EURPRE.agg.v))} Mbbl, ${f0(100*(E2(EURPRE.agg.v)/E2(EURPRE.sup.v)-1))}% above the supported case. Small changes compound, which is why every input needs a source.`],
 eq:`q(t) = q<sub>i</sub>/(1 + bD<sub>i</sub>t)<sup>1/b</sup>;  N<sub>p</sub> = 365.25 q<sub>i</sub><sup>b</sup>[q<sub>i</sub><sup>1−b</sup> − q<sup>1−b</sup>]/[(1 − b)D<sub>i</sub>];  life = [(q<sub>i</sub>/q<sub>el</sub>)<sup>b</sup> − 1]/(bD<sub>i</sub>), capped at ${TCAP} years.`}));
def('lab3',()=>({notice:[
 `At the defaults each barrier fails one time in ten, but the chance that all three fail is ${f4(BR().fr)}, not 0.001. A ${pc0(BAR0.beta)} common-cause share sets the floor.`,
 `Choose "No common cause". The chance that all three fail drops to ${f4(BR({beta:0}).fr)}. The new barrier then avoids ${f2(BR({beta:0}).avoided)} $ million, against ${f2(BR().avoided)} $ million at the base case.`,
 `Choose "Strong common cause, 0.30". Barriers share their failure, so a fourth barrier avoids only ${f2(BR({beta:0.3}).avoided)} $ million, a ratio of ${f2(BR({beta:0.3}).ratio)}. Adding independence is worth more than adding another similar barrier.`],
 eq:`P(all fail) = (1 − β)∏p<sub>k</sub> + β min p<sub>k</sub>;  events/yr = f·P(all fail);  expected loss = events/yr × C;  avoided = (loss now − loss with new barrier) × N;  ratio = avoided/cost.`}));
const FR=(on,fee=100)=>flagRun(on,fee);
def('lab4',()=>({notice:[
 `At the defaults one flag is up (a government decision is pending), so the response is "${['Proceed','Pause and review','Stop and escalate'][FR({gov:true}).level]}".`,
 `Raise the fee slider above ${FEE_LIMIT}% of the benchmark. The fee flag turns on by itself and the count rises to ${FR({gov:true},200).n}.`,
 `Tick "Payment in cash, as an advance, or offshore" alone. One flag is enough for "${['Proceed','Pause and review','Stop and escalate'][FR({cash:true}).level]}", because it is an automatic stop.`],
 eq:`Red flags = number of the eight conditions that hold. Response: 0 flags proceed; 1 or 2 pause and review; 3 or more, or any automatic stop, stop and escalate.`}));
const AR=(o={})=>aiRun({...AI0,...o});
def('lab5',()=>({notice:[
 `As first issued the draft leaves ${AR().open} items open: nonpublic data went to a public tool without authorization, ${AR().gaps} design checks are missing, ${AR().unver} of ${NREF} references are unconfirmed, there is no independent review and no methods note.`,
 `Choose "Enterprise tool, controlled". The confidentiality item closes, because the client authorized the processing, but ${AR({tool:'ent',auth:true}).open} items remain. A good tool does not close the design gaps.`,
 `Choose "Corrected and ready". Every item closes: ${AR({tool:'ent',pasted:false,auth:true,pctv:1,checks:4,indep:true,note:true}).open} open. The tool was never the issue. Verification, review and honest disclosure are.`],
 eq:`Open items = confidentiality (1 if nonpublic data go to an unauthorized public tool) + design checks missing + references (1 if any unconfirmed) + review (1 if sealed without review) + disclosure (1 if needed and no note).`}));
def('lab6',()=>({notice:[
 `The bars show how many words each item has. Items 6 (public statements) and 14 (civility) are the longest, with ${codeWords()[5]} and ${codeWords()[13]} words, together ${pc0((codeWords()[5]+codeWords()[13])/codeWords().reduce((a,b)=>a+b,0))} of the ${codeWords().reduce((a,b)=>a+b,0)} words.`,
 `Pick situation 8 and choose item 7 on purpose. The lab says it is not the best fit and shows what item 7 says, so you learn the wording of the wrong item as well as the right one.`,
 `Several situations touch more than one item. Situation 4 is mainly about public safety (item 4) but also asks for honesty (item 2). Pick the duty that is breached first.`],
 eq:`Share of the Code's words in an item = words in the item text ÷ total words in the 14 items. Words are counted in the item text, not in the title.`}));
})();
const MODSUM={
 m1:[`A profession is a social contract: society grants trust, and sometimes a limited monopoly on certain work, in exchange for competence, candor and service beyond the next quarterly result.`,`Independence means advice stays anchored to the evidence, even when pay or targets push the other way. It does not mean working alone.`,`Where the work could harm the public, licensure and responsible charge say who is accountable. Confirm the local rules before accepting responsibility for sealed work or public filings.`],
 m2:[`Reserves and resources are where incentives bend judgment most. Present ranges with their assumptions, keep the raw data, and let outside evaluators work independently.`,`Small, defensible-looking changes to the initial rate, decline, exponent and economic limit compound. Each input needs a source in the data.`,`Environmental and social duties are practical: measure rather than estimate where feasible, state the limits of any public claim, and consult affected people in good faith.`,`Data integrity and AI are ethical issues: preserve raw data, document transformations, validate models, and keep human oversight effective.`],
 m3:[`Name the tension, gather the facts and their uncertainty, list everyone affected now and later, map the duties, develop alternatives, seek counsel, act, then review. Write down the advice and the reasons.`,`Barriers reduce risk only to the extent that their failures are independent. A common cause sets a floor under the event frequency that extra similar barriers cannot lower.`,`ALARP asks whether more risk reduction is practicable. An expected-loss ratio helps, but it is not the whole test where people can be hurt.`,`Speaking up works when leaders invite dissent, protect people who pause work, and treat retaliation as a serious violation.`],
 m4:[`Do not offer, solicit or accept anything of value to gain an improper advantage. Keep accurate books, keep controls that detect misconduct, and vet third parties.`,`Third parties are the main route for bribery. Red flags are an unknown owner, an odd fee, cash, a success fee for permits, and claims of personal contacts.`,`Custom or small size does not make a payment lawful. When in doubt, stop and get legal or compliance review before value changes hands.`,`Plan lead times so the schedule does not create pressure to pay. Speaking up is a control, and confidential channels and non-retaliation make it work.`],
 m5:[`Using AI to draft text can be acceptable when the engineer keeps authorship, verifies the facts and cites confirmed sources.`,`Pasting nonpublic data into a public tool engages confidentiality duties, whether or not any text is copied back.`,`AI-assisted design needs a higher standard of review. Missed limits are lapses in responsible charge, not formatting errors.`,`Disclose where a contract, policy, regulator or confidentiality duty requires it. Otherwise disclosure is strongly advisable where AI shaped the work or client data were processed outside.`],
 m6:[`The SPE Code of Conduct for Members has 14 items. It asks for competence, honesty and fairness, the safety of the public, care for the environment, respectful public statements, confidentiality, disclosure of conflicts, continued learning, accountability, legal compliance, no bribery and civil conduct.`,`To apply the Code, find the duty that the situation breaches first, then look for others that also apply.`,`Violations are reported to SPE's President and handled by the Conduct Review Committee, which can issue a warning, suspend or expel a member. Always read the current version on the SPE website.`],
 rev:[`Ask what duty is engaged, who is affected, what is known and what is not.`,`Verify before you sign. Document before you need to.`,`Speak early, in writing, to the people who can act.`]
};
