/* ============ DERIVATIONS, GLOSSARY ============ */
DER.dEUR={title:`Where the hyperbolic recovery formula comes from`,predict:`what happens to the late-time rate, and so to the total oil, when ⟦b⟧ gets larger?`,steps:[
 [`The hyperbolic rate is ⟦q=q_i(1+bD_it)^{-1/b}⟧. For ⟦b\\to0⟧ it becomes exponential and for ⟦b=1⟧ it is harmonic. In between the rate falls more slowly than exponential at late times.`,`A larger exponent keeps the tail of the curve higher.`],
 [`Cumulative oil is the area under the rate curve, ⟦N_p=\\int_0^{t}q\\,dt⟧, with ⟦t⟧ in years and a factor of 365.25 to convert bbl/D to bbl per year.`,`Rate in barrels per day times days per year gives barrels per year.`],
 [`Integrating gives ⟦N_p=\\dfrac{365.25\\,q_i}{D_i(1-b)}\\left[1-(1+bD_it)^{-(1-b)/b}\\right]⟧.`,`The antiderivative of ⟦(1+bD_it)^{-1/b}⟧ is a power with exponent ⟦(b-1)/b⟧.`],
 [`Write the rate ratio at time ⟦t⟧ as ⟦q/q_i=(1+bD_it)^{-1/b}⟧. Then ⟦(1+bD_it)^{-(1-b)/b}=(q/q_i)^{1-b}⟧, so ⟦N_p=\\dfrac{365.25\\,q_i^{\\,b}}{D_i(1-b)}\\left[q_i^{\\,1-b}-q^{1-b}\\right]⟧.`,`Substitute the rate ratio for the power of ⟦(1+bD_it)⟧.`],
 [`The oil ends when the rate reaches the economic limit, ⟦q=q_{el}⟧, which gives the formula in the module. A larger ⟦b⟧ makes ⟦q^{1-b}⟧ smaller at a given limit and lengthens the life, so the recovery rises.`,`The life is ⟦[(q_i/q_{el})^b-1]/(bD_i)⟧.`]]};
DER.dBar={title:`Why a common cause sets a floor`,predict:`if every barrier fails one time in ten, can a fourth barrier of the same kind reduce the chance that all fail below the common-cause share?`,steps:[
 [`If the barriers fail independently, all three fail with chance ⟦p_1p_2p_3⟧. Each added barrier multiplies the chance by its own failure chance, so the product keeps falling.`,`Independent chances multiply.`],
 [`Suppose a share ⟦\\beta⟧ of failures comes from one cause that defeats the barriers together. Then in that share, the barriers fail together as often as the weakest one does, with chance ⟦\\min p_k⟧.`,`A shared cause acts on all barriers at once.`],
 [`The rest, a share ⟦1-\\beta⟧, is independent and gives the product ⟦\\prod p_k⟧. Adding the two shares gives ⟦P_{all}=(1-\\beta)\\prod p_k+\\beta\\min p_k⟧.`,`Weight each share by its chance.`],
 [`As more barriers are added the product term goes to zero, but the second term does not change. The chance never falls below ⟦\\beta\\min p_k⟧, and a barrier with a better ⟦\\min p_k⟧ or a smaller ⟦\\beta⟧ is what moves it.`,`Only the second term is left.`]]};
const GLOSS=[
 ['Profession','A career grounded in specialized education and supervised practice that gives independent counsel for defined pay, with duties to clients and to the public.'],
 ['Independence','Keeping professional judgment anchored to the evidence, whatever the pressure from pay or targets.'],
 ['Licensure','Legal permission to practice or to use a title, tied to competence and accountability.'],
 ['Responsible charge','Direct control and personal accountability for engineering work, shown by records of review and of the basis for conclusions.'],
 ['Standard of care','The skill and diligence that prudent peers would use in similar circumstances.'],
 ['Conflict of interest','A circumstance that might influence, or appear to influence, judgment or the fairness or quality of performance.'],
 ['PRMS','Petroleum Resources Management System: shared definitions for classifying and categorizing resources and reserves.'],
 ['Data integrity','Keeping data complete, traceable and unaltered except through documented steps.'],
 ['Bow-tie analysis','A risk picture with a hazardous event at the center, threats and preventive barriers on one side, and consequences and mitigating barriers on the other.'],
 ['ALARP','As low as reasonably practicable: keep reducing risk until further reduction is not practicable.'],
 ['Common cause','One cause that defeats several barriers at the same time, so their failures are not independent.'],
 ['FCPA','Foreign Corrupt Practices Act of the United States: it prohibits bribery of foreign officials and requires accurate books and internal controls.'],
 ['Facilitation payment','A small payment to speed a routine action. The U.S. exception is narrow and the U.K. Bribery Act has none.'],
 ['Beneficial owner','The person who ultimately owns or controls a counterparty.'],
 ['Politically exposed person','Someone who holds or has held a public function, or a close relative, and so carries higher corruption risk.'],
 ['Due diligence','Checking a third party before engagement and again at intervals: ownership, qualifications, fees, sanctions and adverse media.'],
 ['Class VI','A class of well for geologic storage of carbon dioxide in some regulatory systems, with requirements for well integrity, site characterization and monitoring.'],
 ['Area of Review','The area around a storage project in which the pressure and plume could affect people, wells or groundwater.'],
 ['SPE Code of Conduct','The Society of Petroleum Engineers statement of what it expects of its members, with 14 items and a procedure for violations.'],
 ['CRC','Conduct Review Committee: the SPE body that investigates reported violations of the Code.']
];
const OUTCOMES=['Explain what makes work a profession, why independence matters, and what licensure and responsible charge mean for accountability','Recognize where ethical pressure arises in reserves, environmental, digital and social work, and show how small choices in a forecast compound','Apply an eight-step method when duties collide, and read a barrier model, including the effect of a common cause','Apply anti-bribery rules to third parties, hospitality, procurement and records, and know when to stop and escalate','Judge whether the use of artificial intelligence in an engineering deliverable is acceptable, and what to verify and disclose','Read the Society of Petroleum Engineers Code of Conduct and match a situation to the duty that applies'];
