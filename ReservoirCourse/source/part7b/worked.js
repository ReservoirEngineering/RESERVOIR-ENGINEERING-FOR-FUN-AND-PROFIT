/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
{const fs=[0.85,0.90,0.80,0.90,0.90,0.95],P=fs.reduce((a,b)=>a*b,1),Vs=8,Vd=3.2,e=emv2(P,Vs,-Vd),be=cosBreakEven(Vs,-Vd);
WK.wEMV={mod:'m1',title:`Example 1: Chance of success, expected value and break-even`,
 given:`<p>A prospect has factor chances of 0.85 (trap), 0.90 (seal), 0.80 (reservoir), 0.90 (charge), 0.90 (timing) and 0.95 (retention). If successful it is worth $8 million (net present value). A dry hole costs $3.2 million. Find the chance of success, the expected value and the break-even chance of success.</p>`,
 inputs:[IN(`Chance of success (%)`,100*P,0.01),IN(`Expected value ($ million)`,e,0.01),IN(`Break-even chance (%)`,100*be,0.01)],
 steps:[`⟦P_s=0.85\\times0.90\\times0.80\\times0.90\\times0.90\\times0.95=${f4(P)}⟧, which is ${f1(100*P)} percent.`,`⟦EMV=${f4(P)}\\times8+${f4(1-P)}\\times(-3.2)=${f3(P*8)}-${f3((1-P)*3.2)}=${f2(e)}⟧ million.`,`⟦P_{s,be}=\\dfrac{3.2}{8+3.2}=${f4(be)}⟧, or ${f1(100*be)} percent. The prospect clears it by ${f1(100*(P-be))} points.`],
 tip:`Multiply the six factors for the chance, weight the two outcomes for the expected value, and use cost of failure over prize plus cost of failure for the break-even.`};}
{const n=16,m=60,s=24,t=tInv(0.975,15),ci=t*s/Math.sqrt(n),pi=t*s*Math.sqrt(1+1/n),p90=m-1.2815516*s;
WK.wRange={mod:'m2',title:`Example 2: Three ranges from one sample`,
 given:`<p>Sixteen wells have a mean initial rate of ${m} STB/D and a standard deviation of ${s} STB/D. Use ⟦t=${f3(t)}⟧ for 95 percent with 15 degrees of freedom. Find (a) the half-width of the 95 percent confidence interval for the mean, (b) the half-width of the 95 percent prediction interval for the next well, and (c) the P90 of the population, assuming it is normal with these values.</p>`,
 inputs:[IN(`Confidence interval half-width (STB/D)`,ci,0.01),IN(`Prediction interval half-width (STB/D)`,pi,0.01),IN(`P90 of the population (STB/D)`,p90,0.01)],
 steps:[`⟦t\\,s/\\sqrt N=${f3(t)}\\times24/4=${f2(ci)}⟧ STB/D, so the mean lies in ${f1(m-ci)} to ${f1(m+ci)}.`,`⟦t\\,s\\sqrt{1+1/N}=${f3(t)}\\times24\\times\\sqrt{1.0625}=${f2(pi)}⟧ STB/D, so the next well falls in ${f1(m-pi)} to ${f1(m+pi)}.`,`P90 is exceeded with 90 percent probability, so it is the 10th percentile: ⟦60-1.2816\\times24=${f2(p90)}⟧ STB/D. The P10 is ${f2(m+1.2815516*s)}.`],
 tip:`The interval for the mean uses s over the square root of N. The interval for one new well adds the scatter of a single well. P90 is the lower percentile.`};}
{const A=900,h=18,phi=0.20,So=0.72,Bo=1.25,N=oip(A,h,phi,So,Bo)/1e6,Nl=oip(A,h,0.17,So,Bo)/1e6;
WK.wOIP={mod:'m3',title:`Example 3: Oil in place for one trial, and the effect of one input`,
 given:`<p>One trial of a Monte Carlo model draws area ${A} acres, net thickness ${h} ft, porosity ${phi}, oil saturation ${So} and formation volume factor ${Bo} rb/STB. Find the oil in place in million STB. Then find the oil in place if the porosity draw had been 0.17, and the percentage change.</p>`,
 inputs:[IN(`Oil in place (million STB)`,N,0.01),IN(`With porosity 0.17 (million STB)`,Nl,0.01),IN(`Change (%)`,100*(Nl/N-1),0.02)],
 steps:[`⟦N=\\dfrac{7758\\times${A}\\times${h}\\times${phi}\\times${So}}{${Bo}}=${f2(N)}⟧ million STB.`,`⟦N=\\dfrac{7758\\times${A}\\times${h}\\times0.17\\times${So}}{${Bo}}=${f2(Nl)}⟧ million STB.`,`The oil in place is proportional to porosity, so the change is ⟦0.17/0.20-1=${f1(100*(Nl/N-1))}⟧ percent. A Monte Carlo run repeats this for thousands of draws of every input.`],
 tip:`All five inputs are in the one volumetric equation. Keep the 7,758 bbl per acre-ft factor and divide by B_o.`};}
{const t=tree({c:12,pH:0.35,vH:280,vM:30,pN:0.6,vN1:200,vN2:-40,a:1e-9});
WK.wTree={mod:'m5',title:`Example 4: Solving a decision tree`,
 given:`<p>An appraisal well costs $12 million. It gives a high-quality result with probability 0.35, where development is worth $280 million, or a marginal result with probability 0.65, where development is worth $30 million. Without the appraisal, the company develops at once: $200 million with probability 0.60 or −$40 million with probability 0.40. Find the expected value of each strategy, and the value of the appraisal strategy relative to the other.</p>`,
 inputs:[IN(`Appraise: expected value ($ million)`,t.emvA,0.01),IN(`No appraisal: expected value ($ million)`,t.emvN,0.01),IN(`Difference, appraise minus no appraisal ($ million)`,t.emvA-t.emvN,0.02)],
 steps:[`High quality: ⟦280-12=${f0(t.dH)}⟧. Marginal: ⟦30-12=${f0(t.dM)}⟧. ⟦EMV=0.35\\times${f0(t.dH)}+0.65\\times${f0(t.dM)}=${f2(t.emvA)}⟧ million.`,`⟦EMV=0.60\\times200+0.40\\times(-40)=${f0(120)}-16=${f2(t.emvN)}⟧ million.`,`The difference is ⟦${f2(t.emvA)}-${f2(t.emvN)}=${f2(t.emvA-t.emvN)}⟧ million, so on expected value alone ${t.emvA>t.emvN?'appraising':'developing at once'} is better.`],
 tip:`Take the payoff at the end of each branch, subtract the cost already spent, then average the chance nodes.`};}
{const R=100,eu=0.5*uExp(80,1/R)+0.5*uExp(-20,1/R),ce=ceExp(eu,1/R),em=30;
WK.wCE={mod:'m5',title:`Example 5: Certain equivalent and risk premium`,
 given:`<p>A project pays $80 million or loses $20 million with equal chance. The firm has an exponential utility with a risk tolerance of $${R} million, so ⟦U(x)=1-e^{-x/${R}}⟧ with x in $ million. Find the expected value, the certain equivalent, and the risk premium.</p>`,
 inputs:[IN(`Expected value ($ million)`,em,0.01),IN(`Certain equivalent ($ million)`,ce,0.01),IN(`Risk premium ($ million)`,em-ce,0.02)],
 steps:[`⟦EMV=0.5\\times80+0.5\\times(-20)=30⟧ million.`,`⟦U(80)=1-e^{-0.8}=${f4(uExp(80,0.01))}⟧ and ⟦U(-20)=1-e^{0.2}=${f4(uExp(-20,0.01))}⟧. ⟦E[U]=${f4(eu)}⟧, so ⟦CE=-100\\ln(1-${f4(eu)})=${f2(ce)}⟧ million.`,`⟦\\text{risk premium}=30-${f2(ce)}=${f2(em-ce)}⟧ million.`],
 tip:`Convert each payoff to utility, average the utilities, then invert the utility function to get dollars back.`};}
{const b=bayes({pH:0.25,sens:0.85,fp:0.20,cost:0,vH:0,vL:0});
WK.wBayes={mod:'m6',title:`Example 6: Bayes' rule for a test result`,
 given:`<p>The prior chance of a reservoir is 0.25. A test is positive with probability 0.85 if a reservoir is present and 0.20 if not. Find the probability of a positive result, the chance of a reservoir after a positive result, and the chance of a reservoir after a negative result.</p>`,
 inputs:[IN(`P(positive result)`,b.ps,0.01),IN(`P(reservoir | positive)`,b.postP,0.01),IN(`P(reservoir | negative)`,b.postN,0.02)],
 steps:[`⟦P(S)=0.85\\times0.25+0.20\\times0.75=${f4(0.85*0.25)}+${f3(0.2*0.75)}=${f4(b.ps)}⟧.`,`⟦P(H|S)=\\dfrac{0.2125}{${f4(b.ps)}}=${f4(b.postP)}⟧.`,`⟦P(H|\\neg S)=\\dfrac{0.15\\times0.25}{1-${f4(b.ps)}}=\\dfrac{0.0375}{${f4(1-b.ps)}}=${f4(b.postN)}⟧.`],
 tip:`The probability of the result is the sum over the cases. Each posterior divides one case by that sum.`};}
{const P={pH:0.25,sens:0.85,fp:0.20,cost:5,vH:240,vL:-60},b=bayes(P);
WK.wEVSI={mod:'m6',title:`Example 7: Value of a test and of perfect information`,
 given:`<p>Using the test of the previous example (prior 0.25, detection 0.85, false positives 0.20), a development is worth $240 million if there is a reservoir and −$60 million if not. The test costs $5 million. Find the expected value of the test (EVSI), its net value after cost, and the value of perfect information, all in $ million.</p>`,
 inputs:[IN(`EVSI ($ million)`,b.evsi,0.02),IN(`Net value of the test ($ million)`,b.net,0.03),IN(`Value of perfect information ($ million)`,b.evpi,0.01)],
 steps:[`Without the test: ⟦0.25\\times240+0.75\\times(-60)=${f0(b.emv0)}⟧ million, so the company develops.`,`After a positive result the value is ⟦${f4(b.postP)}\\times240-${f4(1-b.postP)}\\times60=${f1(b.dP)}⟧, develop. After a negative one it is ${f1(b.dN)}, so do not. ⟦EVSI=${f4(b.ps)}\\times${f1(b.dP)}+0-${f0(b.emv0)}=${f2(b.evsi)}⟧; net ⟦${f2(b.evsi)}-5=${f2(b.net)}⟧.`,`⟦EVPI=0.25\\times240+0.75\\times0-${f0(b.emv0)}=${f0(b.evpi)}⟧ million. The test captures ${f0(100*b.evsi/b.evpi)} percent of it.`],
 tip:`Find the best decision after each result, weight by the probability of the result, and subtract the best decision without the test.`};}
{const mu=[6,3],sd=[8,3],rho=0.3,w=[0.4,0.6],m=w[0]*mu[0]+w[1]*mu[1],v=w[0]**2*sd[0]**2+w[1]**2*sd[1]**2+2*w[0]*w[1]*rho*sd[0]*sd[1];
WK.wPort={mod:'m7',title:`Example 8: Mean and risk of a two-project portfolio`,
 given:`<p>Project A has an expected value of $6 million and a standard deviation of $8 million. Project B has $3 million and $3 million. Their correlation is 0.3. A portfolio puts 40 percent of capital in A and 60 percent in B. Find its expected value, its standard deviation, and the standard deviation if the correlation were 0.</p>`,
 inputs:[IN(`Expected value ($ million)`,m,0.01),IN(`Standard deviation, ρ = 0.3 ($ million)`,Math.sqrt(v),0.01),IN(`Standard deviation, ρ = 0 ($ million)`,Math.sqrt(w[0]**2*64+w[1]**2*9),0.01)],
 steps:[`⟦0.4\\times6+0.6\\times3=${f2(m)}⟧ million.`,`⟦\\sigma^2=0.16\\times64+0.36\\times9+2\\times0.4\\times0.6\\times0.3\\times8\\times3=${f2(10.24)}+${f2(3.24)}+${f3(3.456)}=${f3(v)}⟧, so ⟦\\sigma=${f3(Math.sqrt(v))}⟧ million.`,`With ⟦\\rho=0⟧ the last term vanishes: ⟦\\sigma^2=${f2(13.48)}⟧ and ⟦\\sigma=${f3(Math.sqrt(13.48))}⟧ million. The correlation adds ${f2(Math.sqrt(v)-Math.sqrt(13.48))} million of risk.`],
 tip:`The portfolio mean is the weighted average. The variance squares the weights and includes a cross term with the correlation.`};}
{const f=farm({Ps:0.3,V:200,C:24,f:0.5,kappa:0.75,cap:8}),own=0.3*200-0.7*24;
WK.wFarm={mod:'m7',title:`Example 9: A farm-out with a capped carry`,
 given:`<p>A well costs $24 million and succeeds with chance 0.30 for a value of $200 million. The company farms out half. The partner carries 75 percent of the company's share of the cost, up to a cap of $8 million. Find the company's dry-hole cost after the farm-out, its value if successful, and its expected value after the farm-out.</p>`,
 inputs:[IN(`Dry-hole cost to the company ($ million)`,f.dry,0.01),IN(`Value if successful ($ million)`,f.succ,0.01),IN(`Expected value after farm-out ($ million)`,f.emv,0.01)],
 steps:[`The company's share of the cost is ⟦0.5\\times24=12⟧. The carry is ⟦\\min(0.75\\times12,8)=\\min(9,8)=8⟧. The dry-hole cost is ⟦12-8=${f0(f.dry)}⟧ million.`,`⟦fV+\\text{carry}=0.5\\times200+8=${f0(f.succ)}⟧ million.`,`⟦EMV=0.30\\times${f0(f.succ)}-0.70\\times${f0(f.dry)}=${f1(0.3*f.succ)}-${f1(0.7*f.dry)}=${f1(f.emv)}⟧ million, against ${f1(own)} without the farm-out. The company gives up ${f1(own-f.emv)} to cut the money at risk from 24 to ${f0(f.dry)}.`],
 tip:`Find the carry first, with the cap. It lowers the cost on failure and adds to the value on success.`};}
{const p50=30,r=3,sg=Math.log(r)/(2*1.2815516),p90=p50*Math.exp(-1.2815516*sg),mean=p50*Math.exp(sg*sg/2),ann=PROF.reduce((a,s,k)=>a+s/Math.pow(1.1,k+1),0),npv=p50*(65-10)*ann-400;
WK.wRisk={mod:'m8',title:`Example 10: Lognormal volume and the value at the median`,
 given:`<p>A volume is lognormal with a P50 of ${p50} million barrels and a P10 to P90 ratio of ${r}. Find ⟦\\sigma⟧ (the standard deviation of the natural logarithm), the P90 volume, and the mean volume. Then find the net present value at the P50 volume with a price of $65/bbl, a lifting cost of $10/bbl, a capital cost of $400 million, a 10 percent discount rate and the production profile of module 8 (the discount sum is ${f4(ann)}).</p>`,
 inputs:[IN(`σ of the logarithm`,sg,0.01),IN(`P90 volume (million bbl)`,p90,0.01),IN(`Mean volume (million bbl)`,mean,0.01),IN(`NPV at P50 volume ($ million)`,npv,0.01)],
 steps:[`⟦\\sigma=\\dfrac{\\ln3}{2\\times1.2816}=\\dfrac{${f4(Math.log(3))}}{2.5631}=${f4(sg)}⟧.`,`⟦P_{90}=30\\,e^{-1.2816\\times${f4(sg)}}=${f2(p90)}⟧ million bbl; P10 is ${f2(p50*Math.exp(1.2815516*sg))}.`,`⟦\\text{mean}=30\\,e^{\\sigma^2/2}=30\\,e^{${f4(sg*sg/2)}}=${f2(mean)}⟧ million bbl, above the median because of the skew.`,`⟦NPV=30\\times(65-10)\\times${f4(ann)}-400=${f0(npv+400)}-400=${f1(npv)}⟧ million.`],
 tip:`P90 and P10 are symmetric around the median on a logarithmic scale. The mean of a lognormal is the median times e to the half of sigma squared.`};}
