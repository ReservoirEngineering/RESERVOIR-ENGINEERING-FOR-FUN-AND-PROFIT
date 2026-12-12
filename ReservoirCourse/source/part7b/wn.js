/* ---------- what to notice, calculation notes and key points (numbers computed from the engine when each lab opens) ---------- */
const WN={};
(function(){const def=(k,g)=>Object.defineProperty(WN,k,{get:g,enumerable:true});
const F1=a=>a.reduce((p,x)=>p*x,1),m2=v=>(v<0?'−$':'$')+f2(Math.abs(v))+' million';
def('lab1',()=>({notice:[
 `At the defaults the six factors multiply to ${pc1(F1(L1D.f))}, so the expected value is ${m2(emv2(F1(L1D.f),5.14,-5.5))} and the break-even chance is ${pc1(cosBreakEven(5.14,-5.5))}. The orange line marks where the expected value crosses zero.`,
 `Choose "Frontier: weak seal". The chance of success falls to ${pc1(F1([0.9,0.5,0.9,0.9,0.95,0.95]))} and the expected value to ${m2(emv2(F1([0.9,0.5,0.9,0.9,0.95,0.95]),5.14,-5.5))}. One weak factor cuts the whole product.`,
 `Choose "Cheap dry hole, $2 million". The break-even chance drops to ${pc1(cosBreakEven(5.14,-2))}. The cost of failure moves the threshold as much as the prize does, as the right plot shows.`],
 eq:`EMV = P<sub>s</sub>V<sub>s</sub> + (1 − P<sub>s</sub>)V<sub>f</sub>;  P<sub>s</sub> = P<sub>trap</sub>P<sub>seal</sub>P<sub>reservoir</sub>P<sub>charge</sub>P<sub>timing</sub>P<sub>retention</sub>;  break-even P<sub>s</sub> = −V<sub>f</sub>/(V<sub>s</sub> − V<sub>f</sub>).`}));
const R2=(o)=>rangesSample(o.N||30,o.sig||0.5,o.seed||3);
def('lab2',()=>({notice:[
 `At N = 30 the 95% confidence interval for the mean is ${f1(R2({}).ci[0])} to ${f1(R2({}).ci[1])} STB/D. The prediction interval for the next single well is ${f1(Math.max(0,R2({}).pi[0]))} to ${f1(R2({}).pi[1])}. They answer different questions, so they are far apart.`,
 `Choose "Large sample, N = 1000". The confidence interval shrinks to a width of ${f1(R2({N:1000}).ci[1]-R2({N:1000}).ci[0])} STB/D, while the P90 to P10 range stays near ${f1(R2({N:1000}).pr[1]-R2({N:1000}).pr[0])}. More data pins down the mean; it does not shrink the spread of the wells.`,
 `Set the dice to "Product". The mean is ${f2(diceStats('prod').mean)}, the median is ${diceStats('prod').median} and the most likely outcomes are 6 and 12: the mean is not the most likely value and not the middle value.`],
 eq:`CI: x̄ ± t s/√N;  PI: x̄ ± t s√(1 + 1/N);  P90 and P10: the 10th and 90th percentiles of the values, P90 = value exceeded with 90% probability.`}));
const M3=(o={})=>summ(Array.from(oipRun(o.N||5000,7,{...OIP0,...(o.P||{})},0).v,x=>x/1e6));
def('lab3',()=>({notice:[
 `At the defaults the mean is ${f1(M3().mean)} million STB, with P90 ${f1(M3().p90)}, P50 ${f1(M3().p50)} and P10 ${f1(M3().p10)}. P10 is the high case, so P90 < P50 < P10 in this convention.`,
 `Set the porosity standard deviation to 0.008. The P90 to P10 range narrows from ${f1(M3().p10-M3().p90)} to ${f1(M3({P:{phiS:0.008}}).p10-M3({P:{phiS:0.008}}).p90)} million STB. The tornado table shows which input has the largest swing.`,
 `Choose "Few trials, N = 200" and change the sample number. P90 wanders from run to run, while with 20,000 trials it is steady. The percentile of a small sample is itself uncertain.`],
 eq:`N = 7758 A h φ S<sub>o</sub> / B<sub>o</sub> (STB);  each trial draws every input from its distribution;  P90 = 10th percentile of the results.`}));
const D4=(r)=>summ(Array.from(oipRun(5000,7,OIP0,r).v,x=>x/1e6));
def('lab4',()=>({notice:[
 `At ρ = 0.6 the P90 to P10 spread is ${f1(D4(0.6).p10-D4(0.6).p90)} million STB. For independent inputs it is ${f1(D4(0).p10-D4(0).p90)}. Positive dependence widens the result, because high values of both inputs occur together.`,
 `Choose "Negative, ρ = −0.6". The spread falls to ${f1(D4(-0.6).p10-D4(-0.6).p90)} million STB, since a high porosity then comes with a lower saturation and the product is steadier.`,
 `The mean moves little (${f1(D4(0).mean)} to ${f1(D4(0.6).mean)}) while the spread moves a lot. Ignoring dependence mostly misstates the range, not the average.`],
 eq:`z<sub>1</sub>, z<sub>2</sub> independent standard normals;  z<sub>b</sub> = ρ z<sub>1</sub> + √(1 − ρ²) z<sub>2</sub>;  u = Φ(z) gives the uniform values that feed each distribution.`}));
const T5=(o={})=>tree(treeP({...L5D,...o}));
def('lab5',()=>({notice:[
 `At the defaults, appraising has an expected value of ${f1(T5().emvA)} and a certain equivalent of ${f1(T5().ceA)} at a risk tolerance of $667 million. Not appraising has ${f1(T5().emvN)} and ${f1(T5().ceN)}. Both measures favour appraising.`,
 `Choose "Risk-averse, R = $150 million". The certain equivalents fall to ${f1(T5({R:150}).ceA)} and ${f1(T5({R:150}).ceN)}, and the risk premium (expected value less certain equivalent) grows. Risk aversion lowers the value of both paths, and the ranking holds.`,
 `Choose "Costly appraisal, $80 million". The payoff after a high-quality result falls to ${f1(T5({c:80}).dH)} and after a marginal result to ${f1(T5({c:80}).dM)}. The expected value of appraising becomes ${f1(T5({c:80}).emvA)}, now below the ${f1(T5().emvN)} of not appraising: information must be worth more than it costs.`],
 eq:`U(x) = 1 − e<sup>−ax</sup>, a = 1/R;  EU = Σ p U(x);  CE = −ln(1 − EU)/a;  risk premium = EMV − CE.`}));
const B6=(o={})=>bayes({...BAY0,...o});
def('lab6',()=>({notice:[
 `At the defaults P(S) is ${f3(B6().ps)}. A positive test lifts the chance of success from 0.30 to ${f3(B6().postP)}; a negative one lowers it to ${f3(B6().postN)}. The test is worth ${f2(B6().evsi)} against a cost of 8, a net of ${f2(B6().net)}.`,
 `Choose "Poor test, false positives 0.5". The posterior after a positive result falls to ${f3(B6({fp:0.5}).postP)} and the test is worth ${f2(B6({fp:0.5}).evsi)}. A test that says yes to everything tells you little.`,
 `Drag the prior chance with the test unchanged. The test is worth most when the decision is close to even, and little when the answer is already clear. The perfect-information value is never below the test's value.`],
 eq:`P(H|S) = P(S|H)P(H)/P(S);  P(S) = P(S|H)P(H) + P(S|¬H)(1 − P(H));  EVSI = Σ P(result) max(EMV|result, 0) − max(EMV, 0);  EVPI = P(H)V<sub>H</sub>⁺ + (1 − P(H))V<sub>L</sub>⁺ − max(EMV, 0).`}));
def('lab7',()=>({notice:[
 `At λ = 0.03 the best mix is ${f0(100*portOpt(PORT0,0.03).w[0])}% in A, ${f0(100*portOpt(PORT0,0.03).w[1])}% in B and ${f0(100*portOpt(PORT0,0.03).w[2])}% in C. At λ = 0.12 it is ${f0(100*portOpt(PORT0,0.12).w[0])}%, ${f0(100*portOpt(PORT0,0.12).w[1])}% and ${f0(100*portOpt(PORT0,0.12).w[2])}%. More risk aversion shifts capital to the steadier project.`,
 `Raise the correlation to 0.8. The benefit of diversifying shrinks, and the best portfolio is riskier at the same λ (standard deviation ${f2(portOpt({...PORT0,rho:0.8},0.03).sd)} against ${f2(portOpt(PORT0,0.03).sd)}).`,
 `In the farm-out, set the carry to 0. The company's dry-hole cost is then ${f1(farm({...FARM0,kappa:0}).atRiskAfter)} and its expected value ${f2(farm({...FARM0,kappa:0}).emv)}. With the base carry the expected value is ${f2(farm(FARM0).emv)} and the cost at risk is ${f1(farm(FARM0).atRiskAfter)}: the company gives up expected value to reduce the loss.`],
 eq:`max<sub>w</sub> [ Σ w<sub>i</sub>μ<sub>i</sub> − λ Σ Σ w<sub>i</sub>w<sub>j</sub>σ<sub>i</sub>σ<sub>j</sub>ρ<sub>ij</sub> ], weights sum to 1;  farm-out dry cost = fC − carry;  success value = fV + carry.`}));
const V8=(o={})=>devRun({...L8D,...o});
def('lab8',()=>({notice:[
 `At the base case the expected value is ${f0(V8().mean)}, P90 ${f0(V8().p90)}, P50 ${f0(V8().p50)} and P10 ${f0(V8().p10)}, with a ${f1(100*V8().ploss)}% chance of a loss. A single number such as the P50 hides a range of about ${f0(V8().p10-V8().p90)}.`,
 `Choose "Low price, $50". The expected value falls to ${f0(V8({price:50}).mean)} and the chance of a loss rises to ${f1(100*V8({price:50}).ploss)}%. Price moves the whole distribution.`,
 `Choose "Wide volume range, 4". The expected value rises to ${f0(V8({ratio:4}).mean)}, because a skewed distribution has a higher mean, while the P90 falls to ${f0(V8({ratio:4}).p90)}. Report all three values and the chance of a loss.`],
 eq:`NPV = V (P − c<sub>lift</sub>) a − Capex;  a = Σ s<sub>t</sub>/(1 + i)<sup>t</sup>;  price and volume are lognormal;  CE = −R ln E[e<sup>−NPV/R</sup>].`}));
})();
const MODSUM={
 m1:[`Expected value is the probability-weighted average of the outcomes. For an exploration well it is P<sub>s</sub>V<sub>s</sub> + (1 − P<sub>s</sub>)V<sub>f</sub>.`,`The break-even chance of success is −V<sub>f</sub>/(V<sub>s</sub> − V<sub>f</sub>). It depends on the prize and on the cost of failure.`,`The chance of success is a product of independent factors: trap, seal, reservoir, charge, timing and retention. One weak factor limits the product.`],
 m2:[`A confidence interval describes where the mean of the population may lie and narrows as the sample grows. A prediction interval describes a single new observation and does not narrow. A percentile range P90 to P10 describes the population itself.`,`In reserves work P90 is the value exceeded with 90 percent probability, so P90 is below P50 and P10 is above it.`,`A mean, a median and a mode are different. A skewed distribution has a mean above its median.`],
 m3:[`A Monte Carlo run samples every uncertain input, computes the result for each trial and reports the distribution. The inputs, the ranges and the dependence are the model.`,`Report the mean, P90, P50 and P10 and say how many trials were used. A small sample leaves the percentiles themselves uncertain.`,`A tornado of one-at-a-time swings shows which input matters. It is a guide to where to spend effort, not a replacement for the full run.`],
 m4:[`Inputs that move together should be sampled together. A Gaussian copula draws correlated normals and converts them to the chosen distributions.`,`Positive dependence widens the range of a product; negative dependence narrows it. The mean moves far less than the spread.`,`The strength of dependence needs evidence. Zero is also an assumption.`],
 m5:[`A decision tree works backward: take the expected value at each chance node and the better option at each decision node.`,`An exponential utility U(x) = 1 − e<sup>−ax</sup> turns a risk tolerance R = 1/a into a certain equivalent. The gap between expected value and certain equivalent is the risk premium.`,`An option to stop after new information has value. A tree that includes it values a development more highly than one that does not.`],
 m6:[`Bayes' rule updates a probability from a test result: P(H|S) = P(S|H)P(H)/P(S).`,`The value of a test is the expected gain from deciding after the result, less the cost. It is largest when the decision is close to even and the test is reliable.`,`Perfect information sets an upper bound on what any test can be worth.`],
 m7:[`Projects are chosen as a portfolio. Weights trade expected value against variance, and correlation reduces the benefit of diversifying.`,`A farm-out gives up part of the upside to cut the money at risk. Judge it by expected value and by the worst case together.`,`A real option is the right, not the obligation, to act later. It adds value to the plan that keeps flexibility.`],
 m8:[`A risked development turns price, volume, cost and timing into a distribution of value. Report the expected value, P90, P50, P10 and the chance of a loss.`,`Say how the P-values are defined, and keep the convention the same across reports.`,`The mean sits above the median when the value is skewed. Neither number alone describes the decision.`],
 rev:[`Say first what is being asked of the number: a mean, a single outcome, or a range of the population.`,`Compute with the formulas in each module's sheet, and check the result against a second route.`,`Label made-up inputs, and do not treat an example as a forecast.`]
};
