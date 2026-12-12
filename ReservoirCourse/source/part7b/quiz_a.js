/* ============ CHECKS: modules 1-4 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
const mc=(r,rho)=>summ(Array.from(oipRun(5000,7,r,rho||0).v,x=>x/1e6));
/* ---------------- M1 ---------------- */
CK.m1q1=Q('m1',`A prospect has an expected value of +$2.2 million, from a 40 percent chance of +$10 million and a 60 percent chance of −$3 million. What does the $2.2 million mean for a single well?`,
 `No single well will return it; it is the average per well over many similar wells`,
 [[`The well will return about $2.2 million, since the expected value is the most probable result of the drill`,`The most likely single result is the dry hole at −$3 million. The expected value need not even be a possible outcome.`],
  [`The company should expect to make $2.2 million on the first well and then less on each later one`,`Nothing in the calculation depends on the order of wells. Each well is a separate draw at the same odds.`],
  [`The well is guaranteed not to lose more than $2.2 million, because the average sets a floor on results`,`The expected value sets no floor. A dry hole still costs $3 million, which is more than the average gain.`]],2,
 `Expected value is a long-run average. A single well ends at one of the two outcomes, and the average describes the policy of drilling many such wells.`);
{const e=emv2(0.35,12,-4);
CK.m1n1=NUM('m1',`A prospect has a 35 percent chance of success, a success value of $12 million and a dry-hole cost of $4 million. What is the expected value, in $ million?`,`$ million`,e,0.01,
 `Weight each outcome by its probability. The dry-hole outcome is a negative number, and its probability is one minus the chance of success.`,
 `⟦EMV=0.35\\times12+0.65\\times(-4)=${f2(0.35*12)}-${f2(0.65*4)}=${f2(e)}⟧ million.`);}
{const be=cosBreakEven(5.14,-2);
CK.m1n2=LAB(NUM('m1',`In Lab 1 choose the preset "Cheap dry hole, $2 million". What is the break-even chance of success, in percent, shown in the readout?`,`%`,100*be,0.01,
 `The break-even chance is the cost of failure divided by the sum of the prize and the cost of failure.`,
 `⟦P_{s,be}=\\dfrac{2}{5.14+2}=${f3(be)}⟧, which is ${f1(100*be)} percent. At the base cost of $5.5 million it was ${f1(100*cosBreakEven(5.14,-5.5))} percent.`));}
{const fs=[0.9,0.5,0.9,0.9,0.95,0.95],P=fs.reduce((a,b)=>a*b,1),e=emv2(P,5.14,-5.5);
CK.m1q2=Q('m1',`In Lab 1 choose the preset "Frontier: weak seal" (seal chance 0.50). What does the readout show about drilling the well?`,
 `The chance is about ${f0(100*P)} percent, under the 52 percent break-even, so the expected value is near −$${f1(-e)} million`,
 [[`The chance is about ${f0(100*P)} percent and the well is still worth drilling, because the success value is large`,`The expected value is negative at this chance. The success value would have to be much larger to make up the dry-hole cost.`],
  [`The chance of success falls by half, to about ${f0(50*0.559)} percent, since each factor weighs the same`,`The factors multiply, and only the seal changed from 0.85 to 0.50, so the product falls by the ratio 0.50 to 0.85, not by half.`],
  [`The break-even chance moves up, since the weak seal raises the cost of a dry hole, so the well fails`,`The break-even depends only on the success value and the dry-hole cost, and neither changed. Only the chance of success fell.`]],0,
 `The break-even chance of success belongs to the money values. Weakening a factor lowers the chance of success itself, and with it the expected value.`,true);}
CK.m1q3=Q('m1',`A team proposes to reflect drilling risk by raising the discount rate from 10 to 25 percent instead of using a chance of success. What is wrong with this?`,
 `A rate works on cash over time; a dry hole is a loss at time zero that it does not reduce`,
 [[`Nothing is wrong, because a higher rate lowers the value of a risky project by the right amount`,`A higher rate lowers late cash more than early cash. It does not model an outcome in which all revenue is lost.`],
  [`The rate would have to be lower, since riskier projects are financed with cheaper money from investors`,`Required returns rise with risk, so a lower rate is not the fix. The fault is asking one rate to stand in for an outcome in which everything is lost.`],
  [`It is correct for exploration wells but wrong for development, which has no chance of failure at all`,`Both can fail. The point is that outcomes with a chance of total loss belong in the tree and the rate belongs in the discounting.`]],3,
 `Keep the chance of failure in the probability tree and use the discount rate for the time value of money and market risk.`);
CK.m1s=MS('m1',`Which statements about expected value and the chance of success are correct?`,
 [[`The break-even chance of success falls when the cost of a dry hole falls`,true,`Correct. A cheaper failure means a prospect needs fewer successes to break even.`],
  [`The chance of success is the product of the factors, when the factors are independent`,true,`Correct. Every factor must hold for the well to succeed, so the chances multiply.`],
  [`A prospect with a positive expected value cannot lose money on a single well`,false,`It can. A dry hole loses its cost whatever the expected value of the policy.`],
  [`The break-even chance depends on the discount rate but not on the success value`,false,`It depends on the success value and the dry-hole cost. The discount rate acts through the success value.`]],
 `Expected value and break-even odds both come from the two money outcomes and one probability.`);
/* ---------------- M2 ---------------- */
CK.m2q1=Q('m2',`Thirty wells give a mean initial rate of 100 STB/D. You are asked for a range in which the next well drilled is likely to come in. Which range answers this?`,
 `A prediction interval, which includes the scatter of single wells as well as the error in the mean`,
 [[`A confidence interval for the mean, since it is built from the same thirty wells and their standard deviation`,`A confidence interval is about the average of the population. A single well scatters far more widely around that average.`],
  [`The P50 value of the sample alone, since half of future wells will be above it and half below`,`The P50 is one number, not a range, and it says nothing about how far a single well can fall from it.`],
  [`The standard error of the mean, which gets smaller as wells are added and so improves the forecast`,`The standard error describes the mean. The next well still scatters by the full standard deviation of the population.`]],1,
 `A prediction interval covers one new observation, so it includes the full scatter of individual wells. A confidence interval covers only the mean.`);
{CK.m2q2=Q('m2',`A study of 25 wells is extended to 100 wells from the same population. What happens to the width of the 95 percent confidence interval for the mean and of the 95 percent prediction interval?`,
 `The confidence interval narrows to about half its width, while the prediction interval stays nearly the same`,
 [[`Both narrow to about half their width, since both come from the same standard deviation and sample size`,`The prediction interval keeps the scatter of a single well, which does not depend on how many wells were drilled.`],
  [`The confidence interval stays the same and the prediction interval narrows, since the new wells add scatter`,`This is reversed. More wells pin the mean down, and the prediction interval is limited by single-well scatter.`],
  [`Neither changes, because the population is the same and intervals describe the population and not the sample`,`The confidence interval is about the mean, which is estimated better with more wells, so it does narrow.`]],0,
 `The error in the mean shrinks with the square root of the number of wells. The scatter of a new well does not shrink at all.`);
}
{const t=tInv(0.975,24),hw=t*30/Math.sqrt(25);
CK.m2n1=NUM('m2',`Twenty-five wells have a mean initial rate of 80 STB/D and a standard deviation of 30 STB/D. The t value for 95 percent with 24 degrees of freedom is ${f3(t)}. What is the half-width of the 95 percent confidence interval for the mean, in STB/D?`,`STB/D`,hw,0.01,
 `The half-width is t times the standard error, which is s divided by the square root of N.`,
 `⟦t\\,\\dfrac{s}{\\sqrt N}=${f3(t)}\\times\\dfrac{30}{5}=${f2(hw)}⟧ STB/D, so the interval is ${f1(80-hw)} to ${f1(80+hw)}.`);}
{const r=rangesSample(1000,0.5,3),w=r.ci[1]-r.ci[0];
CK.m2n2=LAB(NUM('m2',`In Lab 2 choose the preset "Large sample, N = 1000" (spread 0.50, sample number 3). What is the width of the 95 percent confidence interval for the mean, in STB/D, from the readout (upper limit minus lower limit)?`,`STB/D`,w,0.03,
 `Subtract the lower limit of the confidence interval from the upper limit. Both are in the readout under the plots.`,
 `The width is ${f1(r.ci[1])} − ${f1(r.ci[0])} = ${f1(w)} STB/D. At N = 30 it was ${f1(rangesSample(30,0.5,3).ci[1]-rangesSample(30,0.5,3).ci[0])}.`));}
{const a=rangesSample(30,0.5,3),b=rangesSample(1000,0.5,3);
CK.m2q3=Q('m2',`In Lab 2 go from N = 30 to the preset "Large sample, N = 1000". Which change do the plots and the readout show?`,
 `The confidence interval collapses, while the prediction interval and the P90 to P10 range stay wide`,
 [[`All three ranges shrink together, because a larger sample reduces every kind of uncertainty in the same way`,`Only the confidence interval for the mean shrinks. The scatter of single wells is a property of the population.`],
  [`The prediction interval becomes narrower than the confidence interval, since it is computed from more data`,`The prediction interval always contains the confidence interval, because it adds the scatter of a single well.`],
  [`The P90 to P10 range collapses to the width of the confidence interval, as both rely on the same wells`,`The P90 to P10 range stays near ${f0(b.trueP[1]-b.trueP[0])} STB/D wide, the spread of the population, and does not collapse.`]],2,
 `More data narrows what we know about the mean. It leaves the spread of individual wells where it is.`,true);}
CK.m2q4=Q('m2',`A report gives a P90 of 12 million barrels and a P10 of 28 million barrels for a reserves estimate. Which reading follows the reserves convention?`,
 `A 90 percent chance that the volume is at least 12 million barrels, and a 10 percent chance of over 28`,
 [[`There is a 90 percent chance that the volume is below 12 million barrels, so 12 is a pessimistic figure`,`This reverses the convention. A value exceeded with 90 percent probability has 90 percent of the outcomes above it, so it is a low value, but not one that 90 percent of outcomes fall below.`],
  [`The volume lies between 12 and 28 million barrels with a probability of 90 percent, by the usual rule`,`The range between P90 and P10 holds 80 percent of the outcomes, not 90.`],
  [`The P90 is the larger number, since 90 is bigger than 10 and the labels follow the size of the volume`,`In this convention P90 is the smaller volume. The label is the probability of being exceeded.`]],1,
 `P90 is exceeded with 90 percent probability, so it is the conservative low case. P10 is the high case, and the P90 to P10 range holds the middle 80 percent.`);
CK.m2s=MS('m2',`Which statements about the three ranges are correct?`,
 [[`A confidence interval for a mean narrows as the sample grows`,true,`Correct. The standard error falls as one over the square root of the sample size.`],
  [`The P90 to P10 range describes the spread of the population itself`,true,`Correct. It holds the middle 80 percent of the values, and more data only estimates it better.`],
  [`A prediction interval for one new well narrows to zero with enough wells`,false,`It tends to a fixed width set by the scatter of single wells.`],
  [`A 95 percent confidence interval holds 95 percent of individual wells`,false,`It is about the mean. Individual wells scatter well outside it.`]],
 `The three ranges answer three questions: where is the mean, where will the next well fall, and how spread out is the population.`);
/* ---------------- M3 ---------------- */
CK.m3q1=Q('m3',`In a Monte Carlo study of oil in place, which step should come first?`,
 `State the decision the result will inform, so that the inputs and the ranges are chosen to serve it`,
 [[`Run 100,000 trials with every possible input, so that no source of uncertainty can be said to be missing`,`Without a decision in mind there is no way to tell which inputs matter, and a larger model is harder to defend.`],
  [`Choose a distribution shape for each input, starting with the normal because it is the most common`,`The shapes come after the inputs are chosen, and they should follow the evidence and not habit.`],
  [`Compute the P50 case by hand, then add random numbers to it until the result looks reasonable`,`The results should come from the model and the distributions, and not be adjusted until they look right.`]],3,
 `The decision sets which inputs to include, how wide to make them and what to report.`);
{const m=mc(OIP0);
CK.m3n1=LAB(NUM('m3',`In Lab 3 at the default settings (5,000 trials, sample number 7), what is P90 of the oil in place, in million STB?`,`million STB`,m.p90,0.03,
 `P90 is the value exceeded with 90 percent probability. It is the low case, marked on the histogram and where the exceedance curve crosses 0.9.`,
 `The readout gives P90 = ${f1(m.p90)}, P50 = ${f1(m.p50)} and P10 = ${f1(m.p10)} million STB. P90 is below P50 and P10 is above it.`));}
{const m=mc({...OIP0,phiS:0.008}),m0=mc(OIP0),w=m.p10-m.p90;
CK.m3n2=LAB(NUM('m3',`In Lab 3 set the porosity standard deviation to 0.008. What is the P90 to P10 range, the P10 value minus the P90 value, in million STB? (At 0.025 it is ${f1(m0.p10-m0.p90)}.)`,`million STB`,w,0.03,
 `Read P10 and P90 from the readout and subtract. A narrower porosity distribution should give a narrower range.`,
 `P10 is ${f1(m.p10)} and P90 is ${f1(m.p90)}, so the range is ${f1(w)} million STB, down from ${f1(m0.p10-m0.p90)}.`));}
{const T=oipTornado(OIP0),nm={A:'area',h:'net thickness',phi:'porosity',So:'oil saturation',Bo:'formation volume factor'};
CK.m3q2=Q('m3',`In Lab 3 read the one-at-a-time swings listed at the end of the readout at the default settings. Which input has the largest swing in oil in place?`,
 `${nm[T[0].k][0].toUpperCase()+nm[T[0].k].slice(1)}, which has the widest relative range, with a swing of about ${f1((T[0].hi-T[0].lo)/1e6)} million STB`,
 [[`Oil saturation, at about ${f1((T[3].hi-T[3].lo)/1e6)} million STB, since it is the most uncertain input`,`Its swing is ${f1((T[3].hi-T[3].lo)/1e6)} million STB, less than the largest. Its range is narrow in relative terms.`],
  [`Formation volume factor, at about ${f1((T[4].hi-T[4].lo)/1e6)} million STB, since it divides the product`,`This is the smallest swing, ${f1((T[4].hi-T[4].lo)/1e6)} million STB, because its range is only 1.1 to 1.3.`],
  [`All five swing the same, since each input enters the product with the same power`,`The power is equal, but the relative width of the ranges is not. Thickness spans 10 to 25 ft, a factor of 2.5.`]],1,
 `The swing depends on how wide each input is in relative terms, not only on how it enters the equation.`,true);}
CK.m3q3=Q('m3',`In Lab 3 the mean oil in place is a little above the P50. Why?`,
 `A product of positive inputs is skewed to the right, so large values pull the mean up`,
 [[`The mean lies above the median for every distribution, because of how the average is defined`,`For a symmetric distribution the two are equal, and for a left-skewed one the mean is below the median.`],
  [`Monte Carlo sampling is biased upward, so the mean is overstated in a small number of trials`,`Sampling is unbiased, and the effect remains with 20,000 trials. It comes from the shape of the distribution.`],
  [`P50 is computed from a different set of trials than the mean, and the two sets are not the same size`,`Both come from the same list of trials. The difference is in what they measure, the middle or the average.`]],2,
 `A long upper tail raises the mean without moving the middle, so a product of uncertain inputs has a mean above its median.`,true);
CK.m3s=MS('m3',`Which statements about Monte Carlo simulation are correct?`,
 [[`The percentiles of a small sample change when the random numbers change`,true,`Correct. With few trials the percentiles themselves are uncertain, and they settle as trials are added.`],
  [`A tornado of one-at-a-time swings shows which inputs matter most`,true,`Correct. It ranks inputs by effect and tells you where better data would help.`],
  [`The distributions chosen for the inputs do not affect the result if enough trials are run`,false,`More trials reduce sampling noise only. The result still depends fully on the input distributions.`],
  [`A triangular distribution requires a mean and a standard deviation as its inputs`,false,`It takes a minimum, a most likely value and a maximum.`]],
 `Monte Carlo gives the distribution implied by the inputs. It is only as good as those inputs and as steady as the number of trials allows.`);
/* ---------------- M4 ---------------- */
CK.m4q1=Q('m4',`Two inputs of a product are positively related: a high value of one tends to come with a high value of the other. What does sampling them as independent do to the range of the result?`,
 `It makes the range too narrow, since high values of both then occur together less often than in reality`,
 [[`It makes the range too wide, because independence adds randomness that the real inputs do not have`,`Independence removes the pairing of extremes. The product then has fewer very high and very low values.`],
  [`It leaves the range unchanged, since each input keeps its own distribution and so the product is the same`,`The marginals are the same, but the product depends on how the values are paired, and that changes the spread.`],
  [`It shifts the mean of the result by a large amount, with no important change to the spread`,`The mean of a product of independent inputs is the product of the means, and it moves little. The spread is the part that changes.`]],3,
 `Positive dependence lines up the extremes. Ignoring it hides some of the very high and very low outcomes.`);
{const z=0.6*(-0.5)+Math.sqrt(1-0.36)*1.5;
CK.m4n1=NUM('m4',`Two independent standard normal draws are z₁ = −0.5 and z₂ = 1.5. For a correlation of ρ = 0.6, what is the second correlated normal value z_b = ρ z₁ + √(1 − ρ²) z₂?`,``,z,0.01,
 `Use the Gaussian copula mix. The square root term for ρ = 0.6 is √(1 − 0.36).`,
 `⟦z_b=0.6\\times(-0.5)+\\sqrt{1-0.36}\\times1.5=-0.30+0.8\\times1.5=${f2(z)}⟧.`);}
{const a=mc(OIP0,0),b=mc(OIP0,0.9);
CK.m4q2=Q('m4',`In Lab 4 choose the preset "Strong positive, ρ = 0.9". How does the P90 to P10 spread compare with the independent case, and the mean?`,
 `The spread is wider (about ${f1(b.p10-b.p90)} against ${f1(a.p10-a.p90)} million STB) and the mean hardly changes`,
 [[`The spread is narrower, about ${f1(0.8*(a.p10-a.p90))} million STB, and the mean falls to match, as the inputs now offset each other`,`The spread widens with positive dependence. Check the readout, where the correlated spread is the larger.`],
  [`The spread is about the same, and the mean rises by about ${f1(0.1*a.mean)} million STB, since both inputs increase`,`The spread changes noticeably and the mean changes by only a few hundredths of a million STB.`],
  [`The spread doubles to about ${f1(2*(a.p10-a.p90))} million STB, and the mean also roughly doubles`,`The spread grows by only about ${f0(100*((b.p10-b.p90)/(a.p10-a.p90)-1))} percent in the lab, and the mean stays near ${f1(a.mean)}.`]],2,
 `High porosity pairs with high saturation, so the product has more extreme values. The mean of the product barely moves.`,true);}
{const b=mc(OIP0,-0.6),w=b.p10-b.p90;
CK.m4n2=LAB(NUM('m4',`In Lab 4 choose the preset "Negative, ρ = −0.6". What is the P90 to P10 spread of the oil in place (P10 minus P90), in million STB, for the correlated case?`,`million STB`,w,0.03,
 `Read the P10 and P90 of the correlated case from the readout and subtract.`,
 `P10 is ${f1(b.p10)} and P90 is ${f1(b.p90)}, so the spread is ${f1(w)} million STB, narrower than the independent ${f1(mc(OIP0,0).p10-mc(OIP0,0).p90)}.`));}
CK.m4q3=Q('m4',`In a Gaussian copula, what job does the correlation ρ do, and what job is left to the marginal distributions?`,
 `The correlation ties the draws together, and each input's own distribution sets its range and shape`,
 [[`The correlation sets the range of each input, and the marginals decide how the inputs are tied together`,`This reverses the two jobs. The marginals give each input its shape, and the copula adds the dependence.`],
  [`The correlation replaces the marginal distributions, so that only one set of numbers is needed`,`The copula is combined with marginals. It does not replace them.`],
  [`The correlation sets the mean of the result, and the marginals set its standard deviation`,`Neither sets the mean or standard deviation of the result. They act on the inputs, and the result follows from the model.`]],0,
 `A copula separates the dependence from the shape of each input, so any distributions can be tied together with the same method.`);
CK.m4s=MS('m4',`Which statements about dependence between inputs are correct?`,
 [[`A negative correlation between two inputs of a product narrows the range of the product`,true,`Correct. A high value of one comes with a low value of the other, which keeps the product steadier.`],
  [`Zero correlation is itself an assumption and needs support`,true,`Correct. Independence is a choice, and often an optimistic one for physical inputs.`],
  [`A correlation of 0.6 means that 60 percent of the draws of one input equal draws of the other`,false,`Correlation measures how closely the relation resembles a line, and not a share of identical values.`],
  [`Correlation between two inputs shows that one of them causes the other`,false,`Correlation does not identify a cause. Two inputs can move together for a shared reason.`]],
 `Dependence changes how extremes pair up. It matters most for the range of the result.`);
