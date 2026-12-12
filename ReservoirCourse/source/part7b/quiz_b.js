/* ============ CHECKS: modules 5-8 and the cumulative review ============ */
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`What is the correct order of work when solving a decision tree by expected value?`,
 `Start at the payoffs on the right, average at each chance node, and take the best branch at each decision node`,
 [[`Start at the first decision, take the branch with the largest payoff, and then average the chance nodes after it`,`Choosing the largest payoff first ignores the probabilities of what follows. The values must be found from the end back.`],
  [`Average all the payoffs in the tree with equal weights, and choose the branch with the highest average`,`The probabilities must weight each branch. Equal weights treat a rare outcome like a likely one.`],
  [`Start at the payoffs on the right, take the best branch at each chance node and average the decision nodes`,`This swaps the node types. Chance nodes are averaged, and decision nodes are the ones where a choice is made.`]],2,
 `Work backward: each node takes the value of what follows. Chance nodes weight by probability, and decision nodes pick the best.`);
{const t=tree({c:15,pH:0.4,vH:250,vM:20,pN:0.5,vN1:220,vN2:-30,a:1e-9});
CK.m5n1=NUM('m5',`An appraisal costs $15 million. It gives a high-quality result with probability 0.40, where development is worth $250 million, or a marginal result with probability 0.60, where it is worth $20 million. What is the expected value of appraising and then developing, in $ million?`,`$ million`,t.emvA,0.01,
 `Subtract the appraisal cost from each development value first. Then weight the two results by their probabilities.`,
 `High quality: ⟦250-15=${f0(t.dH)}⟧. Marginal: ⟦20-15=${f0(t.dM)}⟧. ⟦EMV=0.40\\times${f0(t.dH)}+0.60\\times${f0(t.dM)}=${f1(t.emvA)}⟧ million.`);}
{const ce=ceExp(0.5*uExp(100,1/200),1/200);
CK.m5n2=NUM('m5',`A bet pays $100 million or nothing with equal chance. A firm has an exponential utility U(x) = 1 − e^(−x/R) with a risk tolerance R = $200 million. What is the certain equivalent of the bet, in $ million?`,`$ million`,ce,0.01,
 `Find the expected utility first, which is half the utility of 100 and half the utility of 0. Then invert the utility function.`,
 `⟦E[U]=0.5(1-e^{-0.5})=${f4(0.5*uExp(100,0.005))}⟧ and ⟦CE=-200\\ln(1-${f4(0.5*uExp(100,0.005))})=${f1(ce)}⟧ million. The expected value is 50, so the risk premium is ${f1(50-ce)} million.`);}
{const t=tree(treeP({...L5D,R:150}));
CK.m5q2=Q('m5',`In Lab 5 choose the preset "Risk-averse, R = $150 million". What happens to the two certain equivalents, and which option is preferred?`,
 `Both fall far below their expected values, to about ${f0(t.ceA)} and ${f0(t.ceN)}, and appraising is still preferred`,
 [[`Both rise above their expected values, since risk-averse firms value a spread of outcomes more highly`,`A risk-averse firm values a spread less. The certain equivalent lies below the expected value.`],
  [`They are unchanged, because the utility affects the ranking only when the expected values are equal`,`The certain equivalents change with the risk tolerance, whatever the ranking of the expected values.`],
  [`The certain equivalent of appraising falls to about ${f0(t.ceN)} and the choice reverses to not appraising`,`Appraising has a certain equivalent of about ${f0(t.ceA)}, above ${f0(t.ceN)} for not appraising, so the choice does not reverse.`]],0,
 `A smaller risk tolerance raises the risk premium. Here the two options carry a similar spread, so the ranking holds.`,true);}
{const t=tree(treeP({...L5D,c:80}));
CK.m5n3=LAB(NUM('m5',`In Lab 5 choose the preset "Costly appraisal, $80 million". What is the expected value of appraising, in $ million, in the readout?`,`$ million`,t.emvA,0.01,
 `After the appraisal, the development is only done if it is worth more than zero. The appraisal cost is paid either way.`,
 `High quality: ⟦300-80=${f0(t.dH)}⟧. Marginal: ⟦40-80=${f0(t.dM)}⟧. ⟦EMV=0.45\\times${f0(t.dH)}+0.55\\times(${f0(t.dM)})=${f1(t.emvA)}⟧, below the ${f0(t.emvN)} of not appraising.`));}
CK.m5q3=Q('m5',`A firm's expected value for a project is $50 million and its certain equivalent is $38 million. What is the $12 million difference called, and what does it measure?`,
 `The risk premium: what the firm would give up to swap the risky project for a sure amount`,
 [[`The standard deviation: the typical size of the departures of the project value from its mean`,`The standard deviation is a spread in dollars of outcomes and is not found by subtracting two values like this.`],
  [`The option value: the extra worth from being able to stop the project after new information`,`An option adds value to the expected value. This gap is the amount subtracted for the spread of outcomes.`],
  [`The discount: the reduction in the project value from delaying its cash flows by one year`,`A discount concerns time. This difference comes from a utility function applied to the spread of outcomes.`]],1,
 `Expected value less certain equivalent is the risk premium. It grows as the risk tolerance falls and the spread grows.`);
CK.m5s=MS('m5',`Which statements about decision trees and utility are correct?`,
 [[`A larger risk tolerance R brings the certain equivalent closer to the expected value`,true,`Correct. As R grows the firm behaves more like an expected-value maximiser.`],
  [`An appraisal can be worth its cost when it lets a poor development be avoided`,true,`Correct. The option to stop after the result is what gives the information its value.`],
  [`The certain equivalent of a risky project is always above its expected value`,false,`For a risk-averse decision maker it is below. The gap is the risk premium.`],
  [`Utility is a way to predict what the market price of a prospect will be`,false,`It describes a decision maker's own valuation of payoffs, and does not predict a price.`]],
 `A tree finds the best path by expected value. Utility adjusts the comparison for how much the spread of outcomes matters to the firm.`);
/* ---------------- M6 ---------------- */
CK.m6q1=Q('m6',`A test detects a reservoir 80 percent of the time, but also gives a false positive 25 percent of the time. The prior chance is 0.30. Why is the chance after a positive result 0.58 and not 0.80?`,
 `Many positives come from the larger group with no reservoir, and these false positives dilute the answer`,
 [[`The prior chance of 0.30 is subtracted from the detection rate of 0.80 and the result is rounded up`,`Bayes' rule multiplies and divides probabilities. It does not subtract the prior from the detection rate.`],
  [`A positive result carries no information, so the prior of 0.30 is averaged with the detection rate`,`The result carries a good deal of information. It moves the chance from 0.30 to 0.58.`],
  [`The detection rate applies to half the wells, since the other half are not tested at all`,`All the prospects are tested. The result depends on the mix of real and false positives.`]],3,
 `Of 1000 prospects, 240 real and 175 false ones give a positive result. Only 240 of 415 positives are real.`);
{const b=bayes({pH:0.2,sens:0.9,fp:0.1,cost:0,vH:0,vL:0});
CK.m6n1=NUM('m6',`The prior chance of a reservoir is 0.20. A test gives a positive result with probability 0.90 if there is a reservoir and 0.10 if there is not. What is the chance of a reservoir after a positive result?`,``,b.postP,0.01,
 `Find P(S) first: the true positives plus the false positives. Then divide the true positives by it.`,
 `⟦P(S)=0.90\\times0.20+0.10\\times0.80=${f3(b.ps)}⟧ and ⟦P(H|S)=\\dfrac{0.18}{${f3(b.ps)}}=${f3(b.postP)}⟧.`);}
{const b=bayes({pH:0.4,sens:0.8,fp:0.25,cost:0,vH:200,vL:-60});
CK.m6n2=NUM('m6',`A development is worth $200 million if there is a reservoir (chance 0.40) and −$60 million if not. What is the value of perfect information, in $ million?`,`$ million`,b.evpi,0.01,
 `Without information the company takes the expected value or zero, whichever is larger. With perfect information it develops only when the reservoir is there.`,
 `Without information: ⟦0.40\\times200+0.60\\times(-60)=${f0(b.emv0)}⟧. With it: ⟦0.40\\times200+0.60\\times0=80⟧. ⟦EVPI=80-${f0(b.emv0)}=${f0(b.evpi)}⟧ million.`);}
{const b=bayes({...BAY0,fp:0.5});
CK.m6q2=Q('m6',`In Lab 6 choose the preset "Poor test, false positives 0.5". Is the test, which costs $8 million, worth buying?`,
 `No: it adds about $${f1(b.evsi)} million of expected value for a cost of $8 million, so the net is negative`,
 [[`Yes: a test with a detection rate of 0.80 has a value above its cost, whatever its false positive rate`,`The false positive rate matters a great deal. Here a positive result raises the chance only from 0.30 to ${f2(b.postP)}.`],
  [`Yes: the posterior after a positive result is above 0.5, and that alone makes a test worth its cost`,`The posterior here is ${f2(b.postP)}, and the test is worth buying only if the expected gain exceeds its cost.`],
  [`No: the test now has negative value, because a result that is wrong half the time can lower the expected value`,`The value of information cannot be negative. Here it is small and positive, and below the cost.`]],1,
 `A test that is positive half the time when nothing is there barely changes the decision, so it is worth little.`,true);}
{const b=bayes({...BAY0,sens:0.98,fp:0.05});
CK.m6n3=LAB(NUM('m6',`In Lab 6 choose the preset "Very reliable test" (detection 0.98, false positives 0.05). What is the value of the test (EVSI) in $ million, from the readout?`,`$ million`,b.evsi,0.01,
 `The readout gives the test's expected value of sample information before subtracting its cost.`,
 `⟦P(S)=${f3(b.ps)}⟧ and the posterior after a positive result is ${f3(b.postP)}. The value is ${f2(b.evsi)} million, close to the ${f0(b.evpi)} of perfect information.`));}
CK.m6q3=Q('m6',`For the same decision, how does the value of any real test compare with the value of perfect information?`,
 `A real test can be worth at most the value of perfect information, and usually worth much less`,
 [[`A real test can be worth more, because it also reveals the cost of the development to the firm`,`Perfect information removes all the uncertainty about the outcome, so nothing can be worth more.`],
  [`The two are equal as long as the test has a detection rate above 0.5 and a low false positive rate`,`They are equal only if the test is itself perfect. Any false result lowers the value.`],
  [`They are unrelated, since one depends on the test cost and the other on the prior chance alone`,`Both depend on the prior and the payoffs. The value of perfect information is an upper bound for the test.`]],2,
 `Perfect information removes all uncertainty about the outcome, so no imperfect test can do better.`);
CK.m6s=MS('m6',`Which statements about Bayes' rule and the value of a test are correct?`,
 [[`A negative result lowers the chance of success below the prior chance`,true,`Correct. A test that detects real reservoirs makes a negative result less likely when one is present.`],
  [`A test is worth buying only when its expected value exceeds its cost`,true,`Correct. The net value is the value of the information less what it costs.`],
  [`A test with a detection rate of 100 percent always gives certainty about the outcome`,false,`False positives still occur, so a positive result leaves doubt unless the false positive rate is also zero.`],
  [`The value of a test is the same whatever the prior chance of success`,false,`It is largest when the decision is close to even, and small when the answer is already clear.`]],
 `A test changes a probability, and the change is worth money only if it can change a decision.`);
/* ---------------- M7 ---------------- */
CK.m7q1=Q('m7',`Why does a portfolio of two projects usually have less risk than the weighted average of their risks?`,
 `The projects do not all do badly at once, so some of their variation cancels when they are combined`,
 [[`Each project is made less uncertain when it is placed in a group, by the larger total capital`,`Grouping does not change the uncertainty of any one project. The reduction comes from combining them.`],
  [`The expected values of the projects add up to more than the sum of their parts, so risk falls as value grows`,`The expected value of a portfolio is the weighted average. Only the spread is reduced.`],
  [`The risks cancel fully once the projects are independent, leaving a sure return`,`Independent projects reduce the spread, but it does not vanish. Some risk remains.`]],3,
 `Imperfect correlation lets good outcomes of one offset bad outcomes of another, so the variance of the mix is lower.`);
{const sd=Math.sqrt(0.36*25+0.16*4);
CK.m7n1=NUM('m7',`Two independent projects have standard deviations of $5 million (A) and $2 million (B). A portfolio puts 60 percent of capital in A and 40 percent in B. What is the standard deviation of the portfolio, in $ million?`,`$ million`,sd,0.01,
 `For independent projects the variances add, each weighted by the square of its share of capital. Take the square root at the end.`,
 `⟦\\sigma^2=0.6^2\\times25+0.4^2\\times4=${f2(0.36*25)}+${f2(0.16*4)}=${f2(sd*sd)}⟧ and ⟦\\sigma=${f3(sd)}⟧ million.`);}
{const a=portOpt(PORT0,0.03),b=portOpt({...PORT0,rho:0.8},0.03);
CK.m7q2=Q('m7',`In Lab 7 at λ = 0.03, choose the preset "Correlated projects, ρ = 0.8". How does the best portfolio compare with the independent case?`,
 `Its standard deviation rises, from about ${f1(a.sd)} to ${f1(b.sd)}, because correlated projects diversify less`,
 [[`Its standard deviation falls, since higher correlation means the projects move together and cancel`,`Moving together means they do not cancel. Correlation reduces the benefit of diversifying.`],
  [`Its standard deviation is unchanged, since λ and the individual project risks have not been changed`,`The portfolio variance depends on the correlations as well as on the individual risks.`],
  [`The mix moves entirely to the lowest-risk project, as correlation removes any reason to hold the others`,`The best mix changes a little, but it still holds several projects. The standard deviation shown in the readout rises.`]],0,
 `Correlation adds covariance terms to the variance, so the same weights carry more risk.`,true);}
{const f=farm({...FARM0,kappa:0});
CK.m7n2=LAB(NUM('m7',`In Lab 7 choose the preset "No carry". What is the expected value of the farm-out well to the company after farming out, in $ million, from the readout?`,`$ million`,f.emv,0.01,
 `With no carry the company simply keeps its share of the cost and of the value.`,
 `Dry cost ⟦0.5\\times30=${f0(f.dry)}⟧ and success value ⟦0.5\\times300=${f0(f.succ)}⟧. ⟦EMV=0.25\\times${f0(f.succ)}-0.75\\times${f0(f.dry)}=${f2(f.emv)}⟧ million, exactly half of the ${f1(f.own)} before.`));}
CK.m7q3=Q('m7',`A lease lets a company wait a year and then drill only if a neighbour's well succeeds. Why is it worth more than a commitment to drill now?`,
 `It lets the company avoid the bad outcome and keep the good one, which adds to the expected value`,
 [[`It guarantees that the well will succeed, because the neighbour's result is known before drilling`,`The neighbour's result changes the odds. It does not guarantee success.`],
  [`The lease lowers the cost of the well, since waiting a year brings a lower drilling cost`,`Costs can rise as well as fall. The option's value comes from the choice not to proceed.`],
  [`It has no value, since waiting means the cash flows come a year later and are discounted more`,`Discounting reduces the value a little. The gain from avoiding the losing case is usually larger.`]],3,
 `A right without an obligation cuts off the downside. Even with discounting, the flexibility has value.`);
CK.m7s=MS('m7',`Which statements about portfolios, farm-outs and options are correct?`,
 [[`A farm-out reduces the money the company can lose and also reduces its expected value`,true,`Correct. In the lab the dry-hole cost falls from 30 to 3 and the expected value from 52.5 to 38.25.`],
  [`The weights chosen by a mean-variance rule shift toward steadier projects as λ rises`,true,`Correct. A larger penalty on variance makes the steadier projects more attractive.`],
  [`A farm-out always increases expected value, because the partner shares the cost of a well`,false,`The partner also shares the success value. Expected value usually falls.`],
  [`A real option has value only when the project has a positive net present value today`,false,`An option can be valuable even when the project is worth less than zero now, because the right to act can be exercised in better states.`]],
 `Reducing risk usually costs some expected value. The question is whether the trade is worth it to this company.`);
/* ---------------- M8 ---------------- */
CK.m8q1=Q('m8',`A development report gives only a P50 net present value. What is the main problem with this?`,
 `It hides the chance of a loss and the upper tail, so a skewed project looks smaller than its mean`,
 [[`The P50 sits above the mean, so it overstates the value of the project to a manager`,`For a right-skewed value the median is below the mean, so a P50 alone tends to understate the mean.`],
  [`The P50 cannot be computed from a Monte Carlo run, which supplies only means and standard deviations`,`A Monte Carlo run supplies the whole distribution, so any percentile can be read from it.`],
  [`The P50 uses the reserves convention, and net present value is not covered by that convention`,`Percentiles of any distribution can be quoted. What matters is that the report states the convention.`]],1,
 `A single percentile gives one point on the distribution. A decision about a risky project needs the spread and the chance of loss.`);
{const d=devRun(L8D);
CK.m8n1=LAB(NUM('m8',`In Lab 8 at the default settings, what is the chance of a loss (net present value below zero), in percent, from the readout?`,`%`,100*d.ploss,0.02,
 `The chance of a loss is the share of trials with a negative net present value. It is in the readout under the plots and is where the curve crosses zero.`,
 `The readout gives a loss chance of ${f1(100*d.ploss)} percent, with an expected value of ${f0(d.mean)} million, a P50 of ${f0(d.p50)} and P10 of ${f0(d.p10)}.`));}
{const a=devRun(L8D),b=devRun({...L8D,price:50});
CK.m8q2=Q('m8',`In Lab 8 choose the preset "Low price, $50". Which description of the change in the readout is correct?`,
 `The expected value falls to about ${f0(b.mean)} million and the chance of a loss rises to about ${f0(100*b.ploss)} percent`,
 [[`The expected value falls to about ${f0(0.85*a.mean)} million and the chance of a loss is nearly unchanged`,`The chance of a loss rises sharply, from about ${f0(100*a.ploss)} percent, because more of the distribution moves below zero.`],
  [`The expected value is unchanged and the chance of a loss rises, since price affects only the spread`,`The mean price falls, so the expected value falls with it. Price shifts the whole distribution.`],
  [`The expected value falls and the P90 rises, since a lower price makes the volume uncertainty smaller`,`The P90 falls with the mean. A lower price does not reduce the volume uncertainty.`]],2,
 `Price multiplies the whole stream of value, so a lower price shifts the distribution down and puts more of it below zero.`,true);}
{const b=devRun({...L8D,ratio:4});
CK.m8n2=LAB(NUM('m8',`In Lab 8 choose the preset "Wide volume range, 4". What is P10 of the net present value, in $ million, from the readout?`,`$ million`,b.p10,0.02,
 `P10 is the value exceeded with 10 percent probability. It is marked in green on the histogram and where the exceedance curve crosses 0.1.`,
 `P10 is ${f0(b.p10)}, while P90 is ${f0(b.p90)}. A wider volume range raises both the high case and the chance of a loss.`));}
CK.m8q3=Q('m8',`Which set of figures gives a decision maker the most useful summary of a risked development?`,
 `Mean, P90, P50, P10, the chance of a loss, the percentile convention and the number of trials run`,
 [[`The P50 value only, with a note that the model was run for a large number of trials to ensure accuracy`,`One percentile hides the spread and the chance of a loss, however many trials were run.`],
  [`The mean and the standard deviation only, with the chance of a loss left out as it is a minor detail`,`The chance of a loss is often the figure a committee wants most, and the standard deviation does not give it.`],
  [`The highest and lowest outcome of the simulation, because they bound every possible result of the model`,`The extremes of a simulation are the least stable numbers in it and change with every run.`]],2,
 `A report should say what the distribution looks like, how likely a loss is, and how the figures were defined.`);
CK.m8s=MS('m8',`Which statements about reporting a risked development are correct?`,
 [[`For a right-skewed value the mean lies above the median`,true,`Correct. The long upper tail pulls the average up.`],
  [`The percentile convention should be stated in the report`,true,`Correct. A reader cannot tell whether P90 is a high or a low case without it.`],
  [`A positive expected value means the chance of a loss is zero`,false,`A project can have a high mean and still lose money in a share of the trials.`],
  [`Correlation of price and volume changes only the mean, and leaves the spread alone`,false,`Dependence between inputs mainly changes the spread of the result.`]],
 `A good report shows the centre, the spread and the downside of the distribution and defines its terms.`);
/* ---------------- Cumulative review ---------------- */
{const fs=[0.8,0.7,0.9,0.9,0.9,0.9],P=fs.reduce((a,b)=>a*b,1),e=emv2(P,20,-6),be=cosBreakEven(20,-6);
CK.rev1=Q('rev',`A prospect has factor chances of 0.80, 0.70, 0.90, 0.90, 0.90 and 0.90, a success value of $20 million and a dry-hole cost of $6 million. What follows from this?`,
 `The chance is ${f0(100*P)} percent against a break-even of ${f0(100*be)} percent, so the expected value is about +$${f1(e)} million`,
 [[`The chance of success is ${f0(100*0.9)} percent, the average of the factors, so the expected value is large and the well pays`,`Factors that must all hold are multiplied, and not averaged. The product is ${f0(100*P)} percent.`],
  [`The chance is ${f0(100*P)} percent but the break-even is ${f0(100*0.5)} percent, so the prospect should not be drilled`,`The break-even is ${f0(100*be)} percent, from 6 divided by 26, and the chance is above it.`],
  [`The prospect loses money, since the factor of 0.70 caps the chance of success below the break-even`,`The cap is the lowest factor, 0.70, which is above the break-even of ${f0(100*be)} percent. The product is also above it.`]],1,
 `Multiply the factors, compare the product with the break-even chance, then find the expected value.`);}
CK.rev2=Q('rev',`A planner needs a range for the cost of the next single well in a development program, from the costs of the 40 wells drilled so far. Which range is the right one to use?`,
 `A prediction interval, because the next well scatters by the full well-to-well variation`,
 [[`A confidence interval for the mean cost, because the planner is working from the average of 40 wells`,`That range describes the average cost of the program. The next well may fall outside it.`],
  [`A confidence interval with a higher confidence level, so that it is wide enough to cover single wells`,`A higher level widens it a little but it still describes the mean, not a new well.`],
  [`The standard error of the mean, because it measures how far a new well is from the average`,`The standard error measures the uncertainty in the average and is far smaller than the scatter of single wells.`]],0,
 `For one new observation, use a prediction interval. For the average cost of many, use the confidence interval.`);
CK.rev3=Q('rev',`A Monte Carlo model of reserves treats porosity and water saturation as independent. Measurements show that porosity and oil saturation rise together. What is the likely effect on the result?`,
 `The P90 to P10 range comes out too narrow, while the mean is close to the right value`,
 [[`The mean is too low and the P90 to P10 range is correct, since independence changes only the average`,`Independence leaves the mean of a product nearly unchanged. It is the spread that is understated.`],
  [`The P90 to P10 range is too wide, as independent inputs add random variation that does not exist`,`Positive dependence widens a product, so ignoring it narrows the range.`],
  [`There is no effect, since each input has the correct distribution and these decide the result`,`The distributions of the inputs are right but the pairing of values is wrong, and that changes the spread.`]],2,
 `The marginal distributions fix the mean of a product. The dependence between them changes the spread.`);
{const b=bayes({...BAY0,cost:12});
CK.rev4=Q('rev',`A test costs $12 million. Using the numbers of Lab 6 (prior 0.30, detection 0.80, false positives 0.25, development worth 260 or −50), what should the company do?`,
 `Skip the test: its value of about ${f1(b.evsi)} million is below its cost of 12, so the net value is negative`,
 [[`Buy the test: the value of perfect information is 35, which is above the cost of 12`,`Perfect information is an upper bound. A real test is worth ${f1(b.evsi)} million, which is less than its cost.`],
  [`Buy the test: it moves the chance of success from 0.30 to 0.58, a large change in the right direction`,`A change in a probability has value only if it changes a decision enough to repay the cost. Here the gain is smaller than the cost.`],
  [`Skip the test and do not develop, since the expected value of development is negative without the test`,`Without the test the expected value of developing is +43 million. The company should develop even without the test.`]],0,
 `A test pays only when the value of the information exceeds its cost, and the value of perfect information is only an upper bound.`);}
CK.rev5=Q('rev',`A company can lose at most $40 million on a well without serious harm. A $30 million well has a 25 percent chance of a $300 million success and a 75 percent chance of a dry hole. Which statement is the best advice?`,
 `Expected value is attractive, but a $30 million dry hole leaves little room; a farm-out trades value for safety`,
 [[`Drill the well alone: expected value of $52.5 million is positive, and no other measure matters to the choice`,`The company's capacity to carry a loss matters too, which is why a utility or a limit is used.`],
  [`Do not drill, since three in four wells of this type are dry and a company should avoid such a record`,`The expected value is positive. A high chance of a dry hole is not a reason to decline by itself.`],
  [`Farm out the whole well, since any transfer of risk improves the company's position`,`A transfer reduces expected value as well as risk. Whether it pays depends on what the company can afford to lose.`]],1,
 `Compare expected value and the largest loss together, and ask what the company can carry.`);
CK.rev6=NUM('rev',`A volume is lognormal with a P50 of 20 million barrels and a P10 to P90 ratio of 2. What is its P90, in million barrels?`,`million bbl`,20/Math.sqrt(2),0.01,
 `The median sits at the geometric middle of P90 and P10, so P90 is the median divided by the square root of the ratio.`,
 `⟦\\sigma=\\dfrac{\\ln2}{2\\times1.2816}=0.270⟧ and ⟦P_{90}=20e^{-1.2816\\times0.270}=${f1(20/Math.sqrt(2))}⟧ million barrels. P10 is ${f1(20*Math.sqrt(2))}.`);
