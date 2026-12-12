/* ============ DERIVATIONS, GLOSSARY ============ */
DER.dCI=Object.assign({},{title:`Why the prediction interval does not shrink`,predict:`what happens to the width of each interval when you take a hundred times more data?`,steps:[
 [`The mean of ⟦N⟧ observations has a standard error ⟦s/\\sqrt N⟧. The error in the sample mean falls as ⟦N⟧ grows, so the confidence interval ⟦\\bar x\\pm t\\,s/\\sqrt N⟧ narrows.`,`Divide the standard deviation by the square root of the sample size.`],
 [`A new single observation is the true mean plus its own scatter ⟦\\varepsilon⟧ with variance ⟦\\sigma^2⟧. Its prediction error has two independent parts: the error in the mean, variance ⟦\\sigma^2/N⟧, and the new scatter, variance ⟦\\sigma^2⟧.`,`Variances of independent parts add.`],
 [`Adding gives ⟦\\sigma^2(1+1/N)⟧, so the prediction interval is ⟦\\bar x\\pm t\\,s\\sqrt{1+1/N}⟧. The second part does not depend on ⟦N⟧, so the interval tends to a fixed width.`,`Take the square root of the sum.`],
 [`The percentile range P90 to P10 is a fact about the population, here about ⟦\\pm1.28\\sigma⟧ for a normal distribution. A bigger sample estimates it better but does not change it.`,`The 90th and 10th percentiles of a normal distribution are at ⟦\\pm1.2816\\sigma⟧ from the mean.`]]});
DER.dBayes={title:`Bayes' rule from a table of cases`,predict:`why does a test that is right 80 percent of the time still leave the answer uncertain?`,steps:[
 [`Imagine 1000 prospects. With a prior ⟦P(H)=0.30⟧, 300 have a reservoir and 700 do not.`,`Multiply the prior by the number of cases.`],
 [`The test is positive for 80 percent of the 300, which is 240, and for 25 percent of the 700, which is 175. The positive results total ⟦240+175=415⟧, so ⟦P(S)=0.415⟧.`,`Add the true and false positives.`],
 [`Of the 415 positive results only 240 are real: ⟦P(H|S)=240/415=0.578⟧. The false positives dilute the answer.`,`Divide the true positives by all positives.`],
 [`In symbols this is ⟦P(H|S)=\\dfrac{P(S|H)P(H)}{P(S|H)P(H)+P(S|\\neg H)P(\\neg H)}⟧. The negative results work the same way: ⟦P(H|\\neg S)=\\dfrac{60}{585}=0.103⟧.`,`Each result has its own posterior.`]]};
const GLOSS=[
 ['Uncertainty and risk','Uncertainty is not knowing a value. Risk is the possibility of a loss that matters if the value turns out badly.'],
 ['Expected monetary value (EMV)','The probability-weighted average of the possible outcomes, Σ p<sub>i</sub>X<sub>i</sub>.'],
 ['Chance of success (COS)','Probability that a prospect finds a commercial accumulation; the product of trap, seal, reservoir, charge, timing and retention chances.'],
 ['Break-even chance','Chance of success at which the expected value is zero.'],
 ['Probability mass function (PMF)','Probability of each value of a discrete variable, such as the outcome of a die.'],
 ['Probability density function (PDF)','A curve whose area over an interval is the probability that the variable falls there.'],
 ['Cumulative distribution function (CDF)','Probability that the variable is at or below a value. Its complement is the probability of exceeding.'],
 ['Confidence interval','A range for an unknown population mean or parameter, built from a sample. It narrows as the sample grows.'],
 ['Prediction interval','A range for one new observation. It stays wide however large the sample is.'],
 ['Percentile range (P90 to P10)','The values exceeded with 90 and with 10 percent probability, describing the population itself. In reserves work, P90 is the low case.'],
 ['Monte Carlo simulation','Repeated trials in which every uncertain input is sampled and the result is recorded, to build its distribution.'],
 ['Latin hypercube sampling','A stratified sampling scheme that covers each input\'s range evenly with fewer trials.'],
 ['Correlation and copula','Correlation measures linear dependence. A copula builds dependence between inputs with any marginal distributions.'],
 ['Tornado diagram','Bars showing how far the result swings when each input moves from low to high with the others held fixed.'],
 ['Utility and certain equivalent','Utility scores payoffs by how much the decision maker values them. The certain equivalent is the sure amount with the same expected utility.'],
 ['Risk tolerance','The constant R = 1/a in an exponential utility; larger R means closer to expected-value decisions.'],
 ['Value of information','The expected gain from deciding after a test result. EVSI is for an imperfect test and EVPI is for a perfect one.'],
 ['Real option','The right, not the obligation, to take an action later, such as to develop or to abandon.'],
 ['Farm-out','Transfer of part of the working interest to a partner, often with the partner paying some of the cost, to reduce capital at risk.'],
 ['Portfolio weight','Share of capital placed in one project.']
];
const OUTCOMES=['Compute the expected value and the break-even chance of success of a prospect, and build the chance of success from its factors','Tell a confidence interval, a prediction interval and a P90 to P10 range apart, and say what each describes','Run and read a Monte Carlo model of oil in place, with its percentiles and a tornado of the inputs','Explain how dependence between inputs changes the range of a result','Solve a decision tree by expected value and by certain equivalent, and read a risk premium','Update a probability with Bayes\' rule and compute the value of a test','Weigh a portfolio and a farm-out by expected value and by the money at risk','Report a risked development with a mean, P90, P50, P10 and the chance of a loss'];
