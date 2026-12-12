/* ============ DERIVATIONS, GLOSSARY, OUTCOMES ============ */
DER.dArps={title:`Integrating the Arps equation`,predict:`if the nominal decline stays constant, what shape is the rate curve on a semilog plot?`,steps:[
 [`Start from the definition of the decline exponent: the nominal decline changes with time at a rate set by its own size, ⟦\\dfrac{dD}{dt}=b\\,D^2⟧ (⟦b\\ge0⟧).`,`With ⟦b=0⟧ the decline never changes.`],
 [`Separate and integrate from ⟦D_i⟧ at ⟦t=0⟧: ⟦-\\dfrac1D+\\dfrac1{D_i}=bt⟧, so ⟦D(t)=\\dfrac{D_i}{1+bD_it}⟧.`,`Solve for ⟦D⟧.`],
 [`The rate follows from ⟦\\dfrac{d\\ln q}{dt}=-D(t)⟧. Integrating gives ⟦\\ln\\dfrac q{q_i}=-\\dfrac1b\\ln(1+bD_it)⟧, so ⟦q=\\dfrac{q_i}{(1+bD_it)^{1/b}}⟧.`,`For ⟦b\\to0⟧ the limit is ⟦q_ie^{-D_it}⟧.`],
 [`Cumulative production is the area under the rate curve, with 365.25 days per year when ⟦t⟧ is in years: ⟦N_p=365.25\\int_0^tq\\,dt=\\dfrac{365.25\\,q_i}{D_i(1-b)}\\left[1-(1+bD_it)^{(b-1)/b}\\right]⟧.`,`For ⟦b=1⟧ the integral is a logarithm.`],
 [`The time to reach a limit ⟦q_{ab}⟧ comes from inverting the rate equation: ⟦t_{ab}=\\dfrac{(q_i/q_{ab})^b-1}{bD_i}⟧.`,`For a constant decline the rate on a semilog plot is a straight line.`]]};
DER.dTerm={title:`The transition to a terminal decline`,predict:`why does a hyperbola with a fixed ⟦b⟧ eventually have a nominal decline below any floor you choose?`,steps:[
 [`The effective floor ⟦a⟧ per year is a constant nominal decline ⟦D_t=-\\ln(1-a)⟧.`,`This is the conversion from Module 1.`],
 [`The hyperbola's nominal decline ⟦D_i/(1+bD_it)⟧ falls toward zero, so it crosses ⟦D_t⟧ at a finite time. Setting ⟦\\dfrac{D_i}{1+bD_it_t}=D_t⟧ gives ⟦t_t=\\dfrac1b\\left(\\dfrac1{D_t}-\\dfrac1{D_i}\\right)⟧.`,`Solve for ⟦t⟧.`],
 [`The rate there is ⟦q_t=q_i(D_t/D_i)^{1/b}⟧, because ⟦1+bD_it_t=D_i/D_t⟧.`,`Substitute into the rate equation.`],
 [`After the transition the decline is exponential from ⟦q_t⟧: ⟦q=q_te^{-D_t(t-t_t)}⟧. The time from ⟦q_t⟧ down to ⟦q_{ab}⟧ is ⟦\\dfrac{\\ln(q_t/q_{ab})}{D_t}⟧ and the oil in that stretch is ⟦365.25\\,\\dfrac{q_t-q_{ab}}{D_t}⟧.`,`Add the oil made before and after the transition for the reserves.`]]};
DER.dAOF={title:`The absolute open flow from the quadratic`,predict:`why does ignoring the ⟦bq^2⟧ term overstate the open flow?`,steps:[
 [`Set the flowing pressure to atmospheric in the Houpeurt equation: ⟦\\Delta=p_r^2-14.7^2=aq+bq^2⟧.`,`This is a quadratic in ⟦q⟧.`],
 [`Rearrange to ⟦bq^2+aq-\\Delta=0⟧ and apply the quadratic formula. The positive root is the physical one: ⟦q_{AOF}=\\dfrac{-a+\\sqrt{a^2+4b\\Delta}}{2b}⟧.`,`The negative root is a negative rate.`],
 [`With ⟦b=0⟧ the equation is linear and ⟦q=\\Delta/a⟧. For ⟦b>0⟧ the square root is smaller than ⟦a+2b\\Delta/a⟧, so part of the drawdown is lost to turbulence and the rate is lower.`,`Compare ⟦\\sqrt{a^2+4b\\Delta}⟧ with ⟦a⟧.`],
 [`In the Rawlins–Schellhardt form the same extrapolation is ⟦q=C\\Delta^n⟧. A log–log line fitted to a few points can extend to ⟦\\Delta⟧ values far from the data, so errors in ⟦n⟧ are amplified.`]]};
DER.dGas={title:`Gas well decline with a non-Darcy term`,predict:`at constant flowing pressure, why does the drawdown shrink in proportion to the gas produced?`,steps:[
 [`With the flowing pressure held constant, the drawdown ⟦\\Delta m=m(p_r)-m(p_{wf})⟧ falls as the average reservoir pressure falls. Gas material balance makes ⟦p_r/z⟧ linear in cumulative production, and ⟦m(p_r)⟧ is close to linear in it, so ⟦\\Delta m=\\Delta m_0(1-G_p/G_{max})⟧.`,`⟦G_{max}⟧ is the gas that can be produced down to the flowing pressure.`],
 [`The backpressure equation at each time is ⟦Aq+Bq^2=\\Delta m_0(1-G_p/G_{max})⟧.`,`This relates rate to cumulative production directly.`],
 [`Differentiate with time, using ⟦dG_p/dt=q⟧: ⟦(A+2Bq)\\dfrac{dq}{dt}=-\\dfrac{\\Delta m_0}{G_{max}}\\,q⟧.`,`This is the form ⟦(A+2Bq)\\,dq/dt=-q/C_\\mu⟧ with ⟦C_\\mu=G_{max}/\\Delta m_0⟧.`],
 [`Separating variables, ⟦\\left(\\dfrac Aq+2B\\right)dq=-\\dfrac{dt}{C_\\mu}⟧, and integrating from ⟦q_i⟧: ⟦t=C_\\mu\\left[A\\ln\\dfrac{q_i}{q}+2B(q_i-q)\\right]⟧.`,`With ⟦B=0⟧ the rate is ⟦q_ie^{-t/(AC_\\mu)}⟧.`],
 [`The nominal decline is ⟦D=-\\dfrac1q\\dfrac{dq}{dt}=\\dfrac1{C_\\mu(A+2Bq)}⟧. It increases as ⟦q⟧ falls, from ⟦1/[C_\\mu(A+2Bq_i)]⟧ at the start toward ⟦1/(C_\\mu A)⟧.`,`The opposite of a hyperbola, whose decline falls with time.`]]};
const GLOSS=[
 ['Nominal decline D','Fractional rate of change of production rate, per unit time. Uses the natural logarithm.'],
 ['Effective decline a','Fraction by which the rate falls over one year, a = 1 − e<sup>−D</sup> for a constant decline.'],
 ['Decline exponent b','Sets how fast the nominal decline fades: 0 exponential, 1 harmonic, between them hyperbolic.'],
 ['Economic limit q<sub>ab</sub>','Rate below which the well no longer pays its operating cost.'],
 ['Terminal decline','Constant effective decline imposed after the hyperbolic decline falls to a minimum value.'],
 ['Reserves','Oil still to be produced after a stated date, up to the economic limit.'],
 ['Backpressure equation','Relation between a gas well\'s rate and its flowing pressure, in pressure-squared or pseudopressure form.'],
 ['Absolute open flow','Rate extrapolated to atmospheric pressure at the sandface. A comparison number, not an operating rate.'],
 ['Non-Darcy flow','Extra pressure loss near the well from high velocity, growing with the square of the rate.']
];
const OUTCOMES=['Write the exponential, harmonic and hyperbolic decline equations and convert between nominal and effective decline','Forecast rate, cumulative production and time to an economic limit from qi, Di and b','Impose a minimum effective decline and find the transition time, the life and the reserves','Explain why a well with several layers looks hyperbolic and why early-time fits underestimate its recovery','Convert monthly volumes to daily rates, fit a decline model, and report reserves as of a stated date','Recognise when a fit is built on transient flow, changing operations or noise, and say how much to trust it','Analyse a flow-after-flow gas test with the Houpeurt and Rawlins–Schellhardt equations and find the absolute open flow','Explain how the non-Darcy term and material balance shape the rate decline of a gas well'];
