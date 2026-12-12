/* worked examples for modules 9-12 */
{const c=300,th=0.15,Gm=30,KL=0.02,Gam=langmuir(c,Gm,KL),dG=Gam/c,R=polyR(c,th,2.0,0.22,0.8,Gm,KL),tD=0.8*R;
WK.wPoly={mod:'m9',title:`Example 12: Polymer retardation`,
 given:`<p>A polymer solution at ⟦c=300⟧ mg/L has ⟦\\Gamma_{max}=30⟧ μg/g and ⟦K_L=0.02⟧ L/mg. The inaccessible pore volume is ⟦\\theta=0.15⟧, with ⟦\\rho_b=2.0⟧ g/cm³, ⟦\\phi=0.22⟧ and ⟦S_w=0.80⟧. Find the retardation factor and the pore volumes injected when the polymer front reaches the producer.</p>`,
 inputs:[IN(`Retardation factor R`,R,0.02),IN(`Pore volumes at polymer arrival`,tD,0.02)],
 steps:[`⟦\\Gamma(c)=30\\times0.02\\times300/(1+0.02\\times300)=${f2(Gam)}⟧ μg/g, so ⟦\\Gamma/c=${f4(dG)}⟧ (μg/g)/(mg/L).`,`⟦R=(1-0.15)+\\dfrac{2.0}{0.22\\times0.80}\\times${f4(dG)}=${f3(R)}⟧.`,`⟦t_{D,c}=S_wR=0.80\\times${f3(R)}=${f3(tD)}⟧ pore volumes.`],
 tip:`A factor below 1 means the polymer runs ahead of a water tracer. A factor above 1 means adsorption holds it back.`};}
{const a=0.35,b=0.00028,pl=0.93,p=(pl-a)/b;
WK.wMMP={mod:'m9',title:`Example 13: Minimum miscibility pressure`,
 given:`<p>A slimtube gives a rising line ⟦RF=0.35+0.00028\\,p⟧ below the miscible pressure (p in psia) and a plateau of ⟦RF=0.93⟧ at 1.2 pore volumes. Find the pressure at which the two lines cross, and the recovery on the rising line at 2,000 psia.</p>`,
 inputs:[IN(`Pressure where the lines cross (psia)`,p,0.01),IN(`Recovery at 2,000 psia`,a+b*2000,0.01)],
 steps:[`Set the line equal to the plateau: ⟦0.35+0.00028\\,p=0.93⟧.`,`⟦p=(0.93-0.35)/0.00028=${f0(p)}⟧ psia.`,`At 2,000 psia: ⟦RF=0.35+0.00028\\times2000=${f3(a+b*2000)}⟧.`],
 tip:`Below this pressure the flood is immiscible and recovery depends strongly on pressure.`};}
{const T=350,mu=andrade(T,100,800,6000),d=marx(0.6,2*365.25);
WK.wTherm={mod:'m10',title:`Example 14: Viscosity and conduction length`,
 given:`<p>An oil has ⟦\\mu=800⟧ cp at ⟦100⟧ °F and an Andrade constant ⟦B=6{,}000⟧ °R. Find the viscosity at ⟦350⟧ °F, and the conduction length after 2 years (730.5 days) for ⟦\\alpha=0.6⟧ ft²/D.</p>`,
 inputs:[IN(`Viscosity at 350 °F (cp)`,mu,0.02),IN(`Conduction length (ft)`,d,0.01)],
 steps:[`Convert to °R: ⟦350+459.67=809.67⟧ and ⟦100+459.67=559.67⟧.`,`⟦\\mu=800\\exp[6000(1/809.67-1/559.67)]=800\\exp(${f3(6000*(1/809.67-1/559.67))})=${f1(mu)}⟧ cp.`,`⟦\\delta_T=\\sqrt{4\\times0.6\\times730.5}=${f1(d)}⟧ ft.`],
 tip:`Temperature must be absolute inside the exponent. Using °F gives a very different answer.`};}
{const n0=-10,cf=[-10,6,6,6],NPV=npv(cf,0.1),EMV=0.6*NPV+0.4*(-8);
WK.wNPV={mod:'m11',title:`Example 15: NPV and expected value`,
 given:`<p>A project spends ⟦10⟧ million dollars now and then earns net cash of ⟦6⟧ million dollars in each of the next 3 years. The discount rate is ⟦10\\%⟧. If it fails, the NPV is ⟦-8⟧ million dollars, and the probability of success is ⟦0.60⟧. Find the success-case NPV and the EMV.</p>`,
 inputs:[IN(`Success-case NPV ($ million)`,NPV,0.02),IN(`EMV ($ million)`,EMV,0.05)],
 steps:[`⟦NPV=-10+6/1.1+6/1.1^2+6/1.1^3=-10+${f3(6/1.1)}+${f3(6/1.21)}+${f3(6/1.331)}=${f3(NPV)}⟧.`,`⟦EMV=0.60\\times${f3(NPV)}+0.40\\times(-8)=${f3(EMV)}⟧.`],
 tip:`A project can have a clearly positive success NPV and a negative EMV.`};}
{const N=40,mx=2.4,dt=(1/N)/mx,steps=1/dt;
WK.wSim={mod:'m12',title:`Example 16: Explicit time step`,
 given:`<p>A one-dimensional water-flood model has ⟦N=40⟧ cells over the length and a largest fractional flow slope of ⟦f_w'^{max}=2.4⟧. Find the largest stable explicit time step in pore volumes, and the number of steps needed to inject 1 pore volume.</p>`,
 inputs:[IN(`Largest time step (PV)`,dt,0.01),IN(`Steps to inject 1 PV`,steps,0.01)],
 steps:[`⟦\\Delta x_D=1/40=0.025⟧.`,`⟦\\Delta t_D\\le\\Delta x_D/f_w'^{max}=0.025/2.4=${f4(dt)}⟧ PV.`,`⟦1/${f4(dt)}=${f0(steps)}⟧ steps.`],
 tip:`Doubling the number of cells doubles the steps and halves the cell size, so the cost of a 3-D model grows quickly.`};}
const FC={
wPoly:`⟦R=(1-\\theta)+\\dfrac{\\rho_b}{\\phi S_w}\\dfrac{\\Gamma(c)}{c}⟧ with ⟦\\Gamma(c)=\\dfrac{\\Gamma_{max}K_Lc}{1+K_Lc}⟧;  ⟦t_{D,c}=S_wR⟧.`,
wMMP:`⟦p_{MMP}=\\dfrac{RF_{pl}-a}{b}⟧ for a rising line ⟦RF=a+b\\,p⟧ and a plateau ⟦RF_{pl}⟧.`,
wTherm:`⟦\\mu(T)=\\mu_{ref}\\exp\\!\\left[B\\left(\\dfrac1{T+459.67}-\\dfrac1{T_{ref}+459.67}\\right)\\right]⟧;  ⟦\\delta_T=\\sqrt{4\\alpha t}⟧.`,
wNPV:`⟦NPV=\\sum_{t=0}^{n}\\dfrac{R_t-C_t}{(1+r)^t}⟧;  ⟦EMV=\\sum p_i\\,NPV_i⟧.`,
wSim:`⟦\\Delta x_D=1/N⟧;  ⟦\\Delta t_D\\le\\dfrac{\\Delta x_D}{f_w'^{\\,max}}⟧.`};
const HC={
wPoly:[`Concept: adsorption removes polymer from the moving water and slows the front, while the excluded pore volume speeds it up.`,`Formula check: find the adsorbed amount at the injected concentration and divide by the concentration before using the retardation factor. Units are μg/g per mg/L.`,`Similar problem: ⟦c=200⟧ mg/L, ⟦\\Gamma_{max}=20⟧, ⟦K_L=0.01⟧, ⟦\\theta=0.10⟧, ⟦\\rho_b=2.0⟧, ⟦\\phi=0.20⟧, ⟦S_w=0.75⟧. Find ⟦R⟧ and ⟦t_{D,c}⟧.`],
wMMP:[`Concept: the estimate is the pressure where the rising trend and the plateau have the same recovery.`,`Formula check: set ⟦a+b\\,p⟧ equal to the plateau and solve for ⟦p⟧.`,`Similar problem: ⟦RF=0.40+0.00030\\,p⟧ with a plateau of 0.94. Find the crossing pressure.`],
wTherm:[`Concept: viscosity falls exponentially with the reciprocal of absolute temperature, and conduction reaches a distance that grows with the square root of time.`,`Formula check: add 459.67 to each temperature before taking reciprocals, and use the time in days with ⟦\\alpha⟧ in ft²/D.`,`Similar problem: ⟦\\mu_{ref}=500⟧ cp at 100 °F, ⟦B=5{,}000⟧ °R, ⟦T=300⟧ °F, ⟦\\alpha=0.5⟧ ft²/D, 1 year. Find ⟦\\mu⟧ and ⟦\\delta_T⟧.`],
wNPV:[`Concept: discount each year's cash back to today, then weight the success and failure NPVs by their probabilities.`,`Formula check: the cash in year ⟦t⟧ is divided by ⟦(1+r)^t⟧. The capital at ⟦t=0⟧ is not discounted.`,`Similar problem: −5 now, then +3 for 3 years at 12 percent, failure NPV −5, success probability 0.5. Find the NPV and the EMV.`],
wSim:[`Concept: in one step a saturation change must not travel more than one cell. The steepest part of the fractional flow curve sets the fastest speed.`,`Formula check: the cell length is ⟦1/N⟧ in pore volumes of length. Divide the total time by the time step to count steps.`,`Similar problem: ⟦N=80⟧ cells, ⟦f_w'^{max}=2.0⟧, 1.5 pore volumes. Find the step and the number of steps.`]};
