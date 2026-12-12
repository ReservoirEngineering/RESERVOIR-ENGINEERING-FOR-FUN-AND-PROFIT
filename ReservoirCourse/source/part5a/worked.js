/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
{const q=750,a=0.30,D=nomFromEff(a),t=3,qt=arpsQ(q,D,0,t),Np=arpsNp(q,D,0,t);
WK.wExp={mod:'m1',title:`Example 1: Exponential decline from an effective rate`,
 given:`<p>A well starts at ⟦q_i=${q}⟧ STB/D and declines exponentially at an effective ${pc0(a)} per year. Find the nominal decline, the rate after 3 years, and the cumulative production over those 3 years.</p>`,
 inputs:[IN(`Nominal decline D (1/year)`,D,0.01),IN(`Rate after 3 years (STB/D)`,qt,0.01),IN(`Cumulative production after 3 years (STB)`,Np,0.01)],
 steps:[`⟦D=-\\ln(1-${a})=${f4(D)}⟧ per year.`,`⟦q=${q}\\,e^{-${f4(D)}\\times3}=${f1(qt)}⟧ STB/D.`,`⟦N_p=\\dfrac{365.25\\times${q}}{${f4(D)}}\\left(1-e^{-${f4(D)}\\times3}\\right)=${f0(Np)}⟧ STB.`],
 tip:`Effective decline is a fraction per year. The equations need the nominal decline, so convert first.`};}
{const q=600,Di=0.9,b=0.5,qab=10,t=tToQ(q,Di,b,qab),Np=npToQ(q,Di,b,qab),q5=arpsQ(q,Di,b,5);
WK.wHyp={mod:'m1',title:`Example 2: Hyperbolic forecast to an economic limit`,
 given:`<p>A well has ⟦q_i=${q}⟧ STB/D, ⟦D_i=${Di}⟧ per year and ⟦b=${b}⟧. The economic limit is ${qab} STB/D. Find the rate after 5 years, the time to reach the limit, and the cumulative production at the limit.</p>`,
 inputs:[IN(`Rate after 5 years (STB/D)`,q5,0.01),IN(`Time to the economic limit (years)`,t,0.01),IN(`Cumulative production at the limit (STB)`,Np,0.01)],
 steps:[`⟦q=${q}/(1+${b}\\times${Di}\\times5)^{1/${b}}=${f1(q5)}⟧ STB/D.`,`⟦t_{ab}=[(${q}/${qab})^{${b}}-1]/(${b}\\times${Di})=${f2(t)}⟧ years.`,`⟦N_p=\\dfrac{365.25\\times${q}^{${b}}}{${Di}(1-${b})}\\left(${q}^{${1-b}}-${qab}^{${1-b}}\\right)=${f0(Np)}⟧ STB.`],
 tip:`The cumulative at a limit can be found without the time, from the rate at the start and at the end.`};}
{const q=400,Ds=0.5,b=0.8,Di=DiFromSec(Ds,b),q2=arpsQ(q,Di,b,2),q1=arpsQ(q,Di,b,1);
WK.wSec={mod:'m1',title:`Example 3: Secant decline to nominal decline`,
 given:`<p>A well with ⟦q_i=${q}⟧ STB/D loses ${pc0(Ds)} of its rate over the first year (a secant decline), and the fit uses ⟦b=${b}⟧. Find the nominal ⟦D_i⟧, then check that the rate after 1 year is ${q*(1-Ds)} STB/D, and find the rate after 2 years.</p>`,
 inputs:[IN(`Nominal decline D<sub>i</sub> (1/year)`,Di,0.01),IN(`Rate after 1 year (STB/D)`,q1,0.01),IN(`Rate after 2 years (STB/D)`,q2,0.01)],
 steps:[`⟦D_i=[(1-${Ds})^{-${b}}-1]/${b}=${f4(Di)}⟧ per year.`,`⟦q(1)=${q}/(1+${b}\\times${f4(Di)})^{1/${b}}=${f1(q1)}⟧ STB/D, which is ${q*(1-Ds)}.`,`⟦q(2)=${q}/(1+${b}\\times${f4(Di)}\\times2)^{1/${b}}=${f1(q2)}⟧ STB/D.`],
 tip:`The secant decline is measured over a year. The nominal decline is the instantaneous value at the start, and is larger.`};}
{const q=600,Di=0.9,b=0.8,a=0.08,qab=5,H=hybrid(q,Di,b,a,qab);
WK.wTerm={mod:'m2',title:`Example 4: Terminal decline`,
 given:`<p>A well has ⟦q_i=${q}⟧ STB/D, ⟦D_i=${Di}⟧ per year and ⟦b=${b}⟧. The forecast switches to an exponential tail when the effective decline falls to ${pc0(a)} per year. The economic limit is ${qab} STB/D. Find the nominal minimum decline, the transition time, the rate at transition and the total cumulative production to the limit.</p>`,
 inputs:[IN(`Minimum nominal decline D<sub>t</sub> (1/year)`,H.Dt,0.01),IN(`Transition time (years)`,H.tt,0.01),IN(`Rate at transition (STB/D)`,H.qt,0.01),IN(`Cumulative production to the limit (STB)`,H.Np,0.01)],
 steps:[`⟦D_t=-\\ln(1-${a})=${f4(H.Dt)}⟧ per year.`,`⟦t_t=\\dfrac1{${b}}\\left(\\dfrac1{${f4(H.Dt)}}-\\dfrac1{${Di}}\\right)=${f2(H.tt)}⟧ years.`,`⟦q_t=${q}(${f4(H.Dt)}/${Di})^{1/${b}}=${f2(H.qt)}⟧ STB/D.`,`The hyperbolic part gives ⟦${f0(H.Np1)}⟧ STB and the exponential tail ⟦365.25(${f2(H.qt)}-${qab})/${f4(H.Dt)}=${f0(H.Np2)}⟧ STB, a total of ⟦${f0(H.Np)}⟧ STB.`],
 tip:`Check that the rate at transition is above the economic limit. If it is not, the terminal decline never applies.`};}
{const L=[{q:300,eff:0.40},{q:100,eff:0.10}],q3=layerQ(L,3),Np10=layerNp(L,10),q0=400;
WK.wLayer={mod:'m3',title:`Example 5: Two independent layers`,
 given:`<p>A well produces from two layers that do not communicate. Layer A starts at 300 STB/D and declines at an effective 40 percent per year. Layer B starts at 100 STB/D and declines at an effective 10 percent per year. Find the total rate after 3 years, the total cumulative production after 10 years, and the share of the rate that comes from layer B after 3 years.</p>`,
 inputs:[IN(`Total rate after 3 years (STB/D)`,q3,0.01),IN(`Cumulative production after 10 years (STB)`,Np10,0.01),IN(`Share of the rate from layer B after 3 years (fraction)`,100*Math.exp(-nomFromEff(0.1)*3)/q3,0.01)],
 steps:[`Nominal declines: ⟦D_A=-\\ln0.60=${f4(nomFromEff(0.4))}⟧ and ⟦D_B=-\\ln0.90=${f4(nomFromEff(0.1))}⟧ per year.`,`⟦q(3)=300e^{-${f4(nomFromEff(0.4))}\\times3}+100e^{-${f4(nomFromEff(0.1))}\\times3}=${f1(300*Math.exp(-nomFromEff(0.4)*3))}+${f1(100*Math.exp(-nomFromEff(0.1)*3))}=${f1(q3)}⟧ STB/D.`,`⟦N_p(10)=\\sum365.25\\,q_j(1-e^{-D_jt})/D_j=${f0(Np10)}⟧ STB.`,`Layer B share ⟦=${f1(100*Math.exp(-nomFromEff(0.1)*3))}/${f1(q3)}=${f3(100*Math.exp(-nomFromEff(0.1)*3)/q3)}⟧.`],
 tip:`Add the layers' rates and their cumulative volumes separately. Never average the declines.`};}
{const r=PARS.rows,m=r[0],s=r[18],drop=1-s.q/m.q;
WK.wPars={mod:'m4',title:`Example 6: Monthly volumes to daily rates`,
 given:`<p>A well made ${f0(m.bbl)} barrels of oil in March 2016 (31 days) and ${f0(s.bbl)} barrels in September 2017 (30 days). Find the average daily rate in each month and the fraction of the rate lost between them.</p>`,
 inputs:[IN(`Rate in March 2016 (STB/D)`,m.q,0.01),IN(`Rate in September 2017 (STB/D)`,s.q,0.01),IN(`Fraction of the rate lost (fraction)`,drop,0.01)],
 steps:[`⟦q=${f0(m.bbl)}/31=${f1(m.q)}⟧ STB/D.`,`⟦q=${f0(s.bbl)}/30=${f1(s.q)}⟧ STB/D.`,`⟦1-${f1(s.q)}/${f1(m.q)}=${f3(drop)}⟧, a loss of ${pc0(drop)} in 18 months.`],
 tip:`Divide by the days in the month, not by 30. A short month would otherwise look like a drop in the rate.`};}
{const pr=3000,a=150,b=0.004,Dl=pr*pr-AOFpsi*AOFpsi,aof=aofHoup(pr,a,b),qt=8000,pw=pwfHoup(pr,a,b,qt);
WK.wAOF={mod:'m5',title:`Example 7: Absolute open flow from a Houpeurt fit`,
 given:`<p>A four-point test on a gas well gives ⟦a=${a}⟧ psi²/(Mscf/D) and ⟦b=${b}⟧ psi²/(Mscf/D)² at an average reservoir pressure of ${f0(pr)} psia. Find the pressure-squared difference to atmospheric pressure (14.7 psia), the absolute open flow, and the flowing pressure at ${f0(qt)} Mscf/D.</p>`,
 inputs:[IN(`p<sub>r</sub>² − 14.7² (psi²)`,Dl,0.01),IN(`Absolute open flow (Mscf/D)`,aof,0.01),IN(`Flowing pressure at 8,000 Mscf/D (psia)`,pw,0.01)],
 steps:[`⟦\\Delta=${f0(pr)}^2-14.7^2=${f0(Dl)}⟧ psi².`,`⟦q_{AOF}=\\dfrac{-${a}+\\sqrt{${a}^2+4\\times${b}\\times${f0(Dl)}}}{2\\times${b}}=${f0(aof)}⟧ Mscf/D.`,`⟦p_{wf}^2=${f0(pr*pr)}-(${a}\\times${qt}+${b}\\times${qt}^2)=${f0(pw*pw)}⟧, so ⟦p_{wf}=${f1(pw)}⟧ psia.`],
 tip:`Taking the root of the quadratic needs the plus sign. The result is a rate far above any rate at which the well would be produced.`};}
{const qi=8,fB=0.30,Gb=4,G=gasDecl({qi,fB,Gmax:Gb}),t1=G.tOf(1)*YR,De=YR/(G.Gm*(G.A+2*G.B*qi)),Dl=YR/(G.Gm*G.A);
WK.wGas={mod:'m6',title:`Example 8: Gas well decline with a non-Darcy term`,
 given:`<p>A gas well starts at ⟦q_i=${qi}⟧ MMscf/D at constant flowing pressure and can produce ⟦G_{max}=${f0(Gb*1000)}⟧ MMscf. ${pc0(fB)} of the initial drawdown is non-Darcy, so ⟦A=${1-fB}/q_i=${f4((1-fB)/qi)}⟧ and ⟦B=${fB}/q_i^2=${f5(fB/(qi*qi))}⟧ in units of the initial drawdown. Find the time to reach 1 MMscf/D, the initial nominal decline, and the late (Darcy) decline.</p>`,
 inputs:[IN(`Time to 1 MMscf/D (days)`,t1,0.01),IN(`Initial nominal decline (1/year)`,De,0.01),IN(`Late nominal decline (1/year)`,Dl,0.01)],
 steps:[`⟦t=${f0(Gb*1000)}\\left[${f4(G.A)}\\ln8+2\\times${f5(G.B)}\\times7\\right]=${f0(t1)}⟧ days.`,`⟦D_i=\\dfrac{365.25}{${f0(Gb*1000)}(${f4(G.A)}+2\\times${f5(G.B)}\\times8)}=${f3(De)}⟧ per year.`,`⟦D_{late}=\\dfrac{365.25}{${f0(Gb*1000)}\\times${f4(G.A)}}=${f3(Dl)}⟧ per year.`],
 tip:`The nominal decline rises as the rate falls, because the quadratic term loses its share of the drawdown.`};}
