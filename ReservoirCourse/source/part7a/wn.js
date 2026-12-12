/* ---------- what to notice, calculation notes and key points (numbers computed from the engine when each lab opens) ---------- */
const WN={};
(function(){const def=(k,g)=>Object.defineProperty(WN,k,{get:g,enumerable:true});
const S1=(o={})=>speeEcon({...SPEE0,...o});
def('lab1',()=>({notice:[
 `At the defaults the investment of $1,000,000 is recovered after ${f2(S1().payout)} months, NTIR is ${f2(S1().ntir)} and the economic limit is ${f2(S1().qelD)} STB/D, reached after ${f1(S1().tel)} years. The cumulative curve crosses zero where the dashed line marks payout.`,
 `Cut the oil price to $12. Payout moves from ${f2(S1().payout)} to ${f1(S1({price:12}).payout)} months and the limit rises from ${f2(S1().qelD)} to ${f2(S1({price:12}).qelD)} STB/D, so life shortens from ${f1(S1().tel)} to ${f1(S1({price:12}).tel)} years. Price moves payout and the limit together.`,
 `Set the operating cost to $4,000 per month. The limit doubles to ${f2(S1({opex:4000}).qelD)} STB/D, and payout becomes ${f2(S1({opex:4000}).payout)} months. Higher fixed cost shortens the life far more than it delays payout.`],
 eq:`Payout = (k − 1) + (−C<sub>k−1</sub>)/(C<sub>k</sub> − C<sub>k−1</sub>);  NTIR = Σ positive cash flows / investment;  q<sub>el</sub> = C<sub>op</sub>/[P × NRI × (1 − s)].`}));
const D2=(i)=>{const c=speeEcon(SPEE0).cf;return{C:npvM(c,i,'C'),B:npvM(c,i,'B'),MP:npvM(c,i,'C',true)}};
def('lab2',()=>({notice:[
 `At 10 percent the effective monthly rate is ${pc2(effM(0.1))} per month and the nominal rate divided by 12 is 0.83 percent. The end-of-month NPV is ${usd(D2(0.1).C)}. Mid-month timing gives ${usd(D2(0.1).MP)}, which is ${pc1(D2(0.1).MP/D2(0.1).C-1)} higher because each cash flow arrives half a month earlier.`,
 `Raise the rate to 40 percent. Mid-month timing now adds ${pc1(D2(0.4).MP/D2(0.4).C-1)}, and the nominal i/12 method lowers the value by ${pc1(1-D2(0.4).B/D2(0.4).C)}. The conventions drift apart as the rate rises.`,
 `Look at the five-year series in the readout. At 10 percent the correct value is 137.24, the whole-column spreadsheet value is 124.76, and mid-year timing gives 192.74. The error from the shifted investment is 12.48, about ${pc0(12.48/137.24)} of the value.`],
 eq:`i<sub>m</sub> = (1 + i)<sup>1/12</sup> − 1;  A: (1 + i)<sup>−m/12</sup>;  B: (1 + i/12)<sup>−m</sup>;  mid-month: exponent (m − 0.5);  continuous: λ = ln(1 + i).`}));
const E3=(o={})=>{const P={...L3D,...o};return{f:wellEcon({...P,escO:0,escG:0,escC:0}),e:wellEcon(P),P}};
def('lab3',()=>({notice:[
 `With 2.5 percent escalation to a $100 cap, the constant-price NPV10 is ${usd(E3().f.npv(0.1))} and the escalated NPV10 is ${usd(E3().e.npv(0.1))}. Escalation adds ${usd(E3().e.npv(0.1)-E3().f.npv(0.1))}.`,
 `Set the operating-cost escalation to 2.5 percent too. The escalated NPV falls to ${usd(E3({escC:0.025}).e.npv(0.1))}, because costs rise with prices and the gain is partly lost.`,
 `With 2.5 percent inflation, a nominal 10 percent is a real ${pc2(realRate(0.1,0.025))}. The constant-dollar flat case at that real rate is worth ${usd(E3().f.npv(realRate(0.1,0.025)))}, more than at 10 percent, since the flows are not inflated. It matches the escalated case with costs rising at the same rate, because both describe the same dollars.`],
 eq:`P(t) = min[P<sub>0</sub>(1 + e)<sup>t</sup>, P<sub>max</sub>];  1 + i<sub>real</sub> = (1 + i<sub>nom</sub>)/(1 + Π);  NPV = Σ NCF<sub>m</sub>/(1 + i)<sup>m/12</sup>.`}));
def('lab4',()=>({notice:[
 `At 10 percent the NPVs are ${f2(npvY(PROJ.A,0.1))} for A, ${f2(npvY(PROJ.B,0.1))} for B, ${f2(npvY(PROJ.C,0.1))} for C and ${f2(npvY(PROJ.D,0.1))} for D. A and D have the same IRR, ${pc1(irrY(PROJ.A)[0])}, and cross zero at the same rate, because D is a scaled copy.`,
 `Raise the discount rate from 0 to about 0.2 percent. The curves of B and C cross there, since B returns 3,800 and C returns 3,700 (thousand dollars) in total, but C returns most of it in year 1. At higher rates C is the better of the two.`,
 `Choose the case with two sign changes. It crosses zero at ${irrY([-100,500,-600]).map(x=>pc0(x)).join(' and ')}. Between those rates the NPV is positive, and outside them it is negative, so a single IRR is not meaningful.`],
 eq:`NPV(r) = Σ F<sub>t</sub>/(1 + r)<sup>t</sup>;  IRR: NPV(r) = 0;  PVR = NPV/outlay;  NTIR = Σ positive F<sub>t</sub> / outlay.`}));
const W5=(o={})=>wellEcon({...WELL0,...o});
def('lab5',()=>({notice:[
 `At the defaults NPV10 is ${usd(W5().npv(0.1))}, IRR ${pc1(W5().irr[0])}, payout ${f1(W5().payout)} months and the last producing month is ${W5().last}. The profile crosses zero at the IRR.`,
 `Drop the oil price to $35. NPV10 falls to ${usd(W5({oilP:35}).npv(0.1))}, IRR to ${pc1(W5({oilP:35}).irr[0])} and the payout stretches to ${f1(W5({oilP:35}).payout)} months. Price moves the whole front of the cash flow.`,
 `Raise the drilling cost to $12 million. NPV10 is ${usd(W5({drill:12e6}).npv(0.1))} and the IRR is ${pc1(W5({drill:12e6}).irr[0])}. Next set the minimum decline to 4 percent: the switch moves later (month ${W5({aMin:0.04}).sw}) but NPV10 changes by only ${usd(W5({aMin:0.04}).npv(0.1)-W5().npv(0.1))}, since the tail is worth little in present value.`],
 eq:`NCF = [V<sub>o</sub>P<sub>o</sub>(1 − s<sub>o</sub>) + V<sub>g</sub>P<sub>g</sub>h(1 − s<sub>g</sub>)](1 − R) − [C<sub>f</sub> + c<sub>o</sub>V<sub>o</sub> + c<sub>g</sub>V<sub>g</sub>];  NPV = Σ NCF<sub>m</sub>/(1 + i)<sup>m/12</sup>.`}));
const N6=(o={})=>[0,1,2,3,4].map(j=>spacingEcon({...SP0,...o},j,RATESV));
const B6=(o)=>{const r=N6(o);return r.reduce((b,x,j)=>x.npv>r[b].npv?j:b,0)};
def('lab6',()=>({notice:[
 `At 10 percent the best spacing is ${SPAC[B6()]} acres with NPV ${usd(N6()[B6()].npv)}. The 40-acre case recovers the most gas (${f1(N6()[0].gas/1e6)} Bcf) and has NPV ${usd(N6()[0].npv)}.`,
 `Move the discount rate to 20 percent. The best spacing is now ${SPAC[B6({disc:0.2})]} acres, and at 0 percent it is ${SPAC[B6({disc:0})]} acres. Higher rates favour fewer wells.`,
 `Cut the well cost to $750,000: the best spacing moves to ${SPAC[B6({cost:75e4})]} acres. At $2,000,000 it is ${SPAC[B6({cost:2e6})]} acres. Look at the right plot: the PVR is highest at ${SPAC[N6().reduce((b,x,j,a)=>x.pvr>a[b].pvr?j:b,0)]} acres whatever the other settings, so PVR alone would never lead to more than one well.`],
 eq:`NCF = V·P(1 − s)(1 − R) − c<sub>v</sub>V − C<sub>f</sub>·(wells);  NPV per section = Σ NCF<sub>m</sub>/(1 + i)<sup>m/12</sup> − wells × cost;  PVR = NPV/investment.`}));
const F7=(o={})=>{const P={...FAC0,...o},S=facSetup(P);return{P,S,r:(q)=>facRun(P,q,S)}};
def('lab7',()=>({notice:[
 `At the base case, the 25,000 Mscf/D design costs ${usdM(F7().r(25000).cap)}, has a construction delay of ${f1(F7().r(25000).delay/12)} years and NPV10 of ${usdM(F7().r(25000).npv)}. The 15,000 Mscf/D design has NPV10 ${usdM(F7().r(15000).npv)} and a higher PVR (${f2(F7().r(15000).pvr)} against ${f2(F7().r(25000).pvr)}).`,
 `Look at the right plot. The three measures have different peaks: NPV is highest near 20,000 to 25,000, IRR near 15,000 and PVR near 12,500 Mscf/D. With unlimited capital the NPV peak is the answer.`,
 `Set the gas price to $2. NPV10 at 25,000 Mscf/D falls to ${usdM(F7({price:2}).r(25000).npv)} and the best NPV moves to a smaller plant. Then set the gas in place to 25 percent less: the plant of 25,000 Mscf/D gives ${usdM(F7({dG:-0.25}).r(25000).npv)}.`],
 eq:`q = C(p̄² − p<sub>wf</sub>²)<sup>n</sup> capped at Q;  p̄/z = (p<sub>i</sub>/z<sub>i</sub>)(1 − G<sub>p</sub>/G);  C<sub>Q</sub> = C<sub>d</sub>(Q/25,000)<sup>0.6</sup>;  delay = 0.5 + Q/15,000 years.`}));
const Wc=(o={})=>waccCalc({...WACC0,...o});
def('lab8',()=>({notice:[
 `The onshore producer preset gives a levered beta of ${f3(Wc({dv:0.4,bu:1.5/1.375}).bl)}, a cost of equity of ${pc2(Wc({dv:0.4,bu:1.5/1.375}).re)} and a WACC of ${pc2(Wc({dv:0.4,bu:1.5/1.375}).w)}. The pipeline preset gives ${pc2(Wc({dv:0.6,bu:0.5,Tc:0.25,rd:0.06}).w)}.`,
 `Set the tax shield factor to 0.5 on the onshore preset: the WACC rises from ${pc2(Wc({dv:0.4,bu:1.5/1.375}).w)} to ${pc2(Wc({dv:0.4,bu:1.5/1.375,phi:0.5}).w)}. Debt is cheaper only when the shield is used.`,
 `In the production-sharing year, raise the recoverable costs from 80 to 120. The cost oil stays at 54 (the limit), the contractor's entitlement stays at 68.4, and the government take stays at 31.6, while the unrecovered carry-forward rises to 66. The limit delays recovery and does not change the split.`],
 eq:`WACC = (D/V) r<sub>d</sub>(1 − φT<sub>c</sub>) + (E/V) r<sub>e</sub>;  r<sub>e</sub> = r<sub>f</sub> + β<sub>L</sub>MRP + λCRP;  β<sub>L</sub> = β<sub>U</sub>[1 + (1 − T<sub>c</sub>)D/E];  cost oil = min(limit, costs).`}));
})();
const MODSUM={
 m1:[`Payout is the time the cumulative net cash flow reaches zero. It is easy to understand and says nothing about what follows.`,`NTIR is positive cash flow divided by investment, with no discounting. It does not rank projects of different timing or size well.`,`The economic limit is q<sub>el</sub> = C<sub>op</sub>/[P × NRI × (1 − s)]. Only costs that stop with the well belong in it.`],
 m2:[`NPV = Σ F<sub>t</sub>/(1 + i)<sup>t</sup>, with the time-zero flow undiscounted. State the rate and the as-of date.`,`Monthly discounting should use the effective rate (1 + i)<sup>1/12</sup> − 1. Dividing the annual rate by 12 discounts slightly too hard.`,`Mid-period timing is closer to how oil is sold. The spreadsheet NPV function discounts its first value by one period, so the time-zero outlay must be added separately.`],
 m3:[`A constant price is a forecast, with the advantage of being transparent. Escalated and constant cases together show how much value comes from prices.`,`Prices and costs rise together, and a constant-dollar cash flow needs a real discount rate: 1 + i<sub>real</sub> = (1 + i<sub>nom</sub>)/(1 + Π).`,`Regulatory cases, such as the average first-of-month price and a 10 percent rate, are standards, not forecasts.`],
 m4:[`NPV measures wealth and favours large projects. IRR measures efficiency and can have several values or none. PVR and DPI rank by value per dollar of capital.`,`The NPV profile shows every IRR and every ranking crossover. When cash flows change sign more than once, report the profile.`,`GRR and CAGR are rate-style measures. A terminal value P(1 + g)/(r − g) is sensitive to g and should be checked against other methods.`],
 m5:[`A single-well cash flow comes from monthly volumes, prices, severance tax, royalty, operating cost and the economic limit. Capital is at time zero unless a delay is modelled.`,`Most of the present value is in the first years. The late tail of a hyperbolic decline adds little to NPV10.`,`NPV, IRR, payout and NTIR answer different questions, so report them together with the rate and conventions.`],
 m6:[`Rate acceleration recovers much the same hydrocarbons sooner. Evaluate it as the difference between the case with the investment and the base case.`,`Choose spacing by incremental NPV against incremental investment. IRR and PVR favour the widest spacing, and the largest NPV is not always the best use of limited capital.`,`The optimum moves to wider spacing with a higher discount rate or higher well cost, and to closer spacing with cheaper wells or higher prices.`],
 m7:[`A facility sets a maximum rate. Cost grows as a power of size and construction time grows too, so a bigger plant starts later.`,`NPV, IRR and PVR have different best sizes. With unlimited capital use NPV, with limited capital the smaller, more efficient size frees funds.`,`The optimum shifts with gas price, discount rate and gas in place, so test a range and check how flat the NPV is near the best.`],
 m8:[`WACC = (D/V) r<sub>d</sub>(1 − φT<sub>c</sub>) + (E/V) r<sub>e</sub>. Use market weights, marginal costs and a cash flow currency that matches the rate.`,`Unlever peer betas, average, and relever to the target leverage. Count country risk once, in the cash flows or in the rate.`,`In a PSC the cost-recovery limit delays recovery without changing the total. Government take compares contracts.`],
 rev:[`Decide first what the question gives and what it asks. Then choose the measure, and say which rate and which timing convention it uses.`,`Compute with the formulas in each module's sheet, in field and dollar units, and check results by an independent route.`,`Label made-up inputs, and do not treat an example price or rate as a forecast.`]
};
