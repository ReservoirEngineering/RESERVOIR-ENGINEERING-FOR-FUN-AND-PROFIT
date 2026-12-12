/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
{const inv=600000,cfm=[150000,130000,115000,100000,90000,80000,70000,60000],cf=[-inv,...cfm],po=payoutIdx(cf),nt=ntir(cf,inv),P=40,nri=0.8,s=0.05,op=3000,qel=op/(P*nri*(1-s)),qd=qel/(YR/12);
WK.wPay={mod:'m1',title:`Example 1: Payout, NTIR and the economic limit`,
 given:`<p>A workover costs $600,000. Its net cash flow in the first eight months is $150,000, $130,000, $115,000, $100,000, $90,000, $80,000, $70,000 and $60,000, and the well is then abandoned. Find the payout by interpolation and the NTIR. A different well has a price of $${P}/bbl, ⟦NRI=${nri}⟧, severance tax ${pc0(s)} and operating cost of $${f0(op)} per month. Find its economic limit in STB/D (30.44 days per month).</p>`,
 inputs:[IN(`Payout (months)`,po,0.01),IN(`NTIR`,nt,0.01),IN(`Economic limit (STB/D)`,qd,0.01)],
 steps:[`The cumulative net cash flow, in thousand dollars, is −450, −320, −205, −105 and −15 after months 1 to 5, and +65 after month 6. Payout ⟦=5+\\dfrac{15}{80}=${f3(po)}⟧ months.`,`The positive cash flows total $${f0(cfm.reduce((a,b)=>a+b,0))}, so ⟦\\text{NTIR}=${f0(cfm.reduce((a,b)=>a+b,0))}/${f0(inv)}=${f3(nt)}⟧.`,`⟦q_{el}=\\dfrac{${op}}{${P}\\times${nri}\\times${1-s}}=${f2(qel)}⟧ bbl/month, and ⟦${f2(qel)}/30.44=${f2(qd)}⟧ STB/D.`],
 tip:`Payout is the first month in which the cumulative cash flow is not negative, interpolated between that month and the one before.`};}
{const i=0.12,em=effM(i),pvC=5000/Math.pow(1+i,0.5),pvB=5000/Math.pow(1+i/12,6);
WK.wDisc={mod:'m2',title:`Example 2: Monthly discount rates`,
 given:`<p>A company discounts at 12 percent per year. Find the effective monthly rate, in percent. Then find the present value of a $5,000 cash flow at the end of month 6 using the effective monthly rate, and using the nominal rate divided by 12.</p>`,
 inputs:[IN(`Effective monthly rate (%)`,100*em,0.01),IN(`PV with the effective rate ($)`,pvC,0.01),IN(`PV with i/12 ($)`,pvB,0.01)],
 steps:[`⟦i_m=1.12^{1/12}-1=${f4(em)}⟧, which is ${f3(100*em)} percent per month.`,`⟦PV=\\dfrac{5000}{(1+${f4(em)})^{6}}=\\dfrac{5000}{1.12^{0.5}}=${f2(pvC)}⟧ dollars.`,`⟦PV=\\dfrac{5000}{(1+0.12/12)^{6}}=\\dfrac{5000}{1.01^6}=${f2(pvB)}⟧ dollars, lower because 1 percent a month compounds to 12.68 percent a year.`],
 tip:`The effective monthly rate is the twelfth root of the annual growth factor, less one.`};}
{const pr=[62.5,64.0,66.2,63.8,61.0,59.5,62.0,65.5,67.0,66.1,64.9,64.4],avg=pr.reduce((a,b)=>a+b,0)/12,rev=avg*240000,rr=realRate(0.09,0.03);
WK.wPrice={mod:'m3',title:`Example 3: A regulatory price and a real rate`,
 given:`<p>The first-of-month oil prices over the twelve months before the end of a year were (illustrative values, $/bbl): ${pr.map(x=>f1(x)).join(', ')}. A reserves case uses the unweighted average of these, held constant. Find the price, and the gross revenue for 240,000 barrels at that price. Separately, a company with a nominal discount rate of 9 percent and 3 percent expected inflation evaluates a constant-dollar cash flow. Find the real rate, in percent.</p>`,
 inputs:[IN(`Reserves-case price ($/bbl)`,avg,0.01),IN(`Gross revenue ($)`,rev,0.01),IN(`Real rate (%)`,100*rr,0.01)],
 steps:[`⟦\\bar P=\\dfrac{${pr.map(x=>f1(x)).join('+')}}{12}=${f2(avg)}⟧ dollars per barrel.`,`⟦${f2(avg)}\\times240{,}000=${f0(rev)}⟧ dollars.`,`⟦i_{real}=\\dfrac{1.09}{1.03}-1=${f4(rr)}⟧, or ${f2(100*rr)} percent. The subtraction 9 − 3 = 6 percent is only an approximation.`],
 tip:`The reserves price is an average of the twelve prices, not the last one. The real rate comes from dividing growth factors.`};}
{const c=PROJ.C,npv=npvY(c,0.1),inv=3500,pvr=npv/inv,nt=ntir(c,inv);
WK.wNPV={mod:'m4',title:`Example 4: NPV, PVR and NTIR for Project C`,
 given:`<p>Project C has cash flows (thousand dollars) of −3,500 at time zero, +6,500 at the end of year 1, and +100 at the end of each of years 2 to 8. Using annual end-of-period discounting at 10 percent, find the NPV, the present value ratio and the NTIR.</p>`,
 inputs:[IN(`NPV10 (thousand $)`,npv,0.01),IN(`PVR`,pvr,0.01),IN(`NTIR`,nt,0.01)],
 steps:[`⟦NPV=-3500+\\dfrac{6500}{1.1}+100\\sum_{t=2}^{8}\\dfrac1{1.1^{t}}=-3500+5909.09+${f2(npv+3500-5909.0909)}=${f2(npv)}⟧.`,`⟦PVR=\\dfrac{${f2(npv)}}{3500}=${f3(pvr)}⟧.`,`⟦\\text{NTIR}=\\dfrac{6500+700}{3500}=${f3(nt)}⟧.`],
 tip:`Discount each year's flow from its own year. The investment at time zero is not discounted.`};}
{const g=grr(PROJ.A,0.1,8),tv=termVal(80,0.09,0.03);
WK.wGRR={mod:'m4',title:`Example 5: Growth rate of return and a terminal value`,
 given:`<p>Project A has an outlay of 3,500 at time zero and 900 at the end of each of years 1 to 8 (thousand dollars). Compound the positive flows at 10 percent to the end of year 8 to find the accumulated cash ⟦B⟧, then find the growth rate of return over 8 years, in percent. Separately, a company is expected to earn $80 million in the final forecast year, growing 3 percent a year after that, at a discount rate of 9 percent. Find the terminal value at that date ($ million).</p>`,
 inputs:[IN(`Accumulated cash B (thousand $)`,g.B,0.01),IN(`GRR (%)`,100*g.g,0.01),IN(`Terminal value ($ million)`,tv,0.01)],
 steps:[`⟦B=900\\,\\dfrac{1.1^{8}-1}{0.1}=${f1(g.B)}⟧.`,`⟦GRR=\\left(\\dfrac{${f1(g.B)}}{3500}\\right)^{1/8}-1=${f4(g.g)}⟧, or ${f2(100*g.g)} percent. It is lower than the IRR of 19.6 percent because the interim cash earns only 10 percent.`,`⟦TV=\\dfrac{80\\times1.03}{0.09-0.03}=${f2(tv)}⟧ million dollars.`],
 tip:`Positive flows are compounded forward, negative flows are discounted back. The terminal value starts from next year's payment.`};}
{const w=wellEcon(WELL0),Dt=w.Dt,v1=w.oil[1];
WK.wWell={mod:'m5',title:`Example 6: Decline switch and first month of the single well`,
 given:`<p>The single well has ⟦q_i=900⟧ STB/D, ⟦D_i=1.45⟧ per year and ⟦b=0.62⟧. Production switches to an exponential decline when the effective decline has fallen to 8 percent per year. Find the minimum nominal decline, the switch time rounded to whole months, the rate at the switch month in STB/D, and the oil produced in the first month (STB), from the difference in cumulative production at 1/12 year and zero.</p>`,
 inputs:[IN(`Minimum nominal decline D<sub>t</sub> (1/year)`,Dt,0.01),IN(`Switch month`,w.sw,0.01),IN(`Rate at the switch month (STB/D)`,hypQ(900,1.45,0.62,w.sw/12),0.02),IN(`Oil in month 1 (STB)`,v1,0.01)],
 steps:[`⟦D_t=-\\ln(1-0.08)=${f4(Dt)}⟧ per year.`,`⟦t_t=\\dfrac1{0.62}\\left(\\dfrac1{${f4(Dt)}}-\\dfrac1{1.45}\\right)=${f3(w.tsw)}⟧ years, which is ${f1(12*w.tsw)} months, so month ${w.sw}.`,`⟦q=\\dfrac{900}{(1+0.62\\times1.45\\times${f3(w.sw/12)})^{1/0.62}}=${f2(hypQ(900,1.45,0.62,w.sw/12))}⟧ STB/D.`,`⟦N_p(1/12)=\\dfrac{365.25\\times900^{0.62}}{1.45(1-0.62)}\\left[900^{0.38}-q_1^{0.38}\\right]=${f0(v1)}⟧ STB with ⟦q_1=${f1(hypQ(900,1.45,0.62,1/12))}⟧ STB/D.`],
 tip:`The switch is where the hyperbola's nominal decline has fallen to the floor. Monthly oil is a difference of cumulatives, not rate times thirty days.`};}
{const I=[1.25,2.5,5,10],N=[1.231489,2.171859,3.014072,3.234747],d=j=>(N[j]-N[j-1])/(I[j]-I[j-1]);
WK.wSpace={mod:'m6',title:`Example 7: Incremental analysis of spacing`,
 given:`<p>For a 640-acre section the NPV10 and investment (all in $ million) are: 640-acre spacing, NPV 1.231, investment 1.25; 320 acres, 2.172 and 2.50; 160 acres, 3.014 and 5.00; 80 acres, 3.235 and 10.00. Find the incremental PVR of each step, from 640 to 320, from 320 to 160, and from 160 to 80 acres.</p>`,
 inputs:[IN(`640 to 320 acres`,d(1),0.01),IN(`320 to 160 acres`,d(2),0.01),IN(`160 to 80 acres`,d(3),0.02)],
 steps:[`⟦\\dfrac{2.172-1.231}{2.50-1.25}=${f3(d(1))}⟧.`,`⟦\\dfrac{3.014-2.172}{5.00-2.50}=${f3(d(2))}⟧.`,`⟦\\dfrac{3.235-3.014}{10.00-5.00}=${f3(d(3))}⟧. Each added dollar of well cost returns less, and the step to 80 acres returns only about four cents of NPV per dollar.`],
 tip:`Divide the change in NPV by the change in investment between neighbouring alternatives.`};}
{const P=FAC0,zi=0.885,T=P.T+459.67,Bgi=0.02827*zi*T/P.pi,G=43560*P.A*P.h*P.phi*(1-P.sw)/Bgi/1e9,qmax=P.C*Math.pow(P.pi*P.pi-P.pwf*P.pwf,P.n),cap=31*Math.pow(15000/25000,0.6),del=0.5+15000/15000;
WK.wFac={mod:'m7',title:`Example 8: Gas in place, maximum rate and facilities cost`,
 given:`<p>For the 12th Man Field, take the initial z-factor as 0.885 at 3,422 psia and 188 °F. Find the initial gas formation volume factor in ft³/scf, the gas in place in Bscf, the largest possible rate in Mscf/D with no facility limit (⟦p_{wf}=600⟧ psia), the cost of a 15,000 Mscf/D plant in $ million, and its construction time in years. Use the inputs of Module 7.</p>`,
 inputs:[IN(`B<sub>gi</sub> (ft³/scf)`,Bgi,0.01),IN(`Gas in place (Bscf)`,G,0.01),IN(`Largest rate (Mscf/D)`,qmax,0.01),IN(`Cost of the 15,000 Mscf/D plant ($ million)`,cap,0.01),IN(`Construction time (years)`,del,0.01)],
 steps:[`⟦B_{gi}=0.02827\\times\\dfrac{0.885\\times${f1(T)}}{3422}=${f5v(Bgi)}⟧ ft³/scf.`,`⟦G=\\dfrac{43{,}560\\times540\\times144\\times0.24\\times0.67}{${f5v(Bgi)}}=${f1(G)}\\times10^9⟧ scf.`,`⟦q=0.0225\\,(3422^2-600^2)^{0.9}=${f0(qmax)}⟧ Mscf/D.`,`⟦C=31\\times(15{,}000/25{,}000)^{0.6}=${f2(cap)}⟧ million dollars.`,`⟦t=0.5+15{,}000/15{,}000=${f2(del)}⟧ years.`],
 tip:`Put the temperature in degrees Rankine, and use the porous volume of the gas-filled pore space, ⟦1-S_w⟧.`};}
{const bu=0.5,Tc=0.25,de=1.5,bl=relever(bu,Tc,de),re=0.04+bl*0.055,w=waccCalc({dv:0.6,rf:0.04,mrp:0.055,bu,Tc,phi:1,rd:0.06,crp:0,lam:0});
WK.wWacc={mod:'m8',title:`Example 9: WACC for a midstream pipeline`,
 given:`<p>A pipeline company has an asset beta of 0.50, a 25 percent tax rate, 60 percent debt by market value, a pre-tax cost of debt of 6.0 percent, a risk-free rate of 4.0 percent and a market risk premium of 5.5 percent. Find the levered beta, the cost of equity in percent, and the WACC in percent.</p>`,
 inputs:[IN(`Levered beta`,bl,0.01),IN(`Cost of equity (%)`,100*re,0.01),IN(`WACC (%)`,100*w.w,0.01)],
 steps:[`⟦D/E=0.60/0.40=1.5⟧, so ⟦\\beta_L=0.50\\,[1+0.75\\times1.5]=${f4(bl)}⟧.`,`⟦r_e=4.0+${f4(bl)}\\times5.5=${f2(100*re)}⟧ percent.`,`⟦WACC=0.60\\times6.0(1-0.25)+0.40\\times${f2(100*re)}=${f2(100*w.w)}⟧ percent.`],
 tip:`Convert the debt share to a ratio of debt to equity before relevering beta.`};}
{const P={gross:150,roy:0.12,cap:0.55,costs:70,carry:0,cSplit:0.35},p=pscCalc(P);
WK.wPSC={mod:'m8',title:`Example 10: A production-sharing year`,
 given:`<p>Gross revenue is $150 million, royalty is 12 percent, cost recovery is limited to 55 percent of the revenue after royalty, recoverable costs are $70 million, and profit oil is split 35 percent to the contractor and 65 percent to the government. Find the cost oil recovered, the contractor's entitlement and the government take as a percent of gross revenue.</p>`,
 inputs:[IN(`Cost oil ($ million)`,p.costOil,0.01),IN(`Contractor entitlement ($ million)`,p.contr,0.01),IN(`Government take (% of gross)`,100*p.govShare,0.01)],
 steps:[`Revenue after royalty is ⟦150\\times0.88=${f1(p.afterRoy)}⟧. The limit is ⟦0.55\\times${f1(p.afterRoy)}=${f1(p.limit)}⟧, which exceeds the costs of 70, so the cost oil is ${f1(p.costOil)}.`,`Profit oil is ⟦${f1(p.afterRoy)}-${f1(p.costOil)}=${f1(p.profit)}⟧. The contractor gets 35 percent, ${f2(p.cProfit)}, and the entitlement is ⟦${f1(p.costOil)}+${f2(p.cProfit)}=${f2(p.contr)}⟧.`,`The government gets the royalty 18.0 plus profit oil ${f2(p.gProfit)}: ⟦${f2(p.gov)}/150=${f1(100*p.govShare)}⟧ percent.`],
 tip:`The cost oil is the smaller of the limit and the costs available to recover.`};}
