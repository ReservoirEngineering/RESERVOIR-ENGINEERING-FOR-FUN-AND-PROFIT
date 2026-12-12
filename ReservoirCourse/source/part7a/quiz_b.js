/* ============ CHECKS: modules 5-8 and the cumulative review (answers are computed from the engine) ============ */
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`A hyperbolic decline with b = 0.62 is switched to an exponential decline at a minimum decline of 8 percent a year. What does the switch do?`,
 `It caps the fall in the nominal decline, which removes an unrealistically long, rich tail`,
 [[`It raises the early rates so that the first year of production matches the data better`,`The switch happens late. The early rates come from the hyperbola and do not change.`],
  [`It lengthens the well life so that more gas is produced after the economic limit`,`The exponential tail declines faster than the hyperbola would, so the life is shorter, not longer.`],
  [`It removes the need for an economic limit, because the rate then falls to zero in finite time`,`An exponential never reaches zero. The economic limit still ends the life.`]],3,
 `A hyperbola with b < 1 has a nominal decline that keeps falling, so late rates stay high. A floor on the decline caps that tail.`);
CK.m5n1=NUM('m5',`What is the minimum nominal decline, in 1/year, that corresponds to an effective decline of 6 percent a year?`,`1/year`,-Math.log(0.94),0.01,
 `The effective decline is the fraction lost in a year, and the nominal decline is its logarithmic form.`,
 `⟦D_t=-\\ln(1-0.06)=${f4(-Math.log(0.94))}⟧ per year.`);
{const r=wellEcon({...WELL0,oilP:35}),b=wellEcon(WELL0);
CK.m5n2=LAB(NUM('m5',`In Lab 5 choose the preset "Oil at $35". What is the NPV at 10 percent, in $ million (negative if the well loses value)?`,`$ million`,r.npv(0.1)/1e6,0.02,
 `Read the NPV in the readout. A negative value means the well does not earn the discount rate.`,
 `At $35 the NPV10 is ${f2(r.npv(0.1)/1e6)} million dollars, with an IRR of ${pc1(r.irr[0])}, below the 10 percent rate. In the base case it is ${f2(b.npv(0.1)/1e6)} million.`));}
{const r=wellEcon({...WELL0,drill:12e6}),b=wellEcon(WELL0);
CK.m5q2=Q('m5',`In Lab 5 choose the preset "Drilling cost $12 million". How do the NPV10 and the payout change from the base case?`,
 `NPV10 falls to about ${f1(r.npv(0.1)/1e6)} million but stays positive, and payout lengthens to about ${f0(r.payout)} months`,
 [[`The NPV10 turns negative, because the extra drilling cost exceeds the value of the oil produced`,`The extra $2.8 million is less than the base NPV10, so the NPV stays positive.`],
  [`The NPV10 and the payout are unchanged, because drilling cost is a sunk cost once the well is planned`,`Before the well is drilled the cost is part of the decision, and it enters both measures.`],
  [`The payout is unchanged, since it depends on production rate, and only the NPV falls`,`Payout is the time to recover the cost, so a larger cost lengthens it.`]],0,
 `Cost is subtracted from the NPV dollar for dollar and delays the break-even point.`,true);}
{const b=wellEcon(WELL0),pos=b.cf.slice(1).filter(x=>x>0).reduce((a,c)=>a+c,0),sh=b.cf.slice(1,25).reduce((a,c)=>a+c,0)/pos*100;
CK.m5n3=LAB(NUM('m5',`In Lab 5 with the base case, what percent of the well's total positive cash flow arrives in the first 24 months? (The cumulative plot and the "Show the calculation" drawer give the numbers.)`,`%`,sh,0.03,
 `Sum the net cash flow for months 1 to 24 and divide by the sum of all positive monthly flows.`,
 `About ${f0(sh)} percent of the positive cash arrives in the first two years, so the NPV depends mainly on the early rates, price and cost.`));}
{const a=wellEcon(WELL0).npv(0.1),b=wellEcon({...WELL0,aMin:0.04}).npv(0.1);
CK.m5q3=Q('m5',`In Lab 5 choose the preset "Minimum decline 4%". The undiscounted cash flow after the switch changes, but the NPV10 changes by less than $100. Why?`,
 `The switch is so late that the cash it changes is small and heavily discounted`,
 [[`Because the model ignores the minimum decline when the discount rate is 10 percent`,`The decline floor is applied in the model, and it changes the late rates.`],
  [`Because production after the switch is zero, so the decline in that period has no effect`,`Production continues after the switch. The cash is small, not zero.`],
  [`Because the extra oil is exactly offset by higher operating costs in that period`,`The cash flow near the end is near zero, but that is not an exact offset.`]],1,
 `Production after month 200 is only a few barrels a day and is discounted by about 0.2, so the choice of floor matters for reserves more than for the NPV.`,true);}
CK.m5s=MS('m5',`Which statements about the single-well economics are correct?`,
 [[`The first month of production is a difference of cumulative volumes, not a rate times 30 days`,true,`Correct. The rate falls through the month.`],
  [`A positive NPV10 means the well earns more than the 10 percent discount rate`,true,`Correct. The IRR is above 10 percent.`],
  [`Payout of 18 months means the NPV10 will be positive`,false,`Payout does not include discounting or the tail. The NPV needs the whole stream.`],
  [`A higher oil price lowers the economic limit rate`,true,`Correct. Revenue per barrel rises, so a lower rate covers the operating cost.`]],
 `The NPV combines the decline, the price, and the costs, and the lab shows which matter most.`);
/* ---------------- M6 ---------------- */
CK.m6q1=Q('m6',`Moving from 160-acre to 80-acre spacing doubles the wells and the investment, yet the PVR falls. Why can the NPV still rise?`,
 `The extra wells add NPV, but less per dollar, so the ratio falls while the total grows`,
 [[`Because PVR is calculated before the extra wells are added, so it is out of date`,`The PVR is calculated for each spacing with its own investment.`],
  [`Because a lower PVR indicates a higher NPV whenever the investment is larger than before`,`The two are not inversely related. The ratio is NPV divided by investment.`],
  [`Because wells at 80-acre spacing produce faster, which raises the PVR in every case`,`Faster production raises the early cash, but the investment rises faster here, so the ratio falls.`]],1,
 `The best spacing sets the incremental PVR near zero, where one more dollar of wells returns just a dollar of value.`);
{const v=(3.0-2.2)/(5.0-2.5);
CK.m6n1=NUM('m6',`A spacing with an investment of $2.5 million has an NPV of $2.2 million, and a denser spacing has an investment of $5.0 million and an NPV of $3.0 million. What is the incremental PVR of the denser pattern?`,`ratio`,v,0.01,
 `Divide the change in NPV by the change in investment.`,
 `⟦\\dfrac{3.0-2.2}{5.0-2.5}=${f2(v)}⟧.`);}
{const r=spacingEcon(SP0,1,RATESV);
CK.m6n2=LAB(NUM('m6',`In Lab 6 with the base case, what is the NPV10 per 640-acre section at 80 acres per well, in $ million?`,`$ million`,r.npv/1e6,0.02,
 `Read the 80-acre point of the NPV curve or the table.`,
 `The NPV10 at 80 acres is ${f2(r.npv/1e6)} million dollars, using the per-well rates from the simulation.`));}
{const P={...SP0,disc:0.2},v=SPAC.map((s,j)=>spacingEcon(P,j,RATESV).npv),best=SPAC[v.indexOf(Math.max(...v))];
CK.m6q2=Q('m6',`In Lab 6 choose the preset "High rate, 20%". Which spacing now has the highest NPV?`,
 `${best} acres per well, which is wider than the 80 acres that was best at 10 percent`,
 [[`40 acres per well, because a higher rate rewards the early cash from more wells`,`At 20 percent the extra wells pay less than they cost, so denser spacing loses.`],
  [`80 acres per well, as in the base case, because the discount rate does not change the ranking`,`The ranking changes with the rate. Compare the curves.`],
  [`640 acres per well, because the single-well case has the highest ratio`,`The widest spacing has a low NPV here, since it leaves much of the gas undeveloped in this time frame.`]],2,
 `A higher discount rate lowers the value of late gas, so the extra wells that recover it are worth less.`,true);}
{const P={...SP0,disc:0.2},r=spacingEcon(P,3,RATESV);
CK.m6n3=LAB(NUM('m6',`In Lab 6 choose the preset "High rate, 20%". What is the NPV at 320 acres per well, in $ million?`,`$ million`,r.npv/1e6,0.03,
 `Read the 320-acre point of the NPV curve or the table.`,
 `The NPV20 at 320 acres is ${f2(r.npv/1e6)} million dollars, the highest of the five spacings at that rate.`));}
CK.m6q3=Q('m6',`What does closer spacing do to recovery and to timing in this example?`,
 `It speeds production and raises recovery, with diminishing returns as the pattern gets denser`,
 [[`It raises recovery and slows production, since more wells compete for the same gas`,`More wells speed production. The competition appears as less gas per well.`],
  [`It speeds production but leaves recovery unchanged, since the gas in place is fixed`,`In low-permeability reservoirs closer wells reach gas that wider wells leave in place within the life.`],
  [`It lowers both, because wells interfere and the total gas produced from the section falls`,`Gas per section rises with density. Interference reduces gas per well.`]],3,
 `The gas per section was ${SPAC.map((s,j)=>f1(spacingEcon(SP0,j,RATESV).gas/1e6)).join(', ')} Bscf for ${SPAC.join(', ')} acres, in that order.`);
CK.m6s=MS('m6',`Which statements about spacing economics are correct?`,
 [[`The spacing with the highest PVR is not necessarily the one with the highest NPV`,true,`Correct. The ratio favours small investments.`],
  [`A higher discount rate moves the best spacing toward wider spacing`,true,`Correct. Lab 6 shows it at 20 percent.`],
  [`Incremental analysis compares each denser spacing with the next-wider one`,true,`Correct. That shows when extra wells stop paying.`],
  [`The best spacing is where the IRR is highest`,false,`The highest IRR is at the widest spacing, where the NPV is smallest.`]],
 `Choose by NPV, check by incremental PVR.`);
/* ---------------- M7 ---------------- */
CK.m7q1=Q('m7',`For the same gas field, the IRR is highest near a 15,000 Mscf/D plant and the NPV is highest near 20,000 to 25,000. What explains the gap?`,
 `Capacity past the IRR peak still adds NPV, since the added cash earns more than the discount rate`,
 [[`Because IRR ignores the plant cost and looks only at the later cash flows, while NPV includes it`,`Both include the plant cost as the initial investment.`],
  [`Because a bigger plant cuts the gas in place, which increases the rate of return on the facility money`,`A larger plant cannot change the gas in place.`],
  [`Because the NPV peak is a calculation error that disappears when the gas price is higher`,`The gap is real and does not come from error.`]],0,
 `NPV rewards extra dollars of value as long as they earn above the discount rate. IRR is the average return and peaks earlier.`);
{const z=zGas(4000,220,0.7),B=0.02827*z*(220+459.67)/4000;
CK.m7n1=NUM('m7',`Gas at 4,000 psia and 220 °F has a z-factor of ${f3(z)}. What is the gas formation volume factor, in ft³/scf?`,`ft³/scf`,B,0.01,
 `Use ⟦B_g=0.02827\\,zT/p⟧ with the temperature in degrees Rankine (°F + 459.67).`,
 `⟦B_g=0.02827\\times${f3(z)}\\times${f2(220+459.67)}/4000=${f5v(B)}⟧ ft³/scf.`);}
{const r=facRun(FAC0,15000);
CK.m7n2=LAB(NUM('m7',`In Lab 7 with the base case, set the design rate to 15,000 Mscf/D. What is the NPV10, in $ million?`,`$ million`,r.npv/1e6,0.02,
 `Move the slider to 15,000 and read the NPV in the output.`,
 `The NPV10 at 15,000 Mscf/D is ${f1(r.npv/1e6)} million dollars, with a plant cost of ${f1(r.cap/1e6)} million and a delay of ${f1(r.delay/12)} years.`));}
{const r=facRun({...FAC0,price:2},25000);
CK.m7n3=LAB(NUM('m7',`In Lab 7 choose the preset "Gas at $2" and set the design rate to 25,000 Mscf/D. What is the NPV10, in $ million?`,`$ million`,r.npv/1e6,0.03,
 `Read the NPV in the output after setting the rate.`,
 `At $2 gas the NPV10 for a 25,000 Mscf/D plant is ${f1(r.npv/1e6)} million dollars, much lower than at $3.50.`));}
CK.m7q2=Q('m7',`Raising the plant size from 15,000 to 50,000 Mscf/D lowers the NPV from about 66 to about 46 million dollars. What causes the fall?`,
 `A bigger plant costs more and is built later, delaying revenue, while gas in place caps sales`,
 [[`The larger plant lowers the gas price, because more gas floods the market and cuts the price received`,`The price is a fixed input in the lab.`],
  [`The larger plant increases the decline rate so much that the gas runs out in a year`,`Faster decline matters, but the field still produces for many years. The main loss is in cost and delay.`],
  [`The larger plant reduces the gas in place through pressure loss in the facilities`,`The gas in place is a reservoir property and does not change with the plant.`]],1,
 `Plant cost scales with ⟦(Q/Q_d)^{0.6}⟧ and the construction time grows with size, so each increment of size costs more and the revenue arrives later.`);
{const a=facRun(FAC0,25000).npv,b=facRun({...FAC0,dG:-0.25},25000).npv;
CK.m7q3=Q('m7',`In Lab 7 choose the preset "25% less gas" and set the rate to 25,000 Mscf/D. By roughly how much does the NPV10 fall from the base case at the same rate?`,
 `About ${f0((a-b)/1e6)} million dollars, a fall of ${f0(100*(a-b)/a)} percent, less than the 25 percent loss of gas`,
 [[`About ${f0(0.25*a/1e6)} million dollars, exactly 25 percent, because the NPV is proportional to the gas`,`The NPV is not proportional to gas in place, since costs are fixed and timing shifts.`],
  [`Nothing, because the rate at the start is set by the plant and not by the gas in place`,`Less gas lowers the rate late in life and the total sold, so the NPV falls.`],
  [`The NPV roughly doubles, because less gas means a shorter and cheaper operation`,`The plant cost is unchanged, and less gas means less revenue.`]],2,
 `The first years' rates are set by the plant and deliverability, so most of the NPV is earned before the lower gas in place matters.`,true);}
CK.m7s=MS('m7',`Which statements about sizing facilities are correct?`,
 [[`The unconstrained initial rate depends on the deliverability and not on the plant size`,true,`Correct. It is set by pressure and the rate equation.`],
  [`A larger plant raises the construction time in this model`,true,`Correct. The delay grows with plant size.`],
  [`The IRR-maximising plant size is always the NPV-maximising plant size`,false,`They differ, as the sweep shows.`],
  [`A lower gas price shifts the NPV-maximising size toward smaller plants`,true,`Correct. At $2 the best size is near 15,000 to 20,000, against 25,000 at $5.`]],
 `Compare NPV, PVR and IRR across the sweep before choosing a size.`);
/* ---------------- M8 ---------------- */
CK.m8q1=Q('m8',`Why does the cost of capital use market values of debt and equity rather than book values?`,
 `The weights should reflect what investors must be paid for capital today, a market measure`,
 [[`Because book values are usually higher, which makes the WACC lower and projects look better`,`Book values can be above or below market, and the aim is accuracy, not a lower rate.`],
  [`Because market values are fixed by regulation and cannot change from year to year`,`Market values move daily.`],
  [`Because only debt is traded in markets, and equity has no value that can be measured today`,`Equity is traded, and its market value is the number of shares times the price.`]],2,
 `The WACC is the return investors require today on the capital in use, so each source is weighted by what it is worth now.`);
{const de=1,bl=relever(0.9,0.25,de);
CK.m8n1=NUM('m8',`A company has an asset beta of 0.90, a tax rate of 25 percent and a debt share of 50 percent (market values). What is the levered beta?`,`beta`,bl,0.01,
 `First find ⟦D/E⟧, then relever with ⟦\\beta_L=\\beta_U[1+(1-T)D/E]⟧.`,
 `⟦D/E=0.5/0.5=1⟧, so ⟦\\beta_L=0.90\\times(1+0.75\\times1)=${f3(bl)}⟧.`);}
{const w=waccCalc({...WACC0,dv:0.2,bu:1,Tc:0.3,phi:0.5,rd:0.09,crp:0.03,lam:0.7});
CK.m8n2=LAB(NUM('m8',`In Lab 8 choose the preset "Deepwater PSC". What is the WACC, in percent?`,`%`,100*w.w,0.01,
 `Read the WACC at the debt share shown by the preset.`,
 `The WACC is ${f2(100*w.w)} percent: the cost of equity is ${f2(100*w.re)} percent with the country-risk premium, and the debt share is only 20 percent.`));}
{const p=pscCalc({gross:100,roy:0.10,cap:0.60,costs:80,carry:0,cSplit:0.40});
CK.m8n3=LAB(NUM('m8',`In Lab 8 with the default production-sharing year (gross revenue $100 million, royalty 10 percent, cost-oil limit 60 percent, costs $80 million, contractor profit share 40 percent), what is the government take, as a percent of gross revenue?`,`%`,100*p.govShare,0.01,
 `Add the royalty and the government's share of profit oil, then divide by gross revenue.`,
 `The royalty is 10 and the government's profit oil is ${f1(p.gProfit)}, so the take is ⟦${f1(p.gov)}/100=${f1(100*p.govShare)}⟧ percent.`));
CK.m8q2=Q('m8',`In the default Lab 8 year the contractor's costs are $80 million but only $54 million of cost oil can be recovered. What happens to the rest?`,
 `The remaining $${f0(p.carryOut)} million carries forward to be recovered in a later year`,
 [[`It is lost, because cost recovery is only allowed in the year the cost is incurred`,`Most contracts carry unrecovered cost forward, which is what the lab does.`],
  [`It is paid by the government as a cash refund at the end of the year`,`The contract recovers costs from production, not from a cash refund.`],
  [`It is added to the royalty, which then falls on the government`,`Royalty is a share of revenue and is not affected.`]],0,
 `The cost-oil limit protects the government's early share while the contractor recovers the balance later.`,true);}
CK.m8q3=Q('m8',`Why might the cost of equity include a country-risk premium for a deepwater project in an unstable country?`,
 `Investors want extra return for risks that diversification cannot remove`,
 [[`Because the premium lowers the tax the company pays and so raises the return on equity`,`A risk premium is a return investors demand, and it does not reduce tax.`],
  [`Because every project in the world carries the same premium, so it is added for completeness`,`The premium varies with the country and is not a universal constant.`],
  [`Because it guarantees that the project will earn the higher return that the premium implies`,`A premium is a required return, not a promise of one.`]],1,
 `The premium raises the discount rate, which lowers the NPV of long-lived projects most.`);
CK.m8s=MS('m8',`Which statements about cost of capital and fiscal terms are correct?`,
 [[`Borrowing raises the levered beta and the cost of equity`,true,`Correct. Financial risk falls on the equity holders.`],
  [`The interest tax shield lowers the after-tax cost of debt`,true,`Correct. The cost is ⟦r_d(1-T)⟧.`],
  [`The government take in a production-sharing contract is only its share of profit oil`,false,`The take includes the royalty.`],
  [`A higher cost-oil limit lets the contractor recover costs faster`,true,`Correct. A larger share of production goes to cost recovery.`]],
 `The discount rate and the fiscal terms together set the value of a project to the investor.`);
/* ---------------- Cumulative review ---------------- */
CK.rev1=Q('rev',`Project X costs $2 million and has an NPV10 of $1.0 million. Project Y costs $10 million and has an NPV10 of $3.0 million. Capital is limited to $10 million, and X can be repeated up to five times. Which use of the budget creates the most value?`,
 `Five copies of X, which create $5 million of NPV against $3 million for Y`,
 [[`Y alone, because its single NPV is larger than the NPV of one copy of X`,`One copy of X is smaller, but five copies use the same budget and give a larger NPV.`],
  [`One copy of X, because it has the lower investment and therefore the lower risk`,`Leaving most of the budget unused gives up value that earns more than the discount rate.`],
  [`Neither, because the two NPVs are not equal and the choice is then arbitrary`,`Projects do not need equal NPVs. With a capital limit, rank by PVR.`]],0,
 `With a capital limit, rank by PVR: X is 0.50 and Y is 0.30, so X comes first.`);
{const v=npvY([-1000,400,500,600],0.1);
CK.rev2=NUM('rev',`A project costs $1,000 at year 0 and returns $400, $500 and $600 at the end of years 1, 2 and 3. What is its NPV at 10 percent?`,`$`,v,0.01,
 `Discount each return from its own year.`,
 `⟦NPV=-1000+\\dfrac{400}{1.1}+\\dfrac{500}{1.21}+\\dfrac{600}{1.331}=${f2(v)}⟧ dollars.`);}
CK.rev3=Q('rev',`At $35 oil the single well has an NPV10 below zero, an IRR near 4 percent and a payout of more than six years. What is the sound conclusion?`,
 `The well does not earn the 10 percent rate at that price, so the price view decides`,
 [[`The well should be drilled, because the undiscounted cash flow is still positive`,`A positive undiscounted total does not cover the cost of the capital.`],
  [`The well is worthless, because an NPV below zero means no oil is produced at all`,`Oil is produced. The cash does not cover the investment plus a return.`],
  [`The IRR of 4 percent is below the payout of 77, so the NPV must be miscalculated`,`The IRR is a rate and the payout is a time, so they cannot be compared.`]],3,
 `The IRR of 4 percent is below the 10 percent hurdle, so the NPV is negative.`);
CK.rev4=MS('rev',`Which statements connect several modules?`,
 [[`Payout, NPV and IRR answer different questions, so reports should state the measure with its basis`,true,`Correct. Each ignores something the others include.`],
  [`Escalating the price without escalating cost, or using a nominal rate with constant dollars, gives inconsistent results`,true,`Correct. The basis must match.`],
  [`A bigger or denser development always has the higher NPV if it recovers more gas`,false,`Extra capital must earn more than the discount rate. Modules 6 and 7 show an optimum.`],
  [`The discount rate used for NPV should reflect the cost of the capital and the risk of the project`,true,`Correct. That is the role of the WACC and premiums.`]],
 `The measures differ in what they include, and the choice of rate and basis can change the ranking.`);
CK.rev5=Q('rev',`A gas field is developed with a plant sized for the highest IRR. What is the likely consequence?`,
 `The plant is below the NPV optimum, so value that beats the discount rate is left unrealised`,
 [[`The plant is larger than needed, so capital is wasted on capacity that does not earn a return`,`The IRR peak comes at a smaller size than the NPV peak.`],
  [`The NPV is zero, because the IRR equals the discount rate at its peak, by definition`,`The IRR at its peak is well above the discount rate.`],
  [`The gas in place is lower, since a smaller plant produces less gas from the field`,`The gas in place is the same, and the smaller plant produces it more slowly.`]],1,
 `IRR is an average rate of return. NPV values each added dollar of capacity that earns more than the discount rate.`);
{const w=0.3*0.07*0.75+0.7*0.10;
CK.rev6=NUM('rev',`A company has 30 percent debt at 7 percent before tax, 70 percent equity at a cost of 10 percent, and a tax rate of 25 percent. What is the WACC, in percent?`,`%`,100*w,0.01,
 `Weight the after-tax cost of debt and the cost of equity.`,
 `⟦WACC=0.30\\times7(1-0.25)+0.70\\times10=${f3(100*w)}⟧ percent.`);}
