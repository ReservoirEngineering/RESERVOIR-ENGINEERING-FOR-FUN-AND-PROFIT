/* ============ CHECKS: modules 1-4 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
/* ---------------- M1 ---------------- */
CK.m1q1=Q('m1',`A workover has a payout of 6 months and a second workover has a payout of 14 months. What can be concluded from payout alone?`,
 `The first recovers its cost sooner, but payout says nothing about the cash that arrives afterward`,
 [[`The first is the more profitable project, since a shorter payout tends to mean a larger total return`,`Payout ignores everything after the cost is recovered, so a slower project with a long, large tail can be worth more.`],
  [`The second is riskier and should be rejected, because a payout beyond one year is not acceptable`,`A long payout can raise risk, but it is not a rejection rule by itself. The decision needs a value measure such as NPV.`],
  [`The two have equal value, since payout is measured in months, the same units used for discount rates`,`Payout is a time, not a rate, and it carries no information about value after the break-even point.`]],1,
 `Payout is the first time the running net cash flow reaches zero. It is a liquidity and risk indicator, not a measure of value.`);
{const cf=[-780,220,190,160,130,100],po=payoutIdx(cf);
CK.m1n1=NUM('m1',`An investment of $780,000 returns $220,000, $190,000, $160,000, $130,000 and $100,000 at the end of months 1 to 5. What is the payout, in months, interpolating within the month it occurs?`,`months`,po,0.01,
 `Add the flows to a running total and find the month where it first reaches zero. The investment is negative at time zero.`,
 `The running total after month 4 is −$80,000, and month 5 adds $100,000, so payout ⟦=4+80/100=${f2(po)}⟧ months.`);}
{const r=speeEcon({...SPEE0,opex:4000});
CK.m1n2=LAB(NUM('m1',`In Lab 1 choose the preset "Higher cost, $4,000/month". What is the economic limit, in STB/D, read from the lab (the readout is in the "Show the calculation" drawer or the plot label)?`,`STB/D`,r.qelD,0.01,
 `The economic limit is the rate at which monthly net revenue equals the monthly operating cost.`,
 `⟦q_{el}=\\dfrac{4000}{25\\times0.85\\times0.90}=${f1(4000/(25*.85*.9))}⟧ bbl/month, which is ${f2(r.qelD)} STB/D at 30.44 days per month.`));}
{const a=speeEcon(SPEE0),b=speeEcon({...SPEE0,price:12});
CK.m1q2=Q('m1',`In Lab 1 choose the preset "Low price, $12". How do the payout and the economic limit compare with the base case?`,
 `The payout is much longer (about ${f0(b.payout)} months against ${f0(a.payout)}) and the economic limit rises to about ${f1(b.qelD)} STB/D`,
 [[`The payout is unchanged because it depends only on the investment, but the economic limit rises with the lower price`,`Payout depends on the revenue stream, which falls with price, so it lengthens.`],
  [`The well does not pay out, because revenue per barrel falls below the operating cost per barrel at once`,`At $12 the well still pays out, only more slowly. Check the readout in the lab.`],
  [`The payout is shorter, since a lower price shortens the life of the well and so the time to a final cash flow`,`A lower price shortens the life, but the payout is the time to recover the cost, which takes longer when revenue is lower.`]],3,
 `A lower price cuts the net revenue every month, so recovering the same cost takes longer, and the limit rate where cost equals revenue moves up.`,true);}
{const q=2500/(30*.75*.94)/MO;
CK.m1n3=NUM('m1',`A well has a price of $30 per barrel, an NRI of 0.75, a severance tax of 6 percent and an operating cost of $2,500 per month. What is the economic limit, in STB/D (use 30.44 days per month)?`,`STB/D`,q,0.01,
 `Convert the operating cost into barrels per month by dividing by the net revenue per barrel, then into barrels per day.`,
 `⟦q_{el}=\\dfrac{2500}{30\\times0.75\\times0.94}=${f1(2500/(30*.75*.94))}⟧ bbl/month, which is ${f2(q)} STB/D.`);}
CK.m1q3=Q('m1',`Two projects both have an NTIR of 2.0. What is true?`,
 `Each returns twice its investment in undiscounted cash, but timing and NPV may differ`,
 [[`They have the same NPV, because the ratio fixes the total of the cash flows received`,`The total is the same per dollar invested, but the discounted value depends on when the cash arrives.`],
  [`They have the same payout, because a ratio of 2.0 means half the cash arrives in the first period`,`The ratio says nothing about timing, so payouts can differ widely.`],
  [`Both must have an IRR above 100 percent, because the cash returned is more than the cost invested`,`An NTIR of 2.0 can come from a very slow return with an IRR of a few percent.`]],0,
 `NTIR is undiscounted, so it measures size of return but not timing. The NPV and IRR bring timing in.`);
CK.m1s=MS('m1',`Which statements about payout and the economic limit are correct?`,
 [[`A higher operating cost raises the economic limit rate and shortens the productive life`,true,`Correct. The well has to stop sooner, when the rate falls to the higher limit.`],
  [`Payout is useful for judging how quickly capital is at risk`,true,`Correct. It shows how long the money is exposed.`],
  [`Payout counts cash flow received after the investment has been recovered`,false,`It stops at the break-even point and ignores everything after it.`],
  [`NTIR is the net revenue after the investment divided by the investment`,false,`NTIR divides the total positive net cash flow by the investment, so the investment itself is not subtracted.`]],
 `Payout and the limit are simple measures that frame risk and life. They do not rank projects.`);
/* ---------------- M2 ---------------- */
CK.m2q1=Q('m2',`Why is a monthly discount rate of i/12 not equivalent to an annual rate i?`,
 `Twelve compoundings at i/12 grow to more than i; the matching rate is the twelfth root of (1 + i), less one`,
 [[`Because the monthly rate should be i divided by 365 and then multiplied by the days in the month`,`The conversion preserves the annual growth factor. A division by the number of days is not equivalent either.`],
  [`Because dividing by 12 gives too low a rate, so the present values come out too large for a given cash flow`,`Dividing by 12 gives a rate that compounds to more than the annual rate, so it discounts too much, not too little.`],
  [`Because the two methods are the same when cash flows are monthly, so the difference is rounding only`,`The gap is small for one month but grows with time, as Lab 2 shows.`]],2,
 `At 12 percent a year, 1 percent a month compounds to 12.68 percent, so it is a different (higher) annual rate.`);
CK.m2n1=NUM('m2',`What is the effective monthly discount rate, in percent, for an annual effective rate of 15 percent?`,`% per month`,100*effM(0.15),0.01,
 `Take the twelfth root of the annual growth factor and subtract one.`,
 `⟦i_m=1.15^{1/12}-1=${f4(effM(0.15))}⟧, which is ${f3(100*effM(0.15))} percent per month. Dividing 15 by 12 would give 1.25.`);
{const st=speeEcon(SPEE0).cf,v=npvM(st,0.1,'C');
CK.m2n2=LAB(NUM('m2',`In Lab 2 the discount rate is 10 percent. What is the NPV of the cash flow stream with the effective monthly method, in dollars?`,`$`,v,0.005,
 `Use the effective monthly rate with end-of-month cash flows, which equals discounting each flow by ⟦(1.10)^{-m/12}⟧.`,
 `⟦NPV_{10}=\\sum CF_m\\,1.10^{-m/12}=${f0(v)}⟧ dollars.`));}
CK.m2q2=Q('m2',`Cash flow arrives evenly through each year, but a model discounts each annual total at the end of the year. How does the NPV compare with mid-year discounting?`,
 `It is lower, because it treats cash as arriving later than it does, about half a year late`,
 [[`It is higher, because end-of-year discounting counts the full year of cash flow before discounting`,`End-of-year discounting uses a larger exponent, so each flow is worth less.`],
  [`It is the same, because the discount factor depends on the rate and not on the timing`,`The timing sets the exponent in the discount factor.`],
  [`It is lower only when the rate is above 20 percent, and the two are equal below that rate`,`The direction holds at every positive rate, and the gap grows with the rate.`]],0,
 `Mid-year discounting multiplies the NPV by about ⟦(1+i)^{0.5}⟧, so at 10 percent it is about 4.9 percent higher.`);
{const v=10000/Math.pow(1.2,0.75);
CK.m2n3=NUM('m2',`At a discount rate of 20 percent per year (effective), what is the present value of $10,000 received at the end of month 9?`,`$`,v,0.005,
 `Month 9 is 0.75 years. Use ⟦(1+i)^{-t}⟧ with t in years.`,
 `⟦PV=\\dfrac{10{,}000}{1.20^{0.75}}=${f0(v)}⟧ dollars.`);}
CK.m2q3=Q('m2',`A spreadsheet discounts monthly cash flows by ⟦(1+i)^{-n}⟧, where n is the month number and i is the annual rate. What is the effect?`,
 `Each month is discounted as a full year, so the NPV is badly understated`,
 [[`The NPV is slightly overstated, because the exponent is rounded to whole months`,`The exponent is far too large, so the flows are discounted far too much.`],
  [`The NPV is correct, because the rate and the exponent are both written in the same formula`,`The rate is annual and the exponent counts months, so the periods do not match.`],
  [`Only the IRR is affected, since the NPV is already stated in dollars and needs no exponent`,`The NPV at any rate is computed from the exponent, so it is wrong too.`]],1,
 `Month 60 would be discounted by ⟦1.10^{60}≈305⟧ instead of ⟦1.10^{5}≈1.6⟧.`);
CK.m2s=MS('m2',`Which statements about discounting are correct?`,
 [[`The effective monthly rate compounds over twelve months to the annual rate`,true,`Correct. That is how it is defined.`],
  [`Mid-year discounting raises the NPV of evenly spread cash flow relative to end-of-year discounting`,true,`Correct. The flows are brought back less far.`],
  [`Dividing the annual rate by 12 and compounding gives the same NPV as the effective monthly method`,false,`The compounded value is larger than the annual rate, so the NPV is lower.`],
  [`The NPV of a stream always rises with the discount rate`,false,`For positive cash flows after an investment, NPV falls as the rate rises.`]],
 `The discount method is part of the answer, so state it with the NPV.`);
/* ---------------- M3 ---------------- */
CK.m3q1=Q('m3',`A reserves report uses the average of the last twelve first-of-month prices, held constant. Why is that rule used?`,
 `It is a stated, repeatable rule that needs no forecast, so companies give comparable figures`,
 [[`Because the average of past prices is the best available forecast of next year's price`,`Past prices carry no promise about future ones. The rule is chosen for consistency.`],
  [`Because the price is guaranteed by contract at that average for the life of the field`,`Most oil is sold at market prices, not at a fixed average.`],
  [`Because the rule gives the highest possible reserves, and the report is meant to show the maximum`,`The rule is not chosen to increase reserves, and a lower average price gives smaller reserves.`]],2,
 `Reserves rules fix price and cost conventions so that the figures can be compared and audited.`);
{const pr=[71,68,66,64,63,65,67,70,72,69,66,64],av=pr.reduce((a,b)=>a+b,0)/12;
CK.m3n1=NUM('m3',`The twelve first-of-month oil prices were $71, $68, $66, $64, $63, $65, $67, $70, $72, $69, $66 and $64 per barrel. What is the unweighted average, in $/bbl?`,`$/bbl`,av,0.005,
 `Add the twelve prices and divide by twelve.`,
 `The sum is ${f0(pr.reduce((a,b)=>a+b,0))}, and ⟦${f0(pr.reduce((a,b)=>a+b,0))}/12=${f2(av)}⟧.`);}
{const S=L3D,flat=wellEcon({...S,escO:0,escG:0,escC:0}),esc=wellEcon(S),d=(esc.npv(S.disc)-flat.npv(S.disc))/1e6;
CK.m3n2=LAB(NUM('m3',`In Lab 3 choose the preset "Base case, 2.5% escalation". By how much, in $ million, does escalation raise the NPV above the constant-price case?`,`$ million`,d,0.02,
 `Read the two NPVs in the lab and subtract. Both are discounted at the same nominal rate.`,
 `The escalated NPV minus the constant-price NPV is ${f2(d)} million dollars.`));}
{const S=L3D,a=wellEcon(S).npv(S.disc),b=wellEcon({...S,escC:0.025}).npv(S.disc);
CK.m3q2=Q('m3',`In Lab 3 set operating-cost escalation to 2.5 percent a year, the same as the price escalation. What happens to the NPV compared with the base case?`,
 `It falls, to about ${f2(b/1e6)} million from ${f2(a/1e6)} million, as costs now grow too`,
 [[`It rises, because costs that grow at the same rate as prices keep the percent margin constant`,`A constant percent margin would keep the dollar margin growing, but the added cost lowers the net cash flow every year.`],
  [`It is unchanged, because the two escalations cancel exactly in the NPV, whatever the discount rate`,`They cancel only in a ratio. The NPV is a difference, so higher costs reduce it.`],
  [`It falls to zero, since escalated costs at once exceed the escalated prices for this well`,`The NPV falls but stays positive. Check the readout.`]],1,
 `Escalating prices without escalating costs overstates the benefit. The comparison should treat both consistently.`,true);}
{const rr=realRate(0.12,0.03);
CK.m3n3=NUM('m3',`A cash flow is in constant (today's) dollars. The nominal discount rate is 12 percent and expected inflation is 3 percent. What real discount rate, in percent, applies?`,`%`,100*rr,0.01,
 `Divide the growth factors, not subtract the rates.`,
 `⟦i_{real}=\\dfrac{1.12}{1.03}-1=${f4(rr)}⟧, which is ${f2(100*rr)} percent. The simple difference of 9 is only approximate.`);}
CK.m3s=MS('m3',`Which statements about price assumptions are correct?`,
 [[`A constant-price case and an escalated case answer different questions and should be labelled`,true,`Correct. One tests value at today's price, the other adds a view of the future.`],
  [`Nominal cash flows use a nominal discount rate, and constant-dollar cash flows use a real rate`,true,`Correct. The dollars and the rate must match.`],
  [`Escalating revenue while holding operating costs constant is a neutral assumption`,false,`It widens the margin each year, which raises the NPV.`],
  [`A price cap in an escalated deck has no effect on the NPV after the cap is reached`,false,`Revenue after the cap stays level instead of rising, which lowers the NPV from the uncapped deck.`]],
 `State the price basis with every economic result.`);
/* ---------------- M4 ---------------- */
CK.m4q1=Q('m4',`Why is NPV preferred to IRR for choosing among mutually exclusive projects?`,
 `NPV is the value created in dollars at a stated rate and has one answer, where IRR can mislead`,
 [[`Because NPV does not depend on the discount rate, so it needs no assumption about the cost of capital`,`NPV depends directly on the rate. That is why the rate must be stated.`],
  [`Because IRR cannot be calculated for any project with more than two cash flows in different years`,`IRR can be computed for any stream, but it may have none or several solutions.`],
  [`Because NPV ranks the project with the highest percentage return first, which is the goal`,`That describes IRR. NPV ranks by dollars of value.`]],2,
 `Projects A and C have the same IRR order as NPV only at some rates. The NPV profiles in Lab 4 show the crossings.`);
{const v=npvY(PROJ.B,0.1);
CK.m4n1=NUM('m4',`Project B has cash flows (thousand dollars) of −3,500 at year 0, +100 in each of years 1 to 7 and +6,600 in year 8. What is its NPV at 10 percent, in thousand dollars (annual end-of-year discounting)?`,`$ thousand`,v,0.01,
 `Discount each year from its own year. The investment at time zero is not discounted.`,
 `⟦NPV=-3500+100\\sum_{t=1}^{7}1.1^{-t}+6600\\times1.1^{-8}=${f2(v)}⟧ thousand dollars.`);}
{const v=npvY(PROJ.C,0.2);
CK.m4n2=LAB(NUM('m4',`In Lab 4 set the discount rate to 20 percent. What is the NPV of Project C, in thousand dollars?`,`$ thousand`,v,0.01,
 `Read it from the NPV table or the plot at 20 percent, or compute it by discounting each year.`,
 `⟦NPV_{20}=-3500+6500/1.2+100\\sum_{t=2}^{8}1.2^{-t}=${f2(v)}⟧ thousand dollars, positive but well below its NPV at 10 percent.`));}
CK.m4q2=Q('m4',`Project D costs $17.5 million and Project A costs $3.5 million, with the same cash-flow pattern scaled five times. Both have a PVR of 0.37 and an IRR of 19.6 percent. With enough capital for either, which is preferred?`,
 `Project D, because the same return per dollar on five times the dollars creates five times the NPV`,
 [[`Project A, because it needs less capital and therefore carries less risk, which settles the choice`,`Risk matters, but with the same return per dollar and capital available, the larger NPV is the value-maximising choice.`],
  [`Neither, because equal ratios and equal IRRs mean the two projects have equal value`,`Equal ratios mean equal return per dollar, not equal value.`],
  [`Project A, because a ratio equal to D's is more reliable when the investment is smaller`,`Reliability does not follow from size. The comparison is on value created.`]],0,
 `With no capital limit take the larger NPV. With a limit, rank by PVR and fill the budget.`);
CK.m4n3=NUM('m4',`A project has cash flows of −100 at year 0, +500 at year 1 and −600 at year 2. How many sign changes does the stream have? (The number of sign changes is the largest possible number of positive IRRs.)`,`sign changes`,2,0.01,
 `Read the signs in order: negative, positive, negative.`,
 `The signs go − + −, which is two changes. Lab 4 shows the stream has IRRs at 100 percent and 200 percent.`);
CK.m4q3=Q('m4',`The growth rate of return (GRR) for Project A is lower than its IRR. Why?`,
 `It compounds the interim cash at a stated reinvestment rate, not at the IRR itself`,
 [[`Because the GRR ignores the investment and counts only the later cash flows`,`The investment is the denominator of the ratio.`],
  [`Because the GRR is computed over a longer life than the IRR, which adds years of lower cash`,`Both use the same eight years.`],
  [`Because the GRR is a pre-tax rate and the IRR is an after-tax rate, so the two differ`,`Neither measure includes tax by itself. The difference is the reinvestment assumption.`]],3,
 `The IRR implicitly reinvests interim cash at the IRR itself. The GRR uses a stated rate, which is more conservative when the IRR is high.`);
{const v=npvY(PROJ.D,0.1)/17500;
CK.m4n4=NUM('m4',`Project D has an NPV10 of ${f0(npvY(PROJ.D,0.1))} thousand dollars and an investment of 17,500 thousand dollars. What is the present value ratio?`,`ratio`,v,0.01,
 `Divide the NPV by the investment, both in thousand dollars.`,
 `⟦PVR=${f0(npvY(PROJ.D,0.1))}/17{,}500=${f3(v)}⟧.`);}
CK.m4s=MS('m4',`Which statements about ranking projects are correct?`,
 [[`The NPV profile of a project crosses zero at its IRR`,true,`Correct. That is the definition of the IRR.`],
  [`When two NPV profiles cross, the preferred project depends on the discount rate`,true,`Correct. Lab 4 shows it for Projects B and C.`],
  [`A project with several sign changes can have several IRRs, so the NPV is the safer measure`,true,`Correct. The NPV has a single answer at a stated rate.`],
  [`A higher IRR always means a higher NPV`,false,`Project C has an IRR near 89 percent, yet Project D has the larger NPV10. Size matters.`]],
 `Use NPV for value, PVR when capital is limited, and IRR as a supporting rate.`);
