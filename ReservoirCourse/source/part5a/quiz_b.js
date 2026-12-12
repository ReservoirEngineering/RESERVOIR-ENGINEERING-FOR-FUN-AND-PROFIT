/* ============ CHECKS: modules 4-6 and review (answers are computed from the engine) ============ */
/* ---------------- M4 ---------------- */
CK.m4q1=Q('m4',`A report lists 31,000 barrels for January and 28,000 for February from the same well. Why should the two months be compared as daily rates?`,
 `Volumes depend on the days in the month, so only the daily rate shows whether the well is declining`,
 [[`Daily rates remove the effect of pressure, so the two months can be compared at the same reservoir condition and flowing pressure`,`Dividing by days does not change pressure. It only removes the length of the month.`],
  [`The decline equations accept rates only in STB/D, so no other unit would give a forecast of any kind`,`The equations work with any consistent unit. The reason is a fair comparison between months of different length.`],
  [`February is a transient month, so its volume cannot be used until it is converted to a rate`,`There is no transient effect in the calendar. The issue is the 28 days against 31.`]],0,
 `The two months give ${f0(31000/31)} and ${f0(28000/28)} STB/D, the same rate. The volumes alone suggest a decline that is not there.`);
{const r=PARS.rows[7];
CK.m4n1=NUM('m4',`Parsifal 21-1 produced ${f0(r.bbl)} barrels of oil in October 2016 (31 days). What was the average daily rate (STB/D)?`,`STB/D`,r.bbl/31,0.01,
 `Divide the monthly volume by the number of days in the month.`,
 `⟦q=${f0(r.bbl)}/31=${f1(r.bbl/31)}⟧ STB/D.`);}
{const P=PFIT(),R=reservesAfter(P.free,PARS.tCut,5,0.1);
CK.m4n2=LAB(NUM('m4',`In Lab 5 choose the preset "Best fit" (limit 5 STB/D). What are the hyperbolic reserves (STB) after 1 January 2018, before any minimum decline?`,`STB`,R.hyp,0.02,
 `Read the reserves from the lab output. They are the cumulative production at the limit minus the cumulative at 1 January 2018.`,
 `The fit has ⟦q_i=${f0(P.free.qi)}⟧, ⟦D_i=${f3(P.free.Di)}⟧, ⟦b=${f3(P.free.b)}⟧. Reserves are ${f0(R.hyp)} STB, and ${f0(R.hy)} STB with a 10 percent minimum decline.`));}
{const P=PFIT(),Rf=reservesAfter(P.free,PARS.tCut,5,0.1),Ro=reservesAfter(P.forced,PARS.tCut,5,0.1);
CK.m4q2=Q('m4',`In Lab 5 switch from the "Best fit" preset to "Forced through last point". What happens to the hyperbolic reserves?`,
 `They rise from about ${f0(Rf.hyp/1000)} to about ${f0(Ro.hyp/1000)} thousand STB, although both curves follow the 19 months of data closely`,
 [[`They fall to about ${f0(Rf.hyp/2000)} thousand STB, because forcing the curve through the last point lowers the late rates and the tail`,`The forced fit has a larger exponent and a slower late decline, so reserves rise.`],
  [`They stay near ${f0(Rf.hyp/1000)} thousand STB, because two curves that match the same data give the same reserves`,`Matching the data does not fix the tail. The two fits differ greatly beyond the last point.`],
  [`They rise only slightly, since reserves are set by the cumulative production already on record`,`The cumulative to date is the same. The reserves depend on the forecast, which differs a lot.`]],2,
 `The forced fit has ⟦b=${f3(P.forced.b)}⟧, close to harmonic, so the tail is very long and reserves are ${f1(Ro.hyp/Rf.hyp)} times larger.`,1);}
{const r1=PARS.rows[10],r2=PARS.rows[16],D=Math.log(r1.q/r2.q)/(r2.t-r1.t);
CK.m4n3=NUM('m4',`Parsifal 21-1 made ${f0(r1.bbl)} barrels in January 2017 (31 days) and ${f0(r2.bbl)} barrels in July 2017 (31 days). Taking the time between the starts of the two months as ${f3(r2.t-r1.t)} years, what exponential nominal decline (per year) connects the two daily rates?`,`per year`,D,0.02,
 `Find both daily rates first, then use ⟦D=\\ln(q_1/q_2)/\\Delta t⟧.`,
 `⟦q_1=${f1(r1.q)}⟧ and ⟦q_2=${f1(r2.q)}⟧ STB/D, so ⟦D=\\ln(${f1(r1.q)}/${f1(r2.q)})/${f3(r2.t-r1.t)}=${f3(D)}⟧ per year.`);}
CK.m4q3=Q('m4',`In Lab 6 the same well gives very different forecasts from different windows of history. What is the main reason?`,
 `Each window sees different operating conditions, such as a rate jump, that the model does not know about`,
 [[`The fitting routine is unstable, so repeated fits to the same window give different curves each time it is run`,`The fit is repeatable. The same window gives the same answer.`],
  [`Hyperbolic models fail on any real well with a history, so a forecast from a hyperbola can only be wrong`,`The model can work well when the history is stable. The difficulty is that this well's history is not.`],
  [`A longer window gives a better forecast, so the short windows are simply too short`,`The first two years, a longer window, gives a worse forecast than the first year for the exponential model.`]],1,
 `A decline fit describes the recent history. A change in operations, such as a workover or a new completion, shifts the rate without any change in the reservoir.`);
{const W=wellFit(17,48,'exp');
CK.m4n4=LAB(NUM('m4',`In Lab 6 choose the exponential model and the preset "After the spring jump" (months 17 to 48). What is the ratio of the forecast cumulative to the actual cumulative over the rest of the history?`,`ratio`,W.ratio,0.03,
 `Read the ratio from the lab output. A ratio below 1 means that the forecast was too low.`,
 `The fit gives ⟦D=${f3(W.f.Di)}⟧ per year. The forecast adds ${f0(W.fc/1000)} thousand STB against ${f0(W.act/1000)} thousand STB produced, a ratio of ${f2(W.ratio)}.`));}
CK.m4s=MS('m4',`Which statements about matching production data are correct?`,
 [[`Downtime in a month lowers the monthly volume, so a rate based on calendar days can look like decline`,true,`Correct. Use the days the well produced when they are known.`],
  [`Reserves should be reported as of a stated date and to a stated economic limit`,true,`Correct. Without both, the figure cannot be compared.`],
  [`A fit that is forced through the last data point can give much larger reserves than a best fit`,true,`Correct. The tail depends on the exponent.`],
  [`A fit with a small error is a forecast with a small error`,false,`The error is measured on the data, not on the forecast.`],
  [`A fitted exponent above 1 means the well will produce for many more years than the data suggest`,false,`It means the data may be transient flow, and the fit needs a limit.`]],
 `A fit is a summary of the history. Its reliability depends on flow regime, operations and the time covered by the data.`);
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`Why is the Houpeurt test plotted as ⟦(p_r^2-p_{wf}^2)/q⟧ against ⟦q⟧?`,
 `Dividing the equation by q gives a straight line whose intercept is a and whose slope is b`,
 [[`The plot removes the effect of the reservoir pressure, so wells at different pressures fall on one line`,`The reservoir pressure remains in the numerator. The plot linearises the equation.`],
  [`The ratio is the same for every rate, so the plot is a horizontal line at the value of the intercept`,`The ratio rises with rate because of the turbulence term, and the slope is b.`],
  [`The plot gives the exponent n directly, as the slope of the points on the page`,`The exponent n comes from the log–log plot of the Rawlins–Schellhardt equation.`]],3,
 `A straight line makes it easy to see whether the four test points agree with the model. The intercept is the laminar loss.`);
{const a=gasA(20,30,620,0.018,0.88,1400,0.35,2);
CK.m5n1=NUM('m5',`Find the laminar coefficient ⟦a⟧ (psi²/(Mscf/D)) for ⟦k=20⟧ md, ⟦h=30⟧ ft, ⟦T=620⟧ °R, ⟦\\mu=0.018⟧ cP, ⟦z=0.88⟧, ⟦r_e=1{,}400⟧ ft, ⟦r_w=0.35⟧ ft and ⟦S=2⟧.`,`psi²/(Mscf/D)`,a,0.01,
 `Use ⟦a=\\dfrac{1422\\mu zT}{kh}[\\ln(0.472r_e/r_w)+S]⟧. Evaluate the logarithm first.`,
 `⟦\\ln(0.472\\times1400/0.35)=${f3(Math.log(0.472*1400/0.35))}⟧, so ⟦a=\\dfrac{1422\\times0.018\\times0.88\\times620}{20\\times30}(${f3(Math.log(0.472*1400/0.35))}+2)=${f1(a)}⟧.`);}
{const aof=aofHoup(3000,FAF0.a,FAF0.b);
CK.m5n2=LAB(NUM('m5',`In Lab 7 set the average reservoir pressure to 3,000 psia and the scatter to 0 percent, leaving the largest test rate at 12,000 Mscf/D. What absolute open flow (Mscf/D) does the Houpeurt fit give?`,`Mscf/D`,aof,0.01,
 `Read the open flow from the lab output. With exact data the fit returns the true coefficients.`,
 `⟦\\Delta=3000^2-14.7^2=${f0(9e6-14.7*14.7)}⟧ and the root of the quadratic is ${f0(aof)} Mscf/D.`));}
{const R=gtRun({pr:2500,err:1,qmax:12000}),R5=gtRun({pr:2500,err:1,qmax:5000});
CK.m5q2=Q('m5',`In Lab 7 set the scatter to 1 percent and reduce the largest test rate from 12,000 to 5,000 Mscf/D. What happens to the absolute open flow from the Houpeurt fit?`,
 `It falls from about ${f0(R.aH/100)*100} to about ${f0(R5.aH/100)*100} Mscf/D, because low-rate tests extrapolate poorly`,
 [[`It stays within 1 percent of the true ${f0(R.aof/100)*100} Mscf/D, because the equation fits the data well at any rate`,`The fit looks good but the extrapolation is long, and the small errors are amplified.`],
  [`It rises above ${f0(R.aof/100)*100} Mscf/D, because lower rates are measured more accurately than high rates`,`The scatter is a fixed percentage of the pressure. The estimate falls here.`],
  [`It does not change, because the open flow is set by the reservoir pressure alone and not by the rates tested`,`The pressure sets the drawdown. The coefficients, and so the open flow, come from the test.`]],0,
 `The test with 5,000 Mscf/D covers only about a third of the way to the open flow, so the fit of the turbulence term is weak.`,1);}
{const aof=aofHoup(2200,90,0.0025);
CK.m5n3=NUM('m5',`A well has ⟦a=90⟧ psi²/(Mscf/D) and ⟦b=0.0025⟧ psi²/(Mscf/D)² at ⟦p_r=2{,}200⟧ psia. What is the absolute open flow (Mscf/D)?`,`Mscf/D`,aof,0.01,
 `Take the positive root of ⟦bq^2+aq-\\Delta=0⟧ with ⟦\\Delta=p_r^2-14.7^2⟧.`,
 `⟦\\Delta=${f0(2200*2200-14.7*14.7)}⟧, so ⟦q=\\dfrac{-90+\\sqrt{90^2+4\\times0.0025\\times${f0(2200*2200-14.7*14.7)}}}{2\\times0.0025}=${f0(aof)}⟧ Mscf/D.`);}
CK.m5q3=Q('m5',`What does the absolute open flow tell you about a gas well?`,
 `A theoretical rate at atmospheric sandface pressure, for comparing wells and not a rate to produce at`,
 [[`The highest rate the well can hold for many years, so it sets the design rate of the surface facilities`,`The extrapolated rate ignores wellbore and surface limits and is far above a sustainable rate.`],
  [`The rate at the current flowing pressure, so it can be read directly from the last point in the test`,`The open flow is at atmospheric pressure, not the flowing pressure of the test.`],
  [`The rate at which turbulence begins, so it separates the laminar from the non-Darcy part of the test`,`Turbulence is part of the equation at every rate. The open flow is the end of the extrapolation.`]],2,
 `The quantity is sensitive to the fit and to the rates tested, so it is best used for comparison and not for design.`);
{const R=gtRun({pr:2500,err:1,qmax:12000});
CK.m5n4=LAB(NUM('m5',`In Lab 7 use the preset "1 % scatter". What deliverability exponent ⟦n⟧ does the log–log fit return?`,`dimensionless`,R.fit.n,0.02,
 `Read ⟦n⟧ from the lab output. The exponent lies between 0.5 and 1.`,
 `The fit gives ⟦n=${f3(R.fit.n)}⟧, between fully turbulent (0.5) and fully laminar (1) flow.`));}
CK.m5s=MS('m5',`Which statements about gas well deliverability are correct?`,
 [[`The intercept of the Houpeurt plot is the laminar coefficient a`,true,`Correct. It is the value at zero rate.`],
  [`A smaller Rawlins–Schellhardt exponent n means more turbulence`,true,`Correct. n = 1 is laminar flow.`],
  [`Scatter in the flowing pressures can change the fitted coefficients considerably`,true,`Correct. Lab 7 shows this at 1 percent scatter.`],
  [`The Houpeurt and Rawlins–Schellhardt fits give the same open flow for any data`,false,`They differ because a power law is only an approximation to the quadratic.`],
  [`A four-point test needs no time to stabilise, so it suits tight formations`,false,`Stabilisation can take days in low-permeability rock. This is why isochronal tests were developed.`]],
 `A test gives a few points. The extrapolation from them to atmospheric pressure is where the largest uncertainty lies.`);
/* ---------------- M6 ---------------- */
CK.m6q1=Q('m6',`At constant flowing pressure in a volumetric reservoir, what decline does a gas well follow when the non-Darcy term B is zero?`,
 `Exponential, with a constant nominal decline set by the gas in place and the coefficient`,
 [[`Harmonic, because the drawdown falls in proportion to the cumulative production`,`The drawdown falls linearly with cumulative production, which gives a constant fractional decline.`],
  [`Hyperbolic with b near 0.5, because gas expands as the pressure falls and the rate follows`,`With B = 0 the equation integrates to an exponential. Gas expansion is in the material balance.`],
  [`A constant rate until the pressure is depleted, because the flowing pressure is constant`,`The drawdown falls as the reservoir pressure falls, so the rate falls too.`]],1,
 `With ⟦B=0⟧ the equation is ⟦A\\,dq/dt=-q/C_\\mu⟧ and the solution is ⟦q=q_ie^{-t/(AC_\\mu)}⟧.`);
{const G=gasDecl({qi:20,fB:0,Gmax:5}),t=G.tOf(2);
CK.m6n1=NUM('m6',`A gas well with ⟦B=0⟧ starts at ⟦q_i=20⟧ MMscf/D and can produce 5 Bscf at constant flowing pressure. How many years does it take for the rate to fall to 2 MMscf/D?`,`years`,t,0.01,
 `With ⟦B=0⟧ the decline is exponential with ⟦D=q_i/G_{max}⟧ per day. Find the time with ⟦t=\\ln(q_i/q)/D⟧.`,
 `⟦D=20/5000=0.004⟧ per day. ⟦t=\\ln10/0.004=${f0(Math.log(10)/0.004)}⟧ days, which is ${f2(t)} years.`);}
{const G=gasDecl({...GD0}),t=G.tOf(GD0.qab);
CK.m6n2=LAB(NUM('m6',`In Lab 8 choose the preset "40 % non-Darcy" (⟦q_i=10⟧ MMscf/D, 6 Bscf, limit 0.5 MMscf/D). How many years does it take to reach the limit?`,`years`,t,0.01,
 `Read the time from the lab. To compute it use ⟦t=G_{max}[A\\ln(q_i/q)+2B(q_i-q)]⟧.`,
 `With ⟦A=0.06⟧ and ⟦B=0.004⟧ in units of the initial drawdown, ⟦t=6000[0.06\\ln20+2\\times0.004\\times9.5]=${f0(t*YR)}⟧ days, or ${f2(t)} years.`));}
{const E=gasDecl({...GD0,fB:0.8}),De=YR/(E.Gm*(E.A+2*E.B*GD0.qi)),Dl=YR/(E.Gm*E.A);
CK.m6q2=Q('m6',`In Lab 8 raise the non-Darcy share from 0 to 80 percent and look at the nominal decline plot. What does the plot show?`,
 `It starts low, near ${f2(De)} per year, and rises toward about ${f1(Dl)} per year as the rate falls`,
 [[`The decline starts high and falls with time, as it does for a hyperbola with b above 0`,`A hyperbola has a falling decline. The non-Darcy gas well has a rising one.`],
  [`The decline stays constant at ${f2(GD0.qi/(GD0.Gmax*1000)*YR)} per year, because the equation is still exponential`,`The constant value applies only for B = 0.`],
  [`The decline starts at ${f1(Dl)} per year and falls toward ${f2(De)} per year, since the rate falls with time`,`The numbers are reversed. The early decline is the lower one.`]],3,
 `The nominal decline is ⟦1/[C_\\mu(A+2Bq)]⟧. It rises as ⟦q⟧ falls.`,1);}
{const G=gasDecl({qi:12,fB:0.5,Gmax:3}),De=YR/(G.Gm*(G.A+2*G.B*12));
CK.m6n3=NUM('m6',`A gas well has ⟦q_i=12⟧ MMscf/D and 3 Bscf of producible gas. Half of the initial drawdown is non-Darcy (⟦A=0.5/q_i⟧ and ⟦B=0.5/q_i^2⟧). What is the initial nominal decline (per year)?`,`per year`,De,0.01,
 `Use ⟦D=1/[C_\\mu(A+2Bq)]⟧ with ⟦C_\\mu=G_{max}⟧ in days and the initial rate. Multiply by 365.25 days per year.`,
 `⟦A+2Bq_i=${f4(G.A)}+2\\times${f5(G.B)}\\times12=${f4(G.A+2*G.B*12)}⟧, so ⟦D=\\dfrac{365.25}{3000\\times${f4(G.A+2*G.B*12)}}=${f3(De)}⟧ per year.`);}
CK.m6q3=Q('m6',`Why can an Arps hyperbola with a positive exponent not describe a strongly non-Darcy gas well at constant flowing pressure?`,
 `Its nominal decline falls with time, while the non-Darcy gas well has one that rises as the rate falls`,
 [[`The hyperbola has no economic limit, so it cannot be applied to a gas well that has to meet a contract`,`The limit is part of any forecast. The mismatch is the shape of the decline.`],
  [`The hyperbola has too few parameters, so it cannot fit the four points of the deliverability test`,`The test and the decline are different measurements. The issue is the direction of the change in decline.`],
  [`The hyperbola applies only to oil, so gas wells have no decline equation of this kind`,`Arps fits are used for gas. The physics here gives a different shape.`]],0,
 `A fit to the early rates would give too shallow a decline for the later life, which is the opposite of what a hyperbola does.`);
CK.m6s=MS('m6',`Which statements about gas well decline are correct?`,
 [[`With no non-Darcy term and constant flowing pressure, the decline is exponential`,true,`Correct. The drawdown falls linearly with cumulative production.`],
  [`With a non-Darcy term the early decline is slower than the late decline`,true,`Correct. The quadratic loss holds up the rate at high rate.`],
  [`The forecast assumes a volumetric reservoir and a constant flowing pressure`,true,`Correct. Water influx or compression changes break these.`],
  [`A fitted hyperbolic b in a gas well is a single physical property of the reservoir`,false,`Several effects can produce it, so it should not be read as one property.`],
  [`The non-Darcy term matters most at low rates`,false,`It grows with the square of the rate, so it matters most at high rates.`]],
 `The equations state their assumptions. A forecast is only as good as those assumptions hold.`);
/* ---------------- Cumulative review ---------------- */
CK.rev1=Q('rev',`A hyperbolic fit to the first 18 months of a tight-oil well gives ⟦b=1.2⟧ and a life of more than 100 years. What is the best first step?`,
 `Treat the data as transient flow, apply a terminal decline and report the result as a range`,
 [[`Report the 100-year forecast, since it is the best fit to the production history`,`The fit is the best match to the early data. The tail is not supported by the data.`],
  [`Refit with an exponential and report that, because exponential declines are conservative for all wells`,`An exponential fit to a transient history can understate or overstate the recovery. Lab 6 shows both.`],
  [`Wait for the economic limit to be reached, since no forecast is possible before then`,`Forecasts are needed before the end of life. The task is to state their basis.`]],1,
 `A fitted exponent above 1 is a sign of transient flow. A terminal decline and sensitivity cases give a defensible forecast.`);
{const H=hybrid(500,1.0,0.6,0.08,5);
CK.rev2=NUM('rev',`A well has ⟦q_i=500⟧ STB/D, ⟦D_i=1.0⟧ per year and ⟦b=0.6⟧, with a minimum effective decline of 8 percent per year and a limit of 5 STB/D. What is the total recovery to the limit (STB)?`,`STB`,H.Np,0.01,
 `Find the transition time and the rate there. Add the hyperbolic volume to that time and the exponential volume after it.`,
 `The transition is at ${f2(H.tt)} years and ${f2(H.qt)} STB/D. The hyperbolic part is ${f0(H.Np1)} STB and the tail ${f0(H.Np2)} STB, a total of ${f0(H.Np)} STB.`);}
CK.rev3=Q('rev',`A four-point test gives an absolute open flow of 20,000 Mscf/D. How should the number be used?`,
 `As a comparison between wells, after checking how far the tests are from it and the scatter`,
 [[`As the rate to design the surface facilities for, since it is the best estimate of the well's capacity at the surface`,`The open flow is far above any rate at which the well can be produced.`],
  [`As the initial rate in a decline forecast, since the open flow and the initial rate are the same quantity`,`The initial rate depends on the flowing pressure chosen. The open flow is at atmospheric pressure.`],
  [`As a precise figure, because it comes from a four-point test with a fitted straight line`,`A short extrapolation from a few points can give a large error, as Lab 7 shows.`]],2,
 `The number comes from an extrapolation. Its reliability depends on how close the test rates come to it.`);
{const H=hybrid(900,1.1,0.72,0.10,2);
CK.rev4=LAB(NUM('rev',`In Lab 3 choose the preset "Low limit, 2 STB/D". What is the total life (years) with the terminal decline?`,`years`,H.life,0.01,
 `Read the life from the lab output. It is the transition time plus the time in the exponential tail.`,
 `The transition is at ${f2(H.tt)} years and ${f2(H.qt)} STB/D. The tail adds ${f2(H.texp)} years, a total life of ${f2(H.life)} years.`));}
{const P=PFIT(),Rf=reservesAfter(P.free,PARS.tCut,5,0.1),Ro=reservesAfter(P.forced,PARS.tCut,5,0.1);
CK.rev5=Q('rev',`Two fits to the same 19 months of data give reserves of about ${f0(Rf.hyp/1000)} and ${f0(Ro.hyp/1000)} thousand STB. How should the reserves be reported?`,
 `As a range with its basis: the fit, the minimum decline, the limit and the date`,
 [[`As the average of the two, since it is the best single estimate between the two fits`,`An average of two fits has no basis of its own and hides the uncertainty.`],
  [`As the lower figure only, because a low estimate protects the company`,`A figure with no basis is not defensible, and the range itself carries information.`],
  [`As the higher figure, since the forced fit passes through the latest point`,`Passing through the last point does not make the fit better as a forecast.`]],0,
 `Both fits match the data. The difference comes from the tail, which the data do not constrain.`);}
{const a=aofHoup(1800,120,0.006);
CK.rev6=NUM('rev',`A gas well has ⟦a=120⟧ psi²/(Mscf/D) and ⟦b=0.006⟧ psi²/(Mscf/D)² at ⟦p_r=1{,}800⟧ psia. What is the absolute open flow (Mscf/D)?`,`Mscf/D`,a,0.01,
 `Take the positive root of the quadratic with ⟦\\Delta=p_r^2-14.7^2⟧.`,
 `⟦\\Delta=${f0(1800*1800-14.7*14.7)}⟧ and ⟦q=\\dfrac{-120+\\sqrt{120^2+4\\times0.006\\times${f0(1800*1800-14.7*14.7)}}}{2\\times0.006}=${f0(a)}⟧ Mscf/D.`);}
