/* ============ CHECKS: modules 1-3 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
/* ---------------- M1 ---------------- */
CK.m1q1=Q('m1',`Which statement describes the decline exponent b in the Arps equations?`,
 `It sets how quickly the nominal decline itself falls with time, and b = 0 means the nominal decline stays constant`,
 [[`It is the fraction of rate lost in the first year, so a larger b means a steeper first year of production`,`The fraction lost in a year is the effective decline. The exponent says how that decline changes afterward.`],
  [`It is the ratio of the final rate to the initial rate, so it is fixed once the economic limit has been chosen`,`The ratio of rates depends on time and on the limit. The exponent is a property of the decline curve itself.`],
  [`It counts the layers that contribute to production, with b = 1 for a single layer and smaller values for more layers`,`Layering can make a decline look hyperbolic (Module 3), but the exponent is defined by how the decline changes, not by layer count.`]],2,
 `Differentiating the nominal decline gives ⟦dD/dt=bD^2⟧: the exponent controls how fast the decline fades.`);
CK.m1n1=NUM('m1',`A well declines exponentially with a nominal decline of 0.40 per year. What is the effective annual decline, as a fraction?`,`fraction`,effFromNom(0.4),0.01,
 `The effective decline is the fraction of the rate lost over one year, which for a constant decline is ⟦1-e^{-D}⟧.`,
 `⟦a=1-e^{-0.40}=${f4(effFromNom(0.4))}⟧, about ${pc1(effFromNom(0.4))} per year.`);
{const t=tToQ(400,0.8,1,20),Np=npToQ(400,0.8,1,20);
CK.m1n2=LAB(NUM('m1',`In Lab 1 choose the preset "Harmonic, b = 1" (⟦q_i=400⟧ STB/D, ⟦D_i=0.80⟧ per year, limit 20 STB/D). How many years does it take to reach the economic limit?`,`years`,t,0.01,
 `Read the time to the limit from the lab. To compute it, invert the harmonic rate equation ⟦q=q_i/(1+D_it)⟧.`,
 `⟦t=(q_i/q_{ab}-1)/D_i=(400/20-1)/0.80=${f2(t)}⟧ years. The cumulative production at that time is ${f0(Np)} STB.`));}
{const lo=npToQ(900,1.1,0,4),hi=npToQ(900,1.1,1,4);
CK.m1q2=Q('m1',`In Lab 1 set ⟦q_i=900⟧ STB/D, ⟦D_i=1.1⟧ per year and a limit of 4 STB/D, then raise b from 0 to 1. What happens to the cumulative production at the limit?`,
 `It rises from about ${f0(lo/1000)} to about ${f0(hi/1000)} thousand STB, because a larger b gives a longer tail at a low rate`,
 [[`It stays close to ${f0(npToQ(900,1.1,0.72,4)/1000)} thousand STB, because the first year of production decides the total and b has no effect on it`,`The first year is almost the same, but the tail changes a great deal. The total moves by a factor of five.`],
  [`It falls from about ${f0(hi/1000)} to about ${f0(lo/1000)} thousand STB, because a larger b means the rate falls faster`,`A larger b makes the nominal decline fade, so the rate falls more slowly later. The total rises.`],
  [`It rises by only a few percent, because the economic limit rather than the exponent sets the recovery`,`The limit matters, but at the same limit the total still differs by a factor of five between b = 0 and b = 1.`]],0,
 `Exponential decline gives ⟦N_p=365.25(q_i-q_{ab})/D_i=${f0(lo)}⟧ STB. Harmonic decline gives ${f0(hi)} STB.`,1);}
{const Np=arpsNp(250,0.5,1,4);
CK.m1n3=NUM('m1',`A harmonic decline has ⟦q_i=250⟧ STB/D and ⟦D_i=0.50⟧ per year. What is the cumulative production after 4 years, in STB?`,`STB`,Np,0.01,
 `For ⟦b=1⟧ the cumulative production involves a natural logarithm. Use 365.25 days per year.`,
 `⟦N_p=\\dfrac{365.25\\times250}{0.50}\\ln(1+0.50\\times4)=${f0(Np)}⟧ STB.`);}
CK.m1q3=Q('m1',`A hyperbolic fit to a well gives ⟦b=1.3⟧. What is the sound response?`,
 `Use the fit only with a terminal decline or limit, since an exponent above 1 gives a forecast with unbounded cumulative production`,
 [[`Replace b with 1.0 and keep the other fit parameters, since the exponent cannot exceed 1 in a physical decline, and then forecast as usual`,`Changing b alone leaves a poor match with the data. The fit parameters depend on each other.`],
  [`Accept the fit as written and extrapolate to the economic limit, since the fit is the best match to the data`,`A best match to the history does not control the tail, and with ⟦b>1⟧ the tail has no finite end.`],
  [`Discard the data, since an exponent above 1 shows that the production records were recorded wrongly`,`Fits to transient flow in low-permeability rock often give b above 1. The data are fine and the model needs a limit.`]],3,
 `With ⟦b>1⟧ the integral of the rate to infinite time does not converge, so reserves depend on where the forecast is cut off.`);
{const D=DiFromSec(0.5,0.5);
CK.m1n4=LAB(NUM('m1',`In Lab 2 set the first-year secant decline to 50 percent and the exponent to ⟦b=0.5⟧. What nominal decline ⟦D_i⟧ (per year) does the lab give?`,`per year`,D,0.01,
 `Read ⟦D_i⟧ from the lab. To compute it invert the secant decline: ⟦D_i=[(1-D_{esi})^{-b}-1]/b⟧.`,
 `⟦D_i=[(0.5)^{-0.5}-1]/0.5=${f4(D)}⟧ per year. It is larger than the secant value because the decline fades during the year.`));}
CK.m1s=MS('m1',`Which statements about decline curves are correct?`,
 [[`A harmonic decline has a longer tail than an exponential decline with the same ⟦q_i⟧ and ⟦D_i⟧`,true,`Correct. The harmonic nominal decline falls with time, so the rate falls more slowly.`],
  [`Cumulative production in STB needs the factor 365.25 when the rate is in STB/D and time is in years`,true,`Correct. The rate must be turned into barrels per year.`],
  [`A lower economic limit can add many years of life while adding little oil to the total`,true,`Correct. The tail is long and the rate in it is small.`],
  [`A nominal decline of 0.30 per year means the rate falls by exactly 30 percent each year`,false,`The effective decline is ${pc1(effFromNom(0.3))}. The nominal decline is a logarithmic rate.`],
  [`A decline curve explains why the production rate falls, such as the mechanism of pressure depletion`,false,`It describes the shape of the history. It says nothing about the cause.`]],
 `Keep the three ideas separate: nominal decline, effective decline and the exponent that says how the decline changes.`);
/* ---------------- M2 ---------------- */
CK.m2q1=Q('m2',`Why do forecasters impose a minimum decline on a hyperbolic forecast?`,
 `The hyperbolic nominal decline keeps falling toward zero, so the tail can last for decades and add doubtful oil`,
 [[`A hyperbola stops at the economic limit by itself, so a terminal decline is needed to add the later oil back to the forecast`,`A hyperbola does not stop. It reaches any positive limit only at a late time, which is the problem.`],
  [`An exponential tail gives larger reserves than the hyperbola it replaces, which is why operators prefer it`,`An exponential tail reduces reserves, since its rate falls faster than the hyperbolic tail it replaces.`],
  [`A hyperbola cannot be integrated for b below 1, so another equation is needed to find cumulative production`,`The cumulative equation exists for b below 1. The reason for the floor is the length of the tail.`]],1,
 `The floor keeps the late-life decline from dropping below a value seen in mature wells, typically 5 to 10 percent per year.`);
CK.m2n1=NUM('m2',`A company limits the late-life decline to an effective 6 percent per year. What nominal decline ⟦D_t⟧ (per year) does that correspond to?`,`per year`,nomFromEff(0.06),0.01,
 `Convert the effective decline to a nominal decline with the logarithm.`,
 `⟦D_t=-\\ln(1-0.06)=${f4(nomFromEff(0.06))}⟧ per year.`);
{const H=hybrid(900,1.1,0.72,0.06,4);
CK.m2n2=LAB(NUM('m2',`In Lab 3 use the example well (⟦q_i=900⟧, ⟦D_i=1.1⟧, ⟦b=0.72⟧, limit 4 STB/D) and set the minimum effective decline to 6 percent per year. What total recovery (STB) does the lab give with the terminal decline?`,`STB`,H.Np,0.01,
 `Read the recovery from the lab. To compute it, add the hyperbolic volume up to the transition and the exponential volume after it.`,
 `The transition is at ${f2(H.tt)} years and ${f2(H.qt)} STB/D. The hyperbolic part is ${f0(H.Np1)} STB and the tail ${f0(H.Np2)} STB, a total of ${f0(H.Np)} STB.`));}
{const H=hybrid(500,1.2,0.9,0.07,5);
CK.m2n3=NUM('m2',`A well has ⟦q_i=500⟧ STB/D, ⟦D_i=1.2⟧ per year and ⟦b=0.9⟧, with a minimum effective decline of 7 percent per year. When (in years) does the forecast switch to the exponential tail?`,`years`,H.tt,0.01,
 `Convert the floor to a nominal decline, then find when the hyperbolic decline falls to it.`,
 `⟦D_t=-\\ln0.93=${f4(H.Dt)}⟧ and ⟦t_t=\\dfrac1{0.9}\\left(\\dfrac1{${f4(H.Dt)}}-\\dfrac1{1.2}\\right)=${f2(H.tt)}⟧ years.`);}
{const H=hybrid(800,2,1.4,0.07,5);
CK.m2q2=Q('m2',`In Lab 3 choose the preset "Fitted b above 1" and compare the hyperbolic-only recovery with the recovery that includes the terminal decline. What does the terminal decline do?`,
 `It cuts the recovery from about ${f1(H.NpH/1e6)} to about ${f1(H.Np/1e6)} million STB and the life from hundreds of years to about ${f0(H.life)} years`,
 [[`It raises the recovery from about ${f1(H.Np/1e6)} to about ${f1(H.NpH/1e6)} million STB, because the exponential tail makes more oil than the hyperbolic tail`,`The exponential tail falls faster than the hyperbolic tail, so recovery is lower.`],
  [`It changes the life but leaves the recovery near ${f1(H.NpH/1e6)} million STB, since the early oil is the same`,`The early oil is the same, but most of the hyperbolic recovery here comes from the tail.`],
  [`It has little effect, since a fitted exponent above 1 already contains a terminal decline`,`An exponent above 1 gives a slower tail than a hyperbola with b below 1, so the floor matters more.`]],3,
 `For ⟦b>1⟧ the hyperbolic-only forecast lasts ${f0(H.tH)} years. The terminal decline gives ${f1(H.life)} years.`,1);}
CK.m2q3=Q('m2',`When is it appropriate to apply a minimum decline to a fitted hyperbolic curve?`,
 `After the well has reached boundary-dominated flow, or when the fit returns b above 1 and a limit is needed`,
 [[`At the start of production, so the early rates are not overestimated by a steep hyperbolic decline`,`The early decline is steep for physical reasons. A floor applies to the tail, not the start.`],
  [`In place of a fit, since the floor value alone is enough to forecast rate and reserves`,`The floor sets only the tail. The earlier part of the forecast still needs a fit to the data.`],
  [`Only when the company reports reserves, because an engineering forecast should use the fitted curve unchanged`,`The floor affects the forecast whether or not it is used for reporting.`]],0,
 `The floor describes the late-life decline of a drained region, which is not what a well shows in transient flow.`);
CK.m2s=MS('m2',`Which statements about terminal decline are correct?`,
 [[`A smaller minimum decline moves the transition time later`,true,`Correct. The hyperbola must fall further before it reaches a smaller floor.`],
  [`The transition rate must be above the economic limit for the exponential tail to matter`,true,`Correct. If the rate is already below the limit, the tail adds nothing.`],
  [`The terminal decline usually removes more life than oil from a hyperbolic forecast`,true,`Correct. The tail is long and low in rate.`],
  [`The minimum decline replaces the fit of ⟦D_i⟧ and ⟦b⟧ to the data`,false,`The fit controls the early part of the forecast. The floor only caps the tail.`],
  [`The exponential tail is chosen because gas wells decline exponentially`,false,`The tail represents a mature, drained region. It is not a statement about gas wells.`]],
 `A terminal decline changes the late part of the forecast. It is set by judgement and by analogy with mature wells.`);
/* ---------------- M3 ---------------- */
CK.m3q1=Q('m3',`A well produces from three layers that do not communicate, and each layer declines exponentially. Why can the total look like a hyperbolic decline?`,
 `The fast layer dominates early and the slow layers take over later, so the combined decline fades like a hyperbola`,
 [[`Each layer is itself hyperbolic, and adding hyperbolic curves keeps the same exponent in the total decline of the well`,`Each layer here is exponential. The shape comes from adding different rates of decline.`],
  [`The layers exchange fluid, and that exchange adds an exponent to the total decline of the well`,`The layers do not communicate in this model. A sum of exponentials is enough.`],
  [`Averaging the declines of the layers gives a single exponential, and the average changes with the layer rates`,`A sum of exponentials is not one exponential. The weights shift with time.`]],2,
 `At early time the total decline is the rate-weighted average of the layer declines. It falls as the fast layers are used up.`);
{const L=[{q:500,eff:0.40},{q:200,eff:0.15},{q:100,eff:0.10}],v=layerQ(L,1);
CK.m3n1=NUM('m3',`Three layers start at 500, 200 and 100 STB/D, with effective declines of 40, 15 and 10 percent per year. What is the total rate after 1 year (STB/D)?`,`STB/D`,v,0.01,
 `Convert each effective decline to a nominal decline, then add the three layer rates.`,
 `⟦q=500\\times0.60+200\\times0.85+100\\times0.90=${f1(v)}⟧ STB/D, since the layers lose 40, 15 and 10 percent in one year.`);}
{const F=mlFits(ML0);
CK.m3n2=LAB(NUM('m3',`In Lab 4 use the three-layer preset with 2 years of history. What decline exponent ⟦b⟧ does the hyperbolic fit return?`,`dimensionless`,F.hy.b,0.03,
 `Read the exponent from the lab output below the plots.`,
 `The fit to 2 years of monthly data gives ⟦b=${f3(F.hy.b)}⟧ and ⟦D_i=${f3(F.hy.Di)}⟧ per year.`));}
{const w=(x)=>{const F=mlFits({...ML0,win:x}),tn=layerNp(F.L,20),hn=arpsNp(F.q0,F.hy.Di,F.hy.b,20);return 1-hn/tn},a=w(0.5),b=w(4);
CK.m3q2=Q('m3',`In Lab 4 use the three-layer preset and change the years of history from 0.5 to 4. What happens to the shortfall of the hyperbolic 20-year forecast?`,
 `It falls from about ${pc0(a)} to about ${pc0(b)}, because a longer history contains more of the slow layers`,
 [[`It rises from about ${pc0(b)} to about ${pc0(a)}, because a longer history adds more noise to the fit`,`The data are exact in the lab. A longer window shows more of the slow layers, so the shortfall falls.`],
  [`It stays near ${pc0((a+b)/2)}, because the fitted exponent is fixed by the layer declines`,`The fitted exponent changes with the window, from ${f2(mlFits({...ML0,win:0.5}).hy.b)} to ${f2(mlFits({...ML0,win:4}).hy.b)}.`],
  [`It becomes zero at 4 years, because a hyperbola can match a sum of exponentials exactly once enough data exist`,`The shortfall is smaller but it does not vanish. A hyperbola is a different shape.`]],1,
 `Each fit explains only the part of the decline the history shows. More history shows more of the slow layers.`,1);}
{const L=[{q:200,eff:0.30},{q:50,eff:0.05}],v=layerNp(L,5);
CK.m3n3=NUM('m3',`Two layers start at 200 STB/D (effective decline 30 percent per year) and 50 STB/D (5 percent per year). What is the total cumulative production after 5 years (STB)?`,`STB`,v,0.01,
 `Add the cumulative volumes of the two layers. Each uses its own nominal decline and 365.25 days per year.`,
 `⟦N_p=\\dfrac{365.25\\times200}{${f4(nomFromEff(0.3))}}(1-e^{-${f4(nomFromEff(0.3))}\\times5})+\\dfrac{365.25\\times50}{${f4(nomFromEff(0.05))}}(1-e^{-${f4(nomFromEff(0.05))}\\times5})=${f0(v)}⟧ STB.`);}
CK.m3q3=Q('m3',`A hyperbolic fit to 2 years of data has ⟦r^2=0.999⟧. What does this tell you about the 20-year forecast?`,
 `Very little, because it measures agreement with early data and says nothing about layers not yet visible`,
 [[`The forecast is reliable to within 1 percent, because the fit explains 99.9 percent of the variation in the data over the first two years`,`The statistic describes the 2 years of data. The forecast is an extrapolation to ten times that time.`],
  [`The forecast is reliable for rate but not for cumulative production, because the fit is made on rate`,`The rate at late time is also uncertain, and the cumulative volume depends on it.`],
  [`The forecast is unreliable only if the points show scatter, so a smooth history means a trustworthy forecast`,`Smooth, exact data from a layered well still give a poor forecast in Lab 4.`]],3,
 `A good fit is necessary and not sufficient. Geology, well tests and logs tell whether layers exist.`);
CK.m3s=MS('m3',`Which statements about layered wells are correct?`,
 [[`A sum of exponential layer declines can be fitted well by a hyperbola over a short window`,true,`Correct. The fit is good where the data are, and the exponent is not physical.`],
  [`Both an exponential and a hyperbolic fit to early data can underestimate long-term recovery of a layered well`,true,`Correct. Both miss the slow layers.`],
  [`Production logs and geology can show whether layers drain separately`,true,`Correct. They give the information the rate history cannot.`],
  [`The fitted hyperbolic exponent equals the average of the layer declines`,false,`The exponent comes from the shape of the sum, which depends on the window.`],
  [`A longer fitting window makes the fit worse because the model is wrong`,false,`A longer window shows more of the slow layers and usually helps.`]],
 `A fit summarises the history. Independent information on the layers is what extends it.`);
