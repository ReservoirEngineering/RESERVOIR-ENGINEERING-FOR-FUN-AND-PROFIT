/* ============ CHECKS: modules 1-6 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
/* Q(mod,question,right,[[wrong,why],...],pos,why,isLab): correct option placed at index pos */
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
const rI=(k,t,phi=0.19,mu=1.9,ct=3.2e-5)=>rInv(k,t,phi,mu,ct);
const dpL1=(k,t,r,q=409,mu=1.9,phi=0.19,ct=3.2e-5)=>KF.dp(q,RT.B,mu,k,RT.h)*pDLine(KF.tD(k,t,phi,mu,ct,RT.rw),r/RT.rw);
const fitWin=(t1,t2)=>{const ix=DRAW.t.map((t,i)=>i).filter(i=>DRAW.t[i]>=t1&&DRAW.t[i]<=t2);const f=linfit(ix.map(i=>Math.log10(DRAW.t[i])),ix.map(i=>DRAW.dp[i]));const m=f.b,k=162.6*RT.q*RT.B*RT.mu/(m*RT.h),S=1.151*(f.a/m-Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))+3.2275);return{m,k,S,p1:f.a}};
/* ---------------- M1 ---------------- */
{const a=rI(50,10),b=rI(200,10);
CK.m1q1=Q('m1',`In Lab 1 raise the permeability from 50 md to 200 md and keep the time at 10 hr. How does the radius of investigation change?`,
 `It doubles, from about ${f0(a)} ft to about ${f0(b)} ft, since distance follows the root of k`,
 [[`It quadruples to about ${f0(4*a)} ft, because permeability is four times larger`,`Distance depends on ⟦\\sqrt{kt}⟧, so a fourfold k gives a twofold radius.`],
  [`It stays near ${f0(a)} ft, because time alone sets how far a disturbance travels`,`Permeability sets how fast the pressure wave moves, so the same time reaches farther in a better rock.`],
  [`It falls to about ${f0(a/2)} ft, because a better rock fills quickly and the effect stays near the well`,`High permeability lets pressure change travel faster and farther, not slower.`]],3,
 `⟦r_{inv}=\\sqrt{kt/(948\\phi\\mu c_t)}⟧, so ${f0(a)} ft becomes ${f0(b)} ft when k is multiplied by 4.`,1);}
CK.m1q2=Q('m1',`Two reservoirs have the same permeability, porosity and viscosity. Reservoir B holds a compressible gas cap, so its total compressibility is much larger. After one day, how do their pressure disturbances compare?`,
 `Disturbance B has travelled a shorter distance, since more fluid must expand per psi`,
 [[`The disturbance in B has travelled farther, because compressible fluid transmits pressure faster`,`Compressibility sits in the denominator of the diffusivity, so a higher value slows the spread.`],
  [`Both have travelled the same distance, because only permeability controls the speed`,`Diffusivity combines permeability with porosity, viscosity and compressibility.`],
  [`Neither has moved, because a transient only starts after the boundary is felt`,`The transient is the period before any boundary is felt, and the disturbance spreads from the first moment.`]],1,
 `Diffusivity ⟦\\eta=0.0002637\\,k/(\\phi\\mu c_t)⟧ falls as ⟦c_t⟧ rises. Storage in the fluid absorbs the pressure change near the well.`);
CK.m1q3=Q('m1',`A well produces at a constant rate in a very large reservoir. Why does the flowing pressure at the well keep falling for weeks?`,
 `The disturbance keeps moving outward, so a growing volume must expand to supply the rate`,
 [[`The rate declines naturally, so the well needs a lower pressure to push the same oil`,`The rate is held constant in this situation. The pressure falls even though the rate does not.`],
  [`The reservoir boundary is already closed around the well, so the pressure drops uniformly`,`Boundaries are not yet felt in a transient. The drop is local and grows with distance.`],
  [`The oil viscosity rises with time, which makes each barrel harder to move`,`Viscosity is fixed for the test. The change comes from the growing region that is expanding.`]],2,
 `Each new ring of rock gives up a little fluid. The pressure drop at the well grows with the logarithm of time during this period.`);
CK.m1n1=NUM('m1',`The reservoir has ⟦k=50⟧ md, ⟦\\phi=0.19⟧, ⟦\\mu=1.9⟧ cp, ⟦c_t=3.2\\times10^{-5}⟧ psi⁻¹. What is the radius of investigation after 24 hours?`,`ft`,rI(50,24),0.01,
 `Use the form ⟦\\sqrt{kt/(948\\phi\\mu c_t)}⟧ with t in hours.`,
 `⟦r_{inv}=\\sqrt{50\\times24/(948\\times0.19\\times1.9\\times3.2\\times10^{-5})}=${f0(rI(50,24))}⟧ ft.`);
{const t=948*0.15*1.0*1e-5*1e6/20;
CK.m1n2=NUM('m1',`A well and an observation well are 1,000 ft apart. ⟦k=20⟧ md, ⟦\\phi=0.15⟧, ⟦\\mu=1.0⟧ cp, ⟦c_t=1\\times10^{-5}⟧ psi⁻¹. About how many hours pass before the observation well feels the disturbance (taking this as the time when ⟦r_{inv}=1{,}000⟧ ft)?`,`hr`,t,0.01,
 `Solve the radius formula for time: ⟦t=948\\phi\\mu c_tr^2/k⟧.`,
 `⟦t=948\\times0.15\\times1.0\\times10^{-5}\\times1000^2/20=${f1(t)}⟧ hr, about ${f1(t/24)} days.`);}
CK.m1n3=LAB(NUM('m1',`In Lab 1 keep the defaults (k = 50 md, t = 10 hr, q = 409 STB/D). Read the pressure drop ⟦p_i-p⟧ at a distance of 100 ft.`,`psi`,dpL1(50,10,100),0.03,
 `Look at the left plot at r = 100 ft. The cursor readout gives the value, or use the calculation drawer.`,
 `The line-source solution gives ⟦p_i-p=${f1(dpL1(50,10,100))}⟧ psi at 100 ft after 10 hr. At the well wall it is ${f1(dpL1(50,10,0.3))} psi.`));
CK.m1s=MS('m1',`Which statements about transient flow are correct?`,
 [[`The radius of investigation grows with the square root of time`,true,`Correct. Quadrupling the time doubles the distance.`],
  [`Pressure disturbances travel faster in a rock with higher permeability`,true,`Correct. Permeability sits in the numerator of the diffusivity.`],
  [`A transient lasts until the disturbance reaches a boundary`,true,`Correct. After that the pressure responds to the boundary.`],
  [`The pressure drop at a given point depends only on the production rate`,false,`Time, distance and rock and fluid properties matter as well as rate.`],
  [`A less compressible fluid carries the pressure change more slowly`,false,`Lower compressibility raises the diffusivity, so the disturbance travels faster.`]],
 `Distance of influence, permeability, and total compressibility all enter one group, the diffusivity.`);
/* ---------------- M2 ---------------- */
CK.m2q1=Q('m2',`In Lab 2 set the distance to ⟦r_D=10⟧. About when does the log approximation begin to match the exact curve?`,
 `Near ⟦t_D=25r_D^2⟧, which is about 2,500, since the wait scales with r_D squared`,
 [[`Near ⟦t_D=25⟧, as it is for the well itself, since r_D does not matter`,`That is the value for ⟦r_D=1⟧. Farther points need to wait longer.`],
  [`Near ⟦t_D=250⟧, which is ten times the value at the well, since the wait scales with r_D`,`The wait scales with ⟦r_D^2⟧, so a factor of 100, not 10.`],
  [`Near ⟦t_D=25{,}000⟧, since the log form is said to need a thousand times longer`,`The factor is 100, so the point is 2,500, not 25,000.`]],1,
 `The vertical marker in the left plot sits at ⟦25r_D^2=${f0(25*100)}⟧. Before it the exact curve lies below the straight line.`,1);
CK.m2q2=Q('m2',`Why can the exponential integral be replaced by a logarithm at late time?`,
 `Its argument becomes small, and then the integral reduces to a logarithm plus a constant`,
 [[`The pressure stops changing at late time, so only a constant term remains in the answer`,`The pressure keeps falling. What is constant is the slope in log time.`],
  [`Wellbore storage disappears at late time, which removes the exponential part of the solution`,`Storage is not part of the line-source model. The simplification comes from its argument.`],
  [`The reservoir becomes bounded at late time, which turns the integral into a straight line`,`The log form describes an infinite reservoir. A boundary adds a different trend.`]],2,
 `⟦-\\mathrm{Ei}(-x)\\approx-\\ln x-0.5772⟧ for small ⟦x⟧, which gives ⟦p_D=\\tfrac12(\\ln t_D+0.809)⟧.`);
CK.m2q3=Q('m2',`How does a positive skin appear on the semilog plot of drawdown?`,
 `The line shifts up by a constant and its slope stays the same`,
 [[`The line becomes steeper, because permeability near the well is lower`,`The slope reflects the formation permeability far from the well, which skin does not change.`],
  [`The line bends upward at late time, because the damaged zone keeps growing`,`The damaged zone has fixed size. Its effect is a fixed extra pressure drop.`],
  [`The line becomes flatter, because the flow converges into a smaller area`,`Skin adds a pressure drop and does not change the slope.`]],3,
 `Skin is a constant added to ⟦p_D⟧, so every point moves up by ⟦0.87mS⟧ psi.`);
{const m=162.6*500*1.2*0.8/(30*40);
CK.m2n1=NUM('m2',`A well produces ⟦q=500⟧ STB/D with ⟦B=1.2⟧, ⟦\\mu=0.8⟧ cp, ⟦k=30⟧ md and ⟦h=40⟧ ft. What is the semilog slope ⟦m⟧ in psi per log cycle?`,`psi/cycle`,m,0.01,
 `Use ⟦m=162.6qB\\mu/(kh)⟧.`,
 `⟦m=162.6\\times500\\times1.2\\times0.8/(30\\times40)=${f1(m)}⟧ psi/cycle.`);}
{const v=KF.tD(50,10,0.19,1.9,3.2e-5,0.3);
CK.m2n2=NUM('m2',`Compute ⟦t_D=0.0002637kt/(\\phi\\mu c_tr_w^2)⟧ for ⟦k=50⟧ md, ⟦t=10⟧ hr, ⟦\\phi=0.19⟧, ⟦\\mu=1.9⟧ cp, ⟦c_t=3.2\\times10^{-5}⟧ psi⁻¹ and ⟦r_w=0.3⟧ ft.`,``,v,0.01,
 `Keep time in hours and radius in feet. The constant 0.0002637 takes care of the units.`,
 `⟦t_D=0.0002637\\times50\\times10/(0.19\\times1.9\\times3.2\\times10^{-5}\\times0.3^2)=${f0(v)}⟧.`);}
{const k=74,S=2.4,m=KF.m(RT.q,RT.B,RT.mu,k,RT.h),c=Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))-3.2275+0.8686*S,v=m*(0+c);
CK.m2n3=LAB(NUM('m2',`In Lab 2 keep the defaults (k = 74 md, S = 2.4). What pressure drop does the straight line give at 1 hour?`,`psi`,v,0.02,
 `The lab prints this value under the plots. Or use ⟦m[\\log t+\\log(k/\\phi\\mu c_tr_w^2)-3.2275+0.8686S]⟧ with t = 1 hr.`,
 `⟦\\Delta p_{1hr}=${f1(m)}\\times[0+${f2(Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2)))}-3.2275+0.8686\\times2.4]=${f1(v)}⟧ psi.`));}
CK.m2s=MS('m2',`Which statements about the line-source solution are correct?`,
 [[`Dimensionless pressure and time remove the units, so one curve describes many wells`,true,`Correct. Scaling by the field constants maps the curve to any well.`],
  [`The line source treats the well as a point with no radius`,true,`Correct. This is why it works well after the first minutes and not before.`],
  [`The log form needs ⟦t_D>100⟧ at the well radius, and a longer wait at greater distance`,true,`Correct. The wait scales with ⟦r_D^2⟧.`],
  [`Skin changes the slope of the semilog straight line`,false,`Skin shifts the line without changing its slope.`],
  [`The solution applies once the outer boundary has been felt`,false,`It describes an infinite-acting reservoir only.`]],
 `The log form is a late-time form of the exact solution for an infinite reservoir.`);
/* ---------------- M3 ---------------- */
{const g=fitWin(10,100),e=fitWin(0.01,0.5);
CK.m3q1=Q('m3',`In Lab 3 press "Too early" and compare with "Good window". What happens to the permeability estimate?`,
 `It drops from about ${f0(g.k)} md to about ${f0(e.k)} md, since storage steepens early points`,
 [[`It rises to about ${f0(1.3*g.k)} md, because the first points show the best rock`,`Early points have a larger slope, and a larger slope gives a smaller k, not a larger one.`],
  [`It barely moves, since the fit uses a straight line whichever points you choose`,`The same data give a different slope in a different window. The window must match the flow regime.`],
  [`It cannot be calculated, because the fit needs at least a full log cycle of data`,`The fit still runs. It returns a number, and the number is wrong.`]],0,
 `Wellbore storage makes the early pressure rise too fast. The slope of that segment is ${f0(e.m)} psi/cycle, against ${f0(g.m)} for the correct window.`,1);}
{const l=fitWin(250,500),g=fitWin(10,100);
CK.m3q2=Q('m3',`In Lab 3 press "Too late". Which feature of the plot explains why k comes out too low?`,
 `The local slope climbs after about 200 hr, because the boundary is felt`,
 [[`The local slope falls after about 200 hr, because the damaged zone heals`,`Skin is steady in this model, and the slope in the lower plot rises, not falls.`],
  [`The points scatter so much that no slope can be defined for the line fit`,`The points are smooth. The problem is a trend, not noise.`],
  [`The late points are in wellbore storage, which raises their slope above the line`,`Storage ended long before. The change late in the test is caused by the outer boundary.`]],1,
 `A larger slope means a lower k: ${f0(l.m)} psi/cycle gives ${f0(l.k)} md, against ${f0(g.k)} md in the correct window.`,1);}
CK.m3q3=Q('m3',`Which pressure-drop term do you add to the line to include the skin zone?`,
 `A constant ⟦0.87mS⟧ psi that does not change with time`,
 [[`A term that grows with ⟦\\log t⟧ at the slope ⟦mS⟧`,`The extra drop of the skin zone is fixed once flow is steady through it.`],
  [`A term proportional to the wellbore storage coefficient ⟦C⟧ in the well`,`Storage and skin are different effects. Storage affects early time and disappears.`],
  [`A term that falls to zero once the transient ends`,`The skin drop stays for the life of the well at the same rate.`]],2,
 `⟦\\Delta p_{skin}=141.2\\,q\\mu BS/(kh)=0.87\\,mS⟧.`);
{const g=fitWin(10,100);
CK.m3n1=NUM('m3',`A drawdown line has slope ⟦m=60⟧ psi/cycle at ⟦q=300⟧ STB/D, ⟦B=1.25⟧, ⟦\\mu=1.5⟧ cp and ⟦h=30⟧ ft. What is the permeability?`,`md`,162.6*300*1.25*1.5/(60*30),0.01,
 `Rearrange ⟦m=162.6qB\\mu/(kh)⟧ for ⟦k⟧.`,
 `⟦k=162.6\\times300\\times1.25\\times1.5/(60\\times30)=${f1(162.6*300*1.25*1.5/(60*30))}⟧ md.`);
{const k=40,m=50,p1=300,phi=0.2,mu=1.0,ct=1e-5,rw=0.3,S=1.151*(p1/m-Math.log10(k/(phi*mu*ct*rw*rw))+3.2275);
CK.m3n2=NUM('m3',`From a semilog line, ⟦m=50⟧ psi/cycle and the line gives ⟦\\Delta p_{1hr}=300⟧ psi. With ⟦k=40⟧ md, ⟦\\phi=0.20⟧, ⟦\\mu=1.0⟧ cp, ⟦c_t=10^{-5}⟧ psi⁻¹ and ⟦r_w=0.3⟧ ft, find the skin factor.`,``,S,0.03,
 `Use ⟦S=1.151[\\Delta p_{1hr}/m-\\log(k/\\phi\\mu c_tr_w^2)+3.2275]⟧.`,
 `⟦S=1.151[300/50-\\log(40/(0.2\\times1.0\\times10^{-5}\\times0.09))+3.2275]=${f2(S)}⟧.`);}
CK.m3n3=LAB(NUM('m3',`In Lab 3 use "Good window" (10 to 100 hr). What skin factor does the fit give?`,``,g.S,0.03,
 `The lab prints S under the plot. It comes from the line value at 1 hr and the slope.`,
 `⟦k=${f1(g.k)}⟧ md and ⟦S=${f2(g.S)}⟧. The damage adds ⟦0.87mS=${f1(0.8686*g.m*g.S)}⟧ psi.`));}
CK.m3s=MS('m3',`Which statements about choosing the semilog line are correct?`,
 [[`The window must come after storage ends and before a boundary is felt`,true,`Correct. Both ends of the window need a reason.`],
  [`A derivative plot helps you find a flat stretch where the line holds`,true,`Correct. The plateau marks the same period as the straight line.`],
  [`Changing the window changes the answers for k and S`,true,`Correct. This is why the choice has to be justified.`],
  [`The window should always start at the first data point to use all the data`,false,`The first points are affected by storage, and the fit would be wrong.`],
  [`The slope of the line gives the skin factor directly`,false,`The slope gives permeability. Skin comes from the intercept.`]],
 `The semilog fit is only as good as the window. A lab such as this one lets you see the effect of each choice.`);
/* ---------------- M4 ---------------- */
{const CD=CDof(0.01,RT.phi,RT.ct,RT.h,RT.rw);
CK.m4q1=Q('m4',`In Lab 4 raise the storage coefficient ⟦C⟧ from 0.01 to 0.1 bbl/psi and keep the other defaults. What happens to the end of the storage period and to the level of the derivative plateau?`,
 `The end moves about ten times later and the plateau stays at the same height`,
 [[`The end moves about ten times later and the plateau rises ten times`,`The plateau equals ⟦70.6qB\\mu/(kh)⟧ and does not depend on ⟦C⟧.`],
  [`The end stays where it was and the plateau drops, because storage dilutes the response`,`Storage delays the end of its own effect in proportion to ⟦C⟧. The plateau is set by permeability.`],
  [`The end moves about three times later and the plateau stays the same`,`The time to end storage scales directly with ⟦C⟧, a factor of 10 here.`]],2,
 `Pure storage gives ⟦\\Delta p=qBt/24C⟧, and the transition ends at ⟦t_D/C_D\\approx60+3.5S⟧, so the time is proportional to ⟦C⟧.`,1);}
CK.m4q2=Q('m4',`On a log–log plot of Δp against time, the early data follow a straight line with unit slope. What does that tell you?`,
 `The well is storing and releasing fluid in the wellbore, so the formation is unseen`,
 [[`Radial flow has begun, and the slope of one is the log of the pressure drop`,`Radial flow appears as a flat derivative, not a unit slope on Δp.`],
  [`A fracture is present, because only fractured wells show a unit slope early in a test`,`A fracture gives half or quarter slopes. A unit slope is a wellbore effect.`],
  [`The reservoir boundary has been reached and the pressure rises linearly with time`,`A boundary gives a late-time trend. This unit slope appears at the start of the test.`]],3,
 `⟦\\Delta p=qBt/(24C)⟧ is a straight line through the origin, so it has slope one on log–log and the derivative lies on it too.`);
CK.m4q3=Q('m4',`Two wells have the same storage coefficient, but one has a skin of +8 and the other −2. Which one shows the higher hump in the derivative?`,
 `The well with skin +8, since ⟦C_De^{2S}⟧ grows with positive skin`,
 [[`The well with skin −2, because stimulation increases the storage effect`,`The hump grows with ⟦C_De^{2S}⟧, which is smaller when the skin is negative.`],
  [`Both look the same, because the storage coefficient is equal in the two wells`,`The combination ⟦C_De^{2S}⟧ governs the shape, so skin matters.`],
  [`Neither shows a hump, because skin removes the transition from storage`,`Skin changes the height and duration of the hump but does not remove it.`]],3,
 `Set the skin to −2 and then to 8 in Lab 4. The hump moves up and the end of storage moves to later times.`);
{const C=300*1.25*0.05/(24*12.5);
CK.m4n1=NUM('m4',`A test at ⟦q=300⟧ STB/D, ⟦B=1.25⟧ shows a unit slope with ⟦\\Delta p=12.5⟧ psi at ⟦t=0.05⟧ hr. What is the storage coefficient?`,`bbl/psi`,C,0.01,
 `Solve ⟦\\Delta p=qBt/(24C)⟧ for ⟦C⟧.`,
 `⟦C=qBt/(24\\Delta p)=300\\times1.25\\times0.05/(24\\times12.5)=${C.toFixed(4)}⟧ bbl/psi.`);}
CK.m4n2=NUM('m4',`Find the dimensionless storage ⟦C_D=0.8936C/(\\phi c_thr_w^2)⟧ for ⟦C=0.01⟧ bbl/psi, ⟦\\phi=0.19⟧, ⟦c_t=3.2\\times10^{-5}⟧ psi⁻¹, ⟦h=50⟧ ft and ⟦r_w=0.3⟧ ft.`,``,CDof(0.01,RT.phi,RT.ct,RT.h,RT.rw),0.01,
 `Be careful with the units: C in bbl/psi, h and r_w in ft, c_t in psi⁻¹.`,
 `⟦C_D=0.8936\\times0.01/(0.19\\times3.2\\times10^{-5}\\times50\\times0.09)=${f0(CDof(0.01,RT.phi,RT.ct,RT.h,RT.rw))}⟧.`);
{const pl=70.6*RT.q*RT.B*RT.mu/(74*RT.h);
CK.m4n3=LAB(NUM('m4',`In Lab 4 the defaults are k = 74 md, C = 0.01 bbl/psi, S = 2. What is the level of the derivative plateau, in psi?`,`psi`,pl,0.02,
 `The dashed horizontal line in the left plot marks the level. It equals ⟦70.6qB\\mu/(kh)⟧.`,
 `⟦70.6\\times409\\times1.35\\times1.9/(74\\times50)=${f1(pl)}⟧ psi. The derivative is the slope per natural-log cycle, which is ⟦m/2.303⟧.`));}
CK.m4s=MS('m4',`Which statements about wellbore storage are correct?`,
 [[`The wellbore fluid supplies the rate at first, so the formation rate starts at zero`,true,`Correct. The sandface rate builds up as storage is used.`],
  [`The coefficient is volume per psi of the fluid in the wellbore`,true,`Correct. ⟦C=V_wc_l⟧ for a liquid-filled hole.`],
  [`Higher storage delays the start of the semilog straight line`,true,`Correct. The delay is proportional to C.`],
  [`Storage affects the slope of the semilog line`,false,`It affects only early time and leaves the slope alone.`],
  [`Storage is larger for a well filled with gas than with a liquid, so it does not need correcting`,false,`Gas has a larger storage, and it has to be considered in the analysis.`]],
 `Storage hides the first minutes to hours of a test. Lab 4 shows how long the effect lasts.`);
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`In Lab 6 add gauge noise of 0.30 psi with the smoothing window at 0.05. What do you see, and what is the usual remedy?`,
 `The derivative scatters, and a window near 0.2 smooths it at the cost of some detail`,
 [[`The derivative stays smooth, because the derivative removes noise by differencing`,`Differencing amplifies noise. This is why a smoothing window is used.`],
  [`The derivative scatters, and lowering the window to zero removes all of the scatter`,`A window of zero takes the closest points, which gives the most noise.`],
  [`The pressure curve scatters but the derivative does not, since a ratio cancels the noise`,`The derivative is computed from nearby points, so it shows the scatter more strongly than the pressure does.`]],1,
 `A wider window averages more points. A very wide one rounds off real features, so values around 0.1 to 0.3 are typical.`,1);
CK.m5q2=Q('m5',`When you slide the data over a type curve, what does the horizontal shift give you?`,
 `The storage coefficient, from the ratio of dimensionless time to field time`,
 [[`The permeability, because the pressure scale lies along the horizontal axis`,`Permeability comes from the vertical (pressure) shift.`],
  [`The skin factor directly, because the log time axis holds the skin value`,`Skin comes from the curve you choose together with the storage match.`],
  [`The drainage area, because horizontal distance on the plot is an area`,`The axis is time, and the match does not give area in an infinite-acting test.`]],3,
 `Vertical shift fixes ⟦k⟧ through ⟦p_D/\\Delta p⟧, horizontal shift fixes ⟦C⟧ through ⟦(t_D/C_D)/t⟧, and the curve number gives ⟦C_De^{2S}⟧.`);
CK.m5q3=Q('m5',`Why do analysts plot the derivative alongside the pressure change?`,
 `Each flow regime has its own derivative signature, such as a plateau for radial flow`,
 [[`The derivative is smoother than the pressure, so it hides the noise in the data`,`The derivative is noisier, not smoother.`],
  [`The derivative removes the effect of skin from the data, so only k remains`,`Skin shifts the level of pressure but the derivative still shows the regimes.`],
  [`The derivative gives the permeability directly without any need for a pressure scale`,`The plateau height gives ⟦k⟧ with the known rate and properties, but it is the shape that identifies the regime.`]],3,
 `Storage gives unit slope, radial flow a plateau, a fracture ½ or ¼, and a closed boundary a rising trend. These are easy to see on the derivative.`);
{const k=141.2*2000*1.2*1.0*0.0042/60;
CK.m5n1=NUM('m5',`A pressure match gives ⟦p_D/\\Delta p=0.0042⟧ psi⁻¹ with ⟦q=2000⟧ STB/D, ⟦B=1.2⟧, ⟦\\mu=1.0⟧ cp and ⟦h=60⟧ ft. What is the permeability?`,`md`,k,0.01,
 `Use ⟦k=141.2qB\\mu(p_D/\\Delta p)/h⟧.`,
 `⟦k=141.2\\times2000\\times1.2\\times1.0\\times0.0042/60=${f1(k)}⟧ md.`);}
CK.m5n2=NUM('m5',`The best match is on the curve ⟦C_De^{2S}=300⟧ and the storage match gives ⟦C_D=150⟧. What is the skin factor?`,``,0.5*Math.log(300/150),0.02,
 `Use ⟦S=\\tfrac12\\ln(C_De^{2S}/C_D)⟧.`,
 `⟦S=0.5\\ln(300/150)=${(0.5*Math.log(2)).toFixed(3)}⟧.`);
{const t=TP1.t.slice(1),dp=TP1.p.slice(1).map(p=>4500-p),d=bourdet(t,dp,0.1);let b=0;for(let i=0;i<t.length-1;i++)if(Math.abs(t[i]-10)<Math.abs(t[b]-10))b=i;
CK.m5n3=LAB(NUM('m5',`In Lab 6 keep the window at 0.10 and noise at zero. Read the derivative at 10 hours.`,`psi`,d[b],0.03,
 `Set the "read at" slider to 10 hr. The value is in the readout under the plots.`,
 `The derivative at 10 hr is about ${f1(d[b])} psi (the point nearest to 10 hr).`));}
CK.m5s=MS('m5',`Which statements about type-curve matching are correct?`,
 [[`Matching works on a log–log plot because shifting along each axis is a multiplication`,true,`Correct. The shape does not change when the axes are scaled.`],
  [`The derivative adds information, because two curves must fit at once`,true,`Correct. This reduces the chance of a poor match.`],
  [`Several type curves can look alike, so extra data on shape help`,true,`Correct. The derivative separates them.`],
  [`A good match proves that the reservoir model is correct`,false,`A good match shows that the model can reproduce the data. Other models may do as well.`],
  [`The vertical shift gives skin factor`,false,`The vertical shift gives permeability.`]],
 `Lab 5 lets you slide the data and snap to the best match. Compare the permeability with the semilog result.`);
/* ---------------- M6 ---------------- */
CK.m6q1=Q('m6',`In Lab 7 change the outer boundary from closed to constant pressure. How does the derivative change at late time?`,
 `It turns down toward zero, since the boundary supplies fluid and pressure steadies`,
 [[`It turns up steeply, since the boundary stops the flow and pressure falls faster`,`That is the response of a closed boundary. A constant-pressure boundary behaves in the opposite way.`],
  [`It stays flat at the radial level, since the boundary has no effect on the derivative`,`The boundary is felt when the disturbance reaches it, and then the derivative changes.`],
  [`It becomes noisy, since the boundary adds random changes to the data`,`The model is smooth. The change in trend is a physical effect.`]],3,
 `A constant-pressure boundary (gas cap, aquifer) holds the pressure, so the drawdown levels out and the derivative falls.`,1);
CK.m6q2=Q('m6',`What does a late-time straight line of pressure against time (not log time) tell you?`,
 `Pseudosteady state in a closed volume, and the slope gives pore volume`,
 [[`Infinite-acting radial flow, and the slope gives permeability`,`Radial flow is a straight line against log time, not against time.`],
  [`A constant-pressure boundary, and the slope gives the aquifer size and strength`,`A constant-pressure boundary makes the pressure level off, not fall linearly.`],
  [`Wellbore storage, and the slope gives the storage coefficient`,`Storage appears at the start of a test and not at the end.`]],1,
 `⟦dp/dt=-0.23395\\,qB/(c_tV_p)⟧, so the pore volume follows from the measured slope.`);
CK.m6q3=Q('m6',`A drawdown test reaches a boundary. How does the derivative of a closed circle differ from that of a single sealing fault?`,
 `The closed circle climbs toward a unit slope; one fault doubles the plateau`,
 [[`Both give a unit slope, and they arrive at the same time in a test`,`A single fault doubles the plateau and then stays flat. Only a fully closed volume gives a unit slope.`],
  [`The closed circle gives a plateau twice as high and a fault gives a unit slope`,`These are reversed.`],
  [`Neither changes the derivative, because boundaries show only on the pressure`,`Boundaries show clearly in the derivative.`]],2,
 `A fault leaves half of the radial pattern, so the plateau doubles. A closed volume has no flow into it from beyond, so pressure falls in proportion to time.`);
{const re=2000,h=30,phi=0.15,PV=Math.PI*re*re*h*phi/5.615;
CK.m6n1=NUM('m6',`A well drains a circle of radius ⟦r_e=2000⟧ ft in a reservoir with ⟦h=30⟧ ft and ⟦\\phi=0.15⟧. What is the pore volume in bbl?`,`bbl`,PV,0.01,
 `⟦V_p=\\pi r_e^2h\\phi/5.615⟧.`,
 `⟦V_p=\\pi\\times2000^2\\times30\\times0.15/5.615=${f0(PV)}⟧ bbl, about ${f2(PV/1e6)} MMbbl.`);}
{const m=0.23395*500*1.2/(1e-5*2e6);
CK.m6n2=NUM('m6',`In pseudosteady state with ⟦q=500⟧ STB/D, ⟦B=1.2⟧, ⟦c_t=10^{-5}⟧ psi⁻¹ and a pore volume of ⟦2\\times10^6⟧ bbl, how fast does pressure fall?`,`psi/hr`,m,0.01,
 `⟦dp/dt=0.23395\\,qB/(c_tV_p)⟧ in psi/hr.`,
 `⟦0.23395\\times500\\times1.2/(10^{-5}\\times2\\times10^6)=${f2(m)}⟧ psi/hr.`);}
{const re=1275,PV=Math.PI*re*re*RT.h*RT.phi/5.615;
CK.m6n3=LAB(NUM('m6',`In Lab 7 keep the defaults (closed circle, ${f0(re)} ft). What pore volume does the lab report, in MMbbl?`,`MMbbl`,PV/1e6,0.02,
 `It is printed under the plots. It uses ⟦\\pi r_e^2h\\phi/5.615⟧ with h = 50 ft and φ = 0.19.`,
 `⟦V_p=\\pi\\times${re}^2\\times50\\times0.19/5.615=${f2(PV/1e6)}⟧ MMbbl, about ${f1(Math.PI*re*re/43560)} acres.`));}
CK.m6s=MS('m6',`Which statements about boundaries in a transient test are correct?`,
 [[`A closed boundary makes the derivative rise late in the test`,true,`Correct. The pressure falls faster than the log of time.`],
  [`A constant-pressure boundary makes the derivative fall`,true,`Correct. Fluid enters from the boundary and the pressure steadies.`],
  [`A test must run long enough to see the boundary before area can be found`,true,`Correct. Otherwise the pore volume is only a lower bound.`],
  [`A boundary changes the semilog slope in the early radial period`,false,`The early radial period is unaffected until the boundary is felt.`],
  [`A closed circle and a constant-pressure circle give the same late pressure`,false,`One keeps falling and the other levels out.`]],
 `Lab 7 compares the three models with the same data. Only one follows the late trend.`);
