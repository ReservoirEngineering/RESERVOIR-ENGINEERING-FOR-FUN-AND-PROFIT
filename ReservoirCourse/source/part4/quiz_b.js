/* ============ CHECKS: modules 7-12 and review ============ */
const _sched=(mode,S)=>mode==='single'?[[0,S.q1]]:mode==='bu'?[[0,S.q1],[S.t1,-S.q1]]:[[0,S.q1],[S.t1,S.q2-S.q1],[S.t2,S.q3-S.q2]];
const spP=(t,L,mode='steps',S={k:74,S:2,q1:400,q2:600,q3:0,t1:50,t2:100})=>{let s=0;for(const[tj,dq]of _sched(mode,S))if(t>tj){const tD=KF.tD(S.k,t-tj,RT.phi,RT.mu,RT.ct,RT.rw);s+=dq*(pDLine(tD,1)+S.S+(L>0?pDLine(tD,2*L/RT.rw):0))}return RT.pi-KF.dp(1,RT.B,RT.mu,S.k,RT.h)*s};
const fitBU=(t1,t2,tp=500)=>buFit(t1,t2,tp);
/* ---------------- M7 ---------------- */
{const w=1000,t=948*RT.phi*RT.mu*RT.ct*w*w/74;
CK.m7q1=Q('m7',`In Lab 8 choose "Rate, then shut in". How does superposition treat the shut-in at 50 hr?`,
 `The well keeps producing, and an equal injection starts at 50 hr`,
 [[`The rate is set to zero and the earlier pressure drop is erased`,`Superposition keeps the earlier production. Its effect continues to spread.`],
  [`The pressure is reset to the initial pressure at 50 hr and a new test starts`,`The reservoir remembers the production. The pressure does not return instantly.`],
  [`The reservoir switches to a different model after 50 hr, with a new permeability`,`The same model is used. Only the rate history changes.`]],0,
 `The sum of a producing well and an equal injector gives zero net rate. Pressure at any time is the sum of the two responses.`,1);}
CK.m7q2=Q('m7',`A sealing fault lies a distance ⟦L⟧ from the well. How does the well pressure behave once the disturbance has reached the fault and returned?`,
 `The semilog slope doubles, as if an image well produced on the far side`,
 [[`The semilog slope halves, since the fault blocks half the reservoir from the flow`,`Blocking flow forces more drawdown, so the slope grows.`],
  [`The pressure stops falling, since the fault supports the pressure`,`A sealing fault gives no support. A constant-pressure boundary does that.`],
  [`The slope stays the same but the line shifts by the skin of the fault`,`A fault changes the slope, not the intercept alone.`]],1,
 `The image well sits at ⟦2L⟧ from the real one. Its effect arrives when ⟦r_{inv}\\approx2L⟧.`);
CK.m7q3=Q('m7',`Which condition is needed to add the responses of separate rate changes?`,
 `The flow equation must be linear, with constant fluid and rock properties`,
 [[`The rates must all be equal, so that each pulse has the same size`,`Rates can differ. Each is a separate term in the sum.`],
  [`The well must be in a closed reservoir, so that pressures do not drift`,`Superposition works in an infinite reservoir, and with boundaries when the images are included.`],
  [`The skin must be zero, so that the sandface rate matches the surface rate`,`Skin is simply a constant in each term, and superposition can include it.`]],2,
 `Doubling the rate doubles the pressure drop only when the equation is linear.`);
CK.m7n1=NUM('m7',`A sealing fault is ⟦L=500⟧ ft from a well in a reservoir with ⟦k=74⟧ md, ⟦\\phi=0.19⟧, ⟦\\mu=1.9⟧ cp, ⟦c_t=3.2\\times10^{-5}⟧ psi⁻¹. About when is the fault first felt (⟦r_{inv}=2L⟧)?`,`hr`,948*RT.phi*RT.mu*RT.ct*1e6/74,0.01,
 `The image is at ⟦2L=1{,}000⟧ ft. Solve ⟦r_{inv}=\\sqrt{kt/(948\\phi\\mu c_t)}⟧ for t.`,
 `⟦t=948\\times0.19\\times1.9\\times3.2\\times10^{-5}\\times1000^2/74=${f0(948*RT.phi*RT.mu*RT.ct*1e6/74)}⟧ hr.`);
{const L=0.01217*Math.sqrt(74*40/(RT.phi*RT.mu*RT.ct));
CK.m7n2=NUM('m7',`On a semilog plot the early and late straight lines of a buildup intersect at ⟦t_x=40⟧ hr, with ⟦k=74⟧ md and the properties of the lab (⟦\\phi=0.19⟧, ⟦\\mu=1.9⟧, ⟦c_t=3.2\\times10^{-5}⟧). Estimate the fault distance.`,`ft`,L,0.02,
 `Use the intersection-time relation ⟦L=0.01217\\sqrt{k\\,t_x/(\\phi\\mu c_t)}⟧ with ⟦t_x⟧ in hours.`,
 `⟦L=0.01217\\sqrt{74\\times40/(0.19\\times1.9\\times3.2\\times10^{-5})}=${f0(L)}⟧ ft.`);}
{const v=spP(300,0);
CK.m7n3=LAB(NUM('m7',`In Lab 8 choose "Three rates" with the defaults (k = 74 md, S = 2, rates 400, 600 and 0 STB/D, changes at 50 and 100 hr, no fault). What is the pressure at 300 hr?`,`psia`,v,0.003,
 `The readout under the plots gives the value at 300 hr.`,
 `Superposition of three rate steps gives ${f1(v)} psia at 300 hr. With a fault 500 ft away it would be ${f1(spP(300,500))} psia.`));}
CK.m7s=MS('m7',`Which statements about superposition and images are correct?`,
 [[`A variable-rate test is the sum of single-rate responses started at each rate change`,true,`Correct. Each change adds a pulse.`],
  [`A sealing fault is modelled by an image well of the same rate at twice the fault distance`,true,`Correct. The two wells make the flow across the fault zero.`],
  [`A constant-pressure boundary is modelled by an image of opposite sign`,true,`Correct. An injector of the same rate holds the pressure fixed.`],
  [`The sum can be used for any rate history, even if the fluid properties change with pressure`,false,`The sum requires linear equations, so large property changes break it.`],
  [`An image well changes the early-time pressure at the well`,false,`The image acts only after the disturbance has gone to it and returned.`]],
 `Superposition builds complex histories out of one simple response.`);
/* ---------------- M8 ---------------- */
{const R=buRadial(),t1=+R.t1.toPrecision(3),t2=+R.t2.toPrecision(3),g=fitBU(t1,t2),w=fitBU(5,100),e=fitBU(0.01,0.3);
CK.m8q1=Q('m8',`In Lab 9, press "Includes the late bend" (window 5 to 100 hr, Horner plot). How does the permeability compare with the radial-flow window?`,
 `It rises from about ${f0(g.k)} md to about ${f0(w.k)} md, since late points bend`,
 [[`It falls to about ${f0(0.8*g.k)} md, since more points average out the noise`,`The data are smooth. The change comes from physics, not noise.`],
  [`It stays at ${f0(g.k)} md, since the Horner line is a property of the data`,`The line fitted depends on the window, and later points no longer follow it.`],
  [`It becomes negative, since the late slope reverses in sign after the boundary`,`The slope keeps its sign. It becomes smaller, which raises k.`]],0,
 `Boundary effects flatten the late buildup, so the fitted slope shrinks and the apparent ⟦k⟧ rises (${f1(g.m)} to ${f1(w.m)} psi/cycle). The derivative has already left its plateau there.`,1);
CK.m8q2=Q('m8',`What does extrapolating the Horner line to a ratio of 1 give?`,
 `The pressure ⟦p^*⟧, which equals initial pressure only in an infinite reservoir`,
 [[`The average reservoir pressure, whatever the boundaries are in this reservoir`,`The average pressure needs a correction when boundaries are felt.`],
  [`The flowing pressure at the instant of shut-in, ⟦p_{wf}⟧, read from the line`,`The ratio of 1 corresponds to infinite shut-in time, not zero.`],
  [`The skin factor, read from the vertical position of the line on the plot`,`Skin uses the pressure at 1 hr and the slope, not the extrapolated value.`]],2,
 `A ratio of 1 means ⟦\\Delta t\\to\\infty⟧.`);
CK.m8q3=Q('m8',`Why is the derivative plotted against the equivalent time ⟦t_a=t_p\\Delta t/(t_p+\\Delta t)⟧ the right one to compare with the Horner slope?`,
 `In radial flow it is exactly flat, at the Horner slope divided by 2.303`,
 [[`Equivalent time removes wellbore storage, so the early data are clean`,`Storage is still present and shows in the early data.`],
  [`Equivalent time doubles the length of the test, so more data are available`,`It is a transform of the same data.`],
  [`Equivalent time is needed only when the rate before shut-in was constant`,`The transform uses the producing time, and it matters most when Δt is not small against that time.`]],3,
 `For ⟦\\Delta t\\ll t_p⟧, ⟦t_a\\approx\\Delta t⟧. For longer shut-in the derivative on Δt droops by the factor ⟦t_p/(t_p+\\Delta t)⟧, but the derivative on ⟦t_a⟧ stays at ⟦70.6qB\\mu/(kh)⟧.`);
CK.m8q4=Q('m8',`On the log–log plot of a buildup, which part of the derivative do you use to choose the points for the Horner line?`,
 `The flat part, after the early hump and before any late bend`,
 [[`The unit-slope part at the start, where Δp and Δp′ lie on one line`,`That is wellbore storage. The points there are not radial flow.`],
  [`The peak of the early hump, where the derivative is largest of all`,`The peak is the end of the storage transition. The derivative is still falling toward the plateau.`],
  [`The last few points, since a line can be drawn through any few points`,`A line through a few points says nothing about the flow regime. Late points are often bent by boundaries.`]],2,
 `A flat derivative, at a dimensionless value of 0.5, means pressure is linear in ⟦\\ln t⟧, which is what the Horner line assumes. In Lab 9 the flat stretch is ${f1(R.level)} psi, from about ${f1(R.t1)} to ${f0(R.t2)} hr.`,1);
{const k=162.6*300*0.9*1.3/(35*45);
CK.m8n1=NUM('m8',`A Horner slope is ⟦m=35⟧ psi/cycle at ⟦q=300⟧ STB/D, ⟦\\mu=0.9⟧ cp, ⟦B=1.3⟧ and ⟦h=45⟧ ft. Find the permeability.`,`md`,k,0.01,
 `⟦k=162.6qB\\mu/(mh)⟧.`,
 `⟦k=162.6\\times300\\times1.3\\times0.9/(35\\times45)=${f1(k)}⟧ md.`);}
CK.m8n2=NUM('m8',`A well produced 12,000 STB before shut-in and its last stable rate was 500 STB/D. What producing time ⟦t_p=N_p/q⟧ do you use, in hours?`,`hr`,12000/500*24,0.01,
 `Divide cumulative oil by the rate, then convert days to hours.`,
 `⟦t_p=12000/500=24⟧ days, which is ${24*24} hr.`);
{const k=70.6*300*1.3*0.9/(45*25);
CK.m8n4=NUM('m8',`The derivative on equivalent time is flat at ⟦\\Delta p'=25⟧ psi in the radial-flow window. The well made ⟦q=300⟧ STB/D with ⟦\\mu=0.9⟧ cp, ⟦B=1.3⟧ and ⟦h=45⟧ ft. Find the permeability without drawing the Horner line.`,`md`,k,0.01,
 `The Horner slope in psi per log cycle is 2.303 times the flat derivative level.`,
 `⟦m=2.303\\times25=57.6⟧ psi/cycle, so ⟦k=162.6qB\\mu/(mh)=70.6qB\\mu/(h\\,\\Delta p')=${f1(k)}⟧ md.`);}
CK.m8n3=LAB(NUM('m8',`In Lab 9 press "Snap to radial flow" (Horner plot, ⟦t_p=500⟧). What permeability does the lab report?`,`md`,g.k,0.02,
 `The value is in the readout under the plots.`,
 `The window gives ⟦m=${f1(g.m)}⟧ psi/cycle and ⟦k=${f1(g.k)}⟧ md, with ⟦S=${f2(g.S)}⟧ and ⟦p^*=${f1(g.ps)}⟧ psia.`));
CK.m8s=MS('m8',`Which statements about buildup analysis are correct?`,
 [[`The Horner plot uses the ratio ⟦(t_p+\\Delta t)/\\Delta t⟧ to account for the production history`,true,`Correct. It treats the buildup as a superposition.`],
  [`The MDH plot is a good approximation when ⟦\\Delta t\\ll t_p⟧`,true,`Correct. The ratio is then close to ⟦t_p/\\Delta t⟧.`],
  [`The points for the Horner line come from the flat part of the derivative plot`,true,`Correct. A flat derivative is radial flow, and the line assumes radial flow.`],
  [`The Horner slope gives skin directly`,false,`The slope gives permeability. Skin comes from the pressure at 1 hr on the line.`],
  [`Three or four late points that fall on a line confirm radial flow`,false,`A few points can be fitted by a line whatever the regime. The derivative plot is the check.`]],
 `Lab 9 shows the derivative on Δt and on equivalent time next to the Horner or MDH plot.`);
}
/* ---------------- M9 ---------------- */
{const FZ_=FZ,tI=(xf,k)=>2*FZ_.phi*FZ_.mu*FZ_.ct*xf*xf/(0.0002637*k);
CK.m9q1=Q('m9',`In Lab 10 double the half-length from 250 ft to 500 ft with the other defaults. What happens to the time at which radial flow begins?`,
 `It is about four times later, ${fmtDur(tI(250,0.5))} becoming ${fmtDur(tI(500,0.5))}, as ⟦t\\propto x_f^2⟧`,
 [[`It is about twice as late, since the time scales with the half-length alone`,`The time scales with the area ⟦x_f^2⟧, so doubling gives a factor four.`],
  [`It is unchanged, since radial flow depends only on the permeability of the rock`,`The fracture length sets the size of the region the flow must cross.`],
  [`It is four times earlier, since a longer fracture drains faster and sooner`,`A longer fracture delays the radial regime because the flow must reach farther.`]],0,
 `⟦t_{Dxf}\\gtrsim2⟧ gives ⟦t=2\\phi\\mu c_tx_f^2/(0.0002637k)⟧.`,1);}
CK.m9q2=Q('m9',`A test shows a derivative with slope ¼ at early time and ½ later. What does this indicate?`,
 `A finite-conductivity fracture, with bilinear flow then linear flow`,
 [[`A closed boundary, whose first sign on the derivative is a quarter slope`,`A closed boundary gives a late rise to unit slope.`],
  [`Wellbore storage, whose slope is one-quarter at the very start of the test`,`Storage gives unit slope.`],
  [`Dual porosity, whose slopes are one-half and one-quarter in turn`,`Dual porosity gives a dip in the derivative, not slopes.`]],1,
 `Bilinear flow (¼) takes place in the fracture and the formation together. Linear flow (½) follows when the fracture acts as a highly conductive plane.`);
CK.m9q3=Q('m9',`A well completed over only a short part of a thick zone shows a derivative that falls with slope −½. Which flow regime is this?`,
 `Spherical flow around limited entry, where Δp varies with ⟦1/\\sqrt{\\Delta t}⟧`,
 [[`Linear flow into a fracture, where the slope of the derivative is positive`,`Linear flow rises with slope +½.`],
  [`Radial flow in a damaged zone, where the derivative is flat on the plot`,`Radial flow gives a plateau.`],
  [`Bilinear flow in a fracture, where the slope of the derivative is one-quarter`,`Bilinear flow has slope +¼ and occurs in a fractured well.`]],2,
 `⟦\\Delta p=a-m/\\sqrt{\\Delta t}⟧, with ⟦m=2453qB\\mu\\sqrt{\\phi\\mu c_t}/k_s^{3/2}⟧.`);
{const Sg=-Math.log(100/(2.015*0.3));
CK.m9n1=NUM('m9',`A fracture of half-length ⟦x_f=100⟧ ft, treated as infinite conductivity, in a well with ⟦r_w=0.3⟧ ft. What is the geometrical skin ⟦S_G=-\\ln[x_f/(2.015r_w)]⟧?`,``,Sg,0.02,
 `Evaluate the logarithm of ⟦100/(2.015\\times0.3)⟧ and change its sign.`,
 `⟦S_G=-\\ln(100/0.6045)=${f2(Sg)}⟧. The fracture acts like a larger wellbore of radius ⟦x_f/2.015=${f1(100/2.015)}⟧ ft.`);}
CK.m9n2=NUM('m9',`Find the dimensionless fracture conductivity ⟦F_{CD}=k_fw_f/(kx_f)⟧ for ⟦k_fw_f=2{,}000⟧ md·ft, ⟦k=0.1⟧ md and ⟦x_f=400⟧ ft.`,``,2000/(0.1*400),0.01,
 `Divide the conductivity by the product of permeability and half-length.`,
 `⟦F_{CD}=2000/(0.1\\times400)=50⟧. Above about 30 the fracture behaves as infinite conductivity.`);
{const Sg=-Math.log(250/(2.015*FZ.rw));
CK.m9n3=LAB(NUM('m9',`In Lab 10 keep the defaults (half-length 250 ft, infinite-conductivity model). What geometrical skin does the lab report?`,``,Sg,0.02,
 `It is printed under the plots, and it uses ⟦x_f/2.015⟧ for the infinite-conductivity model.`,
 `⟦S_G=-\\ln(250/(2.015\\times0.3))=${f2(Sg)}⟧.`));}
CK.m9s=MS('m9',`Which statements about well models are correct?`,
 [[`A half slope on the derivative signals linear flow`,true,`Correct. The derivative is half of the pressure change.`],
  [`A negative geometrical skin from a fracture means the well produces more than a plain well`,true,`Correct. The fracture behaves like an enlarged wellbore.`],
  [`A horizontal well may show radial, linear and then radial flow again`,true,`Correct. Each regime has its own signature.`],
  [`A quarter slope on the derivative indicates a closed boundary`,false,`A closed boundary gives unit slope at late time.`],
  [`Limited entry gives a positive slope on the derivative`,false,`Spherical flow shows a falling derivative.`]],
 `A flow regime is a geometry, and each geometry has a slope on the diagnostic plot.`);
/* ---------------- M10 ---------------- */
{const mn=(w,l)=>{let m=9;for(const t of lgs(1,1e9,90))m=Math.min(m,dpdWell(t,{omega:w,lam:Math.pow(10,l)}));return m};const a=mn(0.05,-6),b=mn(0.005,-6);
CK.m10q1=Q('m10',`In Lab 11 lower the storativity ratio ω from 0.05 to 0.005 and keep λ. What happens to the dip in the derivative?`,
 `It gets deeper, from about ${f2(a)} down to about ${f2(b)}, as fractures hold less`,
 [[`It gets shallower, rising toward 0.5, since less storage is in the fractures`,`A smaller ω means a larger matrix share, which makes the dip deeper.`],
  [`It moves much later but keeps its depth, since ω alone sets the time of the dip`,`The time is set by λ. Depth is set by ω.`],
  [`It disappears, since ω below 0.01 removes the matrix from the system`,`The matrix is still there and the dip grows.`]],0,
 `The two semilog lines are separated by ⟦\\tfrac12\\ln(1/\\omega)⟧.`,1);}
CK.m10q2=Q('m10',`Which parameter controls when the dip appears in a dual-porosity derivative?`,
 `The interporosity coefficient ⟦\\lambda⟧, since a larger value gives earlier exchange`,
 [[`The storativity ratio ⟦\\omega⟧, since it gives the time at which exchange starts`,`ω sets the depth. λ sets the timing.`],
  [`The wellbore storage ⟦C_D⟧, since the dip is a storage effect in the well`,`Storage can hide the dip but does not cause it.`],
  [`The skin factor, since the skin sets the time of the plateau in the test`,`Skin does not control the timing of the dip.`]],1,
 `The minimum falls near ⟦t_D\\approx(\\omega/\\lambda)\\ln(1/\\omega)⟧ for small ω, so the time scales with 1/λ.`);
CK.m10q3=Q('m10',`For gas at about 2,400 psia, why is the pressure itself a poor variable in the diffusion equation?`,
 `The product ⟦\\mu z⟧ changes with pressure, so the equation is not linear in p`,
 [[`Gas has zero compressibility, so a pressure change does not diffuse in it`,`Gas is highly compressible, and its compressibility changes with pressure.`],
  [`Gas flows at a constant pressure, so p has no variation in the reservoir`,`The pressure varies strongly near the well.`],
  [`Pseudopressure is needed only for the semilog plot, not for the equation itself`,`The equation itself contains the pressure dependence of μ and z.`]],3,
 `⟦m(p)=\\int2p/(\\mu z)\\,dp⟧ absorbs that dependence.`);
CK.m10n1=NUM('m10',`Find the vertical separation between the two parallel semilog lines of a dual-porosity test, ⟦\\tfrac12\\ln(1/\\omega)⟧ in ⟦p_D⟧, for ⟦\\omega=0.02⟧.`,``,0.5*Math.log(50),0.02,
 `Take the natural logarithm of ⟦1/0.02⟧ and halve it.`,
 `⟦0.5\\ln(50)=${(0.5*Math.log(50)).toFixed(3)}⟧.`);
CK.m10n2=NUM('m10',`The fractures hold ⟦\\phi Vc_t=2\\times10^{-7}⟧ and the matrix ⟦9.8\\times10^{-6}⟧ (same units). What is ⟦\\omega⟧?`,``,2e-7/(2e-7+9.8e-6),0.01,
 `⟦\\omega=(\\phi Vc_t)_f/[(\\phi Vc_t)_f+(\\phi Vc_t)_m]⟧.`,
 `⟦\\omega=2\\times10^{-7}/(1.0\\times10^{-5})=0.02⟧.`);
{const d=(mOfP(2400)-mOfP(800))/1e6;
CK.m10n3=LAB(NUM('m10',`In Lab 12 keep the reservoir pressure at 2,400 psia. The lab uses a drawdown to one third of ⟦p_r⟧ (800 psia). What is the pseudopressure difference ⟦m(p_r)-m(800)⟧ in millions of psi²/cP?`,`10⁶ psi²/cP`,d,0.02,
 `The value ⟦m(p_r)⟧ is printed in the readout. The difference needs ⟦m(800)⟧ too, which you can read by setting the pressure to 800 psia.`,
 `⟦m(2400)=${f1(mOfP(2400)/1e6)}\\times10^6⟧ and ⟦m(800)=${f1(mOfP(800)/1e6)}\\times10^6⟧, so ⟦\\Delta m=${f1(d)}\\times10^6⟧ psi²/cP.`));}
CK.m10s=MS('m10',`Which statements about dual porosity and gas are correct?`,
 [[`Dual-porosity behaviour shows as a dip in the derivative between two radial-flow plateaus`,true,`Correct. Both plateaus lie at the same level.`],
  [`The p² method is usable at moderate pressure, where ⟦\\mu z⟧ is nearly constant`,true,`Correct. It is a common approximation.`],
  [`Pseudopressure works over the whole pressure range`,true,`Correct. It handles the variation of ⟦\\mu z⟧.`],
  [`The pressure form is accurate at 800 psia, for the same reason as at high pressure`,false,`The variation of ⟦\\mu z⟧ is largest at low pressure.`],
  [`The dip in the derivative is caused by wellbore storage`,false,`It is caused by exchange between matrix and fractures.`]],
 `Lab 11 and Lab 12 show how structure and fluid properties change the diffusion equation.`);
/* ---------------- M11 ---------------- */
const iprRate=(pr,pb,J,pw)=>{const V=x=>1-0.2*x-0.8*x*x;return pw>=pb?J*(pr-pw):J*(pr-pb)+J*pb/1.8*V(pw/pb)};
{const J=900/(3500-2800),a=iprRate(3500,2500,J,1500),l=J*(3500-1500);
CK.m11q1=Q('m11',`In Lab 13 keep the defaults and read the rate at ⟦p_{wf}=1{,}500⟧ psia. How does it compare with a constant productivity index?`,
 `It is about ${f0(a)} STB/D, below the ${f0(l)} STB/D of a straight line`,
 [[`It is about ${f0(l)} STB/D, the same as a straight line, since the PI belongs to the well`,`Below the bubble point the PI falls as gas comes out of solution.`],
  [`It is about ${f0(1.2*l)} STB/D, above a straight line, since gas helps push the oil along`,`The gas takes up pore space and reduces oil relative permeability, so the rate is lower.`],
  [`It is zero, since no oil flows below the bubble point in a well like this`,`Oil keeps flowing. The rate is lower than for a straight line.`]],0,
 `Vogel's curve bends the IPR toward the pressure axis below ⟦p_b⟧.`,1);}
{const R=cnFit(GDATA.carmen.q,GDATA.carmen.pw.map(p=>GDATA.carmen.pr**2-p*p)),aof=R.C*Math.pow(GDATA.carmen.pr**2-14.7**2,R.n);
CK.m11q2=Q('m11',`In Lab 14 pick the isochronal test. Where does the extended-flow point fall relative to the line through the short-period points?`,
 `Above the line, since stabilised flow needs a larger ⟦p^2⟧ drop for the rate`,
 [[`On the line, because the same C and n describe all the points in the test`,`The short-period C is not the stabilised value, and that is why the extended point is needed.`],
  [`Below the line, because the well produces better after a long time on flow`,`The drawdown grows with time, so the stabilised point needs more drop, not less.`],
  [`Far from the line, because the extended flow comes from another well`,`It is the same well flowing for a longer time.`]],1,
 `The slope n is taken from the short periods and C is corrected with the extended point.`,1);}
CK.m11q3=Q('m11',`Why do the C and n of a deliverability test need the flow periods to be stabilised or corrected?`,
 `A short test sees a growing drainage radius, so early deliverability is optimistic`,
 [[`Gas flows only after a long time, so short tests show nothing useful about it`,`Gas flows immediately.`],
  [`The pressure gauge needs time to warm up before the readings become reliable`,`This is not the physical reason.`],
  [`C and n are properties of the fluid and do not depend on the time of flow`,`They depend on the rock, the skin and the time of flow.`]],2,
 `Stabilisation brings the drainage area to its limit, and the isochronal test estimates this effect.`);
CK.m11n1=NUM('m11',`A well tested at ⟦q=600⟧ STB/D with ⟦\\bar p_r=3{,}000⟧ and ⟦p_{wf}=2{,}000⟧ psia, all above the bubble point. What is the productivity index?`,`STB/D/psi`,0.6,0.01,
 `⟦PI=q/(\\bar p_r-p_{wf})⟧.`,
 `⟦PI=600/1000=0.60⟧ STB/D/psi.`);
{const J=0.00708*20*40/(1.2*1.25*(Math.log(745/0.3)-0.75+0));
CK.m11n2=NUM('m11',`Find the Darcy PI for ⟦k=20⟧ md, ⟦h=40⟧ ft, ⟦\\mu=1.2⟧ cp, ⟦B=1.25⟧, ⟦r_e=745⟧ ft, ⟦r_w=0.3⟧ ft and ⟦S=0⟧.`,`STB/D/psi`,J,0.01,
 `⟦PI=0.00708kh/\\{\\mu B[\\ln(r_e/r_w)-0.75+S]\\}⟧.`,
 `⟦PI=0.00708\\times20\\times40/(1.2\\times1.25\\times[\\ln(745/0.3)-0.75])=${J.toFixed(3)}⟧.`);}
{const R=cnFit(GDATA.carmen.q,GDATA.carmen.pw.map(p=>GDATA.carmen.pr**2-p*p)),aof=R.C*Math.pow(GDATA.carmen.pr**2-14.7**2,R.n);
CK.m11n3=LAB(NUM('m11',`In Lab 14 choose Carmen 11-1 with the least-squares fit. What absolute open flow does the lab report, in Mscf/D?`,`Mscf/D`,aof,0.02,
 `The value is printed under the plots. It uses ⟦C(\\bar p_r^2-14.7^2)^n⟧.`,
 `⟦n=${R.n.toFixed(3)}⟧, ⟦C=${R.C.toFixed(4)}⟧, so ⟦q_{AOF}=${f0(aof)}⟧ Mscf/D.`));}
CK.m11s=MS('m11',`Which statements about inflow and deliverability are correct?`,
 [[`The IPR is a straight line above the bubble point for oil`,true,`Correct. The PI is constant.`],
  [`Vogel's curve describes the rate below the bubble point`,true,`Correct. It bends the line.`],
  [`The AOF is the rate extrapolated to atmospheric pressure at the sandface`,true,`Correct. It is an extrapolation.`],
  [`The back-pressure exponent n of a gas well lies between 1 and 2`,false,`It lies between 0.5 and 1.`],
  [`A well test at a single rate is enough to define both C and n`,false,`Two unknowns need at least two rates.`]],
 `Labs 13 and 14 show the oil and gas forms of the inflow relation.`);
/* ---------------- M12 ---------------- */
{const PV=r=>Math.PI*(r*r-0.09)*40*0.18/5.615,N=r=>PV(r)*1.2e-5*1500/1.25;
CK.m12q1=Q('m12',`In Lab 15 double the drainage radius from 1,000 ft to 2,000 ft with the other defaults. What happens to the oil the well can produce?`,
 `It becomes about four times larger, ${f0(N(1000))} STB becoming ${f0(N(2000))} STB`,
 [[`It doubles, since the radius of the drainage area doubles`,`The volume follows the area, which is the radius squared.`],
  [`It does not change, since the rate is set by permeability alone`,`The rate scale depends on permeability, but the total depends on the volume.`],
  [`It falls, since a larger area means a lower pressure drop here`,`The drawdown is fixed in this lab.`]],0,
 `⟦N_{pi}=c_tV_p\\Delta p/B⟧ with ⟦V_p\\propto r_e^2⟧.`,1);}
CK.m12q2=Q('m12',`Why does a well at constant bottomhole pressure show an exponential decline late in its life?`,
 `Once the boundary is felt, the whole area depletes and rate follows average drawdown`,
 [[`The viscosity of the oil rises as the reservoir depletes, which makes each barrel harder to move`,`This can occur but is not the cause of the decline in a depletion model.`],
  [`The well is gradually plugging, so its skin grows exponentially with time`,`Skin is fixed in the model.`],
  [`The rate is held constant by choking, so the pressure follows an exponential in time`,`The pressure is held constant. The rate declines.`]],1,
 `In boundary-dominated flow the rate satisfies ⟦dq/dt\\propto-q⟧.`);
CK.m12q3=Q('m12',`What is the purpose of rate-normalised pressure ⟦(p_i-p_{wf})/q⟧ and material-balance time ⟦N_p/q⟧?`,
 `They turn a variable-rate history into an equivalent constant-rate response`,
 [[`They remove the effect of the reservoir boundary from the data being analysed`,`Boundary effects stay in the data.`],
  [`They make the units dimensionless without any need for reservoir properties`,`The properties are needed to give the data meaning.`],
  [`They give the permeability directly without needing any type curve or line`,`A type curve or a straight line is still needed.`]],2,
 `Material-balance time accounts for the decline of the rate during depletion.`);
{const q=1000*Math.exp(-0.002*500);
CK.m12n1=NUM('m12',`A well declines exponentially from ⟦q_i=1{,}000⟧ STB/D with ⟦D=0.002⟧ per day. What is the rate after 500 days?`,`STB/D`,q,0.01,
 `⟦q=q_ie^{-Dt}⟧.`,
 `⟦q=1000\\,e^{-0.002\\times500}=${f0(q)}⟧ STB/D.`);}
{const PV=Math.PI*(1500**2-0.09)*30*0.2/5.615,N=PV*1e-5*2000/1.2;
CK.m12n2=NUM('m12',`A well drains a circle of radius 1,500 ft with ⟦h=30⟧ ft, ⟦\\phi=0.20⟧, ⟦c_t=10^{-5}⟧ psi⁻¹ and ⟦B=1.2⟧, with a drawdown of 2,000 psi. How much oil can it deliver (⟦c_tV_p\\Delta p/B⟧), in STB?`,`STB`,N,0.01,
 `First find the pore volume in bbl, then multiply by ⟦c_t\\Delta p/B⟧.`,
 `⟦V_p=\\pi\\times1500^2\\times30\\times0.2/5.615=${f0(PV)}⟧ bbl, so ⟦N=${f0(N)}⟧ STB.`);}
{const PV=Math.PI*(1000**2-0.09)*40*0.18/5.615,N=PV*1.2e-5*1500/1.25;
CK.m12n3=LAB(NUM('m12',`In Lab 15 keep the defaults (r_e = 1,000 ft, k = 50 md, h = 40 ft, drawdown 1,500 psi). What is the producible oil ⟦N_{pi}⟧ in STB?`,`STB`,N,0.02,
 `The lab prints it under the plots.`,
 `⟦N_{pi}=c_tV_p\\Delta p/B=${f0(N)}⟧ STB, from ${f2(PV/1e6)} MMbbl of pore volume.`));}
CK.m12s=MS('m12',`Which statements about rate-transient analysis are correct?`,
 [[`The early part of a decline curve is transient and the late part is boundary-dominated`,true,`Correct. The two parts need different models.`],
  [`A type curve collapses decline data from different wells onto one shape`,true,`Correct. Dimensionless variables remove well-specific values.`],
  [`The area of drainage can be found from the late rate decline`,true,`Correct. The decline relates to the pore volume.`],
  [`The early exponential decline is the transient period`,false,`The exponential form belongs to boundary-dominated flow.`],
  [`Rate analysis needs no pressure data`,false,`It needs the pressure drop.`]],
 `Lab 15 shows the decline curve family and the forecast.`);
/* ---------------- Review ---------------- */
CK.rev1=NUM('rev',`A disturbance spreads through a reservoir with ⟦k=30⟧ md, ⟦\\phi=0.15⟧, ⟦\\mu=1.2⟧ cp and ⟦c_t=1.5\\times10^{-5}⟧ psi⁻¹. What is the radius of investigation after 48 hr?`,`ft`,rI(30,48,0.15,1.2,1.5e-5),0.01,
 `⟦r_{inv}=\\sqrt{kt/(948\\phi\\mu c_t)}⟧.`,
 `⟦r_{inv}=${f0(rI(30,48,0.15,1.2,1.5e-5))}⟧ ft.`);
CK.rev2=NUM('rev',`A drawdown at ⟦q=250⟧ STB/D, ⟦B=1.3⟧, ⟦\\mu=2⟧ cp, ⟦h=25⟧ ft has a semilog slope of 80 psi/cycle. What is ⟦k⟧?`,`md`,162.6*250*1.3*2/(80*25),0.01,
 `⟦k=162.6qB\\mu/(mh)⟧.`,
 `⟦k=${f1(162.6*250*1.3*2/(80*25))}⟧ md.`);
CK.rev3=Q('rev',`A drawdown derivative is flat, then doubles to a second flat level and stays there. What is the best interpretation?`,
 `A single sealing fault, which doubles the radial plateau`,
 [[`A closed circle, which gives a unit slope at late time`,`A closed circle does not give a second plateau.`],
  [`A constant-pressure boundary, which makes the derivative drop`,`That boundary lowers the derivative.`],
  [`Wellbore storage, which gives a unit slope at the start`,`Storage appears at the start and not as a second plateau.`]],1,
 `Doubling of the slope is the mark of one linear sealing boundary.`);
CK.rev4=NUM('rev',`Find the Horner producing time for ⟦N_p=30{,}000⟧ STB at the last rate of 400 STB/D, in hours.`,`hr`,30000/400*24,0.01,
 `⟦t_p=N_p/q⟧ in days, then multiply by 24.`,
 `⟦t_p=75⟧ days, which is 1,800 hr.`);
{const R=cnFit(GDATA.carmen.q,GDATA.carmen.pw.map(p=>GDATA.carmen.pr**2-p*p)),q=R.C*Math.pow(GDATA.carmen.pr**2-1500**2,R.n);
CK.rev5=NUM('rev',`Using the Carmen 11-1 fit (⟦\\bar p_r=2{,}204⟧ psia), what rate does the C and n relation give at ⟦p_{wf}=1{,}500⟧ psia?`,`Mscf/D`,q,0.02,
 `⟦q=C(\\bar p_r^2-p_{wf}^2)^n⟧ with C and n from the least-squares fit.`,
 `⟦q=${f0(q)}⟧ Mscf/D.`);}
CK.rev6=Q('rev',`A derivative shows slope ½ at early time and then a plateau. Which model fits best?`,
 `A well with an infinite-conductivity fracture, then radial flow`,
 [[`A well with storage and a skin, followed by a closed boundary at late time`,`Storage gives a unit slope, not a half slope.`],
  [`A dual-porosity reservoir with a small ω, shown by a dip`,`Dual porosity gives a dip and not a half slope.`],
  [`A horizontal well with limited entry and a falling derivative`,`Limited entry gives a falling derivative with slope −½.`]],2,
 `A half slope is linear flow, and a plateau is radial flow.`);
{const q=vogel(1500,3000,1500);
CK.rev7=NUM('rev',`A well has ⟦q_{max}=1{,}500⟧ STB/D, ⟦p_r=3{,}000⟧ psia and ⟦p_b=3{,}000⟧ psia (saturated). Using Vogel's equation, what is the rate at ⟦p_{wf}=1{,}500⟧ psia?`,`STB/D`,q,0.01,
 `⟦q=q_{max}[1-0.2(p/p_r)-0.8(p/p_r)^2]⟧.`,
 `⟦q=1500[1-0.1-0.2]=${f0(q)}⟧ STB/D.`);}
CK.rev8=MS('rev',`Which statements about well test analysis are correct?`,
 [[`Derivative diagnostics identify the flow regimes before a model is chosen`,true,`Correct. The shapes guide the choice.`],
  [`Skin changes the level of the pressure but not the semilog slope`,true,`Correct. It adds a constant drop.`],
  [`Superposition lets a variable-rate history be treated as a set of single-rate problems`,true,`Correct. It needs a linear equation.`],
  [`Wellbore storage changes the permeability that a good semilog window gives`,false,`Storage ends before the correct window.`],
  [`The same window can be used for any test`,false,`The window depends on the data.`]],
 `Match the model to the regimes you can see in the data.`);
