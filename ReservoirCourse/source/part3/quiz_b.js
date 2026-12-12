/* ============ CHECKS: modules 7-12 and review ============ */
/* ---------------- M7 ---------------- */
const _zT=T=>zHY((T+459.67)/PLUM.w.Tp,7644/PLUM.w.pp);
const _Gv=T=>43560*640*58*0.19*(1-0.355)/bgFt3(_zT(T),7644,T)/1e9;
CK.m7q1=MCQ('m7','Check',`Why is p/z, and not p, a straight line against cumulative gas for a volumetric gas reservoir?`,[
 [`Gas volume factor is proportional to ⟦z/p⟧, so the balance becomes linear in ⟦p/z⟧`,`Correct.`],
 [`Pressure falls linearly with production because gas is incompressible at reservoir conditions`,`Gas is highly compressible. Pressure itself falls on a curve because ⟦z\\ne1⟧.`],
 [`The z-factor is constant, so p/z is just a rescaling of p by a fixed number`,`The z-factor changes with pressure, and that is exactly why p alone does not give a line.`],
 [`The reservoir temperature falls with production, which cancels the curvature in pressure`,`The reservoir stays at its temperature. The cancellation comes from using ⟦p/z⟧.`]],0,
 `The line starts at ⟦p_i/z_i⟧ and reaches zero at ⟦G_p=G⟧.`);
CK.m7q2=LAB(MCQ('m7','Check',`In Lab 7 set the influx fraction ε to 0.30. How does the apparent gas in place from the p/z line compare with the volumetric value?`,[
 [`It is about 30% smaller, because influx removes some of the gas from the tank`,`Influx replaces gas volume and holds pressure up, so the extrapolation overshoots the real gas in place.`],
 [`It is unchanged at 64.3 Bcf, because p/z depends only on the gas composition`,`The line slope changes when water enters, and so does the zero-pressure intercept.`],
 [`It is about 43% larger, at 91.9 Bcf against 64.3 Bcf, because the line flattens`,`Correct.`],
 [`It is about 30% larger, at 83.6 Bcf, because ε adds directly to the volumetric value`,`The extrapolated value is the volumetric gas divided by (1 − ε), which here gives 91.9 Bcf.`]],2,
 `Water influx props up the pressure, so the line extrapolated to zero overstates the gas in place.`));
CK.m7q3=MCQ('m7','Check',`Which z-factor method is appropriate at 7,644 psia for a sour gas?`,[
 [`Hall–Yarborough with Wichert–Aziz corrected pseudo-critical properties`,`Correct.`],
 [`Papay's correlation, because it is simple and accurate at all reduced pressures`,`Papay's shortcut is not reliable at high reduced pressures like the ⟦p_{pr}≈11⟧ here.`],
 [`Ideal gas, ⟦z=1⟧, because gas at this temperature behaves ideally`,`At this pressure the gas is far from ideal. The z-factor is about 1.2.`],
 [`Kay's rule alone with no correction, since CO₂ and H₂S have little effect on the critical properties`,`Acid gases shift the critical properties substantially, which the Wichert–Aziz correction handles.`]],2,
 `Use a correlation that is accurate over the range, and correct for the acid gas content.`);
CK.m7n1=NUM('m7',`A gas reservoir is at 5,000 psia with ⟦z=0.99⟧. What is ⟦p/z⟧, in psia?`,`psia`,5000/0.99,0.002,
 `Divide the pressure by the z-factor.`,`⟦p/z=5000/0.99=${(5000/0.99).toFixed(1)}⟧ psia.`);
{const pz0=7644/1.2061,pz1=6026/1.0715,G=pz0/((pz0-pz1)/5.872);
CK.m7n2=NUM('m7',`Two readings: ⟦p_i/z_i=${pz0.toFixed(1)}⟧ psia at ⟦G_p=0⟧, and ⟦p/z=${pz1.toFixed(1)}⟧ psia after ⟦G_p=5.872⟧ Bcf. What gas in place does the line through them give, in Bcf?`,`Bcf`,G,0.01,
 `Use ⟦p/z=(p_i/z_i)(1-G_p/G)⟧ and solve it for ⟦G⟧.`,
 `⟦G=G_p/(1-(p/z)/(p_i/z_i))=5.872/(1-${pz1.toFixed(1)}/${pz0.toFixed(1)})=${G.toFixed(1)}⟧ Bcf.`)}
CK.m7n3=LAB(NUM('m7',`In Lab 7 set the temperature to 200 °F and keep the rest at the defaults. What is the volumetric gas in place, in Bcf?`,`Bcf`,_Gv(200),0.01,
 `Temperature enters both ⟦z_i⟧ and ⟦B_{gi}⟧. Read ⟦G⟧ from the lab, or recompute ⟦T_{pr}⟧, ⟦z_i⟧ and ⟦B_{gi}⟧.`,
 `At 200 °F ⟦z_i=${_zT(200).toFixed(3)}⟧, ⟦B_{gi}=${bgFt3(_zT(200),7644,200).toFixed(5)}⟧ ft³/scf and ⟦G=${_Gv(200).toFixed(1)}⟧ Bcf. At 235 °F it is ${_Gv(235).toFixed(1)}.`));
CK.m7s=MS('m7',`Which statements about gas material balance are correct?`,
 [[`The volumetric p/z line reaches zero at ⟦G_p=G⟧`,true,`That is how the extrapolation reads ⟦G⟧.`],
  [`Sour gas needs a Wichert–Aziz correction to its pseudo-critical properties`,true,`CO₂ and H₂S change ⟦T_{pc}⟧ and ⟦p_{pc}⟧.`],
  [`⟦B_g\\propto z/p\\ \\text{at fixed temperature}⟧`,true,`From the real-gas law.`],
  [`Influx steepens the p/z line`,false,`It flattens it, because pressure falls more slowly.`],
  [`The pressure used for p/z can be a short-shut-in pressure in a tight reservoir`,false,`An early shut-in reads below the average pressure and shrinks the apparent tank.`]],
 `The p/z plot is powerful and fragile. It needs good pressures and a closed tank.`);
/* ---------------- M8 ---------------- */
const _pv8=potPV({re:12000,rR:3000,h:40,phi:0.2,theta:360});
CK.m8q1=MCQ('m8','Check',`What is the key assumption of the pot aquifer?`,[
 [`The aquifer pressure equals the reservoir pressure at all times, with no flow resistance`,`Correct.`],
 [`The aquifer is infinitely large, so its outer boundary stays at the initial pressure`,`That is the Schilthuis assumption of steady-state influx.`],
 [`The aquifer water is incompressible, so influx can come only from the reservoir fluids`,`The pot model is driven entirely by aquifer compressibility.`],
 [`The aquifer pressure drop is delayed by a time constant that depends on permeability`,`That describes the unsteady-state and Fetkovich models. The pot has no delay.`]],0,
 `Because the pressure change is instantaneous, the influx is simply the aquifer's expansion.`);
CK.m8q2=LAB(MCQ('m8','Check',`In Lab 8 raise the aquifer thickness to 70 ft with the other defaults. What happens to the influx after 200 days?`,[
 [`It rises by about 40%, because a thicker aquifer also loses more water to the sides`,`The pot model has no flow resistance, so the influx is exactly proportional to the pore volume.`],
 [`It stays at 3.46 MMRB, because the pressure drop sets the influx and not the thickness`,`The influx is c_t × PV × Δp, and the pore volume grows with thickness.`],
 [`It falls by half, because a thicker aquifer pushes the pressure drop farther away`,`The pot model applies the same Δp to the whole aquifer at once.`],
 [`It doubles, from 3.46 to 6.92 MMRB, because the pore volume doubles`,`Correct.`]],3,
 `In the pot model, influx is linear in every property that adds pore volume.`));
CK.m8q3=MCQ('m8','Check',`When does the pot model overestimate early influx?`,[
 [`When the aquifer permeability is low, so the pressure drop takes a long time to reach its outer part`,`Correct.`],
 [`When the aquifer is very permeable, so the water responds immediately to any pressure change`,`In that case the pot assumption is nearly true, and it gives a good estimate.`],
 [`When the reservoir pressure rises, so the aquifer would have to expand to supply the reservoir`,`The issue is a falling pressure that has not yet reached the outer aquifer.`],
 [`When the encroachment angle is 360°, so the aquifer wraps the whole reservoir`,`The angle scales the volume. It does not change the timing.`]],0,
 `Modules 9 and 10 add the flow resistance that the pot model leaves out.`);
CK.m8n1=NUM('m8',`An aquifer has ⟦r_e=12{,}000⟧ ft, ⟦r_R=3{,}000⟧ ft, ⟦h=40⟧ ft, ⟦\\phi=0.20⟧ and ⟦\\theta=360°⟧. What is its pore volume ⟦PV_a⟧, in RB?`,`RB`,_pv8,0.005,
 `⟦PV_a=\\pi(r_e^2-r_R^2)\\,h\\,\\phi/5.615⟧ in RB.`,
 `⟦\\pi(144\\times10^6-9\\times10^6)\\times40\\times0.20/5.615=${sci(_pv8,4)}⟧ RB.`);
CK.m8n2=NUM('m8',`A pot aquifer has ⟦PV_a=1.0\\times10^9⟧ RB, ⟦c_t=7.0\\times10^{-6}⟧ 1/psi. What is ⟦W_e⟧ for a 150 psi pressure drop, in RB?`,`RB`,7e-6*1e9*150,0.005,
 `⟦W_e=c_tPV_a\\Delta p⟧.`,`⟦W_e=7.0\\times10^{-6}\\times10^9\\times150=1.05\\times10^6⟧ RB.`);
{const P={re:18000,rR:3600,h:35,phi:0.192,theta:180},We=(4.3e-6+3.1e-6)*potPV(P)*2*200;
CK.m8n3=LAB(NUM('m8',`In Lab 8 set the encroachment angle to 180° and keep the other defaults (2 psi/d, 200 days). What is the cumulative influx, in MMRB?`,`MMRB`,We/1e6,0.01,
 `Half of the circle, so half of the pore volume. The default at 360° is 3.462 MMRB.`,
 `⟦W_e=(7.4\\times10^{-6})\\times${sci(potPV(P),4)}\\times400=${(We/1e6).toFixed(3)}⟧ MMRB, which is half of the full-circle value.`))}
CK.m8s=MS('m8',`Which statements about the pot aquifer are correct?`,
 [[`Influx is proportional to the pressure drop`,true,`⟦W_e=W_c\\Delta p⟧ with a constant ⟦W_c⟧.`],
  [`A partial encroachment angle reduces the aquifer volume in proportion`,true,`The factor ⟦\\theta/360⟧ scales the volume.`],
  [`Influx is independent of the aquifer porosity`,false,`Porosity sets the pore volume that expands.`],
  [`The model has no flow resistance`,true,`That is what makes it a "pot".`],
  [`A pot aquifer is accurate for any aquifer permeability`,false,`It is accurate only when the aquifer responds fast compared to the production history.`]],
 `The pot is the limiting case that the other aquifer models approach at late time.`);
/* ---------------- M9 ---------------- */
const _V9=(k)=>veh({k,h:22.7,mu:0.8,ct:7e-6,phia:0.2,rR:2000,rD:10,theta:360,hist:[[0,2500],[0.5,2490],[1,2472],[1.5,2444],[2,2408]]});
const _B9=1.119*0.15*8e-6*1500*1500*30*0.5;
CK.m9q1=LAB(MCQ('m9','Check',`In Lab 9 tick "infinite-acting" and compare the influx at two years with the default r_D = 10. What changes?`,[
 [`It rises only about 2%, from 145,741 to 148,581 RB, since the boundary is not felt`,`Correct.`],
 [`It rises by about 50%, because an infinite aquifer has unlimited water available`,`Unlimited supply matters only at late time. Two years is too short to feel the outer boundary.`],
 [`It falls by about 50%, because an infinite aquifer spreads the pressure drop thinner`,`An infinite aquifer cannot supply less than a finite one with the same early response.`],
 [`It does not change at all, because W_eD does not depend on the outer radius`,`W_eD depends on r_D, and the small difference of 2% shows the boundary has begun to matter.`]],0,
 `Early in the life of a field, a finite aquifer behaves like an infinite one, so its size is hard to learn from early data.`));
CK.m9q2=MCQ('m9','Check',`What does superposition do in the van Everdingen–Hurst calculation?`,[
 [`It sums the aquifer response to each pressure step, each measured from when that step began`,`Correct.`],
 [`It averages the pressure history into one value and applies a single response to it`,`Averaging loses the timing. Superposition keeps each step.`],
 [`It forces the influx to equal the pot value, so the two models agree at every time`,`They agree only at late time, for a finite aquifer.`],
 [`It removes the effect of the early steps once the reservoir pressure has stabilized`,`Early steps keep affecting the influx at all later times.`]],1,
 `The diffusion equation is linear, so responses add.`);
CK.m9q3=MCQ('m9','Check',`What happens to ⟦W_{eD}⟧ at late time for a finite aquifer (r_D = 5)?`,[
 [`It levels off at a maximum, which corresponds to the whole aquifer responding`,`Correct.`],
 [`It keeps growing without limit, as for an infinite aquifer`,`That is the infinite-acting case. A finite aquifer runs out of water.`],
 [`It falls back to zero, because the aquifer pressure recovers to its initial value`,`Pressure does not recover without a change in reservoir pressure. ⟦W_{eD}⟧ stays at its maximum.`],
 [`It oscillates as pressure waves reflect from the outer boundary of the aquifer`,`For this slightly compressible, diffusive problem, there is no oscillation.`]],2,
 `The maximum is a measure of the aquifer's size, and it is what a pot model gives.`);
CK.m9n1=NUM('m9',`With the lab defaults (k = 50 md, ⟦\\phi_a=0.20⟧, ⟦\\mu_w=0.8⟧ cP, ⟦c_t=7\\times10^{-6}⟧ 1/psi, ⟦r_R=2000⟧ ft), what is ⟦t_D⟧ after 1.0 year (365.25 days)?`,``,_V9(50).tDy,0.005,
 `⟦t_D=0.006328\\,k\\,t/(\\phi_a\\mu_wc_tr_R^2)⟧ with ⟦t⟧ in days.`,
 `⟦t_D=0.006328\\times50\\times365.25/(0.20\\times0.8\\times7\\times10^{-6}\\times2000^2)=${_V9(50).tDy.toFixed(2)}⟧.`);
CK.m9n2=NUM('m9',`An aquifer has ⟦\\phi_a=0.15⟧, ⟦c_t=8\\times10^{-6}⟧ 1/psi, ⟦r_R=1{,}500⟧ ft, ⟦h=30⟧ ft and ⟦\\theta=180°⟧. What is the aquifer constant ⟦B⟧, in RB/psi?`,`RB/psi`,_B9,0.005,
 `⟦B=1.119\\,\\phi_ac_tr_R^2h\\,(\\theta/360)⟧.`,
 `⟦B=1.119\\times0.15\\times8\\times10^{-6}\\times1500^2\\times30\\times0.5=${_B9.toFixed(2)}⟧ RB/psi.`);
CK.m9n3=LAB(NUM('m9',`In Lab 9 set the permeability to 100 md and keep the other defaults. What is the cumulative influx after 2 years, in RB?`,`RB`,_V9(100).rows[3].We,0.01,
 `Doubling ⟦k⟧ doubles ⟦t_D⟧ at every time, so ⟦W_{eD}⟧ is read at larger arguments. Read the value from the lab.`,
 `With ⟦k=100⟧ md ⟦W_e=${f0(_V9(100).rows[3].We,0)}⟧ RB, compared with ${f0(_V9(50).rows[3].We,0)} RB at 50 md. More permeability, more influx, but less than twice as much.`));
CK.m9s=MS('m9',`Which statements about the unsteady-state aquifer are correct?`,
 [[`⟦t_D⟧ grows with aquifer permeability`,true,`⟦t_D\\propto k⟧.`],
  [`For an infinite aquifer ⟦W_{eD}⟧ continues to grow with ⟦t_D⟧`,true,`There is always more water farther out.`],
  [`The aquifer constant ⟦B⟧ is independent of the aquifer thickness`,false,`It is proportional to ⟦h⟧.`],
  [`Mid-point plateaus give pulses ⟦\\Delta p_1=(p_0-p_1)/2⟧ and ⟦\\Delta p_j=(p_{j-2}-p_j)/2⟧`,true,`Each plateau is centered on a time point.`],
  [`Aquifer permeability and size can trade off in a history match`,true,`A larger, less permeable aquifer can give similar influx to a smaller, more permeable one.`]],
 `Treat the aquifer parameters as matching parameters and check them against geology.`);
/* ---------------- M10 ---------------- */
const _J10=0.007082*100*50/(0.5*(Math.log(15000/3000)-0.75));
const _F0=gigemFit(),_G10=Math.round(_F0.G),_J10b=Math.round(_F0.J/10)*10,_fc10=gigemForecast(_G10,_J10b,1.0);
CK.m10q1=LAB(MCQ('m10','Check',`In Lab 10a raise the permeability to 500 md. What happens to J and to the exponent of the first step?`,[
 [`J doubles but the exponent stays at 1.895, because it depends only on the step length`,`The exponent is proportional to J, so it also doubles.`],
 [`Both double: J to 360.5 RB/d/psi and the exponent to 3.79, a pot-like aquifer`,`Correct.`],
 [`Both halve, because a more permeable aquifer needs less time to equalize`,`Higher permeability raises J and so the exponent, which means a faster response.`],
 [`Both stay the same, because permeability changes the aquifer size and not its response`,`Permeability appears directly in J and so in the exponent.`]],1,
 `A large exponent means the aquifer pressure follows the reservoir closely, which is the pot limit.`));
CK.m10q2=MCQ('m10','Check',`What does the Schilthuis model assume?`,[
 [`Steady-state flow, with influx proportional to the pressure drop from the initial pressure`,`Correct.`],
 [`An aquifer pressure that falls as water leaves, so influx decays exponentially`,`That is the Fetkovich model.`],
 [`No pressure change anywhere in the reservoir, so influx is a constant rate for all time`,`The pressure difference is the driving force. It is not constant.`],
 [`An aquifer of zero compressibility, so water enters only if the reservoir pressure rises`,`Water enters because of the pressure drop. The aquifer's compressibility is implicit in the supply.`]],1,
 `Large aquifers hold their outer pressure, so the supply looks steady.`);
CK.m10q3=MCQ('m10','Check',`On the Gigem plot, what do the intercept and the slope represent?`,[
 [`The intercept is the gas in place ⟦G⟧, and the slope is the influx constant ⟦J⟧`,`Correct.`],
 [`The intercept is the influx constant, and the slope is the gas in place`,`The roles are reversed in this statement.`],
 [`The intercept is the initial pressure, and the slope is the pressure decline rate`,`The plot does not show pressure on either axis.`],
 [`The intercept is zero, and the slope is the volumetric gas in place`,`The intercept is not zero when there is a tank to support the production.`]],3,
 `The tank and the aquifer separate into intercept and slope.`);
CK.m10n1=NUM('m10',`An aquifer has ⟦k=100⟧ md, ⟦h=50⟧ ft, ⟦\\mu_w=0.5⟧ cP, ⟦r_a=15{,}000⟧ ft, ⟦r_R=3{,}000⟧ ft and ⟦\\theta=360°⟧. What is the Fetkovich productivity index ⟦J⟧, in RB/d/psi?`,`RB/d/psi`,_J10,0.005,
 `⟦J=0.007082\\,kh/\\{\\mu[\\ln(r_a/r_R)-0.75]\\}⟧.`,
 `⟦J=0.007082\\times100\\times50/\\{0.5\\,[\\ln5-0.75]\\}=${_J10.toFixed(2)}⟧ RB/d/psi.`);
CK.m10n2=NUM('m10',`With ⟦J=180.26⟧ RB/d/psi, ⟦p_i=3192⟧ psia and ⟦W_{ei}=27{,}623{,}597⟧ RB, what is the dimensionless step exponent ⟦Jp_i\\Delta t/W_{ei}⟧ for a step of 1,000 hours?`,``,180.26*3192*(1000/24)/27623597,0.005,
 `Convert the step to days (hours/24) before multiplying.`,
 `⟦\\tau=180.26\\times3192\\times(1000/24)/27{,}623{,}597=${(180.26*3192*(1000/24)/27623597).toFixed(3)}⟧.`);
CK.m10n3=LAB(NUM('m10',`In Lab 10b leave ⟦G⟧ and ⟦J⟧ at their defaults and set the future rate to ×1.00. What is the 2010 pressure, in psia?`,`psia`,_fc10.p,0.01,
 `A slower future rate gives less drawdown, so the pressure should end higher than the 2,413 psia of the ×1.25 case.`,
 `With the same line and the rate unchanged for two more years, ⟦p_{2010}=${f0(_fc10.p,0)}⟧ psia.`));
CK.m10s=MS('m10',`Which statements about the Fetkovich and Schilthuis models are correct?`,
 [[`Fetkovich needs only the previous step to compute the next influx`,true,`That makes it easy to use in a spreadsheet.`],
  [`Fetkovich influx falls as the aquifer pressure approaches the reservoir pressure`,true,`The driving term ⟦p_a-p⟧ shrinks.`],
  [`Schilthuis influx can keep growing without limit as long as pressure stays below ⟦p_i⟧`,true,`It has no tank, so it never depletes.`],
  [`The Fetkovich exponent is large when the aquifer is very tight`,false,`A tight aquifer has a small ⟦J⟧ and so a small exponent.`],
  [`On the Gigem plot, a line through all points on the p/z plot would give the same answer`,false,`The p/z line ignores the aquifer and overestimates ⟦G⟧.`]],
 `Fetkovich has a tank, Schilthuis does not. Choose according to the aquifer size.`);
/* ---------------- M11 ---------------- */
const _hm=lsq2(synData(SCEN.both,0.01,5),0.25),_hm0=lsq2(synData(SCEN.both,0.01,5),0);
CK.m11q1=MCQ('m11','Check',`Why can two different combinations of N, m and aquifer strength give an equally good match?`,[
 [`Their effects on pressure are similar, so the history may not separate them`,`Correct.`],
 [`The balance has no unique solution, so any three numbers will match any history`,`The balance is well posed. The difficulty is in distinguishing the effects with noisy data.`],
 [`The match depends only on the first point, so later points are ignored by the fit`,`The fit uses every point. Early points are noisy but they are not the only ones used.`],
 [`The computer solves the equations differently each time, so the answer changes with each run`,`Least squares is deterministic. Non-uniqueness is a property of the data.`]],0,
 `Check the match against geology and independent evidence.`);
CK.m11q2=MCQ('m11','Check',`What do the drive indices (DDI, SDI, WDI, EDI) add up to?`,[
 [`One, because each is a term of the balance divided by ⟦F⟧`,`Correct.`],
 [`The oil recovery factor, because each term measures a part of the recovered oil`,`They are fractions of the withdrawal, not of the oil in place.`],
 [`The gas-cap ratio ⟦m⟧, because every term involves a ratio of reservoir volumes`,`They are unrelated to ⟦m⟧.`],
 [`Zero, because expansion terms on one side cancel those on the other side`,`They are all positive fractions of ⟦F⟧.`]],1,
 `Divide the balance by ⟦F⟧ and the terms become shares of the production.`);
CK.m11q3=LAB(MCQ('m11','Check',`In Lab 11 set r_D = 5, press the fit button at m = 0, then at m = 0.25. What do you find?`,[
 [`N is the same for both, because the fit is determined by the production data alone`,`The data fit both about equally well, but they give different N, so the data do not fix it.`],
 [`N is larger at m = 0.25, because a gas cap adds oil that the fit has to include`,`A gas cap supplies energy, so less oil is needed. N falls when m rises.`],
 [`N is twice as large at m = 0 (37.8 against 19.3 MMSTB), with a smaller misfit`,`Correct.`],
 [`The m = 0 fit is rejected, because its misfit is larger than that of the m = 0.25 fit`,`The misfit is 0.43% at m = 0 and 1.2% at m = 0.25, so the data do not favor m = 0.25.`]],2,
 `Different assumptions can match the history equally well. Geology and independent data must choose between them.`));
CK.m11n1=NUM('m11',`At one step ⟦NE_o=2.0\\times10^6⟧ RB and ⟦F=3.5\\times10^6⟧ RB. What is the depletion-drive index DDI?`,``,2.0/3.5,0.01,
 `Divide the term by the withdrawal.`,`⟦\\mathrm{DDI}=2.0/3.5=${(2/3.5).toFixed(3)}⟧.`);
CK.m11n2=NUM('m11',`At another step ⟦W_e=1.2\\times10^6⟧ RB and ⟦F=4.0\\times10^6⟧ RB. What is the water-drive index WDI?`,``,1.2/4.0,0.01,
 `⟦\\mathrm{WDI}=W_e/F⟧.`,`⟦\\mathrm{WDI}=1.2/4.0=0.300⟧.`);
CK.m11n3=LAB(NUM('m11',`In Lab 11 set the gas-cap ratio ⟦m=0.25⟧ and the aquifer ⟦r_D=5⟧, then press the fit button. What oil in place does the fit give, in MMSTB?`,`MMSTB`,_hm.N,0.02,
 `The button solves ⟦F=NE_o+NmE_g+B\\sum\\Delta pW_{eD}⟧ for ⟦N⟧ and ⟦B⟧ at the ⟦m⟧ you chose. Read ⟦N⟧ from the slider.`,
 `At ⟦m=0.25⟧ the fit returns ⟦N=${_hm.N.toFixed(1)}⟧ MMSTB and ⟦B=${f0(_hm.B,0)}⟧ RB/psi with an RMS misfit of about 1.2%. At ⟦m=0⟧ it returns ${_hm0.N.toFixed(1)} MMSTB with a misfit near 0.4%. Scatter lets a wrong ⟦m⟧ fit as well as the right one.`));
CK.m11s=MS('m11',`Which statements about history matching are correct?`,
 [[`A good match does not prove that the parameters are right`,true,`Different combinations can fit equally well.`],
  [`The balance is linear in ⟦N⟧, ⟦Nm⟧ and ⟦B⟧ for a fixed aquifer shape`,true,`So least squares solves them directly.`],
  [`A match to a synthetic history tests the reservoir`,false,`It tests the method. A synthetic history is not a reservoir.`],
  [`Drive indices change with time`,true,`The share from each source changes as pressure falls.`],
  [`The assumed aquifer ⟦r_D⟧ has no effect on the fitted ⟦N⟧`,false,`It changes ⟦W_{eD}⟧ and so the other fitted values.`]],
 `Matching is a conversation between the model and the evidence.`);
/* ---------------- M12 ---------------- */
const _T12=tarner(Object.assign({},FRES,{Pab:500}),FPVT);
const _N12=30.70e6,_k12=(0.25*3.1e-6+3.4e-6)/(1-0.25),_Efw12=1.572*_k12*500,_Np12=_N12*((1.590-1.572)+_Efw12)/1.590;
const _So12=(1-0.32)*(1-0.10)*(1.15/1.2703);
CK.m12q1=LAB(MCQ('m12','Check',`In Lab 12 raise the critical gas saturation to 0.10 and keep the other defaults. What happens to the recovery factor at 200 psia?`,[
 [`It falls, because the gas that stays in the pores takes up room the oil would use`,`Gas held in place retains the energy of the oil and delays the high-GOR period, so recovery rises.`],
 [`It stays at 29.9%, because the critical saturation changes only the shape of the GOR`,`The gas–oil ratio is lower for longer, so less gas escapes and more oil is recovered.`],
 [`It rises to above 60%, because trapped gas pushes all the oil toward the well`,`The increase is modest, a few percentage points, not a doubling.`],
 [`It rises from 29.9% to 35.1%, because gas stays in the pores and drives oil longer`,`Correct.`]],3,
 `Holding gas in the pores keeps pressure up, delays free-gas flow and raises the recovery.`));
CK.m12q2=MCQ('m12','Check',`Why does the producing gas–oil ratio climb steeply after the gas saturation passes the critical value?`,[
 [`Gas becomes mobile and is far less viscous than oil, so ⟦k_{rg}/k_{ro}⟧ and ⟦\\mu_o/\\mu_g⟧ both favor gas`,`Correct.`],
 [`Oil stops flowing because its viscosity rises sharply when the pressure drops below the bubble point`,`Oil viscosity rises only modestly. The gas ratio rises because gas flows more easily.`],
 [`The solution gas–oil ratio ⟦R_s⟧ increases below the bubble point as gas dissolves back into the oil`,`⟦R_s⟧ decreases below the bubble point as gas leaves the oil.`],
 [`The gas formation volume factor decreases, which makes surface gas volumes larger for the same reservoir volume`,`The gas volume factor ⟦B_g⟧ increases as pressure falls, which works against a rise in R. The mobility change is far larger.`]],1,
 `Mobility ratio, viscosity ratio and volume factor all multiply in ⟦R=R_s+(k_{rg}/k_{ro})(\\mu_o/\\mu_g)(B_o/B_g)⟧.`);
CK.m12q3=MCQ('m12','Check',`Which of these is an assumption of the Tarner forecast?`,[
 [`Saturations are uniform throughout the tank, with no gravity segregation of gas to the top`,`Correct.`],
 [`The reservoir has a large gas cap that expands as the pressure falls`,`Tarner as taught here is for solution-gas drive without a gas cap.`],
 [`Water influx replaces all produced fluid, so reservoir pressure stays constant`,`This would describe a strong water drive, where pressure does not fall.`],
 [`The relative permeability curves change with pressure, so each step has its own curves`,`The curves are fixed functions of saturation.`]],2,
 `Real reservoirs segregate, and a numerical model is the next step.`);
CK.m12n1=NUM('m12',`Using the above-bubble-point field (⟦B_{oi}=1.572⟧, ⟦S_{wi}=0.25⟧, ⟦c_f=3.4\\times10^{-6}⟧, ⟦c_w=3.1\\times10^{-6}⟧, ⟦N=30.70⟧ MMSTB), find ⟦N_p⟧ when pressure has fallen 500 psi and ⟦B_o=1.590⟧ RB/STB. Answer in STB.`,`STB`,_Np12,0.01,
 `⟦N_p=N(E_o+E_{fw})/B_o⟧ with ⟦E_o=B_o-B_{oi}⟧.`,
 `⟦E_{fw}=1.572\\times${_k12.toExponential(3)}\\times500=${_Efw12.toFixed(5)}⟧, ⟦E_o=0.018⟧, so ⟦N_p=30.70\\times10^6\\times${(0.018+_Efw12).toFixed(5)}/1.590=${f0(_Np12,0)}⟧ STB.`);
CK.m12n2=NUM('m12',`A solution-gas-drive reservoir has produced 10% of its oil (⟦N_p/N=0.10⟧). With ⟦S_{wi}=0.32⟧, ⟦B_o=1.15⟧ and ⟦B_{oi}=1.2703⟧ RB/STB, what is the gas saturation?`,``,1-0.32-_So12,0.02,
 `Find ⟦S_o=(1-S_{wi})(1-N_p/N)B_o/B_{oi}⟧, then ⟦S_g=1-S_{wi}-S_o⟧.`,
 `⟦S_o=0.68\\times0.90\\times1.15/1.2703=${_So12.toFixed(3)}⟧, so ⟦S_g=1-0.32-${_So12.toFixed(3)}=${(1-0.32-_So12).toFixed(3)}⟧.`);
CK.m12n3=LAB(NUM('m12',`In Lab 12 set the abandonment pressure to 500 psia and keep the other defaults. What is the recovery factor at 500 psia, as a percent?`,`%`,_T12.rows[_T12.rows.length-1].RF*100,0.01,
 `Read the recovery factor at the end of the run. It falls between the 200 psia value (29.9%) and the value at 1,000 psia.`,
 `At 500 psia ⟦N_p/N=${(_T12.rows[_T12.rows.length-1].RF*100).toFixed(2)}\\%⟧. Lowering the abandonment pressure to 200 psia adds ${(29.8972-_T12.rows[_T12.rows.length-1].RF*100).toFixed(1)} percentage points.`));
CK.m12s=MS('m12',`Which statements about forecasting are correct?`,
 [[`Each Tarner step needs an iteration, because ⟦R⟧ depends on ⟦S_g⟧ and ⟦S_g⟧ on ⟦N_p⟧`,true,`Guess ⟦R⟧, compute the step, update ⟦S_g⟧, and repeat.`],
  [`Producing GOR is constant below the bubble point`,false,`It rises as free gas becomes mobile.`],
  [`A higher critical gas saturation delays the rise in gas–oil ratio`,true,`Gas stays trapped until ⟦S_g>S_{gc}⟧.`],
  [`The Reveille forecast inputs are field measurements`,false,`The fluid properties and relative permeabilities are synthetic and the oil viscosity is a placeholder.`],
  [`Recovery grows slowly at low pressure`,true,`Most of the recovery comes in the first part of the decline.`]],
 `Tarner links the material balance to the saturation history, step by step.`);
/* ---------------- Review ---------------- */
{const p=pAt(3423.3,-7361.9,0.465,-7600);
CK.rev1=NUM('rev',`Water gradient 0.465 psi/ft. The FWL is at −7,361.9 ft with 3,423.3 psia. What is the water pressure at −7,600 ft?`,`psia`,p,0.002,
 `Going deeper in water raises pressure by ⟦\\gamma_w\\Delta z⟧.`,`⟦p=3423.3+0.465\\times(7600-7361.9)=${p.toFixed(1)}⟧ psia.`)}
CK.rev2=MCQ('rev','Check',`A reservoir has a gas cap and no aquifer. Which plot reads both N and m from one line?`,[
 [`Plot B, ⟦F/E_o⟧ against ⟦E_g/E_o⟧`,`Correct.`],
 [`Plot A, F against ⟦E_o⟧ alone`,`Plot A has no gas-cap term, so it cannot give ⟦m⟧.`],
 [`The p/z plot against cumulative gas`,`That plot is for gas reservoirs, not for oil with a gas cap.`],
 [`The Gigem plot of ⟦G_pB_g/(B_g-B_{gi})⟧`,`That plot is for gas reservoirs with influx.`]],0,
 `Intercept ⟦N⟧, slope ⟦Nm⟧.`);
CK.rev3=NUM('rev',`Compute ⟦E_g⟧ for ⟦B_{oi}=1.45⟧, ⟦B_g=0.001584⟧ and ⟦B_{gi}=0.001187⟧ RB/scf, in RB/STB.`,`RB/STB`,mbeEg(1.45,0.001584,0.001187),0.01,
 `⟦E_g=B_{oi}(B_g/B_{gi}-1)⟧.`,`⟦E_g=1.45\\times(0.001584/0.001187-1)=${mbeEg(1.45,0.001584,0.001187).toFixed(3)}⟧.`);
CK.rev4=MCQ('rev','Check',`A gas field's p/z line flattens as production continues. What is the most likely reason?`,[
 [`Water influx is supporting pressure, so extrapolating the early line overstates the gas in place`,`Correct.`],
 [`The gas is becoming less compressible with production, which steepens the line`,`That would not flatten the line.`],
 [`The reservoir is growing larger over time, as the contact moves down and adds gas`,`The contact moves up as water enters, which reduces the gas volume.`],
 [`The pressure gauge is reading too low, which makes the early points lie below the line`,`A gauge offset shifts points and does not change the trend.`]],1,
 `Flattening is the signature of pressure support.`);
CK.rev5=NUM('rev',`A pot aquifer has ⟦c_t=7.4\\times10^{-6}⟧ 1/psi and ⟦PV_a=1.17\\times10^9⟧ RB. What influx results from a 100 psi drop, in RB?`,`RB`,7.4e-6*1.17e9*100,0.01,
 `⟦W_e=c_tPV_a\\Delta p⟧.`,`⟦W_e=7.4\\times10^{-6}\\times1.17\\times10^9\\times100=${f0(7.4e-6*1.17e9*100,0)}⟧ RB.`);
CK.rev6=MCQ('rev','Check',`What does a very small Fetkovich step exponent say about the aquifer?`,[
 [`The aquifer responds slowly, so influx is limited by flow resistance and not by aquifer volume`,`Correct.`],
 [`The aquifer keeps up with the reservoir pressure, so it behaves as a pot`,`That is the large-exponent case.`],
 [`The aquifer has no water, so influx is zero regardless of the pressure drop`,`A small exponent does not mean zero volume.`],
 [`The reservoir pressure is rising, so the aquifer receives water instead of giving it`,`The exponent is a ratio of times. It does not change sign.`]],2,
 `The step length is short compared to the time constant.`);
CK.rev7=NUM('rev',`A history step has ⟦NE_o=2.0\\times10^6⟧, ⟦NmE_g=1.0\\times10^6⟧ and ⟦W_e=1.5\\times10^6⟧ RB. What is the gas-cap drive index SDI?`,``,1.0/4.5,0.01,
 `First sum the terms to get ⟦F⟧, then divide the gas-cap term by it.`,`⟦F=4.5\\times10^6⟧, so ⟦\\mathrm{SDI}=1.0/4.5=${(1/4.5).toFixed(3)}⟧.`);
CK.rev8=MS('rev',`Which statements about material balance are correct?`,
 [[`It treats the reservoir as one tank with a single average pressure`,true,`It gives volumes and energy sources, not locations.`],
  [`It can separate every mechanism uniquely from noisy data`,false,`Mechanisms with similar signatures trade off.`],
  [`Volumetrics and material balance answer different questions`,true,`One counts what is under the map, and the other counts what has felt the pressure.`],
  [`A synthetic history tests the method and not the reservoir`,true,`Say so on every plot that uses one.`],
  [`The balance needs no pressure data`,false,`Pressure is the central measurement.`]],
 `Use the tank for volumes and energy, maps for places, and simulation for both together.`);
