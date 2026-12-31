/* ============ CHECKS: modules 9-12 and review ============ */
const _pw=mu=>{const P={...WF0,muw:mu};return npdAt(P,1,floodCurve(P))/(1-P.Swi)};
const _R=(c,th,Gm,KL)=>polyR(c,th,POLY.rb,POLY.phi,0.8,Gm,KL);
/* ---------------- M9 ---------------- */
CK.m9q1=Q('m9',`A CO₂ flood is operated well below the minimum miscibility pressure. What is the main consequence for the displacement?`,
 `An interface remains, so CO₂ swells and thins the oil but leaves more oil in swept rock`,
 [[`The CO₂ mixes completely with the oil, and the displacement acts like a single-phase flush`,`Complete mixing needs pressure above the MMP. Below it, gas and oil stay as separate phases.`],
  [`The CO₂ travels slower than the oil, so the front is stable and sweeps the pattern evenly`,`CO₂ is far less viscous than oil, so the front is unfavourable and fingers.`],
  [`The slimtube recovery rises to its plateau value because the oil has been vaporized`,`The plateau is reached only above the MMP, where mass transfer removes the interface.`]],1,
 `Below the MMP the flood is immiscible: partial displacement plus swelling and viscosity reduction.`);
CK.m9n1=LAB(NUM('m9',`In Lab 10 set the polymer solution viscosity to 5 cp and keep the other inputs at their defaults. What is the oil recovery at 1 pore volume, as a percent of the oil in place?`,`%`,100*_pw(5),0.01,
 `Read the line in the lab text for the oil recovered at 1 pore volume.`,
 `The lab gives ${pc1(_pw(5))} at 5 cp, against ${pc1(_pw(1))} for water.`));
CK.m9q2=LAB(Q('m9',`In Lab 10 raise the inaccessible pore volume from 0.10 to 0.30 and keep the rest at the defaults. What happens to the polymer front?`,
 `It arrives sooner, at ${f2(0.8*_R(1000,0.3,20,0.01))} instead of ${f2(0.8*_R(1000,0.1,20,0.01))} pore volumes, as less pore space is open`,
 [[`It arrives later, because the excluded pore volume forces the polymer to take a longer path`,`Exclusion shortens the effective pore space the polymer fills, so it runs ahead of a water tracer.`],
  [`It arrives at the same time, because adsorption alone sets the speed and pore space plays no part`,`The inaccessible fraction enters the retardation factor directly, as ⟦1-\\theta⟧.`],
  [`It stalls inside the excluded pores, because the polymer is trapped there for good`,`The excluded pores are bypassed, not blocked. Polymer travels through the pores it can enter.`]],2,
 `⟦R=(1-\\theta)+\\dfrac{\\rho_b}{\\phi S_w}\\dfrac{\\Gamma(c)}{c}⟧ falls from ${f3(_R(1000,0.1,20,0.01))} to ${f3(_R(1000,0.3,20,0.01))}.`,1));
CK.m9n2=NUM('m9',`A polymer solution at ⟦c=500⟧ mg/L has ⟦\\Gamma_{max}=25⟧ μg/g and ⟦K_L=0.02⟧ L/mg. The inaccessible pore volume is ⟦\\theta=0.10⟧, ⟦\\rho_b=2.0⟧ g/cm³, ⟦\\phi=0.22⟧ and ⟦S_w=0.80⟧. What is the retardation factor of the polymer front injected at this concentration?`,`dimensionless`,_R(500,0.1,25,0.02),0.01,
 `First find the adsorbed amount at 500 mg/L and divide by the concentration, then use the retardation factor.`,
 `⟦\\Gamma(c)=25\\times0.02\\times500/(1+0.02\\times500)=${f2(langmuir(500,25,0.02))}⟧ μg/g, so ⟦\\Gamma/c=${f4(langmuir(500,25,0.02)/500)}⟧ and ⟦R=0.90+\\dfrac{2.0}{0.22\\times0.80}\\times${f4(langmuir(500,25,0.02)/500)}=${f3(_R(500,0.1,25,0.02))}⟧.`);
CK.m9q3=Q('m9',`Why is a slimtube a long, narrow tube packed with sand or beads?`,
 `It keeps flow nearly one-dimensional with little fingering, so recovery shows mass transfer`,
 [[`It matches the permeability layering of the reservoir so that sweep can be measured in the lab`,`A packed tube is uniform. It removes sweep effects instead of reproducing them.`],
  [`It makes the gas travel faster than the oil so that breakthrough comes early in the test`,`The aim is to avoid early breakthrough by gas fingering, not to cause it.`],
  [`It allows gravity segregation to be measured at the scale of the whole reservoir`,`The narrow tube suppresses gravity effects at this scale.`]],3,
 `With sweep effects suppressed, the change in recovery with pressure shows where miscibility is reached.`);
CK.m9n3=NUM('m9',`A slimtube gives a rising line ⟦RF=0.62+0.00027(p-2000)⟧ and a plateau at ⟦RF=0.945⟧. At what pressure do the two lines cross?`,`psia`,2000+(0.945-0.62)/0.00027,0.01,
 `Set the rising line equal to the plateau and solve for the pressure.`,
 `⟦p=2000+(0.945-0.62)/0.00027=${f0(2000+(0.945-0.62)/0.00027)}⟧ psia.`);
CK.m9s=MS('m9',`Which statements about gas and polymer methods are correct?`,
 [[`Polymer lowers the mobility ratio and mainly improves sweep`,true,`Correct. It raises the aqueous viscosity.`],
  [`Adsorption of polymer on rock delays the arrival of the polymer front`,true,`Correct. Adsorbed polymer is removed from the moving solution.`],
  [`Recovery in a slimtube levels off once the pressure is above the MMP`,true,`Correct. The plateau marks multicontact miscibility.`],
  [`A polymer solution cuts the residual oil by a factor of ten by itself`,false,`Polymer leaves the capillary number nearly unchanged, so the residual oil stays close to its waterflood value.`],
  [`Miscible gas needs no mobility control because its viscosity matches the oil`,false,`Gas is far less viscous than oil, so WAG or foam is often needed.`]],
 `Polymer acts on viscosity and sweep. Miscibility acts on displacement.`);
/* ---------------- M10 ---------------- */
{const v3=andrade(300,100,2000,5500),d5=marx(0.5,5*365.25);
CK.m10q1=Q('m10',`Why does injected steam tend to override in a thick sand?`,
 `Steam is far less dense than oil and water, so buoyancy lifts it to the top`,
 [[`Steam is more viscous than the oil, so it is forced upward through the pores`,`Steam is far less viscous than oil. The effect comes from density.`],
  [`Steam condenses at the bottom of the sand, which pushes the heated oil upward`,`Condensation heats the oil but does not by itself send steam to the top.`],
  [`The low permeability at depth blocks steam, so it can only enter the upper layers`,`Permeability layering matters, but override occurs even in uniform sand.`]],0,
 `The buoyancy index ⟦\\Delta\\rho\\,g\\,h/(\\Delta p/L)⟧ compares gravity with the viscous drive.`);
CK.m10n1=LAB(NUM('m10',`In Lab 12 keep 2,000 cp at 100 °F and B = 5,500 °R, and set the heated-zone temperature to 300 °F. What is the viscosity, in cp?`,`cp`,v3,0.01,
 `Read it from the lab text, or use the Andrade law with temperatures converted to °R.`,
 `⟦\\mu=2000\\exp[5500(1/759.67-1/559.67)]=${f1(v3)}⟧ cp.`));
CK.m10q2=LAB(Q('m10',`In Lab 12 double the thermal diffusivity at a fixed time. By what factor does the conduction length grow?`,
 `By about 1.41, because the length depends on the square root of ⟦\\alpha t⟧`,
 [[`By a factor of 2, because the length is proportional to the diffusivity`,`The length depends on the square root, so doubling ⟦\\alpha⟧ gives ⟦\\sqrt2⟧.`],
  [`By a factor of 4, because the length is proportional to the diffusivity squared`,`The length does not depend on ⟦\\alpha^2⟧. It depends on ⟦\\sqrt{\\alpha}⟧.`],
  [`It does not change, because the length depends only on time`,`The length is ⟦\\sqrt{4\\alpha t}⟧, so it depends on both.`]],2,
 `⟦\\delta_T=\\sqrt{4\\alpha t}⟧, so ⟦\\sqrt{2}=1.41⟧.`,1));
CK.m10n2=NUM('m10',`A reservoir with ⟦\\alpha=0.5⟧ ft²/D is heated for 5 years (1,826.25 days). What is the conduction length?`,`ft`,d5,0.01,
 `Use ⟦\\delta_T=\\sqrt{4\\alpha t}⟧ with ⟦t⟧ in days.`,
 `⟦\\delta_T=\\sqrt{4\\times0.5\\times1826.25}=${f1(d5)}⟧ ft.`);
CK.m10q3=Q('m10',`Which oil is the best candidate for steamflooding?`,
 `A heavy oil near 15 °API whose viscosity falls by orders of magnitude when heated`,
 [[`A light oil of about 40 °API that already flows well under waterflood without any heat`,`Light oil has little viscosity to lose, so the heat cost is hard to justify.`],
  [`A gas condensate whose viscosity is below 0.1 cp at reservoir temperature`,`A condensate is a gas-phase fluid. Steam does nothing for its mobility.`],
  [`A medium oil of 30 °API in a thin, deep, low-permeability sand with heat losses`,`Deep, thin sand loses much of the heat to the rock above and below.`]],1,
 `Thermal methods target oils below about 20 °API that are otherwise immobile.`);}
CK.m10n3=NUM('m10',`Steam is injected at ⟦\\dot m_s=20{,}000⟧ lbm/D with quality ⟦f_s=0.70⟧ and ⟦h_{fg}=800⟧ Btu/lbm. The condensate cools by ⟦\\Delta T=100⟧ °F with ⟦c_{pw}=1.0⟧ Btu/(lbm °F). What is the heat injected, in million Btu per day?`,`MMBtu/D`,20000*(0.7*800+1*100)/1e6,0.01,
 `Add the latent part and the sensible part per pound, then multiply by the mass rate.`,
 `⟦\\dot Q=20{,}000\\times(0.70\\times800+1.0\\times100)=${f1(20000*(660)/1e6)}\\times10^{6}⟧ Btu/D.`);
CK.m10s=MS('m10',`Which statements about thermal recovery are correct?`,
 [[`Oil viscosity falls strongly with temperature, which improves the mobility ratio`,true,`Correct. This is the dominant mechanism.`],
  [`The conduction length grows with the square root of time`,true,`Correct. Four times as long gives twice the length.`],
  [`Steam override leaves part of the lower sand unheated`,true,`Correct. Steam rises, so heat reaches the lower part by conduction and condensation only.`],
  [`Cyclic steam stimulation usually recovers most of the oil in place`,false,`Typical recovery is 15 to 25 percent of the oil in place.`],
  [`Producer subcool should be held negative to keep the steam trap open`,false,`Subcool is held positive so that live steam is not produced.`]],
 `Heat reduces viscosity. Conduction and gravity limit how far it goes.`);
/* ---------------- M11 ---------------- */
{const S0={dr:4,cx:6,cb:15,pr:70,r:10,p:0.6},cpb=6/0.8+15;
CK.m11q1=Q('m11',`A candidate reservoir has oil of 400 cp at reservoir temperature. Which conclusion do the screening ranges support?`,
 `It exceeds the polymer limit of about 150 cp, so thermal or other options should be checked`,
 [[`It lies inside the polymer range, because polymer works best in the most viscous oils`,`The polymer guideline is a viscosity below about 150 cp. 400 cp is outside it.`],
  [`It qualifies for CO₂ miscible flooding, because the CO₂ guidelines are set by oil viscosity alone`,`The CO₂ guidelines concern pressure above the MMP, porosity and permeability.`],
  [`It needs no screening, since only the oil price decides whether a method is chosen`,`Screening comes first. It removes methods that physics rules out.`]],2,
 `Polymer guideline ranges: gravity above about 15 °API, viscosity below about 150 cp and temperature below about 200 °F (93 °C).`);
CK.m11n1=LAB(NUM('m11',`In Lab 13 with the default inputs, what is the cost per incremental barrel?`,`$/bbl`,cpb,0.01,
 `Read it from the lab text.`,
 `⟦c_{inc}=6/0.8+15=${f2(cpb)}⟧ dollars per barrel.`));
CK.m11q2=LAB(Q('m11',`In Lab 13 lower the probability of technical success from 0.60 to 0.20, keeping the other defaults. What happens?`,
 `EMV falls to about zero (${f2(eorEMV({...S0,p:0.2},70).emv)} million dollars) and the break-even oil price rises`,
 [[`EMV rises, because the failure case costs less than the success case earns`,`A lower success probability gives more weight to the failure case, so EMV falls.`],
  [`EMV does not change, because the success and failure NPVs are the same`,`The two NPVs differ. Only their weights change, and EMV follows the weights.`],
  [`EMV stays positive and the break-even price falls, because failure ends the spending`,`Failure still loses the capital. The break-even price rises as failure becomes likelier.`]],3,
 `⟦EMV=p\\,NPV_{success}+(1-p)\\,NPV_{failure}⟧ moves toward the failure NPV as ⟦p⟧ falls.`,1));
CK.m11n2=NUM('m11',`A project needs ⟦12⟧ million dollars of capital and is expected to recover ⟦1.5⟧ million STB of incremental oil, with an operating and chemical cost of ⟦9⟧ dollars per barrel. What is the cost per incremental barrel?`,`$/bbl`,12/1.5+9,0.01,
 `Spread the capital over the incremental barrels and add the cost per barrel.`,
 `⟦c_{inc}=12/1.5+9=${f2(12/1.5+9)}⟧ dollars per barrel.`);
CK.m11q3=Q('m11',`Why is the EMV often a better ranking number than the success-case NPV alone?`,
 `It weights the outcomes by probability, so a likely failure lowers a project's ranking`,
 [[`It ignores the cost of failure, which makes all projects comparable on one scale`,`EMV includes the cost of failure. That is its purpose.`],
  [`It equals the NPV of the most likely outcome, which is the scenario to plan the work around`,`EMV is a weighted average and can equal none of the individual outcomes.`],
  [`It removes the discount rate, so early and late cash flows count equally in the ranking`,`The discount rate stays inside each scenario NPV. EMV adds the probabilities.`]],0,
 `A weighted average over success and failure shows what the project is worth before the result is known.`);}
CK.m11n3=NUM('m11',`A project has ⟦NPV=+20⟧ million dollars on success and ⟦NPV=-6⟧ million dollars on failure, with a success probability of ⟦0.40⟧. What is the EMV, in million dollars?`,`$ million`,0.4*20+0.6*(-6),0.01,
 `Weight each NPV by its probability and add.`,
 `⟦EMV=0.40\\times20+0.60\\times(-6)=${f1(4.4)}⟧ million dollars.`);
CK.m11s=MS('m11',`Which statements about screening and economics are correct?`,
 [[`Screening ranges are best used to exclude methods, not to approve projects`,true,`Correct. They come from published field experience.`],
  [`A pilot can be worth its cost when it removes the failure branch cheaply`,true,`Correct. It raises the probability of success before the full spend.`],
  [`A lower discount rate raises the NPV of a project whose cash arrives late`,true,`Correct. Late cash is discounted less.`],
  [`A positive success-case NPV proves the project is worth doing`,false,`The failure case and its probability also matter, so check the EMV.`],
  [`Cost per incremental barrel includes only the chemical bought each year`,false,`It also includes the capital spread over the incremental oil.`]],
 `Combine physical screening with value under risk.`);
/* ---------------- M12 ---------------- */
{const PP={...WF0},fcc=floodCurve(PP),A08=npdAt(PP,0.8,fcc),imp=sim1d(PP,50,0.8,{implicit:true,dt:0.3}).Nout;
CK.m12q1=Q('m12',`What causes numerical diffusion in an upwind finite-difference scheme?`,
 `Truncation error acts like added diffusion, so a front is smeared over several cells`,
 [[`The simulator mixes the two fluids because the model includes capillary pressure at the cell faces`,`Numerical diffusion appears even with no capillary pressure at all.`],
  [`Relative permeability tables are interpolated, which adds random scatter to every cell`,`Interpolation is smooth and does not add scatter. The smearing comes from the difference scheme.`],
  [`The time step is too small, so errors from many steps add up in the front region`,`Smaller steps do not cause the smearing. It comes from the cell size.`]],2,
 `The effective coefficient is proportional to the cell size, so refinement reduces it.`);
CK.m12n1=LAB(NUM('m12',`In Lab 14 set 50 cells and a time of 0.80 PV, and choose the implicit step 0.30 PV. What oil produced does the implicit run give, in pore volumes?`,`PV`,imp,0.01,
 `Read the implicit value in the lab text.`,
 `The implicit run gives ${f3(imp)} pore volumes. The analytic value is ${f3(A08)}.`));
CK.m12q2=LAB(Q('m12',`In Lab 14 move from 300 cells down to 20 cells with the explicit step at 0.5. What happens to the saturation profile?`,
 `The front smears over more of the length and oil produced departs from the analytic curve`,
 [[`The front sharpens because fewer cells give a larger step and less accumulated error in total`,`Larger cells give more numerical diffusion, not less.`],
  [`The profile is unchanged, because the physics sets the answer and not the grid`,`The grid sets how well the scheme reproduces the physics.`],
  [`The solution becomes unstable at once, because 20 cells is below the stability limit`,`The step limit depends on the cell size and the slope. It is respected by the 0.5 setting.`]],1,
 `Numerical diffusion scales with the cell size, so coarse grids smear fronts.`,1));
CK.m12n2=NUM('m12',`An explicit model has ⟦N=60⟧ cells over the length and a largest fractional flow slope of ⟦f_w'^{max}=2.5⟧. How many time steps are needed at the stability limit to inject 1.2 pore volumes?`,`steps`,1.2/((1/60)/2.5),0.01,
 `Find the largest time step from the cell size and the slope, then divide the total time by it.`,
 `⟦\\Delta t_D=(1/60)/2.5=${f4((1/60)/2.5)}⟧, so ⟦1.2/${f4((1/60)/2.5)}=${f0(1.2/((1/60)/2.5))}⟧ steps.`);
CK.m12q3=Q('m12',`A model reproduces five years of pressure and rate history closely. What is the best use of it for forecasting?`,
 `Treat it as one of several matched models and show the forecast as a range`,
 [[`Use it as the single forecast, because a good match proves the inputs are right`,`Many different input sets can match the same history.`],
  [`Discard it, because no model that matches history can predict anything`,`A matched model is useful. It is just one of several to compare.`],
  [`Use it only for the first year, because the grid fails after that`,`Grid error depends on cell size and scheme, not on the length of the forecast.`]],3,
 `History matching is non-unique, so a forecast needs a range.`);}
CK.m12n3=NUM('m12',`A grid cell is ⟦330⟧ ft by ⟦330⟧ ft with ⟦h=25⟧ ft and ⟦\\phi=0.20⟧. What is its pore volume in reservoir barrels?`,`RB`,0.2*330*330*25/5.615,0.01,
 `Pore volume in cubic feet is the porosity times the cell volume. Convert to barrels with 5.615.`,
 `⟦V_p=0.20\\times330\\times330\\times25/5.615=${f0(0.2*330*330*25/5.615)}⟧ RB.`);
CK.m12s=MS('m12',`Which statements about simulation are correct?`,
 [[`Upwind weighting takes the flux from the cell the fluid comes from`,true,`Correct. This follows the direction of information flow.`],
  [`Explicit schemes need the time step to stay below a stability limit`,true,`Correct. The limit depends on the cell size and the steepest slope of the fractional flow curve.`],
  [`Many different sets of inputs can reproduce the same history`,true,`Correct. The match is not unique.`],
  [`A finer grid always leaves the answer unchanged`,false,`A finer grid reduces numerical diffusion and can change the answer.`],
  [`An implicit scheme removes numerical diffusion at any step size`,false,`Implicit steps are stable, but large steps add smearing.`]],
 `The scheme, the grid and the step each set the accuracy.`);
/* ---------------- Cumulative review ---------------- */
CK.rev1=NUM('rev',`A fractional flow curve has ⟦S_{wi}=0.25⟧, ⟦f_w(S_{wi})=0⟧, and a tangent point at ⟦S_w^*=0.55⟧ with ⟦f_w^*=0.72⟧. How many pore volumes are injected at breakthrough?`,`PV`,(0.55-0.25)/0.72,0.01,
 `The pore volumes at breakthrough are the reciprocal of the tangent slope.`,
 `⟦t_{D,bt}=(0.55-0.25)/0.72=${f3(0.3/0.72)}⟧.`);
CK.rev2=NUM('rev',`A flood has ⟦S_{wi}=0.20⟧, ⟦S_{or}=0.25⟧, ⟦E_A=0.70⟧ and ⟦E_V=0.65⟧. What is the ultimate recovery as a percent of the oil in place?`,`%`,100*0.7*0.65*(1-0.2-0.25)/0.8,0.01,
 `Find the displacement efficiency first, then multiply the three efficiencies.`,
 `⟦E_d=(1-0.20-0.25)/0.80=${f3(0.55/0.8)}⟧ and ⟦E_R=0.70\\times0.65\\times${f3(0.55/0.8)}=${f3(0.7*0.65*0.55/0.8)}⟧.`);
CK.rev3=Q('rev',`A layered reservoir with a Dykstra–Parsons coefficient of 0.8 is flooded with a mobility ratio of 1. Which statement fits?`,
 `A few high-permeability layers carry most of the water, so the water cut rises early`,
 [[`All layers break through together, because a unit mobility ratio makes the front uniform`,`Unit mobility ratio affects the front shape in each layer, not the contrast between layers.`],
  [`The coefficient is high, so the flood is stable and produces oil without water for a long time`,`A high coefficient means strong contrast, which brings early water.`],
  [`The coefficient describes the thickness of the sand and not the permeability contrast`,`It is a permeability-contrast measure.`]],0,
 `⟦V_{DP}⟧ near 0.8 means the layers differ greatly in permeability.`);
CK.rev4=NUM('rev',`A core data set has a median ⟦k_{50}=20⟧ md and ⟦k_{84.1}=8⟧ md. What is the Dykstra–Parsons coefficient?`,`dimensionless`,(20-8)/20,0.01,
 `Compare the median with the permeability one standard deviation below it.`,
 `⟦V_{DP}=(20-8)/20=0.60⟧.`);
CK.rev5=NUM('rev',`Find the injectivity index for ⟦k=50⟧ md, ⟦h=30⟧ ft, ⟦\\mu_w=0.8⟧ cp, ⟦B_w=1.0⟧, ⟦r_e=500⟧ ft, ⟦r_w=0.35⟧ ft and skin ⟦S=2⟧.`,`BWPD/psi`,IIradial(50,30,0.8,1,500,0.35,2),0.01,
 `Use the radial injectivity expression with the logarithm of the drainage ratio, minus 0.75, plus the skin.`,
 `⟦II=\\dfrac{0.00708\\times50\\times30}{0.8\\times1.0\\times[\\ln(500/0.35)-0.75+2]}=${f3(IIradial(50,30,0.8,1,500,0.35,2))}⟧ BWPD/psi.`);
CK.rev6=Q('rev',`A project must raise the capillary number by a factor of 1,000 to free trapped oil. Which lever can do that?`,
 `Cutting the interfacial tension by three orders of magnitude with surfactant`,
 [[`Raising the injection rate by a factor of 1,000 within the same pattern of wells`,`The pressure needed would exceed the parting pressure long before that.`],
  [`Raising the water viscosity by a factor of 1,000 with a polymer in the injected water`,`Polymer cannot reach a factor of 1,000, and it would also plug the rock.`],
  [`Raising the reservoir temperature by 1,000 °F with steam injected into the reservoir`,`Heat lowers viscosity but cannot supply that range of capillary number.`]],0,
 `⟦C_a\\propto\\mu u/\\sigma⟧, so only a large cut in ⟦\\sigma⟧ gives such a factor.`);
CK.rev7=NUM('rev',`Water of ⟦\\mu=3⟧ cp flows at ⟦u=2⟧ ft/D against an interfacial tension of ⟦15⟧ dyn/cm. What is the capillary number?`,`dimensionless`,3.528e-6*3*2/15,0.01,
 `Use ⟦C_a=3.528\\times10^{-6}\\mu u/\\sigma⟧.`,
 `⟦C_a=3.528\\times10^{-6}\\times3\\times2/15=${(3.528e-6*3*2/15).toExponential(2)}⟧.`);
CK.rev8=MS('rev',`Which statements are correct?`,
 [[`The Welge tangent gives the saturation just behind the water front`,true,`Correct. The tangent from the initial point marks the shock.`],
  [`Polymer improves sweep and leaves the residual oil nearly unchanged`,true,`Correct. It acts on the mobility ratio.`],
  [`Cost per incremental barrel combines the capital and the operating cost`,true,`Correct. Capital is spread over the incremental barrels.`],
  [`A finer simulation grid increases numerical diffusion`,false,`A finer grid reduces it.`],
  [`Areal sweep at breakthrough rises as the mobility ratio rises`,false,`A higher mobility ratio lowers it.`]],
 `Match each statement to the force or efficiency it concerns.`);
