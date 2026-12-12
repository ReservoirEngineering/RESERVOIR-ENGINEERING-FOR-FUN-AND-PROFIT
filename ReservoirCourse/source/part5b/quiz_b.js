/* ============ CHECKS: modules 5-8 ============ */
/* ---------------- M5 ---------------- */
CK.m5q1=Q('m5',`Two line-drive layouts have the same well spacing. Which change gives the better areal sweep?`,
 `Staggering the rows, so the shortest and longest flow paths are closer in length`,
 [[`Placing each injector directly opposite a producer, so the shortest path is as short as possible`,`A direct line drive has a very short path between facing wells and a long one between others, so water breaks through early.`],
  [`Doubling the injection rate in a pattern of the same geometry, to push the fronts faster`,`Rate changes how fast water arrives. It does not change the shape of the flow lines or the sweep at breakthrough.`],
  [`Shutting in the injectors at the corners, so only the central ones inject into the area`,`Removing injectors leaves more of the pattern area with no path for water.`]],3,
 `Sweep at breakthrough improves when the flow paths are more nearly equal in length.`);
CK.m5n1=NUM('m5',`A five-spot has ⟦E_{A,bt}=0.55⟧. After the water injected reaches twice the breakthrough volume, what is the areal sweep?`,`fraction`,0.55+0.2749*Math.log(2),0.01,
 `Use the logarithmic relation with the ratio of water injected to water at breakthrough.`,
 `⟦E_A=0.55+0.2749\\ln2=${f3(0.55+0.2749*Math.log(2))}⟧.`);
CK.m5q2=LAB(Q('m5',`In Lab 5 set ⟦E_{A,bt}=0.60⟧. Compare raising ⟦W_i/W_{i,bt}⟧ from 1 to 2 with raising it from 2 to 4. What do you find?`,
 `Both steps add ${f2(0.2749*Math.log(2))} to the sweep, but the second needs twice as much extra water`,
 [[`The second step adds more sweep, because a bigger pattern volume is contacted at later times`,`Sweep follows the logarithm of the volume ratio, so equal ratios give equal gains. The first step is not smaller.`],
  [`The first step adds more, because the sweep grows linearly with the water injected`,`The curve is logarithmic, not linear. A doubling adds the same increment wherever it starts.`],
  [`Neither step changes it, because the sweep is fixed at the value reached at breakthrough`,`Sweep keeps growing after breakthrough, until it reaches 1.`]],2,
 `Each doubling adds ⟦0.2749\\ln2=${f3(0.2749*Math.log(2))}⟧. Going from 1 to 2 needs one breakthrough volume of water. Going from 2 to 4 needs two.`,1));
CK.m5n2=LAB(NUM('m5',`In Lab 5 set ⟦E_{A,bt}=0.50⟧. How many times the breakthrough volume of water must be injected for the areal sweep to reach 0.95?`,`W_i / W_i,bt`,Math.exp(0.45/0.2749),0.02,
 `Move the second slider until the sweep reads 0.95, or read the value from the lab text.`,
 `⟦W_i/W_{i,bt}=e^{(0.95-0.50)/0.2749}=${f2(Math.exp(0.45/0.2749))}⟧.`));
CK.m5q3=Q('m5',`An isolated pattern in a large reservoir shows an apparent areal sweep above 1. What explains this?`,
 `Water pulls in oil from outside the nominal pattern boundary, adding to the oil produced`,
 [[`The correlation fails, because areal sweep cannot be calculated for a single pattern`,`It can be calculated. The value is simply measured against the nominal pattern area.`],
  [`Water breaks through earlier in isolated patterns, so more volume is swept per barrel injected`,`Earlier breakthrough would lower the sweep at breakthrough, not raise it above 1.`],
  [`The displacement efficiency is above 1, because residual oil is lower in isolated patterns`,`Displacement efficiency cannot exceed 1. The extra comes from oil outside the pattern boundary.`]],2,
 `In a developed pattern, neighbouring patterns balance each other, so ⟦E_A\\le1⟧.`);
CK.m5n3=NUM('m5',`A five-spot has ⟦W_{i,bt}=120{,}000⟧ RB and ⟦E_{A,bt}=0.65⟧. What is the areal sweep after 300,000 RB have been injected?`,`fraction`,0.65+0.2749*Math.log(2.5),0.01,
 `Take the ratio of 300,000 to 120,000 first.`,
 `⟦E_A=0.65+0.2749\\ln2.5=${f3(0.65+0.2749*Math.log(2.5))}⟧.`);
CK.m5s=MS('m5',`Which statements about pattern floods are correct?`,
 [[`Areal sweep at breakthrough falls as the mobility ratio rises`,true,`Correct. A more mobile water front fingers toward the producer.`],
  [`Staggered line drive generally sweeps better than direct line drive at equal spacing`,true,`Correct. Staggering equalises the flow path lengths.`],
  [`Square development can be converted between five-spot and line-drive layouts`,true,`Correct. That is a main reason for choosing it.`],
  [`Areal sweep is unaffected by the water injected after breakthrough`,false,`Sweep keeps growing after breakthrough, though with rising water cut.`],
  [`Peripheral floods need more injectors per producer than five-spots do`,false,`They need fewer injectors per producer.`]],
 `Pattern choice trades sweep, flexibility and cost.`);
/* ---------------- M6 ---------------- */
{const Dd=dpStats(PERMS),l2=lorenz(dpLayers(PERMS,2)).L,l284=lorenz(PERMS).L,stV=stiles(layersFromV(0.6,10,10,0.2),1),r5=stilesAt(stV,5);
CK.m6q1=Q('m6',`What does a Dykstra–Parsons coefficient near 0.8 tell you about a reservoir, compared with one near 0.2?`,
 `Permeability contrast between layers is much larger, so water channels through a few layers`,
 [[`The reservoir is more uniform, so water will advance evenly through the whole thickness`,`A low coefficient means uniform permeability. A high one means strong contrast.`],
  [`The porosity is higher, so more oil is stored in the swept layers than in a coefficient of 0.2`,`The coefficient is calculated from permeability alone and says nothing about porosity.`],
  [`The reservoir is thicker, so more pay is available before water reaches the producer`,`The coefficient is dimensionless and is not a measure of thickness.`]],1,
 `⟦V_{DP}=(k_{50}-k_{84.1})/k_{50}⟧ grows as the spread in permeability grows.`);
CK.m6n1=NUM('m6',`A core data set has median permeability ⟦k_{50}=5.0⟧ md and ⟦k_{84.1}=2.6⟧ md. What is the Dykstra–Parsons coefficient?`,`dimensionless`,(5-2.6)/5,0.01,
 `Subtract the two permeabilities and divide by the median.`,
 `⟦V_{DP}=(5.0-2.6)/5.0=${f2((5-2.6)/5)}⟧.`);
CK.m6q2=LAB(Q('m6',`In Lab 6 move the number of layers from 284 (each core its own layer) down to 2. What happens to the Lorenz coefficient, and why?`,
 `It falls from ${f2(l284)} to ${f2(l2)}, because thick layers average out the contrast`,
 [[`It rises from ${f2(l284)} to ${f2(Math.min(0.95,l284+0.2))}, because fewer layers mean a more strongly bowed curve`,`Averaging cores together removes contrast, so the curve moves toward the diagonal.`],
  [`It stays at ${f2(l284)}, because the Lorenz coefficient depends only on the original core data`,`It depends on how the data are grouped into layers as well as on the data.`],
  [`It falls to zero at 2 layers, because two layers have identical permeability`,`Two layers still differ. The coefficient falls to ${f2(l2)}, not to zero.`]],3,
 `The coefficient measures contrast between layers. Grouping reduces contrast, so the choice of layer thickness matters.`,1));
CK.m6n2=LAB(NUM('m6',`In Lab 7 set ⟦V=0.60⟧, 10 layers and ⟦M=1⟧. What fraction of the displaceable oil is recovered at a water–oil ratio of 5? (Read the value from the lab text.)`,`fraction`,r5,0.04,
 `Set the three sliders, then read the recovery at WOR 5 from the lab text.`,
 `At ⟦\\mathrm{WOR}=5⟧ the Stiles curve gives about ${f2(r5)}.`));
CK.m6q3=Q('m6',`In the Stiles method with a unit mobility ratio, which layer breaks through first, and what sets how fast it does so?`,
 `The most permeable layer, because the front in each layer advances in proportion to its permeability`,
 [[`The thickest layer, because the front in a thick layer travels farther than in a thin one`,`Front speed depends on permeability, not thickness.`],
  [`The layer with the highest porosity, because it holds the most injected water per unit volume`,`Higher porosity slows the front. Permeability speeds it.`],
  [`The lowest layer, because gravity pulls the injected water to the bottom of the reservoir`,`The Stiles model neglects gravity and ranks layers by permeability only.`]],0,
 `At the same pressure gradient, a layer with twice the permeability moves its front twice as fast.`);
CK.m6n3=NUM('m6',`In a Stiles calculation the layers that have broken through hold 75% of the total flow capacity. What is the producing water–oil ratio (⟦M=1⟧)?`,`dimensionless`,0.75/0.25,0.01,
 `Water comes from the flooded layers, oil from the rest. Both rates scale with flow capacity.`,
 `⟦\\mathrm{WOR}=C_j/(1-C_j)=0.75/0.25=3.0⟧.`);
CK.m6s=MS('m6',`Which statements about layered reservoirs are correct?`,
 [[`The Dykstra–Parsons and Stiles models assume no crossflow between layers`,true,`Correct. Crossflow needs separate treatment, often by simulation.`],
  [`A Lorenz curve that bows farther above the diagonal indicates more heterogeneity`,true,`Correct. A few intervals then carry most of the flow.`],
  [`An unfavourable mobility ratio worsens channelling through the permeable layers`,true,`Correct. A mobile front runs through the easy layers faster.`],
  [`A Dykstra–Parsons coefficient of 0 describes the most heterogeneous reservoir`,false,`Zero means perfectly uniform permeability.`],
  [`Vertical sweep is controlled mainly by the well pattern seen in plan view`,false,`Layering and gravity control it. Plan view patterns set the areal sweep.`]],
 `Contrast between layers drives early breakthrough and low vertical sweep.`);}
/* ---------------- M7 ---------------- */
{const II0=IIradial(100,20,0.5,1.02,660,0.35,0),II10=IIradial(100,20,0.5,1.02,660,0.35,10),II50=IIradial(50,20,0.5,1.02,660,0.35,0),Wf=fillUp(0.2,25,20*43560,0.25,0.05,1.0);
CK.m7q1=Q('m7',`A well injects water into an oil zone. As the water bank grows, injectivity changes even though the pressures stay fixed. Why?`,
 `Fluid mobility near the well changes as the bank grows, so the pressure drop across it changes`,
 [[`The permeability of the rock grows as more water passes through the pores of the zone`,`Rock permeability does not rise simply because water passes through it. The change is in the mobility of the fluids.`],
  [`The parting pressure rises as the bank grows, so the injector can take more water`,`The parting pressure is set by the rock stress and does not follow the bank radius.`],
  [`The oil in the bank turns to water, which has a lower formation volume factor than the oil`,`Volume factors do not change the injectivity in this way. Bank mobility does.`]],2,
 `The pressure drop is the sum across the banks, each with its own mobility. As the banks change, so does the sum.`);
CK.m7n1=NUM('m7',`Find the injectivity index for ⟦k=50⟧ md, ⟦h=30⟧ ft, ⟦\\mu_w=0.6⟧ cp, ⟦B_w=1.0⟧, ⟦r_e=500⟧ ft, ⟦r_w=0.3⟧ ft and ⟦S=2⟧.`,`BWPD/psi`,IIradial(50,30,0.6,1.0,500,0.3,2),0.01,
 `Find the bracket ⟦\\ln(r_e/r_w)-0.75+S⟧ first, then use the oilfield-unit constant 0.00708.`,
 `The bracket is ⟦\\ln(500/0.3)-0.75+2=${f3(Math.log(500/0.3)-0.75+2)}⟧, so ⟦II=0.00708\\times50\\times30/(0.6\\times1.0\\times${f3(Math.log(500/0.3)-0.75+2)})=${f2(IIradial(50,30,0.6,1.0,500,0.3,2))}⟧.`);
CK.m7q2=LAB(Q('m7',`In Lab 8 (default settings) raise the skin from 0 to 10. What happens to the injectivity index?`,
 `It falls from ${f2(II0)} to ${f2(II10)} BWPD/psi, because skin adds resistance to the flow`,
 [[`It rises from ${f2(II0)} to ${f2(II0*1.4)} BWPD/psi, because a higher skin stimulates the well`,`A positive skin is damage. It adds resistance and lowers injectivity.`],
  [`It stays at ${f2(II0)} BWPD/psi, because skin affects only the producers`,`Skin is a property of any well, injector or producer.`],
  [`It falls to zero, because a skin of 10 closes the well completely`,`The skin adds 10 to a bracket of 6.8, so injectivity falls by about 60%, not to zero.`]],1,
 `⟦II\\propto1/[\\ln(r_e/r_w)-0.75+S]⟧, and the bracket goes from 6.79 to 16.79.`,1));
CK.m7n2=LAB(NUM('m7',`In Lab 8 set the permeability to 50 md and the parting pressure to 3,800 psi (leave the rest at the defaults). What is the maximum injection rate below the parting pressure?`,`BWPD`,II50*1300,0.02,
 `Read the maximum rate from the lab text after changing the two inputs.`,
 `⟦II=${f2(II50)}⟧ BWPD/psi and ⟦\\Delta p=3800-2500=1300⟧ psi, so ⟦i_{w,max}=${f0(II50*1300)}⟧ BWPD.`));
CK.m7q3=Q('m7',`In a step-rate test the plot of bottomhole pressure against injection rate is a straight line up to a point and then bends to a lower slope. What does the bend show?`,
 `Fracture initiation, because the formation takes more water per psi once the rock parts`,
 [[`Wellbore storage, because the well is still filling with fluid at the start of each rate`,`Storage affects the early time behaviour of one rate, not the pressure at stabilised rates.`],
  [`The end of fill-up, because the gas has been compressed and so the pressure builds faster`,`Fill-up delays the pressure build-up and does not create a bend in a stabilised step-rate plot.`],
  [`A change in water viscosity, because the injection water has cooled on its way down`,`A viscosity change would not appear as a sudden break at a particular pressure.`]],3,
 `The bend marks the parting pressure, and it is why the maximum rate in the injectivity model is set at that pressure.`);
CK.m7n3=NUM('m7',`A region of 20 acres (1 acre = 43,560 ft²) has ⟦\\phi=0.20⟧, ⟦h=25⟧ ft and ⟦B_w=1.0⟧. It must be filled from ⟦S_{gi}=0.25⟧ to ⟦S_{gf}=0.05⟧ at 800 STB/D. How long does fill-up take?`,`years`,Wf/(365.25*800),0.02,
 `Find the water volume to fill the region first, then divide by the yearly injection.`,
 `⟦W_{if}=0.20\\times25\\times871{,}200\\times0.20/(5.615\\times1.0)=${f0(Wf)}⟧ STB, so ⟦t_f=${f0(Wf)}/(365.25\\times800)=${f2(Wf/(365.25*800))}⟧ years.`);
CK.m7s=MS('m7',`Which statements about injection and fill-up are correct?`,
 [[`Fill-up volume scales with porosity and thickness, while injectivity scales with permeability and thickness`,true,`Correct. They respond to different rock properties.`],
  [`The injection pressure at the well is found from the surface pressure plus the hydrostatic head minus friction`,true,`Correct. That is the bottomhole pressure balance.`],
  [`Compressing gas during fill-up reduces the water needed to reach the target gas saturation`,true,`Correct. Pressure rise shrinks the gas volume.`],
  [`Injectivity is fixed by the rock permeability alone and does not depend on skin`,false,`Skin adds resistance and lowers injectivity.`],
  [`A step-rate test needs a shut-in period before the first rate step to find the parting pressure`,false,`A step-rate test steps the rate up and finds the bend. A falloff test uses shut-in.`]],
 `Fill-up and injectivity decide whether an interval is worth flooding.`);}
/* ---------------- M8 ---------------- */
{const sMid=SorCa(CaNum(1,1,30),0.3,0.03,2e-5,1.5),s01=SorCa(CaNum(1,1,0.1),0.3,0.03,2e-5,1.5),Mv=Mend({...WF0,muw:20});
CK.m8q1=Q('m8',`A project plans to add surfactant to cut the interfacial tension by a factor of 10,000. Which efficiency does the project mainly aim to improve, and how?`,
 `Displacement efficiency, by lifting the capillary number so less oil stays trapped`,
 [[`Areal sweep, by making the injected water more viscous so that it fingers less`,`Raising the water viscosity is what polymer does. Surfactant acts on the interfacial tension.`],
  [`Vertical sweep, by plugging the most permeable layers so that water enters tighter rock`,`Plugging thief layers is done with gels and foams, which are conformance treatments.`],
  [`Overall recovery, by raising the oil viscosity so that the oil moves faster than water`,`Raising the viscosity of the oil would raise the mobility ratio, which is unfavourable.`]],0,
 `Capillary number ⟦C_a\\propto1/\\sigma⟧, so a 10,000-fold drop in tension gives a 10,000-fold rise in ⟦C_a⟧.`);
CK.m8n1=NUM('m8',`Water with a viscosity of 2 cp flows at ⟦u=0.5⟧ ft/D against an interfacial tension of 0.01 dyn/cm. What is the capillary number?`,`dimensionless`,3.528e-6*2*0.5/0.01,0.02,
 `Use the capillary number with the oilfield constant 3.528 × 10⁻⁶. Give your answer as a plain number, for example 0.0001.`,
 `⟦C_a=3.528\\times10^{-6}\\times2\\times0.5/0.01=${(3.528e-6*2*0.5/0.01).toExponential(2)}⟧.`);
CK.m8q2=LAB(Q('m8',`In Lab 9 with the defaults (1 cp, 30 dyn/cm), lower the interfacial tension to 0.1 dyn/cm. What happens to the residual oil saturation?`,
 `It falls from ${f3(sMid)} to about ${f3(s01)}, because the capillary number has entered the range that frees oil`,
 [[`It stays at ${f3(sMid)}, because the tension has to fall below 0.001 dyn/cm for any effect`,`The curve starts to fall well before that. At 0.1 dyn/cm the reduction is already large.`],
  [`It rises to about ${f3(Math.min(0.35,sMid+0.03))}, because a lower tension traps more oil in the pores`,`Lower tension weakens capillary trapping and lowers residual oil.`],
  [`It falls to the minimum of 0.03, because any tension reduction removes all the residual oil`,`The reduction is partial at 0.1 dyn/cm. The minimum needs a much lower tension.`]],1,
 `⟦C_a⟧ rises by a factor of 300, which takes it past the characteristic value ⟦C_a^*=2\\times10^{-5}⟧ on the desaturation curve.`,1));
CK.m8n2=LAB(NUM('m8',`In Lab 9 set the aqueous viscosity to 20 cp (leave the oil viscosity at 2.01 cp). What is the end-point mobility ratio?`,`dimensionless`,Mv,0.03,
 `Read it from the lab text.`,
 `⟦M=(1/20)/(1/2.01)=${f2(Mv)}⟧.`));
CK.m8q3=Q('m8',`A polymer flood is run in a rock that has already reached its waterflood residual oil saturation. What should you expect?`,
 `Better sweep from a lower mobility ratio, with little change in the residual oil in the swept rock`,
 [[`A large drop in residual oil, because the viscous polymer solution raises the capillary number enough`,`The tension is unchanged and the viscosity rise is small compared with the factor needed.`],
  [`No change in recovery, because polymer cannot alter any displacement property of the flood`,`Polymer lowers the mobility ratio, which improves sweep, so recovery can rise.`],
  [`A rise in the residual oil, because a viscous solution traps oil in the smallest pores`,`Residual oil is controlled mainly by the capillary number and wettability, not by trapping caused by polymer.`]],3,
 `Polymer acts on ⟦M⟧, not on ⟦\\sigma⟧. The capillary number rises only by the viscosity factor.`);
CK.m8n3=NUM('m8',`A capillary desaturation curve has ⟦S_{or,ref}=0.28⟧, ⟦S_{or,min}=0.04⟧ and ⟦m=1.5⟧. What is ⟦S_{or}⟧ at a capillary number equal to ⟦C_a^*⟧?`,`S_or`,0.04+(0.28-0.04)/2,0.02,
 `At ⟦C_a=C_a^*⟧ the ratio inside the bracket is 1.`,
 `⟦S_{or}=0.04+(0.28-0.04)/(1+1)=${f2(0.16)}⟧.`);
CK.m8s=MS('m8',`Which statements about enhanced recovery mechanisms are correct?`,
 [[`Mixed-wet rocks often leave the lowest residual oil after long flooding`,true,`Correct. Wettability changes how oil is held and drained.`],
  [`Polymer mainly improves macroscopic sweep through mobility control`,true,`Correct. It raises the aqueous viscosity.`],
  [`Foams and gels divert flow from swept zones into bypassed rock`,true,`Correct. They reduce permeability where water has already gone.`],
  [`Raising the injection rate alone is enough to reach the capillary numbers needed for ganglia`,false,`The factor needed is thousands. Only tension reduction can supply that.`],
  [`The capillary number compares gravity forces with viscous forces`,false,`It compares viscous forces with capillary forces.`]],
 `Match the mechanism to the efficiency it acts on.`);}
