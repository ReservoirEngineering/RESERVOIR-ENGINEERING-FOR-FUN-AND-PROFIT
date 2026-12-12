/* ============ ADDED ITEMS: lab-linked numerics, select-all items, cumulative review ============ */
const C='Correct.';
const LAB=(x)=>{x.tag='Lab check';return x};
// ---------- Lab-linked numerics ----------
CK.m1n3=LAB(NUM('m1',`In Lab 1 keep the water–air settings (σ = 72 mN/m, θ = 0°, Δρ = 1000 kg/m³) and change the throat radius until the water rises 10 ft. What radius is that, in µm?`,`µm`,4.8176,0.03,
 `Rearrange the rise equation for the radius, ⟦r=2\\sigma\\cos\\theta/(\\Delta\\rho\\,g\\,h)⟧ with ⟦h⟧ in metres (10 ft = 3.048 m), or set the lab and move the radius slider until the readout shows 10 ft.`,
 `⟦r=2(0.072)/(1000\\times9.807\\times3.048)=4.82\\times10^{-6}⟧ m. A 10 ft column needs a throat about five times wider than the 1 µm default, which gives 48 ft.`));
CK.m2n3=LAB(NUM('m2',`In Lab 2 keep ⟦S_{gt,\\max}=0.30⟧ and ⟦S_{gi,\\max}=0.80⟧ and move the reversal point to ⟦S_{gi}=0.70⟧. How much gas is trapped after imbibition?`,``,0.2847,0.02,
 `The trapping coefficient does not change when only the reversal point moves. Apply ⟦S_{gt}=S_{gi}/(1+C\\,S_{gi})⟧ with the same ⟦C⟧.`,
 `⟦C=3.333-1.25=2.083⟧, so ⟦S_{gt}=0.70/(1+2.083\\times0.70)=0.285⟧. Starting from 0.50 traps 0.245, so a deeper invasion traps more gas, but a smaller share of what was invaded.`));
CK.m3n3=LAB(NUM('m3',`In Lab 3 the contact angle is 30° and the capillary pressure for a 1 µm throat with σ = 26 mN/m is 6.53 psi. Set the angle to 60° with everything else unchanged. What is the capillary pressure in psi?`,`psi`,3.771,0.02,
 `Capillary pressure scales with ⟦\\cos\\theta⟧, so the ratio of the two answers is ⟦\\cos60^\\circ/\\cos30^\\circ⟧.`,
 `⟦6.53\\times0.5/0.866=3.77⟧ psi. A wider contact angle lowers the pressure even though the rock is still water-wet.`));
CK.m4n5=LAB(NUM('m4',`In Lab 4 the TKT threshold for gas–water (σ = 72 dyn/cm) is 979 psi at ⟦k=0.001⟧ mD. What permeability, in mD, gives a threshold of 200 psi?`,`mD`,0.02396,0.03,
 `The estimate is ⟦p\\approx0.43\\,\\sigma/\\sqrt{k}⟧. Solve for ⟦\\sqrt{k}⟧ first, then square it.`,
 `⟦\\sqrt{k}=0.43(72)/200=0.1548⟧, so ⟦k=0.024⟧ mD. Because ⟦p\\propto1/\\sqrt{k}⟧, raising the permeability 24 times lowers the threshold only about five times.`));
CK.m5n3=LAB(NUM('m5',`In Lab 5 change the field permeability to 10 mD and the field porosity to 0.10, keeping the lab core at 37 mD and 0.15. By what factor does the field ⟦p_c⟧ exceed the lab ⟦p_c⟧ at the same saturation?`,``,1.5706,0.02,
 `The lab-to-field factor is ⟦\\sqrt{(k^l\\phi^f)/(k^f\\phi^l)}⟧ when the fluids are the same.`,
 `⟦\\sqrt{(37\\times0.10)/(10\\times0.15)}=\\sqrt{2.467}=1.571⟧. The field rock is tighter, so it holds higher capillary pressures at each saturation.`));
CK.m6n4=LAB(NUM('m6',`In Lab 6 at the default fluid and rock settings, at what Darcy velocity does the inertial term reach 10% of the viscous term? Give the velocity in m/s.`,`m/s`,0.12666,0.03,
 `The ratio of inertial to viscous resistance is ⟦\\varepsilon=\\beta\\rho k\\,u/\\mu⟧. Set ⟦\\varepsilon=0.1⟧ and solve for ⟦u⟧ in SI units.`,
 `⟦u=0.1\\mu/(\\beta\\rho k)=0.1(10^{-3})/(10^{7}\\times800\\times9.87\\times10^{-14})=0.127⟧ m/s, about 36,000 ft/d. Ordinary reservoir flow is far below this, which is why Darcy works away from the well.`));
CK.m7n4=LAB(NUM('m7',`In Lab 7 the Kozeny–Carman permeability at the defaults is 704 mD. What tube radius, in µm, makes the capillary-bundle permeability equal to that value at ⟦\\phi=0.20⟧?`,`µm`,5.2718,0.03,
 `Use ⟦k=\\phi r^2/8⟧ in SI units (1 mD = 9.869×10⁻¹⁶ m²) and solve for ⟦r⟧.`,
 `⟦r=\\sqrt{8k/\\phi}=\\sqrt{8(6.95\\times10^{-13})/0.20}=5.27\\times10^{-6}⟧ m. The 10 µm default overshoots because the bundle model gives each tube a full-width path.`));
CK.m8n4=LAB(NUM('m8',`In Lab 8 the flow efficiency is 84% at ⟦s=1.46⟧. What skin factor halves the rate of the undamaged well, with all other inputs unchanged?`,``,7.7329,0.02,
 `Flow efficiency is ⟦\\ln(r_e/r_w)/[\\ln(r_e/r_w)+s]⟧. Set it equal to 0.5.`,
 `Halving the rate doubles the denominator, so ⟦s=\\ln(r_e/r_w)=\\ln(833/0.365)=7.73⟧.`));
CK.m9n4=LAB(NUM('m9',`In Lab 9a set the dip to 25° and keep ⟦p_0=1400⟧ psia and 42 °API oil. At what ⟦p_1⟧ does the flow stop?`,`psia`,1250.76,0.01,
 `No flow means equal potentials: ⟦p_1+\\gamma_oz_1=p_0⟧ with ⟦z_1=L\\sin\\theta⟧ and ⟦\\gamma_o=0.3531⟧ psi/ft.`,
 `⟦z_1=1000\\sin25^\\circ=422.6⟧ ft, so ⟦p_1=1400-0.3531(422.6)=1250.8⟧ psia. At 15° the same bed stops flowing at 1308.6 psia, so a steeper dip needs a bigger pressure offset.`));
CK.m9n5=LAB(NUM('m9',`In Lab 9b the time to reach pseudosteady state is 13.5 hours at the defaults (k = 50 mD). Change the permeability to 5 mD. How many hours now?`,`hr`,135,0.02,
 `The time is inversely proportional to permeability, with everything else fixed.`,
 `A 10-fold lower permeability gives a 10-fold longer time: 135 hours. In a nanodarcy shale the same estimate runs to years, which is why boundaries rarely matter there.`));
CK.m10n4=LAB(NUM('m10',`In Lab 10 at the defaults the pressure-squared rate differs from the pseudopressure rate by 3.8%. By what percentage does the linear Δp rate differ?`,`%`,27.0,0.05,
 `Read the table under the plots. The linear form holds ⟦\\mu z⟧ at the outer-boundary value.`,
 `The linear form overestimates by about 27%, against 3.8% for ⟦p^2⟧. With a drawdown from 3000 to 1000 psia, the property changes are too large for a constant ⟦B_g\\mu_g⟧.`));
CK.m11n3=LAB(NUM('m11',`In Lab 11a, at what water saturation do the Corey ⟦k_{rw}⟧ and ⟦k_{ro}⟧ curves cross at the default settings (⟦n_w=2.6,\\ n_o=2.1⟧)?`,``,0.549,0.01,
 `Read the crossover from the readout under the plot, or find the saturation where the two curves meet.`,
 `The Corey curves cross at ⟦S_w=0.549⟧. Raise ⟦n_w⟧ and the crossover moves right; raise ⟦n_o⟧ and it moves left.`));
CK.m12n4=LAB(NUM('m12',`In Lab 12d change layer 4 permeability from 5 mD to 50 mD and keep the thicknesses. What is the new parallel effective permeability in mD?`,`mD`,16.014,0.02,
 `Use the thickness-weighted arithmetic average: ⟦\\sum k_ih_i/\\sum h_i⟧.`,
 `⟦(1\\times20+0.1\\times10+20\\times30+50\\times10)/70=16.0⟧ mD. The perpendicular value barely moves because the 0.1 mD layer still controls it.`));
// ---------- New multiple-choice item for the residual-saturation material ----------
CK.m3q4=MCQ('m3','Predict',`Glass-bead packs are flooded with water at three wettabilities: water-wet, intermediate and strongly oil-wet. Which pattern of residual oil saturation is observed?`,
 [[`About 14% water-wet, over 30% intermediate, then lower again oil-wet`,C],[`Lowest at intermediate wetting, with larger values at both wettability extremes`,`That is reversed. The peak in residual oil is at intermediate wetting in these packs.`],[`The same value at every wettability, since the beads are identical`,`The packs are identical, but the fluid distribution is not. Wettability controls trapping.`],[`Rising steadily from water-wet to oil-wet, with no turnover`,`The value falls again in strongly oil-wet packs, so the trend is not monotonic.`]],0,
 `Wettability controls where the oil sits and how it is trapped, so residual saturation changes with wettability and does not rise or fall steadily from one extreme to the other.`);
// ---------- Select-all items (one per module) ----------
CK.m1s=MS('m1',`Which statements about capillary pressure are correct?`,
 [[`It is the pressure difference across a curved interface between two immiscible fluids`,true,`That is the definition: ⟦p_c=p_{nw}-p_w⟧, set by interfacial tension and curvature.`],[`For a given fluid pair and contact angle it rises as the pore throat narrows`,true,`⟦p_c=2\\sigma\\cos\\theta/r⟧, so it goes as ⟦1/r⟧.`],[`It depends on the fluid densities but not on the interfacial tension`,false,`Interfacial tension is the source of the pressure jump. Density only enters the height of the rise.`],[`A flat interface carries the same pressure jump as a curved one`,false,`A flat interface has infinite radius of curvature and no pressure difference.`]],
 `Capillary pressure comes from interfacial tension acting on a curved interface, and it grows as pores shrink.`);
CK.m2s=MS('m2',`Which statements about drainage, imbibition and trapping are correct?`,
 [[`At the same saturation the drainage curve lies above the imbibition curve`,true,`Drainage is controlled by narrow throats and needs higher pressure.`],[`Trapped nonwetting phase is immobile but still occupies pore volume`,true,`Disconnected blobs cannot flow, yet they take up space.`],[`Run slowly enough, imbibition retraces the drainage curve exactly`,false,`The loop comes from geometry and contact-angle hysteresis, not from speed.`],[`Land's relation says the trapped fraction of the invaded gas rises as the invasion gets larger`,false,`The trapped saturation rises but saturates, and the trapped fraction of what was invaded falls.`]],
 `The loop and the trapping are pore-scale effects. Land's relation captures the trapping with one coefficient.`);
CK.m3s=MS('m3',`Which statements about wettability are correct?`,
 [[`A contact angle near 90° gives a small capillary pressure`,true,`⟦\\cos\\theta\\approx0⟧, so either phase can enter easily.`],[`The Amott–Harvey index runs from +1 (water-wet) to −1 (oil-wet)`,true,`It is ⟦I_w-I_o⟧, each between 0 and 1.`],[`In Prudhoe Bay mixed-wet rock, higher initial water saturation went with more oil-wet behavior`,false,`It was the opposite: higher initial water saturation went with more water-wet rock.`],[`Wettability is fixed by the mineral alone and cannot change with exposure to crude oil or mud`,false,`Muds, injected water and polar crude components can all shift it.`]],
 `Wettability is measured by angle or core-scale index, and it can change with a rock's history.`);
CK.m4s=MS('m4',`Which statements about capillary-pressure models are correct?`,
 [[`Brooks–Corey gives a finite entry pressure at ⟦S_e=1⟧`,true,`⟦p_c(S_e=1)=p_e⟧.`],[`The shifted form is zero at ⟦S_e=1⟧, so ⟦p^*⟧ is not the entry pressure`,true,`It is a scale parameter, not an entry pressure.`],[`van Genuchten has a sharp, kinked entry pressure like Brooks–Corey`,false,`It is smooth through the entry region.`],[`The Thomeer hyperbola is a direct reservoir capillary-pressure function`,false,`It parameterizes mercury-injection data and needs scaling to reservoir fluids.`]],
 `Choose the model for the job: sharp entry for Brooks–Corey, smooth for van Genuchten, MICP structure for Thomeer.`);
CK.m5s=MS('m5',`Which statements about J-function scaling are correct?`,
 [[`It combines ⟦p_c,k,\\phi,\\sigma\\cos\\theta⟧ into one dimensionless group`,true,`⟦J=p_c\\sqrt{k/\\phi}/(\\sigma\\cos\\theta)⟧ up to the unit constant.`],[`It assumes similar pore geometry and wettability across the rocks`,true,`That is why rock typing comes first.`],[`It works unchanged between a clean sandstone and a vuggy carbonate`,false,`Pore geometry differs, so the curves do not collapse.`],[`It removes the need to know the interfacial tension`,false,`⟦\\sigma\\cos\\theta⟧ is part of the group.`]],
 `Scale only between comparable rocks, and carry σ cos θ with you.`);
CK.m6s=MS('m6',`Which statements about where Darcy's law applies are correct?`,
 [[`It applies when the Reynolds number in the pores is far below 1`,true,`Viscous forces dominate, so the inertial term drops out.`],[`Gas slippage raises the apparent permeability at low pressure`,true,`⟦k_{gas}=k(1+b_K/p)⟧.`],[`Inertial (Forchheimer) resistance makes the pressure drop smaller than Darcy predicts`,false,`It adds a term, so the pressure drop is larger.`],[`Darcy's law needs turbulent flow to apply`,false,`It is a laminar, creeping-flow result.`]],
 `Darcy's law is a low-Reynolds-number result with known corrections at either end.`);
CK.m7s=MS('m7',`Which statements about pore-scale models of permeability are correct?`,
 [[`For one tube, flow rate scales with the fourth power of the radius`,true,`⟦Q=\\pi r^4\\Delta p/(8\\mu L)⟧.`],[`The interstitial velocity is the Darcy velocity divided by the porosity`,true,`⟦v=u/\\phi⟧.`],[`Kozeny–Carman permeability does not depend on grain size`,false,`For spheres, ⟦k\\propto d^2⟧.`],[`The capillary-bundle estimate gives quantitatively accurate permeability for real rocks`,false,`Tortuosity and throat control make it qualitative.`]],
 `Pore-scale models give scaling laws. They are not substitutes for measurement.`);
CK.m8s=MS('m8',`Which statements about radial flow, skin and layering are correct?`,
 [[`Positive skin means damage and reduces the rate for a given drawdown`,true,`It adds to the logarithm in the denominator.`],[`Concentric zones in series combine through a logarithmic harmonic average`,true,`⟦1/k_{eff}=\\sum\\ln(r_{i+1}/r_i)/(k_i\\ln(r_e/r_w))⟧.`],[`Parallel layers combine with a harmonic average`,false,`Parallel layers add their capacities, an arithmetic average.`],[`Skin is a change in the reservoir permeability far from the well`,false,`It describes the near-well altered zone.`]],
 `Near-well low permeability is costly, and layer direction decides the averaging.`);
CK.m9s=MS('m9',`Which statements about flow geometries and regimes are correct?`,
 [[`Linear flow has a constant flow area along the flow path`,true,`Area does not change, so the pressure profile is linear.`],[`Flow potential includes gravity, so flow can go uphill`,true,`Fluids move from high to low potential, not high to low pressure.`],[`Spherical flow has area ⟦2\\pi rh⟧`,false,`That is radial flow. Spherical area is ⟦4\\pi r^2⟧.`],[`The time to pseudosteady state does not depend on permeability`,false,`⟦t_{pss}\\propto1/k⟧.`]],
 `Geometry fixes the area, potential fixes the direction, and permeability fixes the time scale.`);
CK.m10s=MS('m10',`Which statements about gas-rate equations are correct?`,
 [[`Pseudopressure accounts for the variation of ⟦\\mu⟧ and ⟦z⟧ with pressure`,true,`It is the integral of ⟦2p/\\mu z⟧.`],[`The ⟦p^2⟧ form is accurate where ⟦\\mu z⟧ is nearly constant, at low pressure`,true,`The integrand is then linear in ⟦p⟧.`],[`With 0.001127, ⟦B_g⟧ may be used in ft³/scf`,false,`This coefficient needs RB/scf. Using ft³/scf is off by 5.615.`],[`The linear form is the best choice for a large drawdown`,false,`It needs a small drawdown at high pressure.`]],
 `Match the equation to the pressure range, and keep the units of ⟦B_g⟧ consistent with the coefficient.`);
CK.m11s=MS('m11',`Which statements about relative-permeability models are correct?`,
 [[`Normalized saturation rescales between the irreducible water and residual oil endpoints`,true,`⟦S_{wn}=(S_w-S_{wir})/(1-S_{wir}-S_{orw})⟧.`],[`A larger Corey exponent bends a curve lower at intermediate saturation`,true,`A higher power of a fraction is smaller.`],[`The water endpoint ⟦k_{rw}^0⟧ is always 1`,false,`It is usually well below 1.`],[`Oil relative permeability is zero at irreducible water saturation`,false,`It is at its endpoint ⟦k_{ro}^0⟧ there.`]],
 `The endpoints carry rock-specific values, and the exponents carry the curve shape.`);
CK.m12s=MS('m12',`Which statements about three-phase flow, hysteresis and layering are correct?`,
 [[`Stone-type closures should reproduce the two-phase oil–water curve when ⟦S_g=0⟧`,true,`It is the edge check for the model.`],[`Flow perpendicular to layers uses a thickness-weighted harmonic average`,true,`The same flux crosses every layer.`],[`Flow parallel to layers uses a harmonic average`,false,`Parallel flow adds the rates, an arithmetic average.`],[`Gas hysteresis matters only for primary drainage, not for WAG`,false,`WAG cycles through scanning curves, so hysteresis is central.`]],
 `Check the model edges, document the variant, and match the averaging to the flow direction.`);
// ---------- Cumulative review ----------
CK.rev1=NUM('rev',`Using the lab core (⟦\\phi=0.15,\\ k=37⟧ mD, ⟦\\sigma\\cos\\theta=26⟧ dyn/cm), compute the J-function at ⟦S_w=0.406⟧, where the lab ⟦p_c=43.906⟧ psi.`,``,5.7447,0.02,
 `Use ⟦J=0.2166\\,p_c\\sqrt{k/\\phi}/(\\sigma\\cos\\theta)⟧.`,
 `⟦J=0.2166(43.906)(15.706)/26=5.74⟧.`);
CK.rev2=NUM('rev',`A well has ⟦r_e=833⟧ ft and ⟦r_w=0.365⟧ ft and a skin of +3. What fraction of the undamaged rate does it deliver at the same drawdown?`,``,0.7205,0.02,
 `The rate ratio is ⟦\\ln(r_e/r_w)/[\\ln(r_e/r_w)+s]⟧.`,
 `⟦7.733/(7.733+3)=0.72⟧: a skin of only 3 costs about 28% of the rate.`);
CK.rev3=NUM('rev',`A tight core has intrinsic permeability 0.05 mD and a slip factor of 60 psi. What apparent gas permeability does it show at a mean pressure of 30 psi?`,`mD`,0.15,0.02,
 `⟦k_{gas}=k(1+b_K/p_{avg})⟧.`,
 `⟦0.05(1+60/30)=0.15⟧ mD: three times the intrinsic value.`);
CK.rev4=MCQ('rev','Check',`A gas well has ⟦p_e=4500⟧ psia and ⟦p_{wf}=4000⟧ psia in a reservoir where ⟦2p/\\mu z⟧ is nearly constant above 4000 psia. Which treatment is adequate?`,
 [[`A linear Δp equation, since the integrand is nearly flat`,C],[`The p² form, since it is the standard for every gas well`,`The p² form needs ⟦\\mu z\\approx\\mathrm{const}⟧. Here it is the integrand ⟦2p/\\mu z⟧ that is constant.`],[`Only the full pseudopressure, since no simplification is ever safe`,`Pseudopressure is valid but unnecessary when the integrand is flat. Use it when it matters.`],[`None of them, because Darcy's law fails above 4000 psia`,`Darcy's law holds. The question is how to handle the property variation.`]],0,
 `When the integrand is flat, pseudopressure increments are proportional to pressure increments, which is the linear treatment.`);
CK.rev5=MCQ('rev','Check',`A core has an Amott–Harvey index of −0.6. Which description and relative-permeability signature fits?`,
 [[`Oil-wet, with the crossover at a low water saturation`,C],[`Water-wet, with the crossover at a high water saturation`,`A negative index means oil-wet. The water-wet crossover is at higher ⟦S_w⟧.`],[`Neutral, with no crossover between the two curves at all`,`An index of −0.6 is well away from zero, and the curves still cross.`],[`Water-wet, with the crossover at a low water saturation`,`The sign puts it on the oil-wet side.`]],0,
 `Negative Amott–Harvey values are oil-wet, and oil-wet rock moves the crossover to lower ⟦S_w⟧.`);
CK.rev6=NUM('rev',`Two equal-thickness layers have ⟦k=100⟧ mD and ⟦k=1⟧ mD. What is the effective permeability for flow perpendicular to the layers, in mD?`,`mD`,1.9802,0.02,
 `Use the harmonic average: ⟦1/k=\\sum f_i/k_i⟧ with ⟦f_i=0.5⟧.`,
 `⟦1/(0.5/100+0.5/1)=1.98⟧ mD. The 1 mD layer controls the result.`);
CK.rev7=MS('rev',`Which of these are good practice when you build multiphase flow functions for a simulator?`,
 [[`Keep the relative-permeability and capillary-pressure normalizations consistent`,true,`Mismatched endpoints give inconsistent saturation functions.`],[`Check the two-phase edges of a Stone-type closure`,true,`Edge checks catch the most common errors.`],[`Document which Stone or Killough variant is used`,true,`The same label can hide different equations.`],[`Take wettability as given and reuse one set of curves across rock types`,false,`Wettability and pore structure change the curves, so rock types need their own.`]],
 `Consistent endpoints, edge checks and documentation make the functions reproducible.`);
CK.rev8=MCQ('rev','Predict',`The permeability of a reservoir drops 100-fold, with all else unchanged. How does the time to reach pseudosteady state change?`,
 [[`It increases by a factor of 100, since time goes as 1/k`,C],[`It decreases by a factor of 100, since flow slows down`,`Lower permeability slows the pressure response, so the time increases.`],[`It increases by a factor of 10, since time goes as ⟦1/\\sqrt{k}⟧`,`The time is proportional to ⟦1/k⟧, not to ⟦1/\\sqrt{k}⟧.`],[`It does not change, since only drainage area matters`,`Permeability appears in the denominator of the estimate.`]],0,
 `⟦t_{pss}\\propto1/k⟧, so a 100-fold drop gives a 100-fold longer time.`);
