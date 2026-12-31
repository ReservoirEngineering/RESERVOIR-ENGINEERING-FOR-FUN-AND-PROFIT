/* ============ CHECKS: modules 1-6 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const _c1=contacts({z:-7272,p:3394.5},{z:-7474,p:3475.4},0.32,0.465);
/* ---------------- M1 ---------------- */
CK.m1q1=LAB(MCQ('m1','Check',`In Lab 1 raise the oil-well pressure by 5 psi and leave everything else at its default. What happens to the free-water level?`,[
 [`It moves about 34 ft deeper, so a few psi shift the contact a lot`,`Correct.`],
 [`It moves about 34 ft shallower, because higher pressure pushes the contact upward`,`A higher oil pressure puts the oil line above its old position, so the lines cross deeper, not shallower.`],
 [`It moves about 5 ft deeper, one foot for every psi added to the oil well`,`The shift is divided by the gradient difference of 0.145 psi/ft, so each psi moves the contact about 7 ft.`],
 [`It does not move, because the contact depends only on the two fluid gradients`,`The crossing depth also depends on the measured pressures, so a pressure change moves it.`]],0,
 `The FWL moves from −7,361.9 ft to −7,396.3 ft. A small pressure error becomes a large depth error because the two gradients are close.`));
CK.m1q2=MCQ('m1','Check',`Which statement is true at the free-water level?`,[
 [`Oil and water pressures are equal, so the capillary pressure between the phases is zero`,`Correct.`],
 [`Water saturation falls to its irreducible value because oil first appears at this depth`,`At the FWL the rock is fully water-filled. Saturation changes only above it, over the transition zone.`],
 [`Oil saturation is at its maximum because the oil column is thickest at the lowest point`,`Oil saturation is zero at the FWL and rises with height. The oil column does not start with a high saturation.`],
 [`The pressure is the same in every fluid at all depths, so the gradient there is zero`,`Pressure still increases with depth. Only the oil and water pressures are equal at this one depth.`]],1,
 `Capillary pressure is the oil pressure minus the water pressure, so it is zero where the lines cross.`);
CK.m1q3=MCQ('m1','Check',`A well finds oil down to −7,285 ft. A colleague says the free-water level is therefore at −7,285 ft. What is wrong with that?`,[
 [`The lowest oil seen depends on where wells were drilled, and the FWL can be deeper than any well found oil`,`Correct.`],
 [`The FWL sits above the lowest known oil, because oil cannot lie below its own free-water level`,`This reverses the order. Oil sits above the FWL, so the lowest known oil is above it or at it, never below.`],
 [`Free-water levels are defined only by saturation measurements on core, and not by logs or by pressures`,`Pressure lines are a standard way to locate the FWL, and the lab does exactly that.`],
 [`The oil gradient is zero in a transition zone, so the depth of the last oil is not a valid measurement`,`The gradient in the oil leg is constant. The point is that a drilled well samples one place only.`]],2,
 `Lowest known oil gives a bound. The pressure lines give a number, and the difference is the margin the team uses in volumetrics.`);
CK.m1n1=NUM('m1',`Using the lab defaults (FWL ⟦p=${_c1.pFWL.toFixed(1)}⟧ psia at ${(-_c1.zFWL).toFixed(1)} ft subsea, ⟦\\gamma_o=0.320⟧ psi/ft), what is the oil pressure 100 ft above the FWL?`,`psia`,_c1.pFWL-0.32*100,0.002,
 `Moving up 100 ft in oil lowers the pressure by ⟦\\gamma_o\\times100⟧. Subtract it from the FWL pressure.`,
 `⟦p=${_c1.pFWL.toFixed(1)}-0.320\\times100=${(_c1.pFWL-32).toFixed(1)}⟧ psia.`);
{const c=contacts({z:-5000,p:2500},{z:-5200,p:2590},0.32,0.465);
CK.m1n2=NUM('m1',`An oil point (−5,000 ft, 2,500 psia) and a water point (−5,200 ft, 2,590 psia) are measured, with gradients 0.320 and 0.465 psi/ft. How deep is the free-water level, in ft below sea level?`,`ft`,-c.zFWL,0.002,
 `Write both lines, ⟦p_o+\\gamma_o(z_o-z)⟧ and ⟦p_w+\\gamma_w(z_w-z)⟧, set them equal and solve for ⟦z⟧.`,
 `⟦z=\\dfrac{(2500+0.32(-5000))-(2590+0.465(-5200))}{0.32-0.465}=${c.zFWL.toFixed(1)}⟧ ft, so the FWL is ${(-c.zFWL).toFixed(1)} ft below sea level.`)}
{const g=contacts({z:-7272,p:3394.5},{z:-7474,p:3475.4},0.35,0.465);
CK.m1n3=LAB(NUM('m1',`In Lab 1 set the oil gradient to 0.350 psi/ft and leave the pressures and the water gradient at their defaults. How deep is the free-water level, in ft below sea level?`,`ft`,-g.zFWL,0.002,
 `A denser oil lowers the gap between the two gradients, which moves the crossing. Read the FWL from the lab readout or redo the algebra with ⟦\\gamma_o=0.350⟧.`,
 `⟦z=\\dfrac{(3394.5+0.350(-7272))-(3475.4+0.465(-7474))}{0.350-0.465}=${g.zFWL.toFixed(1)}⟧ ft, which is ${(-g.zFWL).toFixed(1)} ft below sea level and ${(_c1.zFWL-g.zFWL).toFixed(1)} ft deeper than with 0.320 psi/ft.`))}
CK.m1s=MS('m1',`Which statements about pressure gradients and contacts are correct?`,
 [[`The water gradient (0.465 psi/ft) is larger than a typical oil gradient (0.320 psi/ft)`,true,`Water is denser, so pressure rises faster with depth in water.`],
  [`The FWL is found where the oil and water pressure lines meet`,true,`There the two phase pressures are equal and ⟦p_c=0⟧.`],
  [`The highest known water marks the position of the FWL exactly`,false,`It is only a bound. The FWL can be shallower or deeper depending on where water was first seen.`],
  [`A 1 psi error in one pressure can move the computed FWL by several feet`,true,`The gradients differ by only 0.145 psi/ft, so a 1 psi change shifts the crossing by about ⟦1/0.145≈7⟧ ft.`],
  [`The oil leg gradient is zero because oil is a liquid`,false,`Oil has weight, so pressure increases with depth in the oil leg at its own gradient.`]],
 `Two gradients and two measured points fix the FWL. The result is sensitive to small pressure errors.`);
/* ---------------- M2 ---------------- */
const _hAt=(pe,lam,Swi,sw,dg)=>pe*Math.pow((sw-Swi)/(1-Swi),-1/lam)/dg;
CK.m2q1=MCQ('m2','Check',`Why is there a transition zone, instead of a sharp change from all water to mostly oil at the free-water level?`,[
 [`Oil must exceed the entry pressure of the pores, and the pressure difference grows only gradually with height`,`Correct.`],
 [`Oil and water mix freely in the pores, so saturation changes smoothly with no role for capillary forces`,`The fluids are immiscible. The shape of the zone comes from capillary forces, not from mixing.`],
 [`The aquifer pressure fluctuates in time, so the contact moves up and down and smears the saturation`,`Contacts can move over geologic time, but the zone exists in a static, equilibrated column as well.`],
 [`Gravity acts on the oil but not on the water, so the oil climbs slowly through the rock above the FWL`,`Gravity acts on both fluids. It is the difference in their weights that builds pressure with height.`]],0,
 `Height times the gradient difference gives the capillary pressure that pushes oil into pores, first the largest and then smaller ones.`);
CK.m2q2=MCQ('m2','Check',`Two reservoirs have the same free-water level. One rock is tight (large entry pressure) and the other is clean sandstone. Which statement is correct?`,[
 [`The tight rock has a thicker transition zone, so a contact picked at a given saturation sits higher above the FWL`,`Correct.`],
 [`The clean sandstone has the thicker zone because it holds more fluid and takes longer to drain`,`A thick zone comes from large entry pressure, which is the tight rock's property.`],
 [`Both rocks have the same transition zone because it depends only on the fluid densities`,`Density sets the gradient difference, but the rock's capillary curve sets how much height is needed.`],
 [`The tight rock has no transition zone, because very small pores trap water and stop all movement`,`Small pores are why entry pressure is large. They produce a thicker zone, not an absent one.`]],1,
 `Entry height is ⟦p_e/(\\gamma_w-\\gamma_o)⟧, so doubling the entry pressure doubles the height of the 100%-water level.`);
CK.m2q3=LAB(MCQ('m2','Check',`In Lab 2 double the entry pressure from 2 psi to 4 psi and leave everything else alone. What happens to the height of the S_w = 0.50 contact above the FWL?`,[
 [`It stays at 23.9 ft, because the free-water level alone fixes the height of every contact`,`The FWL fixes where the pressures are equal, but the height of a saturation contact above it depends on the rock.`],
 [`It doubles, from 23.9 ft to 47.8 ft, since height scales with entry pressure`,`Correct.`],
 [`It rises by only about 14 ft, because only the water-saturated level responds`,`Every height in the zone scales with the entry pressure, so the S_w = 0.50 contact also doubles.`],
 [`It falls to about 12 ft, because a tighter rock holds more water close to the FWL`,`A tighter rock needs a longer oil column to displace water, so the zone gets taller, not shorter.`]],1,
 `With the same density contrast, every height in the zone is proportional to the entry pressure.`));
CK.m2n1=NUM('m2',`A rock has an entry pressure of 3.0 psi. With ⟦\\gamma_w-\\gamma_o=0.145⟧ psi/ft, how high above the FWL is the 100%-water level, in ft?`,`ft`,3.0/0.145,0.01,
 `At the entry pressure, gravity just balances capillarity: ⟦p_e=(\\gamma_w-\\gamma_o)h_e⟧.`,
 `⟦h_e=3.0/0.145=${(3/0.145).toFixed(1)}⟧ ft.`);
CK.m2n2=NUM('m2',`With ⟦p_e=2.0⟧ psi, ⟦\\lambda=2⟧, ⟦S_{wi}=0.25⟧ and ⟦\\gamma_w-\\gamma_o=0.145⟧ psi/ft, how high above the FWL is the point where ⟦S_w=0.60⟧?`,`ft`,_hAt(2,2,0.25,0.6,0.145),0.01,
 `Invert ⟦S_w=S_{wi}+(1-S_{wi})(p_e/p_c)^\\lambda⟧ for ⟦p_c⟧, then divide by the gradient difference.`,
 `⟦S_e=(0.60-0.25)/0.75=0.467⟧, ⟦p_c=2.0\\,(0.467)^{-1/2}=${(2*Math.pow(0.35/0.75,-0.5)).toFixed(2)}⟧ psi, ⟦h=p_c/0.145=${_hAt(2,2,0.25,0.6,0.145).toFixed(1)}⟧ ft.`);
CK.m2n3=LAB(NUM('m2',`In Lab 2 set the contact angle to 60° and leave everything else at its default. How high above the FWL is ⟦S_w=0.50⟧, in ft?`,`ft`,_hAt(2*Math.cos(Math.PI/3),2,0.25,0.5,0.145),0.02,
 `Cos 60° = 0.5, so the effective entry pressure is 1.0 psi. Read the height from the lab, or compute it with the same inversion as before.`,
 `⟦p_e=2.0\\cos60°=1.0⟧ psi, ⟦p_c=1.0\\,(0.3333)^{-1/2}=1.732⟧ psi, ⟦h=1.732/0.145=${_hAt(1,2,0.25,0.5,0.145).toFixed(1)}⟧ ft. For a water-wet rock the same saturation sits ${_hAt(2,2,0.25,0.5,0.145).toFixed(1)} ft above the FWL.`));
CK.m2s=MS('m2',`Which statements about the transition zone and the contact are correct?`,
 [[`A contact used in a volumetric model is a convention that must be stated with the volume`,true,`Different teams pick different saturations or cut-offs, and the volume changes with the choice.`],
  [`A smaller pore-size index ⟦\\lambda⟧ gives a broader transition zone`,true,`A small ⟦\\lambda⟧ means a wide pore-size distribution, so saturation changes slowly with height.`],
  [`The 100%-water level coincides with the FWL`,false,`It lies above the FWL by the entry height ⟦p_e/(\\gamma_w-\\gamma_o)⟧.`],
  [`Making the rock less water-wet lowers the effective entry pressure`,true,`The entry pressure scales with ⟦\\cos\\theta⟧.`],
  [`The transition zone thickness depends only on the oil gradient`,false,`It depends on the gradient difference and on the rock's capillary curve.`]],
 `The FWL is a pressure statement. The transition zone and the contact are rock statements.`);
/* ---------------- M3 ---------------- */
const _N3=(V,phi,ntg,swi,boi)=>7758.4*V*phi*ntg*(1-swi)/boi;
CK.m3q1=MCQ('m3','Check',`What does the factor 7758.4 in the volumetric equation do?`,[
 [`It converts acre-feet of pore volume to barrels, since one acre-foot holds 7,758.4 bbl`,`Correct.`],
 [`It converts reservoir barrels to stock-tank barrels, which would be the role of the oil volume factor`,`The conversion between reservoir and stock-tank barrels is the division by ⟦B_{oi}⟧, not this constant.`],
 [`It converts porosity from a percentage to a fraction, so that the product is dimensionless`,`Porosity is entered as a fraction already. The constant has units of barrels per acre-foot.`],
 [`It corrects the net thickness for well deviation, which depends on the structure and the well path`,`No such correction is part of this constant. It is a pure unit conversion.`]],0,
 `One acre-foot is 43,560 ft³, and 43,560/5.615 = 7,758.4 bbl.`);
CK.m3q2=LAB(MCQ('m3','Check',`In Lab 3 switch from the trapezoidal rule to Simpson's rule at the default contour areas. How does the oil in place change?`,[
 [`It falls by about 10%, because Simpson's rule removes the extra volume of each slab`,`The two rules differ in how they weight the areas, and for these smooth contours they agree closely.`],
 [`It rises by about 10%, because Simpson's rule adds curvature that the trapezoid misses`,`Curvature corrections are small when areas change smoothly, here under 1%.`],
 [`It falls by about 0.15%, from 2.249 to 2.246 MMSTB, which is small`,`Correct.`],
 [`It does not change at all, because both rules use exactly the same contour areas`,`The same areas are used, but the weights differ, so the result moves slightly from 3,524.16 to 3,519.04 acre-ft.`]],2,
 `The integration rule is a small effect compared with the uncertainty in the contact, porosity and saturation.`));
CK.m3q3=MCQ('m3','Check',`Why do teams quote a range of volumetric oil in place instead of one number?`,[
 [`Area, porosity, saturation and net-to-gross all carry error, and the errors multiply in the product`,`Correct.`],
 [`The integration rule can differ by a factor of two, so no single rule can be trusted for the structure`,`The two rules differ by 0.15% here. Rule choice is a minor term compared with the property uncertainty.`],
 [`The stock-tank barrel changes with reservoir pressure, so oil in place is not defined at a single time`,`The stock-tank barrel is fixed. Reservoir pressure changes ⟦B_o⟧, which is already in the equation.`],
 [`Oil in place cannot be measured, so any number has no physical meaning and only a range is honest`,`The number has meaning. Only its accuracy is limited, and production data narrow it later.`]],1,
 `A range is the honest report, and material balance (Modules 4 to 7) is one way to narrow it.`);
CK.m3n1=NUM('m3',`A structure has a gross rock volume of 3,000 acre-ft, ⟦\\phi=0.20⟧, ⟦N/G=0.80⟧, ⟦S_{wi}=0.30⟧ and ⟦B_{oi}=1.30⟧ RB/STB. What is the oil in place, in MMSTB?`,`MMSTB`,_N3(3000,0.2,0.8,0.3,1.3)/1e6,0.01,
 `Multiply 7,758.4 by the volume, porosity, net-to-gross and ⟦(1-S_{wi})⟧, then divide by ⟦B_{oi}⟧.`,
 `⟦N=7758.4\\times3000\\times0.20\\times0.80\\times0.70/1.30=${_N3(3000,0.2,0.8,0.3,1.3).toFixed(0)}⟧ STB, or ${(_N3(3000,0.2,0.8,0.3,1.3)/1e6).toFixed(3)} MMSTB.`);
CK.m3n2=NUM('m3',`Contour areas of 100, 70 and 30 acres at heights 0, 2 and 4 ft above the contact. What is the volume from Simpson's 1/3 rule, in acre-ft?`,`acre-ft`,simpsonHybrid([0,2,4],[100,70,30]),0.002,
 `With one pair of intervals: ⟦V=\\Delta h/3\\,[A_0+4A_1+A_2]⟧.`,
 `⟦V=(2/3)(100+4\\times70+30)=${simpsonHybrid([0,2,4],[100,70,30]).toFixed(2)}⟧ acre-ft. The trapezoid gives ${trap([0,2,4],[100,70,30]).toFixed(0)}.`);
CK.m3n3=LAB(NUM('m3',`In Lab 3 move the contact up by 10 ft and keep the other defaults with the trapezoidal rule. What is the oil in place, in MMSTB?`,`MMSTB`,_N3(trap(HGT.slice(5),AREAS.slice(5)),0.185,0.87,0.305,1.36)/1e6,0.01,
 `Only the rock above the new contact counts. Read the volume and the oil in place from the lab.`,
 `The volume above 10 ft is ${trap(HGT.slice(5),AREAS.slice(5)).toFixed(1)} acre-ft, so ⟦N=${(_N3(trap(HGT.slice(5),AREAS.slice(5)),0.185,0.87,0.305,1.36)/1e6).toFixed(3)}⟧ MMSTB, down from 2.249 MMSTB. A 10 ft shift in contact removes ${((1-trap(HGT.slice(5),AREAS.slice(5))/trap(HGT,AREAS))*100).toFixed(0)}% of the oil.`));
CK.m3s=MS('m3',`Which statements about volumetric oil in place are correct?`,
 [[`Dividing by ⟦B_{oi}⟧ converts reservoir barrels to stock-tank barrels`,true,`One STB occupies ⟦B_{oi}⟧ reservoir barrels at initial conditions.`],
  [`Raising the connate water saturation raises the oil in place`,false,`Water takes pore space, so more water means less oil.`],
  [`The trapezoidal and Simpson results for Reveille differ by about 0.15%`,true,`3,524.16 versus 3,519.04 acre-ft.`],
  [`Moving the contact up reduces the gross rock volume`,true,`The rock below the new contact is no longer counted.`],
  [`Net-to-gross can exceed 1.0 when the sand is clean`,false,`It is a ratio of net to gross thickness, so it is at most 1.`]],
 `The equation is a product of six inputs. Every one of them matters, and each one has its own uncertainty.`);
/* ---------------- M4 ---------------- */
const _kk=(cf,cw,swi)=>(cw*swi+cf)/(1-swi),_efw=(cf,cw,swi,dp)=>1.2435*_kk(cf,cw,swi)*dp;
CK.m4q1=MCQ('m4','Check',`Why does the undersaturated balance include rock and connate-water expansion?`,[
 [`Oil is only slightly compressible, so the rock and connate water supply a comparable share of the expansion`,`Correct.`],
 [`The rock and water expansion exceeds the oil expansion, because the pore volume exceeds the oil volume`,`The rock term is small per unit volume. It matters here only because oil expands so little.`],
 [`The bubble point has been crossed, so free gas has to be accounted for with extra expansion terms`,`This module is above the bubble point. There is no free gas.`],
 [`Water compressibility is zero in the reservoir, so only the rock needs to be included in the term`,`Water is slightly compressible and contributes through ⟦S_{wi}c_w⟧.`]],0,
 `The more compressible the oil, the smaller the share of the rock and water.`);
CK.m4q2=LAB(MCQ('m4','Check',`In Lab 4 raise the rock compressibility to 10 × 10⁻⁶ 1/psi and keep the rest at its defaults. What happens to the estimate of N?`,[
 [`It rises, because a more compressible rock holds more oil that must be produced`,`Rock expansion supplies part of the withdrawal, so less oil is needed to match the same history.`],
 [`It stays at 118.4 MMSTB, because the rock compressibility acts only on the pore volume`,`The compressibility enters the expansion term E_fw, which changes the fit of the slope.`],
 [`It drops to about zero, because rock expansion removes the need for any oil`,`Rock and water supply a large share, but the oil expansion term still has to match the data.`],
 [`It falls from 118.4 to 80.2 MMSTB, because rock now explains more of the withdrawal`,`Correct.`]],3,
 `Compressibility is rarely measured well, and N̂ depends strongly on it when oil expansion is small.`));
CK.m4q3=MCQ('m4','Check',`Why is an undersaturated reservoir a poor place to test material balance?`,[
 [`Expansion is tiny, so small errors in pressure or in the compressibilities have a large effect on the answer`,`Correct.`],
 [`The balance does not apply above the bubble point, because gas is the only fluid that can expand`,`It does apply. Oil, water and rock all expand, which is what the equation says.`],
 [`The oil volume factor is unknown above the bubble point, so there is nothing to compute from`,`It is measured, and it is slightly larger than ⟦B_{oi}⟧ as pressure falls.`],
 [`Pressure rises during production above the bubble point, which breaks the sign of every term`,`Pressure falls with production. All terms keep their sign.`]],3,
 `Expansion of only 0.001 to 0.004 RB/STB means a gauge error of 10 psi is a large fraction of the signal.`);
CK.m4n1=NUM('m4',`At the last Kyle point the pressure has fallen 365 psi. With ⟦S_{wi}=0.335⟧, ⟦c_w=3.2\\times10^{-6}⟧ and ⟦c_f=4.5\\times10^{-6}⟧ 1/psi, what is ⟦E_{fw}⟧ in RB/STB?`,`RB/STB`,_efw(4.5e-6,3.2e-6,0.335,365),0.01,
 `⟦E_{fw}=B_{oi}\\dfrac{S_{wi}c_w+c_f}{1-S_{wi}}\\Delta p⟧ with ⟦B_{oi}=1.2435⟧.`,
 `⟦(0.335\\times3.2+4.5)\\times10^{-6}/0.665=8.379\\times10^{-6}⟧ 1/psi, so ⟦E_{fw}=1.2435\\times8.379\\times10^{-6}\\times365=${_efw(4.5e-6,3.2e-6,0.335,365).toFixed(5)}⟧.`);
{const dp=3767-3501,E=(1.2464-1.2435)+_efw(4.5e-6,3.2e-6,0.335,dp),F=541939*1.2464;
CK.m4n2=NUM('m4',`At the second Kyle point (⟦N_p=541{,}939⟧ STB, ⟦B_o=1.2464⟧, ⟦p=3501⟧ psia) use that one point alone. What ⟦N⟧ does the balance give, in MMSTB?`,`MMSTB`,F/E/1e6,0.02,
 `Form ⟦F=N_pB_o⟧, then ⟦E=E_o+E_{fw}⟧ with ⟦\\Delta p=3767-3501⟧, and divide.`,
 `⟦F=${F.toFixed(0)}⟧ RB, ⟦E_o=0.0029⟧, ⟦E_{fw}=${_efw(4.5e-6,3.2e-6,0.335,dp).toFixed(5)}⟧, so ⟦N=${F.toFixed(0)}/${E.toFixed(5)}=${(F/E/1e6).toFixed(1)}⟧ MMSTB.`)}
CK.m4n3=LAB(NUM('m4',`In Lab 4 set ⟦c_f=10\\times10^{-6}⟧ 1/psi, keep the other defaults and include rock and water expansion. What is the estimated ⟦N⟧, in MMSTB?`,`MMSTB`,kyleN(1e-5,3.2e-6,0.335,true).N/1e6,0.02,
 `The estimate is ⟦\\sum EF/\\sum E^2⟧ with a larger ⟦E_{fw}⟧, so ⟦N⟧ must fall below the 118 MMSTB of the default.`,
 `A more compressible rock (larger ⟦c_f⟧) supplies more expansion, so the oil needed drops to ${(kyleN(1e-5,3.2e-6,0.335,true).N/1e6).toFixed(1)} MMSTB.`));
CK.m4s=MS('m4',`Which statements about the undersaturated oil balance are correct?`,
 [[`Production is converted to a reservoir volume with ⟦F=N_pB_o+W_pB_w⟧`,true,`Barrels at the surface become barrels at reservoir conditions.`],
  [`Free gas must be included in the expansion terms`,false,`Above the bubble point there is no free gas.`],
  [`Leaving out rock and water expansion biases ⟦N⟧ high`,true,`The denominator is too small, so ⟦N⟧ is too large.`],
  [`The same average pressure should be used for ⟦E_o⟧ and ⟦E_{fw}⟧`,true,`Mixing pressures mixes volumes at different conditions.`],
  [`The estimate ⟦\\hat N=\\sum EF/\\sum E^2⟧ forces the line through the origin`,true,`With no production there is no expansion.`]],
 `The balance has few terms, and every one has to be supported by measured pressures and a defensible compressibility.`);
/* ---------------- M5 ---------------- */
const _gc=(Np,Gp,Wp,m,We)=>{const F=mbeF(Np,1.655,Gp/Np,1040,0.001584,Wp,1),Eo=mbeEo(1.655,1.45,1040,1040,0.001584),Eg=mbeEg(1.45,0.001584,0.001187);return{F,Eo,Eg,N:(F-We)/(Eo+m*Eg)}};
CK.m5q1=MCQ('m5','Check',`What does the two-phase formation volume factor ⟦B_t=B_o+(R_{si}-R_s)B_g⟧ represent?`,[
 [`The reservoir volume of one stock-tank barrel of oil plus all of its originally dissolved gas`,`Correct.`],
 [`The volume of free gas alone, since the dissolved-gas term is the only part that changes below the bubble point`,`It includes the oil volume as well. Only the extra term accounts for the gas that has left solution.`],
 [`The shrinkage of oil on its way to the stock tank, which is the difference between ⟦B_o⟧ and one`,`That is the shrinkage, which ⟦B_o⟧ alone describes. ⟦B_t⟧ adds the liberated gas.`],
 [`The volume of the gas cap divided by the volume of the oil zone, written for the whole reservoir`,`That ratio is ⟦m⟧. It is unrelated to the volume factor.`]],0,
 `Above the bubble point ⟦B_t=B_o⟧, which is why ⟦E_o\\to B_o-B_{oi}⟧ there.`);
CK.m5q2=LAB(MCQ('m5','Check',`In Lab 5 compare two runs: one with the gas-cap ratio m set to 0, and one with the water influx W_e set to 0. Which gives the larger N?`,[
 [`Setting m to 0 gives the larger N, at 6.774 MMSTB against 5.518 MMSTB`,`Correct.`],
 [`Setting W_e to 0 gives the larger N, at 6.774 MMSTB against 5.518 MMSTB`,`The two values are swapped. Removing the gas cap leaves the aquifer to explain more of the withdrawal, which gives the larger N.`],
 [`Both runs give about the same N, near the default of 4.257 MMSTB`,`The default N is 4.257 MMSTB, and each removed energy source forces N up, by different amounts.`],
 [`Both runs give a smaller N than the default, because removing energy lowers the oil`,`Removing a source of energy leaves more of the production to be explained by oil, so N rises.`]],0,
 `N depends strongly on the assumed gas-cap size and water influx, more than on the production data.`));
CK.m5q3=MCQ('m5','Check',`Which source of energy does the term ⟦NmE_g⟧ describe?`,[
 [`Expansion of a free-gas cap above the oil zone as pressure falls`,`Correct.`],
 [`Expansion of dissolved gas leaving the oil as pressure falls below the bubble point`,`That belongs to ⟦NE_o⟧ through the term ⟦(R_{si}-R_s)B_g⟧.`],
 [`Expansion of connate water and contraction of the pore volume as pressure falls`,`That is ⟦E_r⟧ or ⟦E_{fw}⟧.`],
 [`Water entering from an aquifer to replace produced fluid at the same reservoir pressure`,`That is ⟦W_e⟧.`]],2,
 `⟦m⟧ is the ratio of cap to oil-zone hydrocarbon volume, and ⟦E_g⟧ is the cap's expansion per barrel of oil.`);
CK.m5n1=NUM('m5',`A reservoir has ⟦G=1.30\\times10^9⟧ scf in the gas cap, ⟦N=4.26\\times10^6⟧ STB, ⟦B_{oi}=1.45⟧ RB/STB and ⟦B_{gi}=0.001187⟧ RB/scf. What is the gas-cap ratio ⟦m⟧?`,``,1.3e9*0.001187/(4.26e6*1.45),0.01,
 `The ratio of the cap's hydrocarbon volume ⟦GB_{gi}⟧ to the oil zone's ⟦NB_{oi}⟧.`,
 `⟦m=\\dfrac{1.30\\times10^9\\times0.001187}{4.26\\times10^6\\times1.45}=${(1.3e9*0.001187/(4.26e6*1.45)).toFixed(3)}⟧.`);
{const F=mbeF(0.8e6,1.655,900e6/0.8e6,1040,0.001584,30000,1);
CK.m5n2=NUM('m5',`A well group has produced ⟦N_p=0.80⟧ MMSTB, ⟦G_p=900⟧ MMscf and ⟦W_p=30{,}000⟧ STB. Use the two-phase ⟦B_t=1.655⟧ RB/STB, ⟦R_{si}=1040⟧ scf/STB, ⟦B_g=0.001584⟧ RB/scf and ⟦B_w=1.0⟧. What is ⟦F⟧ in RB?`,`RB`,F,0.005,
 `⟦R_p=G_p/N_p⟧. Then ⟦F=N_p[B_t+(R_p-R_{si})B_g]+W_pB_w⟧.`,
 `⟦R_p=1125⟧ scf/STB, so ⟦F=0.80\\times10^6\\,[1.655+(1125-1040)\\times0.001584]+30000=${F.toFixed(0)}⟧ RB.`)}
CK.m5n3=LAB(NUM('m5',`In Lab 5 set the water influx ⟦W_e⟧ to 0 and keep the other defaults. What is ⟦N⟧, in MMSTB?`,`MMSTB`,_gc(1e6,1100e6,50000,0.25,0).N/1e6,0.01,
 `With ⟦W_e=0⟧ the numerator is the whole withdrawal ⟦F=1{,}800{,}040⟧ RB. The denominator is unchanged.`,
 `⟦N=1{,}800{,}040/0.32625=${(_gc(1e6,1100e6,50000,0.25,0).N/1e6).toFixed(3)}⟧ MMSTB. With the aquifer at its default, ⟦N=${(_gc(1e6,1100e6,50000,0.25,411281).N/1e6).toFixed(3)}⟧.`));
CK.m5s=MS('m5',`Which statements about the general material balance are correct?`,
 [[`Withdrawal equals expansion of the fluids and rock plus water influx`,true,`That is the structure of the balance.`],
  [`⟦E_g=B_{oi}(B_g/B_{gi}-1)⟧ is the expansion of the gas cap per STB of original oil`,true,`It is the cap's expansion expressed per barrel of oil, so that ⟦NmE_g⟧ is the cap's expansion.`],
  [`The gas-cap ratio ⟦m⟧ has units of scf/STB`,false,`It is a ratio of two volumes at reservoir conditions, so it is dimensionless.`],
  [`When ⟦R_s=R_{si}⟧ the dissolved-gas part of ⟦E_o⟧ vanishes`,true,`The term ⟦(R_{si}-R_s)B_g⟧ is zero, leaving ⟦B_o-B_{oi}⟧.`],
  [`Gas injection has no effect on the balance`,false,`Injected gas occupies reservoir volume and is added to the expansion side.`]],
 `Each term is a source of voidage replacement. Identify the active sources before choosing a plot.`);
/* ---------------- M6 ---------------- */
{const D=synData(SCEN.both,0,5),l=fitLine(D.map(d=>d.Eg/d.Eo),D.map(d=>d.F/d.Eo));
CK.m6n3=LAB(NUM('m6',`In Lab 6 choose "Gas cap and water drive", plot B and set the scatter to 0%. The line is read as if there were only a gas cap. What apparent ⟦m=\\text{slope}/\\text{intercept}⟧ does it give?`,``,l.m/l.b,0.03,
 `The true ⟦m⟧ is 0.25. Read the intercept and slope from the lab readout, and divide.`,
 `The apparent ⟦m=${(l.m/l.b).toFixed(2)}⟧ is not 0.25, because the aquifer's work shows up as extra "gas-cap" expansion. Plot B cannot separate the two.`))}
CK.m6q1=LAB(MCQ('m6','Check',`In Lab 6 choose "Water drive, no gas cap" and plot A. How does the slope-based N compare with the plot D value?`,[
 [`It is about half as large, because plot A leaves out the water that left the reservoir`,`Ignoring the aquifer puts its contribution into the slope, which inflates N.`],
 [`It is about twice as large, at 41.5 MMSTB against 20.5 MMSTB, and the points curve`,`Correct.`],
 [`It is nearly the same, because plot A is correct whenever the history is noise-free`,`Without noise the points still curve, because the missing aquifer term does not vanish.`],
 [`It is negative, because the aquifer pushes water into the reservoir and reduces F`,`F is positive production. The aquifer adds energy, and the slope reads too high, not negative.`]],1,
 `The aquifer supplies part of the withdrawal, and plot A assigns all of it to oil expansion.`));
CK.m6q2=MCQ('m6','Check',`In plot C the late points lie above the early trend. What is the likely cause?`,[
 [`The assumed ⟦m⟧ is too small, so gas-cap expansion is missing from the abscissa`,`Correct.`],
 [`The assumed ⟦m⟧ is too large, so the abscissa grows faster than the withdrawal`,`Too large an ⟦m⟧ bends the points down, not up.`],
 [`The pressure data are too accurate, which makes small curvature easier to see`,`Accurate data do not create curvature. They reveal it.`],
 [`The oil in place is too large, which moves every point upward by the same factor`,`A wrong ⟦N⟧ changes the slope of the line but does not bend it.`]],1,
 `Adjust ⟦m⟧ until the points straighten. Then the slope is ⟦N⟧.`);
CK.m6q3=MCQ('m6','Check',`Why are the earliest points the least reliable in a Havlena–Odeh plot?`,[
 [`⟦E_o⟧ is tiny early on, so a small pressure or volume error becomes a large relative error`,`Correct.`],
 [`The first points are taken before the reservoir has produced much, so they carry no information`,`Production history starts at the first point. Those points do carry information, only with large relative error.`],
 [`The aquifer responds only after one year, so the early data are insensitive to it`,`Response time varies. The error problem exists even without an aquifer.`],
 [`The fluid properties change discontinuously at the start, so interpolation fails for the first points`,`Properties vary smoothly with pressure at the start.`]],2,
 `Weight the fit toward later points, or ignore the first few.`);
CK.m6n1=NUM('m6',`Two points lie on a plot B line: ⟦E_g/E_o=1.0⟧ with ⟦F/E_o=25⟧ MMSTB, and ⟦E_g/E_o=3.0⟧ with ⟦F/E_o=35⟧ MMSTB. What gas-cap ratio ⟦m⟧ results?`,``,0.25,0.01,
 `The intercept is ⟦N⟧ and the slope is ⟦Nm⟧. Find the slope from the two points and extrapolate to ⟦E_g/E_o=0⟧.`,
 `Slope ⟦(35-25)/(3-1)=5⟧ MMSTB, intercept ⟦25-5\\times1=20⟧ MMSTB, so ⟦m=5/20=0.25⟧.`);
CK.m6n2=NUM('m6',`In plot C with ⟦m=0.20⟧, a point has ⟦F=3.0\\times10^6⟧ RB, ⟦E_o=0.10⟧ and ⟦E_g=0.25⟧ RB/STB. What ⟦N\\ (=F/(E_o+mE_g))⟧ does this point suggest, in MMSTB?`,`MMSTB`,3.0e6/(0.10+0.2*0.25)/1e6,0.01,
 `Compute the abscissa ⟦E_o+mE_g⟧ first, and divide the withdrawal by it.`,
 `⟦E_o+mE_g=0.10+0.20\\times0.25=0.15⟧, so ⟦N=3.0\\times10^6/0.15=20\\times10^6⟧ STB, or 20 MMSTB.`);
CK.m6s=MS('m6',`Which statements about Havlena–Odeh plots are correct?`,
 [[`Plot A is a line through the origin when only depletion is active`,true,`There is no intercept because no production means no expansion.`],
  [`In plot B the intercept is ⟦Nm⟧ and the slope is ⟦N⟧`,false,`It is the other way round: intercept ⟦N⟧, slope ⟦Nm⟧.`],
  [`Water influx can mimic a gas cap on plot B`,true,`Both add expansion that grows with ⟦E_g/E_o⟧, so plot B reads a false ⟦m⟧.`],
  [`The straight line proves the model is correct`,false,`A straight line shows consistency, not uniqueness. Other combinations may fit as well.`],
  [`Scatter in early points should not dominate the fit`,true,`Divide by a tiny ⟦E_o⟧ and error is amplified.`]],
 `A straight line is a diagnostic. Curvature means a missing energy source.`);
