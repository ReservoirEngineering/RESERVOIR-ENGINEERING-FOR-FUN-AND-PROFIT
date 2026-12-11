/* ============ DERIVATIONS + CHECKS + WORKED: modules 1-4 ============ */
DER.dAniso={title:`Why the geometric-mean stretch makes the medium isotropic`,predict:`if you stretch x by a factor a and y by a factor b, how must a and b be related for the area to be unchanged?`,steps:[
 [`Steady incompressible flow in a 2D homogeneous medium with principal permeabilities ⟦k_x,k_y⟧ obeys ⟦k_x\\,\\partial^2p/\\partial x^2+k_y\\,\\partial^2p/\\partial y^2=0⟧.`,`The two terms carry different coefficients, which destroys the circular symmetry of the radial solution.`],
 [`Substitute ⟦x'=ax⟧ and ⟦y'=by⟧. Each second derivative picks up the square of the scale: ⟦\\partial^2/\\partial x^2=a^2\\,\\partial^2/\\partial x'^2⟧.`],
 [`The equation becomes ⟦k_xa^2\\,p_{x'x'}+k_yb^2\\,p_{y'y'}=0⟧. It is isotropic when ⟦k_xa^2=k_yb^2≡\\bar k⟧.`,`We call the common value ⟦\\bar k⟧ because it is the permeability of the equivalent isotropic medium.`],
 [`So ⟦a=(\\bar k/k_x)^{1/2}⟧ and ⟦b=(\\bar k/k_y)^{1/2}⟧.`],
 [`Demand that the area is unchanged, ⟦ab=1⟧: ⟦\\bar k/\\sqrt{k_xk_y}=1⟧, so ⟦\\bar k=\\sqrt{k_xk_y}⟧, the geometric mean.`,`This is why the geometric mean, and not the arithmetic mean, is the permeability of the transformed medium.`],
 [`Finally, ⟦a=(k_y/k_x)^{1/4}⟧ and ⟦b=(k_x/k_y)^{1/4}⟧. The high-permeability direction is shortened and the low one stretched.`]]};
DER.dForch={title:`The linearization of the Forchheimer equation`,steps:[
 [`Start from ⟦-\\nabla p=\\dfrac{\\mu}{k}u+\\beta\\rho\\,|u|\\,u⟧ for flow in one direction.`],
 [`Define an apparent permeability by absorbing everything into a Darcy form: ⟦-\\nabla p=\\dfrac{\\mu}{k_{app}}u⟧.`],
 [`Equate and divide by ⟦u⟧: ⟦\\dfrac{\\mu}{k_{app}}=\\dfrac{\\mu}{k}+\\beta\\rho|u|⟧.`],
 [`Divide by ⟦\\mu⟧: <b>⟦\\dfrac1{k_{app}}=\\dfrac1k+\\beta\\,\\dfrac{\\rho}{\\mu}\\,|u|⟧</b>.`,`A straight line in the plane (⟦\\rho|u|/\\mu⟧, ⟦1/k_{app}⟧): the intercept is ⟦1/k⟧ and the slope is ⟦\\beta⟧.`]]};
DER.dFWL={title:`Free-water level from two pressure points`,steps:[
 [`Each phase has a straight pressure line in depth: ⟦p_w=p_1+g_w(z-z_1)⟧ and ⟦p_o=p_2+g_o(z-z_2)⟧.`,`The gradients ⟦g⟧ are constants over the column, ⟦g=\\rho g_{grav}⟧ (or ⟦0.433\\gamma⟧ in field units).`],
 [`At the FWL the capillary pressure is zero, ⟦p_c=p_o-p_w=0⟧, so ⟦p_o=p_w⟧ at ⟦z=z_{FWL}⟧.`],
 [`Equate: ⟦p_1+g_wz-g_wz_1=p_2+g_oz-g_oz_2⟧.`],
 [`Collect ⟦z⟧ on one side: ⟦z\\,(g_w-g_o)=p_2-p_1+g_wz_1-g_oz_2⟧.`],
 [`Divide: <b>⟦z_{FWL}=\\dfrac{p_2-p_1+g_wz_1-g_oz_2}{g_w-g_o}⟧</b>. The denominator is positive because water is denser than oil.`,`The FOL formula is the same algebra with oil in the role of water and gas in the role of oil.`]]};
DER.dGgas={title:`Where 0.01875 comes from`,steps:[
 [`Real-gas density: ⟦\\rho=\\dfrac{pM}{zRT}⟧ in lbm/ft³, with ⟦M=28.97\\gamma_g⟧ and ⟦R=10.7316⟧.`],
 [`A column of fluid of density ⟦\\rho⟧ lbm/ft³ gives ⟦\\rho/144⟧ psi/ft (144 in² per ft², and 1 lbf per lbm at the surface of the Earth).`],
 [`Combine: ⟦g_g=\\dfrac{28.97\\,\\gamma_g\\,p}{144\\times10.7316\\,zT}⟧.`],
 [`The numerical constant is ⟦28.97/(144\\times10.7316)=0.01875⟧, so <b>⟦g_g=0.01875\\,\\gamma_gp/(zT)⟧</b>.`,`The gradient depends on p, T and z, so it is not a constant down a long gas column. Treat the number as local.`]]};
DER.dBg={title:`Where 0.02829 and 0.00504 come from`,steps:[
 [`By definition ⟦B_g=V_{res}/V_{sc}⟧ for the same number of moles ⟦n⟧.`],
 [`Reservoir: ⟦V_{res}=znRT/p⟧. Standard conditions: ⟦V_{sc}=z_{sc}nRT_{sc}/p_{sc}⟧ with ⟦z_{sc}\\approx1⟧.`],
 [`Divide: ⟦B_g=\\dfrac{zT}{p}\\cdot\\dfrac{p_{sc}}{T_{sc}}⟧. The gas constant and the moles cancel.`],
 [`With ⟦p_{sc}=14.7⟧ psia and ⟦T_{sc}=519.67⟧ °R: ⟦14.7/519.67=0.02829⟧, so ⟦B_g=0.02829\\,zT/p⟧ ft³/scf.`],
 [`One barrel is 5.615 ft³: ⟦0.02829/5.615=0.00504⟧, so ⟦B_g=0.00504\\,zT/p⟧ RB/scf.`,`If the contract base is 14.65 or 14.73 psia, the constant changes in the third digit, which is why the wet-gas relation of Module 10 uses 0.00502.`]]};
DER.dCo={title:`Undersaturated oil volume factor from constant compressibility`,steps:[
 [`Definition: ⟦c_o=-\\dfrac1{B_o}\\dfrac{\\partial B_o}{\\partial p}⟧ at constant temperature and composition (above ⟦p_b⟧ no gas leaves, so the composition is fixed).`],
 [`Separate variables: ⟦\\dfrac{dB_o}{B_o}=-c_o\\,dp⟧.`],
 [`Integrate from the bubble point: ⟦\\int_{B_{ob}}^{B_o}\\dfrac{dB}{B}=-c_o\\int_{p_b}^{p}dp⟧.`],
 [`⟦\\ln(B_o/B_{ob})=-c_o(p-p_b)⟧, so <b>⟦B_o=B_{ob}\\exp[-c_o(p-p_b)]⟧</b>.`,`Valid when ⟦c_o⟧ can be treated as constant over the pressure range. Over a 2,000 psi step, ⟦c_o=1.2\\times10^{-5}⟧ shrinks the oil by 2.4%.`]]};

/* ---- worked examples ---- */
WK.wAPI={mod:'m1',title:`Example 3: API calculations`,
 given:`<p>(a) What are the density, in ppg and ppb, of a 36.5 °API oil? (b) An oil has a density of 0.78 g/cm³: what is its API gravity? Use ⟦\\rho_w=62.4⟧ lbm/ft³ and 7.4805 gal/ft³. (The third part of the problem asks you to plot API against density: see Lab 1.)</p>`,
 inputs:[{l:`Specific gravity ⟦\\gamma_o⟧ of the 36.5 °API oil`,ans:apiSG(36.5),tol:0.005},{l:`Density (ppg)`,ans:ppgOf(36.5),tol:0.01},{l:`Density (ppb)`,ans:ppgOf(36.5)*42,tol:0.01},{l:`API gravity at 0.78 g/cm³ (°API)`,ans:sgApi(0.78),tol:0.005}],
 steps:[`Specific gravity: ⟦\\gamma_o=141.5/(131.5+36.5)=0.8423⟧.`,`Density: ⟦\\rho_o=0.8423\\times62.4=52.6⟧ lbm/ft³.`,`Divide by 7.4805 gal/ft³: ⟦52.6/7.4805=7.03⟧ ppg. Multiply by 42 gal/bbl: ⟦7.03\\times42=295⟧ ppb.`,`Second part: for liquids near standard conditions, density in g/cm³ is numerically close to specific gravity, so ⟦\\gamma_o≈0.78⟧ and ⟦°\\mathrm{API}=141.5/0.78-131.5=49.9⟧.`,`Third part: ⟦°\\mathrm{API}(\\rho_o)=141.5\\times62.4/\\rho_o-131.5⟧ with ⟦\\rho_o⟧ in lbm/ft³, or ⟦141.5/\\rho_o-131.5⟧ with ⟦\\rho_o⟧ in g/cm³. The curve is steep at low density and flattens as density grows.`],
 tip:`Light oil, high API. 36.5 °API is a typical medium-light crude, about 295 lbm per barrel. A barrel of 40 °API crude is about 288 lbm, so a tonne is about 7.7 barrels.`};
WK.wCO2a={mod:'m1',title:`Example 8: CO₂ from burning a barrel of octane`,
 given:`<p>A barrel of octane (⟦\\mathrm{C_8H_{18}}⟧) has a density of 0.70 g/cm³. Find the mass of the barrel, its API gravity, and the mass of CO₂ produced by complete combustion. Use ⟦M_{C}=12.01,\\ M_H=1.008⟧ and ⟦M_{CO_2}=44.01⟧ g/mol.</p>`,
 inputs:[{l:`Mass of octane in the barrel (kg)`,ans:111.29,tol:0.005},{l:`API gravity of octane (°API)`,ans:70.64,tol:0.005},{l:`Mass of CO₂ produced (kg)`,ans:343.0,tol:0.01}],
 steps:[`One barrel is 42 gal = 158.987 L = 158,987 cm³. Mass ⟦=0.70\\times158{,}987=111{,}291⟧ g = 111.29 kg.`,`API: ⟦141.5/0.70-131.5=202.14-131.5=70.64⟧ °API.`,`Combustion: ⟦\\mathrm{C_8H_{18}}+\\tfrac{25}{2}\\mathrm{O_2}\\to8\\mathrm{CO_2}+9\\mathrm{H_2O}⟧, so one mole of octane gives eight of CO₂.`,`Molar mass of octane: ⟦8(12.01)+18(1.008)=114.224⟧ g/mol, so the barrel holds ⟦111{,}291/114.224=974.3⟧ mol.`,`CO₂: ⟦8\\times974.3=7{,}794.6⟧ mol ⟦\\times44.01=343{,}040⟧ g = 343.0 kg.`,`Check: ⟦343.0/111.29=3.08⟧ kg CO₂ per kg of octane. More mass leaves than enters the burner, because the oxygen comes from the air.`],
 tip:`A barrel of octane makes about 3.08 times its own mass of carbon dioxide. Always compare masses with the same basis (tonne of fuel, tonne of CO₂).`};
WK.wCO2b={mod:'m1',title:`Example 9: methane needed for one MMTPA of CO₂`,
 given:`<p>How much methane, in MMscf/day, must be burned to produce 1 MMTPA (10⁶ tonne/yr) of CO₂? Use 365 days/yr, ⟦M_{CO_2}=44.01⟧ g/mol and 0.836 scf/mol (379.3 scf/lbmol) at standard conditions.</p>`,
 inputs:[{l:`CO₂ rate in mol/day (enter as 6.2e7 style)`,ans:6.2252e7,tol:0.01},{l:`Methane rate (MMscf/d)`,ans:52.0,tol:0.015}],
 steps:[`Stoichiometry: ⟦\\mathrm{CH_4}+2\\mathrm{O_2}\\to\\mathrm{CO_2}+2\\mathrm{H_2O}⟧. One mole of methane gives one mole of CO₂.`,`Convert: ⟦1\\ \\text{MMTPA}=10^9⟧ kg/yr ⟦=10^9/365=2.7397\\times10^6⟧ kg/d.`,`Moles: ⟦2.7397\\times10^6/0.04401=6.2252\\times10^{7}⟧ mol/d.`,`Methane moles per day are the same. At 0.836 scf/mol: ⟦6.2252\\times10^7\\times0.836=5.20\\times10^7⟧ scf/d.`,`That is <b>about 52 MMscf/d</b>.`],
 tip:`About 52 MMscf per day of methane per million tonnes per year of CO₂. That is roughly the output of a mid-sized gas plant.`};
WK.wPor1={mod:'m2',title:`Example 1: porosity of close-packed spheres`,
 given:`<p>Identical spheres are stacked in an ideal close-packed arrangement (FCC, which has the same porosity as HCP). Derive a porosity expression that does not depend on the sphere radius and compute its value.</p>`,
 inputs:[{l:`Spheres per FCC unit cell`,ans:4,tol:0.001},{l:`Cell edge ⟦a⟧ in units of ⟦r⟧ (⟦a/r⟧)`,ans:2*Math.SQRT2,tol:0.005},{l:`Porosity ⟦\\phi⟧`,ans:phiFCC(),tol:0.005}],
 steps:[`The FCC cell has 8 corner spheres, each shared by 8 cells, and 6 face spheres, each shared by 2 cells: ⟦8(1/8)+6(1/2)=4⟧ spheres.`,`Solid volume: ⟦V_s=4\\cdot\\tfrac43\\pi r^3=\\tfrac{16}{3}\\pi r^3⟧.`,`Spheres touch along a face diagonal, which is ⟦4r⟧ long. The diagonal of a cube face is ⟦a\\sqrt2⟧, so ⟦a=2\\sqrt2\\,r=2.828\\,r⟧.`,`Bulk volume: ⟦V_b=a^3=(2\\sqrt2r)^3=16\\sqrt2\\,r^3⟧.`,`Porosity: ⟦\\phi=1-\\dfrac{16\\pi r^3/3}{16\\sqrt2\\,r^3}=1-\\dfrac{\\pi}{3\\sqrt2}=0.2595⟧.`,`The radius cancels, so porosity depends only on geometry. Packing fraction ⟦\\pi/(3\\sqrt2)=0.7405⟧ is the densest possible for equal spheres. Cubic packing was 0.476, so tight packing removes about 22 percentage points.`],
 tip:`Close packing leaves 26% void. Real sandstones are lower still when cement fills the gaps, or higher when grains are poorly sorted and angular.`};
WK.wPor2={mod:'m2',title:`Example 2: three spheres in a cylinder`,
 given:`<p>Three identical spheres of radius ⟦r⟧ sit in the smallest right circular cylinder that holds them. In cross-section the centers form an equilateral triangle. Take the repeating unit to be one sphere diameter (⟦2r⟧) tall. Find the porosity of this unit.</p>`,
 inputs:[{l:`Cylinder radius ratio ⟦\\beta=R/r⟧`,ans:1+2*Math.sqrt(3)/3,tol:0.005},{l:`Porosity ⟦\\phi⟧`,ans:phiCyl3(),tol:0.01}],
 steps:[`Solid volume: ⟦V_s=3\\cdot\\tfrac43\\pi r^3=4\\pi r^3⟧.`,`The centers form an equilateral triangle of side ⟦2r⟧. Its height is ⟦h=\\sqrt{(2r)^2-r^2}=\\sqrt3\\,r⟧.`,`The distance from the center of the triangle to each vertex (the circumradius) is ⟦2h/3=\\dfrac{2\\sqrt3}{3}r⟧.`,`The smallest cylinder touches each sphere, so ⟦R=r+\\dfrac{2\\sqrt3}{3}r=\\beta r⟧ with ⟦\\beta=1+2\\sqrt3/3=2.1547⟧ and ⟦\\beta^2=4.6427⟧.`,`Bulk volume: ⟦V_b=\\pi R^2(2r)=2\\pi\\beta^2r^3⟧.`,`Porosity: ⟦\\phi=1-\\dfrac{4\\pi r^3}{2\\pi\\beta^2r^3}=1-\\dfrac2{\\beta^2}=0.5692⟧, which equals ⟦24\\sqrt3-41⟧. It is independent of ⟦r⟧.`],
 tip:`A cylinder is a poor container for spheres, so the porosity is high (57%). Containers matter: wall effects and non-uniform packing are one reason that a packed core holder gives different results from a natural rock.`};

/* ---- checks ---- */
CK.m1n1=NUM('m1',`How many pounds does a barrel of 36.5 °API oil weigh? (This is the ppb answer from the example.) Compute it from the equation without looking.`,`lbm`,ppgOf(36.5)*42,0.01,`Specific gravity 0.8423, times 62.4 lbm/ft³, divided by 7.4805 gal/ft³, times 42 gal/bbl.`,`⟦0.8423\\times62.4/7.4805\\times42=295⟧ lbm. Close to 300 lb, which is why one person could roll a full barrel.`);
CK.m1n2=NUM('m1',`How many barrels per tonne for a 40 °API crude? (Barrel = 0.158987 m³; use ⟦\\gamma_o⟧ from the API equation and 1 g/cm³ for water.)`,`bbl/tonne`,1000/(apiSG(40)*158.987),0.01,`A tonne is 1,000 kg. A barrel of this oil weighs 158.987 L times the density in kg/L.`,`⟦\\gamma_o=0.825⟧, so a barrel is ⟦158.987\\times0.825=131.2⟧ kg, and ⟦1000/131.2=7.62⟧ bbl/tonne. That is between the BP and NPD factors, as expected for a crude lighter than their global average.`);
CK.m2n1=NUM('m2',`Density-log porosity: ⟦\\rho_{ma}=2.65⟧ g/cm³ (sandstone), ⟦\\rho_f=1.0⟧ and a measured bulk density ⟦\\rho_b=2.35⟧. What is the porosity (fraction)?`,``,(2.65-2.35)/(2.65-1.0),0.02,`⟦\\phi=(\\rho_{ma}-\\rho_b)/(\\rho_{ma}-\\rho_f)⟧.`,`⟦(2.65-2.35)/(2.65-1.0)=0.30/1.65=0.182⟧, or 18%.`);
CK.m2n2=NUM('m2',`Using cubic packing as the reference, by how many percentage points does ideal close packing reduce porosity? (Compute ⟦(\\phi_{cubic}-\\phi_{FCC})\\times100⟧.)`,`points`,(phiCubic()-phiFCC())*100,0.03,`⟦\\phi_{cubic}=1-\\pi/6⟧ and ⟦\\phi_{FCC}=1-\\pi/(3\\sqrt2)⟧.`,`⟦47.64-25.95=21.7⟧ percentage points. The warm-up answer was the option "about 20 percentage points".`);
CK.m3n1=NUM('m3',`A core (⟦A=11.4⟧ cm², ⟦L=5.08⟧ cm) is flowed with oil of 2 cP at a rate of 0.1 cm³/s and a pressure drop of 0.5 atm. What is ⟦k⟧ in darcies? (Darcy units: cm, cP, atm, cm³/s.)`,`D`,0.1*2*5.08/(11.4*0.5),0.01,`In Darcy units ⟦k=Q\\mu L/(A\\Delta p)⟧ directly gives darcies.`,`⟦k=0.1\\times2\\times5.08/(11.4\\times0.5)=0.178⟧ D, or 178 mD.`);
CK.m3n2=NUM('m3',`Using the Forchheimer form, a core has ⟦k=100⟧ mD. At a velocity where the inertial term equals the viscous term, what is ⟦k_{app}⟧ in mD?`,`mD`,50,0.01,`If ⟦\\beta\\rho u=\\mu/k⟧ then ⟦1/k_{app}=2/k⟧.`,`When the inertial term equals the viscous term the pressure gradient doubles, so ⟦k_{app}=k/2=50⟧ mD.`);
CK.m3n3=NUM('m3',`Re-imposing overburden can reduce permeability by as much as 60%. A surface-condition core permeability is 50 mD. What is the lowest in-situ value this implies (mD)?`,`mD`,20,0.02,`A 60% reduction leaves 40% of the original.`,`⟦50\\times(1-0.60)=20⟧ mD. This is why unstressed core permeability can overestimate in-situ values by a factor of two or more.`);
CK.m4n1=NUM('m4',`With ⟦k_x=10⟧ and ⟦k_y=0.1⟧ mD, what is the effective length (ft) of a 5,000 ft horizontal well drilled <i>normal</i> to the fractures (along ⟦y⟧)?`,`ft`,Lprime(5000,1,0.1),0.01,`⟦L_i'=L(\\bar k/k_i)^{1/2}⟧ with ⟦i=y⟧.`,`⟦5000\\sqrt{1/0.1}=15{,}811⟧ ft. The well that crosses the fractures drains ten times more effectively than the one that runs parallel to them (1,581 ft).`);
CK.m4n2=NUM('m4',`What is the effective wellbore radius ratio ⟦r_w'/r_w⟧ for ⟦k_x/k_y=100⟧?`,``,rwEff(1,100,1),0.01,`⟦r_w'/r_w=\\tfrac12[(k_x/k_y)^{1/4}+(k_y/k_x)^{1/4}]⟧.`,`⟦\\tfrac12(3.162+0.316)=1.74⟧. Even with a 100:1 contrast the effective radius changes by under a factor of two.`);
CK.m4n3=NUM('m4',`In the 3D transformation, by what factor is the vertical coordinate scaled for ⟦k_x=k_y=100⟧, ⟦k_z=1⟧? (⟦z'/z=(\\bar k/k_z)^{1/2}⟧)`,``,Math.sqrt(Math.pow(1e4,1/3)/1),0.01,`⟦\\bar k=21.54⟧ and ⟦k_z=1⟧.`,`⟦\\sqrt{21.54}=4.64⟧. The vertical direction is stretched, while the horizontal ones are shortened by ⟦\\sqrt{21.54/100}=0.46⟧.`);
