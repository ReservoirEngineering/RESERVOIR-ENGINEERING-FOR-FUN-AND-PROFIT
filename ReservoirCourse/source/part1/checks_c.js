/* ============ CHECKS + WORKED + GLOSSARY: modules 9-12 ============ */
const glRef=glSolve({});
WK.wGL={mod:'m10',title:`Example 7: gas and liquids from one stream`,
 given:`<p>Use the composition, component data and prices from the tables above and the lab (gathering loss 1.25%, C₇₊ recovered upstream of gathering, 100% recovery of C₃ to C₆, 100% removal of CO₂ and N₂, no fuel loss). Per MMscf of produced gas, find: (1) the gas specific gravity; (2) bbl of C₇₊; (3) bbl of plant NGL; (4) the shrinkage to sales gas (%); (5) the Btu content of the sales gas (Btu/scf); (6) the price per Mscf of sales gas ($/Mscf at $3.19/MMBtu); (7) NGL revenue per Mscf produced ($); (8) total revenue per Mscf produced ($).</p>`,
 inputs:[{l:`(1) Specific gravity ⟦\\gamma_g⟧`,ans:0.825,tol:0.005},{l:`(2) C₇₊ (bbl/MMscf)`,ans:18.8,tol:0.01},{l:`(3) Plant NGL (bbl/MMscf)`,ans:89.3,tol:0.015},{l:`(4) Shrinkage (%)`,ans:17.5,tol:0.01},{l:`(5) Sales-gas heating value (Btu/scf)`,ans:1042,tol:0.005},{l:`(6) Sales-gas price ($/Mscf)`,ans:3.32,tol:0.01},{l:`(7) NGL revenue ($/Mscf produced)`,ans:4.32,tol:0.02},{l:`(8) Total revenue ($/Mscf produced)`,ans:7.06,tol:0.015}],
 steps:[`<b>1. Gravity.</b> ⟦\\bar M=\\sum y_iM_i=23.91⟧ lbm/lbmol, so ⟦\\gamma_g=23.91/28.97=0.825⟧. This gas is well heavier than methane (0.554).`,`<b>2. C₇₊.</b> Heptane (0.40499) plus octane (0.38300) is 0.78799 gal/Mscf. Times 1,000 Mscf and divided by 42 gal/bbl: ⟦787.99/42=18.8⟧ bbl/MMscf. It comes off at the facility, upstream of gathering, so no gathering loss applies.`,`<b>3. NGL.</b> Raw yield of C₃ to C₆ is 3.80 gal/Mscf. After 1.25% loss: ⟦0.9875\\times3.80=3.75⟧ gal/Mscf. Times 1,000 and divided by 42: ⟦3{,}750/42=89.3⟧ bbl/MMscf.`,`<b>4. Shrinkage.</b> Sales gas is C₁ plus C₂: ⟦0.8004+0.0350=0.8354⟧. After gathering loss: ⟦0.8354\\times0.9875=0.8250⟧. So 825 Mscf is sold from every 1,000 Mscf produced, a shrinkage of <b>17.5%</b>. (The plant removes the liquids, about 11.3 mol% C₃ to C₆ after gathering loss, plus 3.36 mol% of N₂, CO₂ and argon.)`,`<b>5. Btu.</b> Weight C₁ and C₂ by their share of the sales gas: ⟦(0.8004\\times1010+0.0350\\times1769.7)/0.8354=870.344/0.8354=1{,}042⟧ Btu/scf.`,`<b>6. Gas price.</b> ⟦\\$3.19/\\text{MMBtu}\\times1042/1000=\\$3.32⟧ per Mscf. (1 MMBtu = 10⁶ Btu and 1 Mscf = 1,000 scf.)`,`<b>7. NGL revenue.</b> For each liquid component multiply the adjusted mole fraction (C₃ to C₆ reduced by 1.25%, C₇₊ not) by its barrels per MMscf and its price: propane 0.69, iso-butane 0.56, n-butane 0.46, iso-pentane 0.58, n-pentane 0.49, hexane 0.71, heptane 0.42, octane 0.40 $/Mscf. The total is <b>$4.32/Mscf</b>, which is more than the dry-gas revenue.`,`<b>8. Total.</b> Gas: ⟦0.825\\times3.32=\\$2.74⟧ per Mscf produced. Total: ⟦2.74+4.32=\\$7.06⟧ per Mscf produced.`],
 tip:`Liquids can be worth more than the gas that carries them. This is why rich-gas and liquids-rich plays are developed even when dry-gas prices are low.`};

CK.m9n1=NUM('m9',`Standing's pseudocritical pressure for ⟦\\gamma_g=0.70⟧ (psia)?`,`psia`,ppcStanding(0.7),0.01,`⟦p_{pc}=706-51.7\\gamma_g-11.1\\gamma_g^2⟧.`,`⟦706-36.19-5.44=664.4⟧ psia.`);
CK.m9n2=NUM('m9',`Gas formation volume factor at 4,000 psia, 200 °F (659.67 °R), ⟦z=0.78⟧, in ft³/scf:`,`ft³/scf`,BgFt(0.78,659.67,4000),0.01,`⟦B_g=0.02829\\,zT/p⟧.`,`⟦0.02829\\times0.78\\times659.67/4000=3.64\\times10^{-3}⟧ ft³/scf, or about 0.00065 RB/scf. One scf expands about 275 times from the surface to this reservoir condition.`);
CK.m9n3=NUM('m9',`Using the real-gas law, what is the gas density in lbm/ft³ at 2,000 psia, 150 °F (609.67 °R), ⟦\\gamma_g=0.65⟧ and ⟦z=0.86⟧?`,`lbm/ft³`,rhoGas(2000,0.65,0.86,609.67),0.01,`⟦\\rho=28.97\\gamma_gp/(zRT)⟧.`,`⟦28.97(0.65)(2000)/(0.86\\times10.7316\\times609.67)=6.69⟧ lbm/ft³.`);

CK.m10n1=NUM('m10',`Gas at $3.19/MMBtu and 1,042 Btu/scf: price per Mscf?`,`$/Mscf`,3.19*1042/1000,0.01,`⟦\\text{price}\\times\\text{Btu/scf}/1000⟧.`,`⟦3.19\\times1.042=\\$3.32⟧ per Mscf.`);
CK.m10n2=NUM('m10',`Wobbe index of a gas with HHV 1,010 Btu/scf and ⟦\\gamma_g=0.60⟧:`,`Btu/scf`,1010/Math.sqrt(0.6),0.01,`⟦W=\\mathrm{CV}/\\sqrt{\\gamma_g}⟧.`,`⟦1010/\\sqrt{0.6}=1{,}304⟧. Dilute with 5% N₂ and the CV and W both fall, which is why interchangeability limits are written on W.`);
CK.m11n1=NUM('m11',`Standing bubble point for ⟦R_s=400⟧ scf/STB, API 35, ⟦T=200⟧ °F, ⟦\\gamma_g=0.80⟧ (psia):`,`psia`,pbStanding(400,35,200,0.8),0.01,`⟦p_b=18.2\\left[(R_s/\\gamma_g)^{0.83}10^{0.00091T-0.0125\\,\\mathrm{API}}-1.4\\right]⟧.`,`This is the inverse of the Standing ⟦R_s⟧ equation. Lab 14 plots it.`);
CK.m11n2=NUM('m11',`⟦B_{ob}=1.30⟧, ⟦c_o=1.2\\times10^{-5}⟧ psi⁻¹, ⟦p_b=2000⟧ psia. What is ⟦B_o⟧ at 4,000 psia?`,``,1.3*Math.exp(-1.2e-5*2000),0.002,`⟦B_o=B_{ob}\\exp[-c_o(p-p_b)]⟧.`,`⟦1.30\\,e^{-0.024}=1.269⟧. The oil has lost 2.4% of its volume.`);
CK.m11n3=NUM('m11',`⟦c_r=5\\times10^{-6}⟧, ⟦c_w=3\\times10^{-6}⟧, ⟦c_o=1.5\\times10^{-5}⟧ psi⁻¹ with ⟦S_o=0.7⟧, ⟦S_w=0.3⟧, no gas. What is ⟦c_t⟧ in 10⁻⁶ psi⁻¹?`,`×10⁻⁶ psi⁻¹`,5+0.7*15+0.3*3,0.01,`⟦c_t=c_r+S_oc_o+S_wc_w⟧.`,`⟦5+10.5+0.9=16.4\\times10^{-6}⟧ psi⁻¹. The oil contributes about two thirds of the total.`);
CK.m12n1=NUM('m12',`DLE data: ⟦R_{sb}=561⟧ (flash), ⟦R_{sd,b}=620⟧, ⟦B_{ob}=1.28⟧, ⟦B_{odb}=1.32⟧. At a stage with ⟦R_{sd}=400⟧, the stock-tank-basis ⟦R_s⟧?`,`scf/STB`,561-(620-400)*(1.28/1.32),0.01,`⟦R_s=R_{sb}-(R_{sd,b}-R_{sd})(B_{ob}/B_{odb})⟧.`,`⟦561-220(0.9697)=561-213.3=347.7⟧ scf/STB.`);
CK.m12n2=NUM('m12',`A swell test mixes 25 mol of oil with 10 mol of CO₂. What is the RMI?`,``,10/25,0.01,`⟦\\mathrm{RMI}=n_{inj}/n_{orig}⟧.`,`⟦10/25=0.40⟧. The mole fraction injected is ⟦F_{inj}=10/35=0.286⟧.`);

const GLOSS=[
 ['API gravity','⟦\\gamma_o=141.5/(131.5+\\mathrm{API})⟧. Higher API means a lighter oil; 10 °API equals fresh water.'],
 ['Barrel (bbl)','42 US gallons = 158.987 L = 5.615 ft³.'],
 ['Biot coefficient','⟦\\alpha⟧ in ⟦\\sigma^{\\prime}=\\sigma-\\alpha p⟧. Terzaghi uses ⟦\\alpha=1⟧.'],
 ['Bubble point','Pressure at which the first gas bubble forms as pressure falls at constant temperature.'],
 ['CCE','Constant composition expansion: volume measured as pressure falls with no fluid removed.'],
 ['Cricondenbar','Highest pressure at which two phases coexist.'],
 ['Cricondentherm','Highest temperature at which two phases coexist.'],
 ['CVD','Constant volume depletion: gas is removed at each step to hold volume fixed. The standard test for condensates.'],
 ['Darcy','Unit of permeability, 1 D ≈ 9.869×10⁻¹³ m².'],
 ['Dew point','Pressure at which the first liquid drop forms as pressure falls in a gas.'],
 ['DLE','Differential liberation expansion: evolved gas is removed at each step. Values are relative to residual oil.'],
 ['Effective stress','⟦\\sigma^{\\prime}=\\sigma_{total}-\\alpha p⟧. Governs compaction and failure.'],
 ['Forchheimer equation','⟦-\\nabla p=(\\mu/k)u+\\beta\\rho|u|u⟧. Adds inertia to Darcy.'],
 ['Free-water level (FWL)','Depth at which oil and water pressures are equal (⟦p_c=0⟧).'],
 ['Formation volume factor','Reservoir volume per unit of standard volume: ⟦B_o⟧, ⟦B_g⟧ and ⟦B_w⟧.'],
 ['Geometric-mean permeability','⟦\\bar k=\\sqrt{k_xk_y}⟧ in 2D or ⟦(k_xk_yk_z)^{1/3}⟧ in 3D.'],
 ['Heating value (HHV, LHV)','Heat of combustion with water liquid (HHV) or vapor (LHV).'],
 ['Klinkenberg effect','Gas slippage at the pore wall: ⟦k_g=k_L(1+b_K/p_m)⟧.'],
 ['Lowest known oil (LKO)','The deepest depth at which oil has actually been found.'],
 ['MMP','Minimum miscibility pressure, from the slimtube recovery plateau.'],
 ['Newman correlation','⟦c_r=a/(1+b\\chi\\phi)^{1/b}⟧ for pore compressibility.'],
 ['Overpressure','Pore pressure above hydrostatic.'],
 ['Permeability','Capacity to transmit fluid. ⟦u=-(k/\\mu)\\nabla p⟧.'],
 ['Porosity','⟦\\phi=V_p/V_b⟧. Total or effective.'],
 ['Pseudocritical properties','Mixture ⟦p_{pc},T_{pc}⟧ for corresponding-states z-factors.'],
 ['Relative moles injected (RMI)','⟦n_{inj}/n_{orig}⟧ in a swell test.'],
 ['Solution GOR','⟦R_s⟧: gas dissolved in oil, scf/STB.'],
 ['Specific gravity','Density ratio: to water for liquids, to air (28.97) for gases.'],
 ['Tonne','1,000 kg.'],
 ['Total compressibility','⟦c_t=c_r+S_oc_o+S_gc_g+S_wc_w⟧.'],
 ['Underpressure','Pore pressure below hydrostatic.'],
 ['van der Waals equation','⟦p=RT/(v-b)-a/v^2⟧. Ancestor of cubic EOS.'],
 ['Wet gas','Single-phase in the reservoir, condenses liquid at the surface.'],
 ['Wobbe index','⟦W=\\mathrm{CV}/\\sqrt{\\gamma_g}⟧. Burner interchangeability.'],
 ['Y-function','⟦Y=(p_b-p)/[p(V_{rt}-1)]⟧, linear in p.'],
 ['z-factor','⟦pV=znRT⟧. Real-gas deviation factor.']
];
const OUTCOMES=['Convert between oilfield and SI units, including API, barrels and tonnes','Derive porosity of ideal packings and interpret porosity logs','Correct gas permeability for slip, and explain Forchheimer inertia','Use the geometric-mean transformation for anisotropy','Estimate pore compressibility and effective stress','Find FWL and FOL from pressure gradients and diagnose compartments','Read a phase envelope and classify a reservoir fluid','Compute gas z, density, Bg, compressibility and viscosity','Compare Standing, Vasquez–Beggs and Glasø; compute total compressibility','Interpret CCE, DLE, CVD, separator, swell and slimtube tests'];
