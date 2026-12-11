/* Worked examples: formula first, hints only, full solution after a correct answer, two wrong tries or all hints. */
(function(){
const F={
wAPI:`⟦\\gamma_o=\\dfrac{141.5}{131.5+{}^\\circ\\mathrm{API}}⟧,  ⟦\\rho_o=\\gamma_o\\,\\rho_w⟧ with ⟦\\rho_w=62.4⟧ lbm/ft³,  ppg = (lbm/ft³) ÷ 7.4805,  ppb = ppg × 42.`,
wCO2a:`⟦m=\\rho V⟧ with 1 bbl = 158,987 cm³;  ⟦{}^\\circ\\mathrm{API}=141.5/\\gamma_o-131.5⟧;  ⟦\\mathrm{C_8H_{18}}+\\tfrac{25}{2}\\mathrm{O_2}\\to8\\mathrm{CO_2}+9\\mathrm{H_2O}⟧;  ⟦n=m/M⟧.`,
wCO2b:`⟦\\mathrm{CH_4}+2\\mathrm{O_2}\\to\\mathrm{CO_2}+2\\mathrm{H_2O}⟧;  ⟦\\dot n=\\dot m/M⟧;  ⟦q_{CH_4}=\\dot n\\times0.836⟧ scf/mol.`,
wPor1:`⟦\\phi=1-V_s/V_b⟧;  FCC cell: spheres touch along the face diagonal, ⟦a\\sqrt2=4r⟧;  ⟦V_s=N\\cdot\\tfrac43\\pi r^3⟧,  ⟦V_b=a^3⟧.`,
wPor2:`⟦\\phi=1-V_s/V_b⟧;  ⟦V_s=3\\cdot\\tfrac43\\pi r^3⟧;  ⟦V_b=\\pi R^2(2r)⟧;  ⟦R=r+\\text{circumradius of the triangle of centers}⟧.`,
wFWL:`⟦g_w=0.433\\gamma_w,\\ g_o=0.433\\gamma_o,\\ g_g=0.01875\\,\\gamma_g\\,p/(zT)⟧;  FWL: ⟦z=\\dfrac{p_o-p_w+g_wz_w-g_oz_o}{g_w-g_o}⟧;  FOL: ⟦z=\\dfrac{p_g-p_o+g_oz_o-g_gz_g}{g_o-g_g}⟧.`,
wGrad:`⟦g=0.433\\gamma⟧ psi/ft;  ⟦z_{FWL}=\\dfrac{p_o-p_w+g_wz_w-g_oz_o}{g_w-g_o}⟧.`,
wRho:`⟦M=28.97\\gamma_g⟧;  ⟦\\rho=\\dfrac{pM}{zRT}⟧ with ⟦R=10.7316⟧ psia·ft³/(lbmol·°R) and ⟦T⟧ in °R = °F + 459.67.`,
wHC:`⟦\\mathrm{C}_n\\mathrm{H}_m+\\left(n+\\tfrac{m}{4}\\right)\\mathrm{O_2}\\to n\\,\\mathrm{CO_2}+\\tfrac{m}{2}\\,\\mathrm{H_2O}⟧;  ⟦M=12.011\\,n+1.008\\,m⟧;  kg CO₂ per kg fuel ⟦=44.009\\,n/M⟧.`,
wGL:`Mass-balance each component: component stream = mole fraction × (1 − gathering loss) for C₃ to C₆; C₇₊ leaves upstream of gathering; ⟦\\gamma_g=\\bar M/28.97⟧; Btu of sales gas = mole-fraction-weighted heating value of C₁ and C₂; $/Mscf = $/MMBtu × Btu/scf ÷ 1000.`
};
const H={
wAPI:[`Concept: work in this order, API to specific gravity, specific gravity to density in lbm/ft³, then change units. Do not skip the specific-gravity step.`,`Units: lbm/ft³ becomes ppg when you divide by the gallons in one cubic foot (7.4805). A barrel holds 42 gallons, so ppb is 42 times ppg.`,`Similar problem: a 28 °API oil has ⟦\\gamma_o=141.5/(131.5+28)=0.887⟧. Run the same chain on your oil. For the reverse direction, rearrange the first relation to ⟦{}^\\circ\\mathrm{API}=141.5/\\gamma_o-131.5⟧ and use that liquid density in g/cm³ is close to specific gravity.`],
wCO2a:[`Concept: one barrel is a volume. Convert it to cm³ before multiplying by a density in g/cm³, then convert grams to kilograms.`,`Concept: the balanced equation links moles of fuel to moles of CO₂. Find moles of octane from its molar mass, then scale by the stoichiometric ratio.`,`Similar problem: a barrel of a 0.74 g/cm³ liquid has mass 0.74 × 158,987 g. Follow the same steps with its own molar mass and carbon count. Finish with the CO₂ molar mass.`],
wCO2b:[`Concept: start from the CO₂ mass rate, convert tonnes per year to kilograms per day, and then to moles per day.`,`Concept: the balanced equation gives one mole of CO₂ per mole of methane, so the molar rates are equal.`,`Similar problem: for 2 MMTPA every number doubles. Check the unit ladder: kg/d ÷ kg/mol = mol/d, then × scf/mol = scf/d, then ÷ 10⁶ = MMscf/d.`],
wPor1:[`Concept: count whole spheres per cell. A corner sphere is shared by 8 cells and a face sphere by 2 cells.`,`Geometry: the spheres touch along a face diagonal. That diagonal is 4r long and also equals a√2 by Pythagoras, so a depends on r.`,`Similar problem: for simple cubic packing there is 1 sphere per cell and the spheres touch along an edge, a = 2r. Follow the same steps and compare the two porosities.`],
wPor2:[`Concept: the centers of three touching spheres form an equilateral triangle of side 2r.`,`Geometry: the smallest cylinder wall touches each sphere. Its radius is r plus the distance from the triangle's center to a vertex (the circumradius, equal to side/√3).`,`Similar problem: four spheres with centers at the corners of a square of side 2r have circumradius ⟦\\sqrt2\\,r⟧, so ⟦R=(1+\\sqrt2)r⟧. Then use the same porosity relation.`],
wFWL:[`Concept: each fluid has a pressure line against depth. The free water level is where the water line and the oil line meet, and the free oil level is where the oil line meets the gas line.`,`Gradients first: liquids use 0.433 × specific gravity. Find the oil gravity from the API value. The gas gradient needs the temperature at the gas point in °R and the given z.`,`Similar problem: with ⟦g_w=0.465,\\ g_o=0.367⟧ and points (8,000 ft, 4,000 psia) in water and (7,500 ft, 3,800 psia) in oil, the same crossing formula gives the FWL.`],
wGrad:[`Concept: a gradient is pressure per foot of depth, and a liquid gradient is 0.433 times its specific gravity.`,`Apply the crossing formula to each oil well separately, using the same dry-hole water point each time.`,`Interpretation: connected oil wells on one aquifer give one FWL. Compare your two values and decide what a large difference means.`],
wRho:[`Concept: molar mass comes from gas gravity. Convert temperature to an absolute scale before using the real-gas law.`,`Formula check: with p in psia, T in °R and R = 10.7316, density comes out in lbm/ft³. Then use 1 lbm/ft³ = 16.0185 kg/m³.`,`Similar problem: at 3,000 psia, 180 °F, z = 0.85 and γ_g = 0.65, set M = 28.97 × 0.65 and follow the same arithmetic.`],
wHC:[`Concept: one carbon atom in the fuel becomes one CO₂ molecule. Count the carbons, then compare the mass of CO₂ with the mass of the fuel molecule.`,`Formula check: the molar mass is the sum of the atomic masses, 12.011 per carbon and 1.008 per hydrogen. CO₂ is 44.009 g/mol. Oxygen needed is one O₂ per carbon plus one O₂ per four hydrogens.`,`Similar problem: octane, C₈H₁₈, has ⟦M=114.23⟧ g/mol and gives ⟦8\\times44.009/114.23=3.08⟧ kg of CO₂ per kg. Follow the same steps for each molecule, then divide one result by the other for the comparison.`],
wGL:[`Concept: work through the list in order. Gravity first, then the liquids, then the sales gas, since each later answer builds on earlier ones.`,`Basis: every quantity is per MMscf of produced gas. C₃ to C₆ lose 1.25% in gathering. C₇₊ is removed before gathering, so no loss applies to it.`,`Prices: $/MMBtu × Btu/scf ÷ 1,000 gives $/Mscf for gas. For liquids, multiply barrels by each component's price, then divide by 1,000 to get $/Mscf produced.`]
};
for(const id of Object.keys(WK)){
  const w=WK[id];
  w.sol=w.steps.map(s=>'<p>'+s+'</p>').join('');
  w.steps=H[id]||[];w.formula=F[id]||'';
  w.title=w.title.replace(/^Example \d+:\s*/,'');
  if(!H[id]||!F[id])console.error('worked rules missing',id);
}
})();
