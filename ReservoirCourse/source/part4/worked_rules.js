/* Worked examples: formula first, hints only, full solution after a correct answer, two wrong tries or all hints. */
(function(){
const F={
wDiff:`⟦r_{inv}=\\sqrt{\\dfrac{kt}{948\\phi\\mu c_t}}⟧ and ⟦t=\\dfrac{948\\phi\\mu c_tr^2}{k}⟧;  k in md, t in hr, r in ft, ⟦c_t⟧ in psi⁻¹.`,
wLS:`⟦m=\\dfrac{162.6qB\\mu}{kh}⟧;  ⟦\\Delta p_{wf}=m\\left[\\log t+\\log\\dfrac{k}{\\phi\\mu c_tr_w^2}-3.2275+0.8686S\\right]⟧.`,
wSemi:`⟦k=\\dfrac{162.6qB\\mu}{mh}⟧;  ⟦S=1.151\\left[\\dfrac{\\Delta p_{1hr}}{m}-\\log\\dfrac{k}{\\phi\\mu c_tr_w^2}+3.2275\\right]⟧.`,
wStor:`⟦C_D=\\dfrac{0.8936\\,C}{\\phi c_thr_w^2}⟧;  end of storage ⟦t_D/C_D\\approx60+3.5S⟧;  ⟦t=t_D\\dfrac{\\phi\\mu c_tr_w^2}{0.0002637k}⟧.`,
wType:`⟦k=\\dfrac{141.2qB\\mu}{h}\\left(\\dfrac{p_D}{\\Delta p}\\right)⟧;  ⟦C_D=\\dfrac{0.0002637k}{\\phi\\mu c_tr_w^2\\,(t_D/C_D)/t}⟧;  ⟦S=\\tfrac12\\ln\\dfrac{C_De^{2S}}{C_D}⟧.`,
wBound:`⟦A=\\dfrac{\\pi r_e^2}{43560}⟧;  ⟦V_p=\\dfrac{\\pi r_e^2h\\phi}{5.615}⟧;  ⟦\\dfrac{dp}{dt}=-\\dfrac{0.23395\\,qB}{c_tV_p}⟧.`,
wSup:`⟦r_{inv}=2L⟧ gives ⟦t=\\dfrac{948\\phi\\mu c_t(2L)^2}{k}⟧;  an image well of equal rate doubles the semilog slope.`,
wHorn:`⟦m=2.303\\,\\Delta p'_{\\text{radial}}⟧;  ⟦k=\\dfrac{162.6qB\\mu}{mh}⟧;  ⟦S=1.151\\left[\\dfrac{p_{1hr}-p_{wf}}{m}-\\log\\dfrac{k}{\\phi\\mu c_tr_w^2}+3.2275\\right]⟧.`,
wFrac:`⟦S_G=-\\ln\\dfrac{x_f}{2.015r_w}⟧ (infinite conductivity);  ⟦F_{CD}=\\dfrac{k_fw_f}{kx_f}⟧.`,
wDual:`⟦\\Delta p_D=\\tfrac12\\ln\\dfrac1\\omega⟧;  ⟦m(p)=\\int_{p_0}^p\\dfrac{2p'}{\\mu z}dp'⟧.`,
wIPR:`⟦q_b=PI(\\bar p_r-p_b)⟧;  ⟦q_{max}=q_b+\\dfrac{PI\\,p_b}{1.8}⟧;  below ⟦p_b⟧: ⟦q=q_b+\\dfrac{PI\\,p_b}{1.8}\\left[1-0.2\\dfrac{p_{wf}}{p_b}-0.8\\left(\\dfrac{p_{wf}}{p_b}\\right)^2\\right]⟧.`,
wRTA:`⟦V_p=\\dfrac{\\pi r_e^2h\\phi}{5.615}⟧;  ⟦N=\\dfrac{c_tV_p\\Delta p}{B}⟧;  ⟦q=q_ie^{-Dt}⟧.`
};
const H={
wDiff:[`Concept: the disturbance reaches a distance that grows with the square root of time and permeability, and shrinks with porosity, viscosity and compressibility.`,`Formula check: all inputs are in field units, so use hours and feet. Compute the denominator 948φμc_t first.`,`Similar problem: k = 20 md, φ = 0.15, μ = 1.0 cp, c_t = 1×10⁻⁵ psi⁻¹. Find the radius after 24 hr and the time to reach 500 ft.`],
wLS:[`Concept: the well pressure drop is a straight line in log time, and the skin adds a fixed amount to it.`,`Formula check: start with the slope. Then take the logarithm of k/(φμc_t r_w²), subtract 3.2275 and add 0.8686 S inside the brackets.`,`Similar problem: q = 200, B = 1.2, μ = 0.8, k = 25, h = 20, φ = 0.15, c_t = 1×10⁻⁵, r_w = 0.3, S = 0 at t = 5 hr. Find m and the drop.`],
wSemi:[`Concept: the slope of the straight line fixes permeability, and the height of the line at 1 hr fixes skin.`,`Formula check: find k first, because the skin equation needs it. Keep the logarithm to base 10.`,`Similar problem: m = 50 psi/cycle, Δp at 1 hr = 250 psi, q = 300, B = 1.2, μ = 1.0, h = 40, φ = 0.2, c_t = 1×10⁻⁵, r_w = 0.3. Find k and S.`],
wStor:[`Concept: storage delays the start of the semilog line. The delay is proportional to C and grows with positive skin.`,`Formula check: C in bbl/psi, h and r_w in ft. Convert dimensionless time back to hours with the same group used for C_D.`,`Similar problem: C = 0.01, φ = 0.2, c_t = 2×10⁻⁵, h = 30, r_w = 0.3, k = 40, μ = 1.2, S = 0. Find C_D and the end time.`],
wType:[`Concept: the vertical shift is a pressure scale and gives permeability. The horizontal shift is a time scale and gives storage.`,`Formula check: find k first, since C_D uses it. Then compare the curve number with C_D to find the skin.`,`Similar problem: p_D/Δp = 0.004, q = 1000, B = 1.2, μ = 1.0, h = 50, time match 20 per hr, φ = 0.2, c_t = 2×10⁻⁵, r_w = 0.3. Find k and C_D.`],
wBound:[`Concept: a closed circle has an area, a pore volume, and a steady rate of pressure fall once the boundary is felt.`,`Formula check: radius and thickness in ft. Divide the cylinder volume by 5.615 to get barrels and by 43,560 for acres.`,`Similar problem: r_e = 1,000 ft, h = 20, φ = 0.2, q = 100, B = 1.2, c_t = 1×10⁻⁵. Find the area, V_p and dp/dt.`],
wSup:[`Concept: a sealing fault acts like a second well at twice the distance. Its effect arrives when the radius of investigation equals that distance.`,`Formula check: use 2L in the time formula, not L. After the effect arrives the slope is the sum of two wells.`,`Similar problem: L = 300 ft with the same fluid and k = 50 md. Find the time the fault is felt.`],
wHorn:[`Concept: in radial flow the derivative on equivalent time is flat, and the Horner slope per log cycle is 2.303 times that flat level.`,`Formula check: the slope gives k first. Skin then needs k, the pressure at 1 hr read on the line, and the flowing pressure at shut-in. Use log base 10.`,`Similar problem: a flat derivative of 12 psi, q = 250, μ = 1.2, B = 1.1, h = 40. Find m and k.`],
wFrac:[`Concept: an infinite-conductivity fracture behaves as a larger wellbore, which gives a negative skin.`,`Formula check: the equivalent radius is x_f/2.015. The skin is minus the log of the ratio to r_w.`,`Similar problem: x_f = 200 ft, r_w = 0.3, k_fw_f = 500 md·ft, k = 0.5 md. Find S_G and F_CD.`],
wDual:[`Concept: the matrix holds most of the storage when ω is small, and the second semilog line is shifted by a fixed amount.`,`Formula check: the shift is half the natural log of 1/ω. Pseudopressure is a numerical integral over the property table, so use the lab readouts.`,`Similar problem: ω = 0.1, find the separation. Then ω = 0.01.`],
wIPR:[`Concept: above the bubble point the rate is linear in drawdown. Below it the curve bends according to Vogel.`,`Formula check: find q_b first. The Vogel term uses p_wf/p_b, not p_wf/p_r.`,`Similar problem: PI = 2, p_r = 3,000, p_b = 2,000, p_wf = 800. Find q_b, q_max and the rate.`],
wRTA:[`Concept: the oil a well can deliver is limited by the expansion of the fluid in its pore volume over the drawdown.`,`Formula check: find the pore volume in barrels first. Then apply the exponential law with time in days.`,`Similar problem: r_e = 1,000, h = 30, φ = 0.2, c_t = 1×10⁻⁵, B = 1.2, drawdown 1,500 psi. Find N.`]
};
for(const id of Object.keys(WK)){
  const w=WK[id];
  w.sol=w.steps.map(s=>'<p>'+s+'</p>').join('');
  w.steps=H[id]||[];w.formula=F[id]||'';
  if(!H[id]||!F[id])console.error('worked rules missing',id);
}
})();
