/* Worked examples: formula first, hints only, full solution after a correct answer, two wrong tries or all hints. */
(function(){
const F={
wEff:`⟦E_d=\\dfrac{1-S_{or}-S_{wi}}{1-S_{wi}}⟧;  ⟦E_R=E_dE_AE_V⟧;  ⟦N_p=N\\,E_R⟧.`,
wFw:`⟦f_w=\\dfrac{1}{1+\\dfrac{k_{ro}\\mu_w}{k_{rw}\\mu_o}}⟧;  ⟦M=\\dfrac{k_{rw}/\\mu_w}{k_{ro}/\\mu_o}⟧.`,
wWelge:`⟦m=\\dfrac{f_w^*-f_w(S_{wi})}{S_w^*-S_{wi}}⟧;  ⟦t_{D,bt}=\\dfrac1m⟧;  ⟦\\bar S_{w,bt}=S_{wi}+\\dfrac1m⟧.`,
wBT:`⟦V_p=\\dfrac{LA\\phi}{5.615}⟧ RB;  ⟦W_i=\\dfrac{t_DV_p}{B_w}⟧ STB;  ⟦t=\\dfrac{W_i}{q_w}⟧ days;  ⟦N_p=\\dfrac{(\\bar S_w-S_{wi})V_p}{B_o}⟧ STB.`,
wPost:`⟦t_D=\\dfrac{1}{f_w'(S_{w2})}⟧;  ⟦\\bar S_w=S_{w2}+\\dfrac{1-f_{w2}}{f_w'(S_{w2})}⟧;  ⟦N_{pD}=\\bar S_w-S_{wi}⟧.`
,wAreal:`⟦E_A\\approx E_{A,bt}+0.2749\\ln\\dfrac{W_i}{W_{i,bt}}⟧;  ⟦\\dfrac{W_i}{W_{i,bt}}=e^{(E_A-E_{A,bt})/0.2749}⟧.`,
wDP:`⟦V_{DP}=\\dfrac{k_{50}-k_{84.1}}{k_{50}}⟧;  ⟦k_{84.1}=k_{50}(1-V_{DP})⟧.`,
wStiles:`⟦C_j=\\dfrac{\\sum_{i\\le j}k_ih_i}{\\sum k_ih_i}⟧;  ⟦\\mathrm{WOR}_j=\\dfrac{C_j}{1-C_j}⟧;  ⟦R_j=\\dfrac{\\sum_{i\\le j}\\phi_ih_i+\\sum_{i>j}\\phi_ih_ik_i/k_j}{\\sum\\phi_ih_i}⟧.`,
wInj:`⟦II=\\dfrac{0.00708\\,k\\,h}{\\mu_wB_w\\left[\\ln(r_e/r_w)-0.75+S\\right]}⟧;  ⟦i_{w,max}=II\\,(p_{frac}-p_r)⟧.`,
wFill:`⟦W_{if}=\\dfrac{\\phi\\,h\\,A_s\\,(S_{gi}-S_{gf})}{5.615\\,B_w}⟧;  ⟦t_f=\\dfrac{W_{if}}{365.25\\,i_w}⟧ years.`,
wCap:`⟦C_a=\\dfrac{3.528\\times10^{-6}\\mu u}{\\sigma}⟧;  ⟦S_{or}=S_{or,min}+\\dfrac{S_{or,ref}-S_{or,min}}{1+(C_a/C_a^*)^m}⟧.`
};
const H={
wEff:[`Concept: the displacement ceiling is the movable oil as a fraction of the oil in place, and the sweeps then multiply it.`,`Formula check: saturations are fractions. Oil in place N is already the starting oil, so ⟦N_p=N\\,E_R⟧.`,`Similar problem: ⟦S_{wi}=0.25⟧, ⟦S_{or}=0.30⟧, ⟦E_A=0.80⟧, ⟦E_V=0.60⟧, ⟦N=5\\times10^6⟧ STB. Find ⟦E_d⟧ and ⟦N_p⟧.`],
wFw:[`Concept: each phase carries a share of the flow in proportion to its mobility, relative permeability divided by viscosity.`,`Formula check: compute both mobilities first. Then ⟦f_w=\\lambda_w/(\\lambda_w+\\lambda_o)⟧ and ⟦M=\\lambda_w/\\lambda_o⟧.`,`Similar problem: ⟦k_{rw}=0.3⟧, ⟦k_{ro}=0.2⟧, ⟦\\mu_w=0.5⟧ cp, ⟦\\mu_o=4⟧ cp. Find ⟦f_w⟧ and ⟦M⟧.`],
wWelge:[`Concept: the tangent is a straight line from the initial point. Its slope is the speed of the front in pore volumes.`,`Formula check: the rise is ⟦f_w^*-f_w(S_{wi})⟧ and the run is ⟦S_w^*-S_{wi}⟧. Breakthrough happens after the reciprocal of the slope.`,`Similar problem: ⟦S_{wi}=0.20⟧, ⟦S_w^*=0.50⟧, ⟦f_w^*=0.70⟧. Find ⟦m⟧, ⟦t_{D,bt}⟧ and ⟦\\bar S_{w,bt}⟧.`],
wBT:[`Concept: find the pore volume in reservoir barrels, then convert the pore volumes injected at breakthrough to stock-tank water with ⟦B_w⟧. Oil produced is the rise of the average saturation, converted with ⟦B_o⟧.`,`Formula check: 5.615 converts cubic feet to barrels. Time is the water injected divided by the surface injection rate.`,`Similar problem: ⟦L=800⟧ ft, ⟦A=20{,}000⟧ ft², ⟦\\phi=0.20⟧, ⟦q_w=600⟧ STB/D, ⟦t_{D,bt}=0.5⟧, ⟦B_w=1.0⟧. Find the pore volume, the water injected and the days to breakthrough.`],
wPost:[`Concept: after breakthrough the producer saturation rises. The Welge integral turns it into an average saturation for the whole bed.`,`Formula check: the pore volumes injected are the reciprocal of the slope at the producer saturation. The remaining oil fraction ⟦1-f_{w2}⟧ divided by that slope is what lifts the average above ⟦S_{w2}⟧.`,`Similar problem: ⟦S_{w2}=0.60⟧, ⟦f_{w2}=0.85⟧, ⟦f_w'=1.43⟧, ⟦S_{wi}=0.20⟧. Find ⟦t_D⟧, ⟦\\bar S_w⟧ and ⟦N_{pD}⟧.`],
wAreal:[`Concept: after breakthrough the sweep grows with the logarithm of the water injected relative to the breakthrough volume.`,`Formula check: take the ratio of volumes first. To go backwards, divide the sweep gain by 0.2749 and exponentiate.`,`Similar problem: ⟦E_{A,bt}=0.55⟧, ⟦W_{i,bt}=60{,}000⟧ RB. Find ⟦E_A⟧ at 150,000 RB and the volume at ⟦E_A=0.90⟧.`],
wDP:[`Concept: the coefficient compares the median permeability with the permeability exceeded by 84.1% of samples, which is one standard deviation below the median on a log-normal scale.`,`Formula check: both permeabilities must be in the same units. The answer has no units.`,`Similar problem: ⟦k_{50}=8⟧ md and ⟦k_{84.1}=3.2⟧ md. Find ⟦V_{DP}⟧.`],
wStiles:[`Concept: layers are ranked by permeability. When layer j breaks through, layers above it are fully flooded and tighter layers are swept in proportion to their permeability.`,`Formula check: the water–oil ratio uses flow capacity ⟦kh⟧. The recovery uses pore volume ⟦\\phi h⟧ and the fraction ⟦k_i/k_j⟧.`,`Similar problem: layers with ⟦k=12, 6, 3⟧ md, equal thickness and porosity. Find the WOR and recovery when layer 1 breaks through.`],
wInj:[`Concept: injectivity is rate per unit pressure difference, and the geometry enters through the log of the drainage ratio.`,`Formula check: the 0.00708 constant requires md, ft, cp and psi. Skin adds to the bracket.`,`Similar problem: ⟦k=40⟧ md, ⟦h=15⟧ ft, ⟦\\mu_w=0.5⟧ cp, ⟦B_w=1.0⟧, ⟦r_e=500⟧, ⟦r_w=0.3⟧, ⟦S=0⟧. Find ⟦II⟧.`],
wFill:[`Concept: the water needed is the gas pore volume to be replaced, converted to stock-tank barrels. Time is that volume over the injection rate.`,`Formula check: convert acres to ft² first (1 acre = 43,560 ft²). The 5.615 converts ft³ to barrels.`,`Similar problem: 20 acres, ⟦\\phi=0.2⟧, ⟦h=20⟧ ft, ⟦S_{gi}-S_{gf}=0.1⟧, ⟦B_w=1.0⟧, 500 STB/D. Find ⟦W_{if}⟧ and ⟦t_f⟧.`],
wCap:[`Concept: the capillary number is the ratio of viscous to capillary forces, and the desaturation curve turns it into a residual oil saturation.`,`Formula check: use consistent oilfield units (cp, ft/D, dyn/cm). Divide ⟦C_a⟧ by ⟦C_a^*⟧ before raising it to the power ⟦m⟧.`,`Similar problem: ⟦\\mu=1⟧ cp, ⟦u=1⟧ ft/D, ⟦\\sigma=0.1⟧ dyn/cm, with the same curve parameters. Find ⟦C_a⟧ and ⟦S_{or}⟧.`]

};
Object.assign(F,FC);Object.assign(H,HC);
for(const id of Object.keys(WK)){
  const w=WK[id];
  w.sol=w.steps.map(s=>'<p>'+s+'</p>').join('');
  w.steps=H[id]||[];w.formula=F[id]||'';
  if(!H[id]||!F[id])console.error('worked rules missing',id);
}
})();
