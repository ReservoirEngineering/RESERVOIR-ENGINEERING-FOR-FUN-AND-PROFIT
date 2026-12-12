/* Worked examples: formula first, hints only, full solution after a correct answer, two wrong tries or all hints. */
(function(){
const F={
wEff:`⟦E_d=\\dfrac{1-S_{or}-S_{wi}}{1-S_{wi}}⟧;  ⟦E_R=E_dE_AE_V⟧;  ⟦N_p=N\\,E_R⟧.`,
wFw:`⟦f_w=\\dfrac{1}{1+\\dfrac{k_{ro}\\mu_w}{k_{rw}\\mu_o}}⟧;  ⟦M=\\dfrac{k_{rw}/\\mu_w}{k_{ro}/\\mu_o}⟧.`,
wWelge:`⟦m=\\dfrac{f_w^*-f_w(S_{wi})}{S_w^*-S_{wi}}⟧;  ⟦t_{D,bt}=\\dfrac1m⟧;  ⟦\\bar S_{w,bt}=S_{wi}+\\dfrac1m⟧.`,
wBT:`⟦V_p=\\dfrac{LA\\phi}{5.615}⟧ RB;  ⟦W_i=\\dfrac{t_DV_p}{B_w}⟧ STB;  ⟦t=\\dfrac{W_i}{q_w}⟧ days;  ⟦N_p=\\dfrac{(\\bar S_w-S_{wi})V_p}{B_o}⟧ STB.`,
wPost:`⟦t_D=\\dfrac{1}{f_w'(S_{w2})}⟧;  ⟦\\bar S_w=S_{w2}+\\dfrac{1-f_{w2}}{f_w'(S_{w2})}⟧;  ⟦N_{pD}=\\bar S_w-S_{wi}⟧.`
};
const H={
wEff:[`Concept: the displacement ceiling is the movable oil as a fraction of the oil in place, and the sweeps then multiply it.`,`Formula check: saturations are fractions. Oil in place N is already the starting oil, so ⟦N_p=N\\,E_R⟧.`,`Similar problem: ⟦S_{wi}=0.25⟧, ⟦S_{or}=0.30⟧, ⟦E_A=0.80⟧, ⟦E_V=0.60⟧, ⟦N=5\\times10^6⟧ STB. Find ⟦E_d⟧ and ⟦N_p⟧.`],
wFw:[`Concept: each phase carries a share of the flow in proportion to its mobility, relative permeability divided by viscosity.`,`Formula check: compute both mobilities first. Then ⟦f_w=\\lambda_w/(\\lambda_w+\\lambda_o)⟧ and ⟦M=\\lambda_w/\\lambda_o⟧.`,`Similar problem: ⟦k_{rw}=0.3⟧, ⟦k_{ro}=0.2⟧, ⟦\\mu_w=0.5⟧ cp, ⟦\\mu_o=4⟧ cp. Find ⟦f_w⟧ and ⟦M⟧.`],
wWelge:[`Concept: the tangent is a straight line from the initial point. Its slope is the speed of the front in pore volumes.`,`Formula check: the rise is ⟦f_w^*-f_w(S_{wi})⟧ and the run is ⟦S_w^*-S_{wi}⟧. Breakthrough happens after the reciprocal of the slope.`,`Similar problem: ⟦S_{wi}=0.20⟧, ⟦S_w^*=0.50⟧, ⟦f_w^*=0.70⟧. Find ⟦m⟧, ⟦t_{D,bt}⟧ and ⟦\\bar S_{w,bt}⟧.`],
wBT:[`Concept: find the pore volume in reservoir barrels, then convert the pore volumes injected at breakthrough to stock-tank water with ⟦B_w⟧. Oil produced is the rise of the average saturation, converted with ⟦B_o⟧.`,`Formula check: 5.615 converts cubic feet to barrels. Time is the water injected divided by the surface injection rate.`,`Similar problem: ⟦L=800⟧ ft, ⟦A=20{,}000⟧ ft², ⟦\\phi=0.20⟧, ⟦q_w=600⟧ STB/D, ⟦t_{D,bt}=0.5⟧, ⟦B_w=1.0⟧. Find the pore volume, the water injected and the days to breakthrough.`],
wPost:[`Concept: after breakthrough the producer saturation rises. The Welge integral turns it into an average saturation for the whole bed.`,`Formula check: the pore volumes injected are the reciprocal of the slope at the producer saturation. The remaining oil fraction ⟦1-f_{w2}⟧ divided by that slope is what lifts the average above ⟦S_{w2}⟧.`,`Similar problem: ⟦S_{w2}=0.60⟧, ⟦f_{w2}=0.85⟧, ⟦f_w'=1.43⟧, ⟦S_{wi}=0.20⟧. Find ⟦t_D⟧, ⟦\\bar S_w⟧ and ⟦N_{pD}⟧.`]
};
for(const id of Object.keys(WK)){
  const w=WK[id];
  w.sol=w.steps.map(s=>'<p>'+s+'</p>').join('');
  w.steps=H[id]||[];w.formula=F[id]||'';
  if(!H[id]||!F[id])console.error('worked rules missing',id);
}
})();
