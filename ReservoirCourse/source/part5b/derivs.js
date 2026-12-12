/* ============ DERIVATIONS, GLOSSARY, OUTCOMES ============ */
DER.dFw={title:`Where the fractional flow equation comes from`,predict:`what happens to the water share of the flow if the oil becomes ten times more viscous?`,steps:[
 [`Darcy's law for each phase in a horizontal bed with no capillary pressure: ⟦q_w=-\\dfrac{k k_{rw}A}{\\mu_w}\\dfrac{\\partial p}{\\partial x}⟧ and ⟦q_o=-\\dfrac{k k_{ro}A}{\\mu_o}\\dfrac{\\partial p}{\\partial x}⟧.`,`Both phases feel the same pressure gradient.`],
 [`The water fraction is the water rate over the total rate: ⟦f_w=q_w/(q_w+q_o)⟧.`,`Divide top and bottom by ⟦q_w⟧.`],
 [`The common factors cancel, leaving ⟦f_w=\\dfrac{1}{1+\\dfrac{k_{ro}\\mu_w}{k_{rw}\\mu_o}}⟧.`,`Only the ratio of mobilities remains.`],
 [`Add the weight of the fluids in a dipping bed. The pressure gradient along the bed for each phase includes ⟦\\rho g\\sin\\alpha⟧, and the difference between the phases adds the gravity numerator ⟦1-0.001127\\,k\\,k_{ro}A\\,\\Delta\\gamma\\sin\\alpha/(\\mu_oq_t)⟧ in field units.`,`With ⟦\\alpha>0⟧ for displacement updip, it reduces ⟦f_w⟧.`],
 [`Ten times more viscous oil multiplies the second term in the denominator by 0.1, which raises ⟦f_w⟧ everywhere between the end points.`]]};
DER.dWelge={title:`Why the Welge tangent gives the front`,predict:`which saturation moves fastest, one low on the curve or one high on it?`,steps:[
 [`Water mass balance for incompressible flow in one dimension: ⟦\\phi\\dfrac{\\partial S_w}{\\partial t}+u_t\\dfrac{\\partial f_w}{\\partial x}=0⟧.`,`⟦u_t⟧ is the total velocity.`],
 [`A saturation value is carried along a line in ⟦x\\text{–}t⟧ with speed ⟦\\dfrac{dx}{dt}=\\dfrac{u_t}{\\phi}\\dfrac{df_w}{dS_w}⟧.`,`In dimensionless form the speed is ⟦f_w'(S_w)⟧.`],
 [`On the rising part of the curve ⟦f_w'⟧ grows with saturation, so a higher saturation would overtake a lower one. That is not physical, so a jump (a shock) forms.`],
 [`Conservation across the jump from ⟦S_{wi}⟧ to ⟦S_w^*⟧ gives its speed: ⟦\\dfrac{f_w(S_w^*)-f_w(S_{wi})}{S_w^*-S_{wi}}⟧.`,`This is the slope of the chord.`],
 [`The shock saturation is the one for which this chord speed equals the speed of the saturation just behind the jump, ⟦f_w'(S_w^*)⟧. Geometrically the chord touches the curve: the Welge tangent.`]]};
DER.dAvg={title:`Average saturation after breakthrough`,predict:`why must the average saturation be larger than the producer saturation's front value?`,steps:[
 [`The saturation distribution is ⟦x_D=t_Df_w'(S_w)⟧ behind the front. The average saturation is the area under the profile, ⟦\\bar S_w=\\int_0^1S_w\\,dx_D⟧.`,`Integrate by parts.`],
 [`Integration by parts gives ⟦\\bar S_w=S_{w2}+\\int_{S_{w2}}^{1-S_{or}}x_D\\,dS_w⟧ with ⟦x_D=1⟧ at the producer saturation ⟦S_{w2}⟧.`,`The producer is at ⟦x_D=1⟧.`],
 [`With ⟦x_D=t_Df_w'⟧ the integral becomes ⟦t_D\\,[f_w(1-S_{or})-f_w(S_{w2})]=t_D(1-f_{w2})⟧.`,`The condition at the producer gives ⟦t_D=1/f_w'(S_{w2})⟧.`],
 [`So ⟦\\bar S_w=S_{w2}+\\dfrac{1-f_{w2}}{f_w'(S_{w2})}⟧ and ⟦W_{iD}=1/f_w'(S_{w2})⟧.`]]};
const GLOSS=[
 ['Displacement efficiency E<sub>d</sub>','Fraction of the oil in the swept rock that the displacing fluid removes.'],
 ['Areal sweep E<sub>A</sub>','Fraction of the pattern area contacted by the injected fluid.'],
 ['Vertical sweep E<sub>V</sub>','Fraction of the thickness contacted by the injected fluid.'],
 ['Fractional flow f<sub>w</sub>','Share of the total flow, at reservoir conditions, carried by water at a given saturation.'],
 ['Mobility ratio M','Mobility of the displacing fluid over that of the displaced fluid.'],
 ['Shock saturation S<sub>w</sub>*','Water saturation just behind the sharp front, found with the Welge tangent.'],
 ['Breakthrough','The moment the front reaches the producer and the water cut jumps from zero.'],
 ['Pore volume injected t<sub>D</sub>','Volume of water injected, in reservoir barrels, divided by the pore volume of the bed.'],
 ['Water–oil ratio','Stock-tank water produced per stock-tank barrel of oil.']
];
const OUTCOMES=['Split recovery into displacement, areal sweep and vertical sweep, and say which one a given measure improves','Build a fractional flow curve from relative permeability and viscosity, with and without gravity','Find the shock saturation with the Welge tangent and read the breakthrough point from it','Forecast oil and water production before and after breakthrough','Use pattern sweep, Dykstra–Parsons, Lorenz and Stiles ideas to see how layers and patterns limit recovery','Estimate injectivity, fill-up time and the pressure limit on injection','Explain how capillary number, mobility ratio and heat each act in an enhanced recovery method','Screen EOR options and judge them by cost per incremental barrel and expected value','Describe how a numerical simulator treats the same flow, and where numerical diffusion comes from'];
