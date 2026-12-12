/* ============ CHECKS: modules 1-4 (answers are computed from the engine) ============ */
const LAB=x=>{x.tag='Lab check';return x};
const Q=(mod,q,right,wrongs,pos,why,isLab)=>{const o=wrongs.map(w=>[w[0],w[1]]);o.splice(pos,0,[right,'Correct.']);const it=MCQ(mod,'Check',q,o,pos,why);return isLab?LAB(it):it};
const TC=WF0,PRE=k=>({...WF0,...WFPRE[k].v});
const L1N=(Swi,Sor,EA,EV)=>7758*40*20*0.22*(1-Swi)/1.25*((1-Sor-Swi)/(1-Swi))*EA*EV;
/* ---------------- M1 ---------------- */
CK.m1q1=Q('m1',`A project team adds a surfactant that lowers the oil–water interfacial tension by two orders of magnitude. Which of the three efficiencies does this mainly improve?`,
 `Displacement efficiency, because lower tension frees oil that capillary forces had trapped in the swept rock`,
 [[`Areal sweep, because the chemical carries the injected water farther across the whole pattern between the wells`,`Areal sweep is set by the well pattern, the mobility ratio and lateral heterogeneity. A surfactant acts at the pore scale.`],
  [`Vertical sweep, because the chemical shuts off the most permeable layers so water enters tighter rock`,`Shutting off thief layers is conformance control with gels or foams. A surfactant does not plug rock.`],
  [`None of the three, because interfacial tension affects only the gas phase and leaves oil and water alone`,`Interfacial tension acts between oil and water and sets the capillary forces that hold oil in place.`]],0,
 `Displacement efficiency is a pore-scale quantity. Lower interfacial tension raises the capillary number ⟦\\mu u/\\sigma⟧ and lowers the residual oil saturation.`);
CK.m1n1=NUM('m1',`A flood reaches a displacement efficiency of 0.55, an areal sweep of 0.72 and a vertical sweep of 0.60. What is the overall recovery efficiency (fraction of the oil in place)?`,`fraction`,0.55*0.72*0.60,0.01,
 `Multiply the three efficiencies. Keep each as a fraction, not a percentage.`,
 `⟦E_R=0.55\\times0.72\\times0.60=${f3(0.55*0.72*0.60)}⟧.`);
CK.m1q2=Q('m1',`In Lab 1 keep ⟦E_A=0.70⟧, ⟦E_V=0.65⟧, ⟦S_{wi}=0.20⟧ and ⟦S_{or}=0.20⟧ and raise ⟦E_d⟧ as far as the slider allows. What is the largest recovery efficiency, and what limits it?`,
 `About ${f2(0.75*0.7*0.65)}, since even a perfect displacement cannot reach the unswept part of the reservoir`,
 [[`About ${f2(0.7*0.65)}, the volumetric sweep, because displacement in the swept rock is complete`,`Residual oil remains in the swept rock, so displacement efficiency cannot exceed 0.75 here.`],
  [`About 0.75, the displacement ceiling, because sweep can be raised to full simply by adding more wells`,`The sweeps multiply the displacement. Holding them at 0.70 and 0.65 caps the product well below 0.75.`],
  [`About ${f2(0.75*0.7)}, because only areal sweep multiplies the displacement efficiency`,`Vertical sweep multiplies it too. The product includes all three factors.`]],2,
 `⟦E_{d,max}=(1-0.20-0.20)/(1-0.20)=0.75⟧, so ⟦E_R=0.75\\times0.70\\times0.65=${f3(0.75*0.7*0.65)}⟧.`,1);
CK.m1n2=LAB(NUM('m1',`In Lab 1 set ⟦S_{wi}=0.25⟧ and ⟦S_{or}=0.15⟧, leave ⟦E_A=0.70⟧ and ⟦E_V=0.65⟧, and set ⟦E_d⟧ to its maximum. How many stock-tank barrels does the flood produce?`,`STB`,L1N(0.25,0.15,0.7,0.65),0.01,
 `Read the produced oil in the lab readout, or compute oil in place first (it depends on the initial water saturation) and then multiply by the recovery efficiency.`,
 `Oil in place is ⟦7758\\times40\\times20\\times0.22\\times0.75/1.25=${f0(7758*40*20*0.22*0.75/1.25)}⟧ STB. ⟦E_{d,max}=0.80⟧, so ⟦E_R=0.80\\times0.70\\times0.65=0.364⟧ and the flood produces ${f0(L1N(0.25,0.15,0.7,0.65))} STB.`));
CK.m1q3=Q('m1',`A core flood in a rock sample reaches a displacement efficiency of 0.78. The field flood in the same rock recovers 0.30 of the oil in place. What is the most likely explanation?`,
 `Volumetric sweep is only about 0.4, so much of the reservoir was left uncontacted by water`,
 [[`The core result is invalid, because any field recovery below the core value means the core was contaminated`,`Core and field answer different questions. A lower field recovery is expected when sweep is incomplete.`],
  [`Residual oil is higher in the field than in the core and sweep plays no part in the difference`,`The recovery gap is far larger than rock variation alone explains. Sweep multiplies the displacement and is usually the larger loss.`],
  [`Displacement efficiency falls with scale, so a core flood overstates recovery by about half in every case`,`Displacement is a pore-scale property and does not shrink by a fixed fraction with size. Sweep does the shrinking.`]],1,
 `⟦E_R=E_dE_{vol}⟧, so ⟦E_{vol}=0.30/0.78≈${f2(0.30/0.78)}⟧.`);
CK.m1n3=NUM('m1',`A reservoir has ⟦S_{wi}=0.18⟧ and ⟦S_{or}=0.25⟧. What is the displacement efficiency of an ideal piston-like flood in perfectly swept rock?`,`fraction`,(1-0.25-0.18)/(1-0.18),0.01,
 `Movable oil is what lies between the two saturations, taken as a fraction of the oil that was there at the start.`,
 `⟦E_{d,max}=(1-0.25-0.18)/(1-0.18)=${f3((1-0.25-0.18)/(1-0.18))}⟧.`);
CK.m1s=MS('m1',`Which statements about recovery efficiency are correct?`,
 [[`Raising the viscosity of the injected water mainly improves sweep`,true,`Correct. A lower mobility ratio gives a more even front.`],
  [`Mixed-wet rocks often leave the lowest residual oil after long flooding`,true,`Correct. Wettability changes how oil is held and drained.`],
  [`Overall recovery is the product of the three efficiencies, not their sum`,true,`Correct. Each factor reduces what the next one acts on.`],
  [`A higher displacement efficiency guarantees a higher overall recovery`,false,`Poor sweep can still limit the result, since the factors multiply.`],
  [`Vertical sweep is controlled mainly by the well pattern in plan view`,false,`Vertical sweep depends on layering and gravity. The plan-view pattern sets areal sweep.`]],
 `The three efficiencies answer different questions: what the water does to oil it touches, and how much of the volume it touches.`);
/* ---------------- M2 ---------------- */
{const P=PRE('table'),a=fw(0.5,P),b=fw(0.5,{...P,alpha:20,qw:300,k:300}),H=PRE('heavy'),s50=(Q_=>{let s=P.Swi;for(const x of linspace(P.Swi,1-P.Sor,2000))if(fw(x,{...P,muo:20})>=0.5){s=x;break}return s})();
CK.m2q1=Q('m2',`At a given saturation, the oil viscosity rises from 2 cp to 50 cp while the relative permeabilities and water viscosity stay the same. How does the water fractional flow change?`,
 `It rises, because the oil moves less easily and water carries a larger share`,
 [[`It falls, because a more viscous oil resists displacement and holds more of the flow`,`The oil is harder to move, so it carries less of the total flow, which raises the water share.`],
  [`It stays the same, because relative permeability alone decides who carries the flow`,`Mobility is relative permeability divided by viscosity, so viscosity enters the ratio.`],
  [`It becomes zero at every saturation, because a heavy oil blocks water completely`,`Water still flows wherever ⟦k_{rw}>0⟧. A viscous oil only shifts the curve toward higher ⟦f_w⟧.`]],3,
 `⟦f_w=1/(1+k_{ro}\\mu_w/(k_{rw}\\mu_o))⟧ rises with ⟦\\mu_o⟧.`);
CK.m2n1=NUM('m2',`At some saturation ⟦k_{rw}=0.15⟧ and ⟦k_{ro}=0.40⟧ with ⟦\\mu_w=0.8⟧ cp and ⟦\\mu_o=3.2⟧ cp. What is the water fractional flow (horizontal, no capillary pressure)?`,`fraction`,1/(1+0.40*0.8/(0.15*3.2)),0.01,
 `Find each mobility (relative permeability divided by viscosity) and take water's share of the total.`,
 `⟦\\lambda_w=0.15/0.8=0.1875⟧, ⟦\\lambda_o=0.40/3.2=0.125⟧, ⟦f_w=0.1875/(0.1875+0.125)=${f3(1/(1+0.40*0.8/(0.15*3.2)))}⟧.`);
CK.m2q2=Q('m2',`In Lab 2 use the table-case preset and look at ⟦f_w⟧ at ⟦S_w=0.50⟧ (the midpoint of the movable range is 0.50). Now set the dip to +20° (displacement updip), the injection rate to 300 STB/D and the permeability to 300 md. What happens?`,
 `It falls from ${f3(a)} to ${f3(b)}, because gravity resists the upward movement of water`,
 [[`It rises from ${f3(a)} to about ${f3(Math.min(1,a+(a-b)))}, because water drains down faster along the dip`,`Updip displacement moves water against gravity, so the water share falls. Downdip would raise it.`],
  [`It stays at ${f3(a)}, because gravity only matters for gas and has no effect on a water flood`,`Water and oil differ in density, so gravity changes their shares in a dipping bed.`],
  [`It falls to zero, because a dip of 20° holds all of the water back behind the front`,`The reduction is moderate at these rates. Fractional flow does not reach zero here.`]],1,
 `The numerator ⟦1-0.001127\\,k\\,k_{ro}A(0.433\\Delta\\gamma)\\sin\\alpha/(\\mu_oq_t)⟧ becomes smaller than 1 for ⟦\\alpha>0⟧.`,1);
CK.m2n2=LAB(NUM('m2',`In Lab 2 use the table-case preset and raise the oil viscosity to 20 cp with no dip. At what water saturation does water carry half of the flow? (Read it from the lab, to two decimals.)`,`S_w`,s50,0.015,
 `Find where the curve crosses 0.5. A higher oil viscosity shifts the crossing to a lower saturation than for the 2 cp case.`,
 `At ⟦\\mu_o=20⟧ cp the curve crosses ⟦f_w=0.5⟧ at ⟦S_w≈${f2(s50)}⟧.`));
CK.m2q3=Q('m2',`Which change lowers the water fractional flow at a given saturation, and so tends to make the front more stable?`,
 `Raising the viscosity of the injected water, for example by adding a polymer`,
 [[`Raising the viscosity of the oil, for example by letting the reservoir cool`,`A more viscous oil makes water carry more of the flow, which is the unfavourable direction.`],
  [`Raising the water end-point relative permeability, for example by a wettability change`,`A higher ⟦k_{rw}⟧ makes the water more mobile, which raises ⟦f_w⟧.`],
  [`Raising the injection rate in a reservoir that dips downward from the injector`,`Rate reduces the gravity term. In a downdip flood this removes a destabilising effect rather than adding stability.`]],0,
 `Water share ⟦\\lambda_w/(\\lambda_w+\\lambda_o)⟧ falls when ⟦\\mu_w⟧ rises.`);
CK.m2n3=NUM('m2',`At some saturation ⟦k_{rw}=0.30⟧, ⟦\\mu_w=1.2⟧ cp, ⟦k_{ro}=0.10⟧ and ⟦\\mu_o=4.8⟧ cp. What is the mobility ratio ⟦M=\\lambda_w/\\lambda_o⟧?`,`dimensionless`,(0.30/1.2)/(0.10/4.8),0.01,
 `Water mobility divided by oil mobility, each as relative permeability over viscosity.`,
 `⟦\\lambda_w=0.25⟧ and ⟦\\lambda_o=0.020833⟧, so ⟦M=${f1((0.30/1.2)/(0.10/4.8))}⟧.`);
CK.m2s=MS('m2',`Which statements about fractional flow are correct?`,
 [[`At connate water saturation, the water fractional flow is zero`,true,`Correct. Water is immobile there.`],
  [`Capillary pressure gradients smooth saturation changes and matter most at low rates`,true,`Correct. Their effect fades when viscous forces dominate.`],
  [`Downdip displacement can cause water to underrun the oil`,true,`Correct. Water is denser and can slump under the oil.`],
  [`The fractional flow depends on the pore volume of the bed`,false,`It depends on mobilities and forces, not on the size of the bed.`],
  [`Fractional flow is the same thing as water cut at surface conditions`,false,`Fractional flow is a ratio of reservoir volumes. Water cut uses surface volumes, which differ by the volume factors.`]],
 `Fractional flow depends on mobility, driving forces and saturation, and it is a reservoir-volume ratio.`);}
/* ---------------- M3 ---------------- */
{const H=welge(PRE('heavy')),T=welge(TC),A=welge(PRE('appx'));
CK.m3q1=Q('m3',`Why does injected water move as a sharp front in a rock with an S-shaped fractional flow curve?`,
 `Higher saturations move faster, so they catch up with lower ones and pile into a front`,
 [[`The injected water is denser than oil, so it drops to the bottom of the bed first`,`Gravity is not needed. A front forms in a horizontal bed with a curved flux function.`],
  [`Capillary pressure pulls the water forward uniformly, so every saturation arrives together`,`Capillary pressure smooths saturation jumps. The shock comes from the shape of the flux curve.`],
  [`Viscosity differences vanish at the front, so the displacement becomes piston-like by itself`,`Viscosity is still contrasting at the front. The front sharpens because characteristics converge.`]],3,
 `The speed of a saturation is ⟦\\mathrm df_w/\\mathrm dS_w⟧. On the rising part of the curve this speed increases with saturation, so high saturations overtake low ones.`);
CK.m3n1=NUM('m3',`A tangent drawn from ⟦(S_{wi},f_w)=(0.25,0)⟧ touches the fractional flow curve at ⟦S_w^*=0.55⟧ where ⟦f_w^*=0.78⟧. What is the slope of the tangent line (the dimensionless front speed)?`,`dimensionless`,0.78/0.30,0.01,
 `The slope is the rise over the run between the two points.`,
 `⟦(0.78-0)/(0.55-0.25)=${f2(0.78/0.30)}⟧.`);
CK.m3q2=Q('m3',`In Lab 3 select the “Viscous oil (50 cp)” preset. Compared with the table case (tangent point ${f3(T.Sf)}), where is the tangent point and what does it mean for the front?`,
 `It moves down to about ${f3(H.Sf)}, so the front is sharper and carries less water behind it`,
 [[`It moves up to about ${f3(Math.min(0.78,T.Sf+0.1))}, so the front carries more water and breakthrough is later`,`A more viscous oil raises ⟦f_w⟧ at low saturation. The tangent touches earlier, at a lower saturation.`],
  [`It stays at ${f3(T.Sf)}, because only the relative permeability curves set the tangent point`,`The fractional flow curve contains viscosity through ⟦k_{ro}\\mu_w/(k_{rw}\\mu_o)⟧, so the tangent point moves.`],
  [`It disappears, so a very viscous oil gives no front at all and a piston-like flood`,`A viscous oil makes the S shape more pronounced. The front stays and gets sharper.`]],2,
 `A lower shock saturation means less water behind the front, so ⟦t_{D,bt}=1/m⟧ falls from ${f3(T.tDbt)} to ${f3(H.tDbt)} pore volumes.`,1);
CK.m3n2=LAB(NUM('m3',`In Lab 3 select the “End points 0.4 and 0.9” preset. What is the shock saturation ⟦S_w^*⟧?`,`S_w`,A.Sf,0.01,
 `Read the tangent point from the readout. It lies above the table-case value because the water end point is lower.`,
 `The tangent from ⟦(0.20,0)⟧ touches the curve at ⟦S_w^*=${f3(A.Sf)}⟧ with ⟦f_w^*=${f3(A.fwf)}⟧ and slope ${f3(A.m)}.`));
CK.m3q3=Q('m3',`In the Welge construction, which two points define the tangent line?`,
 `The initial point ⟦(S_{wi},f_w(S_{wi}))⟧ and the point where the line just touches the curve`,
 [[`The origin ⟦(0,0)⟧ and the point where the curve reaches ⟦f_w=1⟧ at the end of the movable range`,`The line starts at the initial saturation, not at the origin, and it touches the curve instead of ending at its top.`],
  [`The two points on the curve where ⟦f_w=0.5⟧ and ⟦f_w=1⟧, joined by a straight chord`,`Those are points of the curve itself. The tangent line starts at the initial state.`],
  [`The inflection point of the curve and the end point ⟦1-S_{or}⟧ of the movable range`,`The inflection point has the largest slope but is not the shock. The chord from the start decides the shock.`]],0,
 `The line from ⟦(S_{wi},f_w(S_{wi}))⟧ has the largest slope where it touches the curve. That slope is the shock speed.`);
CK.m3n3=NUM('m3',`The Welge tangent has slope 2.5. How many pore volumes of water must be injected before the front reaches the producer?`,`pore volumes`,1/2.5,0.01,
 `Breakthrough occurs when the front position reaches 1. The front moves at the tangent slope.`,
 `⟦t_{D,bt}=1/m=1/2.5=0.40⟧ pore volumes.`);
CK.m3s=MS('m3',`Which statements about the Welge tangent are correct?`,
 [[`The tangent point is the saturation just behind the front`,true,`Correct. Saturations behind the front lie between the tangent point and ⟦1-S_{or}⟧.`],
  [`The slope of the tangent equals the front speed in dimensionless units`,true,`Correct. The speed of the shock is the chord slope.`],
  [`With a favourable mobility ratio and straight-line relative permeabilities there may be no sharp front`,true,`Correct. The curve has no S shape, so the tangent falls at the start.`],
  [`The tangent is drawn from the origin of the plot`,false,`It starts at the initial saturation on the curve, which is not the origin unless ⟦S_{wi}=0⟧.`],
  [`The front speed depends on the length of the bed`,false,`In dimensionless variables it depends only on the shape of the fractional flow curve.`]],
 `The construction needs only the fractional flow curve and the starting saturation.`);}
/* ---------------- M4 ---------------- */
{const P=TC,w=welge(P),V=wfVol(P),fc=floodCurve(P),pr1=profile(P,1.0),fw1=fw(pr1.Sout,P),np1=npdAt(P,1.0,fc);
CK.m4q1=Q('m4',`A producer has been making only oil. The water front arrives. What does the water cut at the producer do at that moment?`,
 `It jumps from zero to the fractional flow at the shock saturation and then keeps rising`,
 [[`It rises smoothly from zero, because the front is gradually spread out by the time it arrives`,`In the Buckley–Leverett picture the front is a discontinuity, so the cut jumps.`],
  [`It jumps straight to 100%, because the arriving water displaces all the oil at once`,`Behind the front the bed still holds mobile oil, so the cut jumps to ⟦f_w(S_w^*)⟧, not to 1.`],
  [`It stays near zero until the injected water reaches a total of one pore volume`,`Breakthrough comes after ⟦1/m⟧ pore volumes, which is less than one for an S-shaped curve with a sharp front.`]],0,
 `At breakthrough ⟦f_{w,bt}=f_w(S_w^*)⟧, ${pc0(w.fwf)} in the table case.`);
CK.m4n1=NUM('m4',`A one-dimensional bed has pore volume ⟦V_p=500{,}000⟧ RB, ⟦S_{wi}=0.25⟧, ⟦B_o=1.20⟧, and the average water saturation at breakthrough is ⟦\\bar S_{w,bt}=0.70⟧. How many stock-tank barrels of oil have been produced at breakthrough?`,`STB`,(0.70-0.25)*500000/1.2,0.01,
 `Oil produced in pore volumes is the rise of the average saturation. Convert to barrels with the pore volume, then to stock tank with the volume factor.`,
 `⟦N_p=(0.70-0.25)\\times500{,}000/1.20=${f0((0.70-0.25)*500000/1.2)}⟧ STB.`);
CK.m4q2=Q('m4',`In Lab 4 (table case) inject 1.00 pore volume. What is the water cut at the producer?`,
 `About ${f0(100*fw1)}%, because the producer saturation is well above the front value`,
 [[`About ${f0(100*w.fwf)}%, the value at the moment of breakthrough, because the cut stays there afterwards`,`The cut rises after breakthrough as the producer saturation climbs toward ⟦1-S_{or}⟧.`],
  [`100%, because the bed holds no mobile oil left after one full pore volume injected`,`The producer is at ${pc1(fw1)}. Oil is still produced, at a falling rate.`],
  [`About ${f0(100*0.45)}%, because only half of the pore volume has been swept by then`,`Pore volumes injected and water cut are different things. The cut depends on ⟦f_w⟧ at the producer saturation.`]],3,
 `At ⟦t_D=1⟧ the producer saturation satisfies ⟦f_w'(S_{w2})=1⟧, giving ⟦S_{w2}=${f3(pr1.Sout)}⟧ and ⟦f_w=${f3(fw1)}⟧.`,1);
CK.m4n2=LAB(NUM('m4',`In Lab 4 (table case) inject 1.00 pore volume. How many stock-tank barrels of oil have been produced?`,`STB`,np1*V.PV/P.Bo,0.02,
 `Read the oil produced from the lab readout after setting the slider to 1.00.`,
 `After 1.00 pore volume the average saturation is ${f3(P.Swi+np1)}, so ⟦N_p=${f3(np1)}\\times${f0(V.PV)}/1.25=${f0(np1*V.PV/P.Bo)}⟧ STB.`));
CK.m4q3=Q('m4',`Why does oil recovery keep rising after breakthrough even though the producer is making water?`,
 `Average saturation keeps rising as water displaces oil left behind the front`,
 [[`The producing wells make water only from an aquifer, so the flood is not affected`,`The water is the injected water arriving through the bed, and it is a result of the flood.`],
  [`The relative permeability to oil increases with time as the water cut grows`,`Oil relative permeability falls as water saturation rises. Recovery rises because more oil is swept out.`],
  [`The injection rate is increased automatically once the water front arrives`,`Rate is an operating choice and is held constant in this model. The recovery gain comes from the saturation change.`]],1,
 `⟦N_{pD}=\\bar S_w-S_{wi}⟧, and ⟦\\bar S_w⟧ increases as the producer saturation increases.`);
CK.m4n3=NUM('m4',`After breakthrough the producer saturation is ⟦S_{w2}=0.65⟧ with ⟦f_w=0.9126⟧ and ⟦f_w'=1.0633⟧. What is the average water saturation in the bed?`,`S_w`,0.65+(1-0.9126)/1.0633,0.01,
 `Use the Welge integral result: the producer saturation plus the remaining oil fraction divided by the slope.`,
 `⟦\\bar S_w=0.65+(1-0.9126)/1.0633=${f3(0.65+(1-0.9126)/1.0633)}⟧.`);
CK.m4s=MS('m4',`Which statements about production before and after breakthrough are correct?`,
 [[`Before breakthrough, oil produced equals water injected in reservoir volumes`,true,`Correct. The front displaces oil one for one.`],
  [`The breakthrough time in days equals the pore volumes at breakthrough times pore volume divided by the reservoir injection rate`,true,`Correct. ⟦t=t_{D,bt}V_p/(i_wB_w)⟧.`],
  [`Water cut at the producer rises after breakthrough as the producer saturation increases`,true,`Correct. The cut follows ⟦f_w(S_{w2})⟧.`],
  [`The average saturation behind the front equals the shock saturation`,false,`The average includes the spread behind the front and is larger than ⟦S_w^*⟧.`],
  [`A one-dimensional result applies directly to an entire pattern`,false,`Pattern geometry and layers change breakthrough time. The 1-D curve gives displacement behaviour.`]],
 `Breakthrough marks the change from piston-like oil production to a rising water cut.`);}
