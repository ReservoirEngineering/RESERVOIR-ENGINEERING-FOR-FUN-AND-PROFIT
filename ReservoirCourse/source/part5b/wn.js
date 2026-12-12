/* ---------- what to notice, calculation notes and key points (numbers computed from the engine when each lab opens) ---------- */
const WN={
 get lab1(){const e=(a,b,c,d,s)=>{const ed=(1-c-a)/(1-a);return ed*s*d};return{notice:[
  `At the defaults the displacement efficiency reached is 0.60, the sweeps are 0.70 and 0.65, and the recovery efficiency is ${f3(0.6*0.7*0.65)}. Of every 100 barrels in place, about ${f0(100*0.6*0.7*0.65)} are produced.`,
  `Raise the displacement efficiency to its ceiling of ${f2((1-0.2-0.2)/(1-0.2))}. Recovery rises to ${f3(0.75*0.7*0.65)}, still well short of 0.75, because the sweeps keep multiplying it.`,
  `Now raise the areal sweep to 1.00 and compare the gain with the same-sized gain in displacement. Each factor has the same leverage on the product.`],
  eq:`E<sub>R</sub> = E<sub>d</sub> E<sub>A</sub> E<sub>V</sub>;  E<sub>d,max</sub> = (1 − S<sub>or</sub> − S<sub>wi</sub>)/(1 − S<sub>wi</sub>);  N = 7758 A h φ (1 − S<sub>wi</sub>)/B<sub>o</sub>.`}},
 get lab2(){const P=WF0,a=fw(0.5,P),b=fw(0.5,{...P,alpha:20,qw:300,k:300}),c=fw(0.5,{...P,muo:20});return{notice:[
  `At the table case, water carries ${pc0(a)} of the flow at ⟦S_w=0.50⟧. The curve starts at zero at ⟦S_{wi}⟧ and reaches 1 at ⟦1-S_{or}⟧.`,
  `Raise the oil viscosity to 20 cp. Water carries ${pc0(c)} at the same saturation, and the curve bends upward earlier and more sharply.`,
  `Set the dip to +20° (updip displacement), the rate to 300 STB/D and k to 300 md. Water now carries ${pc0(b)} at ⟦S_w=0.50⟧ because gravity pulls the heavy water back down the bed.`],
  eq:`f<sub>w</sub> = [1 − 0.001127 k k<sub>ro</sub> A Δγ sinα /(μ<sub>o</sub> q<sub>t</sub>)] / [1 + (k<sub>ro</sub> μ<sub>w</sub>)/(k<sub>rw</sub> μ<sub>o</sub>)];  M = (k<sub>rw</sub>/μ<sub>w</sub>)/(k<sub>ro</sub>/μ<sub>o</sub>).`}},
 get lab3(){const w=welge(WF0),h2=welge(PRE('heavy')),n=welge(PRE('noshock'));return{notice:[
  `At the table case the tangent touches the curve at ⟦S_w^*=${f3(w.Sf)}⟧, ⟦f_w^*=${f3(w.fwf)}⟧. The slope is ${f3(w.m)}, so breakthrough comes after ${f3(w.tDbt)} pore volumes.`,
  `Choose the viscous-oil preset. The tangent point drops to ${f3(h2.Sf)} and breakthrough comes after ${f3(h2.tDbt)} pore volumes.`,
  `Choose the no-shock preset. The curve has no S shape, the tangent touches at the start, and the lab shows ${n.shock?'a front':'no sharp front'}.`],
  eq:`m = [f<sub>w</sub>(S<sub>w</sub><sup>*</sup>) − f<sub>w</sub>(S<sub>wi</sub>)]/(S<sub>w</sub><sup>*</sup> − S<sub>wi</sub>) = f<sub>w</sub>′(S<sub>w</sub><sup>*</sup>);  t<sub>D,bt</sub> = 1/m;  S̄<sub>w,bt</sub> = S<sub>wi</sub> + 1/m.`}},
 get lab4(){const P=WF0,w=welge(P),V=wfVol(P);return{notice:[
  `Before breakthrough the oil produced equals the water injected. At ${f3(w.tDbt)} pore volumes (${f0(w.tDbt*V.PV/V.qin)} days) the front reaches the producer.`,
  `Move the slider past breakthrough. The water cut jumps to ${pc0(w.fwf)} at once and then climbs. On the rate plot the oil rate drops from ${f0(V.qin/P.Bo)} STB/D to ${f0((1-w.fwf)*V.qin/P.Bo)} STB/D at that moment, then declines while the water rate rises toward the injection rate.`,
  `At 1.00 pore volume injected the producer saturation has risen to ${f3(profile(P,1).Sout)} and the water cut is ${pc0(fw(profile(P,1).Sout,P))}.`],
  eq:`t<sub>D</sub> = W<sub>i</sub>/V<sub>p</sub>;  after breakthrough S̄<sub>w</sub> = S<sub>w2</sub> + (1 − f<sub>w2</sub>)/f<sub>w</sub>′(S<sub>w2</sub>);  t<sub>D</sub> = 1/f<sub>w</sub>′(S<sub>w2</sub>);  N<sub>pD</sub> = S̄<sub>w</sub> − S<sub>wi</sub>.`}}
};
const MODSUM={
 m1:[`Overall recovery is the product of displacement, areal sweep and vertical sweep.`,`Displacement efficiency is a pore-scale quantity. Its ceiling is (1 − S<sub>or</sub> − S<sub>wi</sub>)/(1 − S<sub>wi</sub>).`,`Each method of improving recovery acts mainly on one of the three factors.`],
 m2:[`Fractional flow is the share of the flow carried by water at one saturation, set by mobilities, gravity and capillary pressure.`,`Higher oil viscosity or a higher water end point raises f<sub>w</sub>. A more viscous water lowers it.`,`Displacing updip lowers f<sub>w</sub> and helps. Downdip does the opposite.`],
 m3:[`Saturations on the steep part of the f<sub>w</sub> curve move fastest, so they pile into a shock front.`,`The Welge tangent from the initial point gives the shock saturation and the front speed.`,`The slope of the tangent is the reciprocal of the pore volumes injected at breakthrough.`],
 m4:[`Before breakthrough the producer makes only oil. At breakthrough the water cut jumps to f<sub>w</sub>(S<sub>w</sub>*).`,`After breakthrough the producer saturation rises, and the Welge integral gives the average saturation.`,`Oil recovery in pore volumes is the rise of the average water saturation above S<sub>wi</sub>.`]
};
