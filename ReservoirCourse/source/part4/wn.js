/* ---------- what to notice, calculation notes and key points (numbers computed from the engine when each lab opens) ---------- */
const WN={
 get lab1(){const a=rI(50,10),b=rI(200,10);return{notice:[
  `At the defaults (k = 50 md, t = 10 hr) the radius of investigation is ${f0(a)} ft. The pressure drop is ${f1(dpL1(50,10,0.3))} psi at the well wall and ${f1(dpL1(50,10,100))} psi at 100 ft.`,
  `Raise the permeability to 200 md. The radius becomes ${f0(b)} ft, twice as far, because distance grows with the square root of permeability.`,
  `Raise the compressibility or the viscosity and the disturbance travels a shorter distance in the same time, because more fluid must expand or move for each psi.`],
  eq:`r<sub>inv</sub> = √[ k t / (948 φ μ c<sub>t</sub>) ];  η = 0.0002637 k / (φ μ c<sub>t</sub>);  Δp = 141.2 q B μ / (k h) · p<sub>D</sub>(t<sub>D</sub>, r<sub>D</sub>).`}},
 get lab2(){const m=KF.m(RT.q,RT.B,RT.mu,74,RT.h),c=Math.log10(74/(RT.phi*RT.mu*RT.ct*RT.rw**2))-3.2275+0.8686*2.4;return{notice:[
  `At the defaults the straight-line slope is ${f1(m)} psi per cycle and the line gives ${f1(m*c)} psi at 1 hr. The exact curve and the log form agree after t<sub>D</sub> = 100 at the well.`,
  `Set r<sub>D</sub> to 10. The log form now needs t<sub>D</sub> near 25 r<sub>D</sub>² = 2,500 before it matches.`,
  `Raise the skin by 5. Every point on the right-hand plot moves up by ${f1(0.8686*m*5)} psi, and the slope does not change.`],
  eq:`p<sub>D</sub> = ½ [ ln(t<sub>D</sub>/r<sub>D</sub>²) + 0.80907 ];  Δp = m [ log t + log(k/φμc<sub>t</sub>r<sub>w</sub>²) − 3.2275 + 0.8686 S ].`}},
 get lab3(){const g=fitWin(10,100),e=fitWin(0.01,0.5),l=fitWin(250,500);return{notice:[
  `The good window (10 to 100 hr) gives k = ${f1(g.k)} md and S = ${f2(g.S)}.`,
  `The too-early window gives k = ${f1(e.k)} md, because storage steepens the first points.`,
  `The too-late window gives k = ${f1(l.k)} md. The lower plot shows the local slope rising after about 200 hr, which is the boundary.`],
  eq:`m = 162.6 q B μ / (k h);  S = 1.151 [ Δp<sub>1hr</sub>/m − log(k/φμc<sub>t</sub>r<sub>w</sub>²) + 3.2275 ].`}},
 get lab4(){const pl=70.6*RT.q*RT.B*RT.mu/(74*RT.h);return{notice:[
  `At the defaults the derivative plateau is ${f1(pl)} psi and the unit-slope line marks storage at early time.`,
  `Raise C tenfold. The end of storage moves about ten times later, and the plateau stays at the same level.`,
  `Raise the skin from 2 to 8. The hump in the derivative grows and the end of storage moves later.`],
  eq:`Δp = q B t / (24 C);  C<sub>D</sub> = 0.8936 C / (φ c<sub>t</sub> h r<sub>w</sub>²);  t<sub>D</sub>/C<sub>D</sub> ≈ 60 + 3.5 S.`}},
 get lab5(){return{notice:[
  `Press "Snap to the best match". The data lie on the curve C<sub>D</sub>e<sup>2S</sup> = 170 and the lab prints k, C<sub>D</sub> and S.`,
  `Move the pressure shift alone. The data slide up and down, and k changes in proportion.`,
  `Change the curve number without moving the data. The hump of the derivative no longer fits, which shows why both curves are matched.`],
  eq:`k = 141.2 q B μ (p<sub>D</sub>/Δp) / h;  C<sub>D</sub> = 0.0002637 k / [φ μ c<sub>t</sub> r<sub>w</sub>² (t<sub>D</sub>/C<sub>D</sub>)/t];  S = ½ ln(C<sub>D</sub>e<sup>2S</sup> / C<sub>D</sub>).`}},
 get lab6(){const t=TP1.t.slice(1),dp=TP1.p.slice(1).map(p=>4500-p),d=bourdet(t,dp,0.1);let b=0;for(let i=0;i<t.length-1;i++)if(Math.abs(t[i]-10)<Math.abs(t[b]-10))b=i;return{notice:[
  `With no noise the derivative at 10 hr is ${f1(d[b])} psi, and it changes very little between L = 0.05 and L = 0.3.`,
  `Add 0.3 psi of noise with L = 0.05. The derivative scatters badly while the pressure curve still looks clean.`,
  `Raise L to 0.2 to 0.3. The scatter falls, and a very wide window rounds off features.`],
  eq:`Δp′ = dΔp / d ln t, from the weighted slopes on the left and right points at least L apart in ln t.`}},
 get lab7(){const re=1275,PV=Math.PI*re*re*RT.h*RT.phi/5.615;return{notice:[
  `At the defaults the closed circle (${f0(re)} ft, ${f1(Math.PI*re*re/43560)} acres) follows the late data and holds ${f2(PV/1e6)} MMbbl of pore volume.`,
  `Choose "None (infinite)". The late pressure stays above the data, because no boundary pulls it down.`,
  `Choose the constant-pressure circle. The model's derivative falls instead of rising, and the late pressure flattens.`],
  eq:`dp/dt = −0.04167 q B / (c<sub>t</sub> V<sub>p</sub>);  V<sub>p</sub> = π r<sub>e</sub>² h φ / 5.615.`}},
 get lab8(){const tf=948*RT.phi*RT.mu*RT.ct*(1000)**2/74;return{notice:[
  `With three rates and no fault, the pressure at 300 hr is ${f1(spP(300,0))} psia.`,
  `Put a fault at 500 ft. The effect appears near ${f0(tf)} hr and the pressure at 300 hr falls to ${f1(spP(300,500))} psia.`,
  `Choose "Rate, then shut in". The model adds an injection of equal rate at the shut-in time and the pressure rises.`],
  eq:`p<sub>wf</sub>(t) = p<sub>i</sub> − (141.2 B μ / k h) Σ Δq<sub>j</sub> [ p<sub>D</sub>(t − t<sub>j</sub>) + S ];  image at 2L.`}},
 get lab9(){const r=buRadial(),g=buFit(+r.t1.toPrecision(3),+r.t2.toPrecision(3)),w=buFit(5,100),e=buFit(0.01,0.3);return{notice:[
  `Press "Snap to radial flow". The green band sits on the flat part of the dashed derivative, about ${f1(r.level)} psi. In dimensionless form that level is 0.5. The Horner slope is ${f1(g.m)} psi/cycle, which is 2.303 times it, and k = ${f1(g.k)} md with S = ${f2(g.S)}.`,
  `Press "Storage part". The line through those points has no meaning: it gives k = ${f1(e.k)} md. Then press "Includes the late bend": the slope falls to ${f1(w.m)} psi/cycle and k rises to ${f1(w.k)} md.`,
  `The two derivatives agree at small Δt and part company later. The one on equivalent time stays flat longer, and it is the one whose level equals the Horner slope divided by 2.303.`],
  eq:`Horner line: p<sub>ws</sub> = p* − m log[(t<sub>p</sub> + Δt)/Δt]; radial-flow level of Δp′ on equivalent time = m/2.303 = 70.6 q B μ / (k h).`}},
 get lab10(){const tI=2*FZ.phi*FZ.mu*FZ.ct*250*250/(0.0002637*0.5);return{notice:[
  `At the defaults F<sub>CD</sub> = ${f1(200/(0.5*250))} and the geometrical skin is ${f2(-Math.log(250/(2.015*FZ.rw)))}. Radial flow starts after about ${fmtDur(tI)}.`,
  `Lower k<sub>f</sub>w<sub>f</sub> to 20. F<sub>CD</sub> falls to ${f2(20/(0.5*250))} and the bilinear line (¼ slope) shifts. The two model curves stay put, because they assume the fracture does not limit the flow. A well with F<sub>CD</sub> below about 1 would follow the bilinear line early.`,
  `Double x<sub>f</sub> to 500 ft. Radial flow starts four times later and the skin becomes more negative.`],
  eq:`S<sub>G</sub> = −ln[x<sub>f</sub>/(2.015 r<sub>w</sub>)];  F<sub>CD</sub> = k<sub>f</sub>w<sub>f</sub>/(k x<sub>f</sub>);  linear flow Δp = 4.06 q B/(h x<sub>f</sub>) √(μΔt/(kφc<sub>t</sub>)).`}},
 get lab11(){const mn=(w,l)=>{let m=9;for(const t of lgs(1,1e9,90))m=Math.min(m,dpdWell(t,{omega:w,lam:Math.pow(10,l)}));return m};return{notice:[
  `At ω = 0.05 and λ = 10⁻⁶ the derivative dips to ${f2(mn(0.05,-6))} between two plateaus at 0.5.`,
  `Lower ω to 0.005. The dip falls to ${f2(mn(0.005,-6))} and the two semilog lines move farther apart.`,
  `Raise λ. The dip moves to earlier time and its depth stays the same.`],
  eq:`Δp<sub>D</sub> between lines = ½ ln(1/ω);  minimum near t<sub>D</sub> ≈ (ω/λ) ln(1/ω).`}},
 get lab12(){const e=(pr,w)=>{const pb=(pr+w)/2,mz=muOf(pb)*zOf(pb),ex=mOfP(pr)-mOfP(w);return[((pr*pr-w*w)/mz/ex-1)*100,(2*pr*(pr-w)/(muOf(pr)*zOf(pr))/ex-1)*100]};const a=e(2400,800),b=e(1200,400);return{notice:[
  `At 2,400 psia and a drawdown to 800 psia the p² form is off by ${f1(a[0])}% and the pressure form by ${f1(a[1])}%.`,
  `Lower the reservoir pressure to 1,200 psia. For a drawdown to 400 psia the p² form is off by ${f1(b[0])}% and the pressure form by ${f1(b[1])}%.`,
  `The curve of μz against pressure has a minimum, so neither simple form holds across the whole range.`],
  eq:`m(p) = ∫ 2p′ / (μ z) dp′;  p² form: Δm ≈ (p<sub>r</sub>² − p<sub>wf</sub>²) / (μ z)<sub>avg</sub>.`}},
 get lab13(){const J=900/700,a=iprRate(3500,2500,J,1500),l=J*(3500-1500);return{notice:[
  `At the defaults the PI is ${f2(J)} and the rate at 1,500 psia is ${f0(a)} STB/D, against ${f0(l)} STB/D for a straight line.`,
  `Raise the bubble point to 3,500 psia. The whole curve bends, because gas is present at every pressure below p<sub>r</sub>.`,
  `Choose "Darcy equation" and add skin. The PI falls and the curve rotates toward the pressure axis.`],
  eq:`PI = q/(p̄ − p<sub>wf</sub>);  q = q<sub>b</sub> + (PI p<sub>b</sub>/1.8)[1 − 0.2 p<sub>wf</sub>/p<sub>b</sub> − 0.8 (p<sub>wf</sub>/p<sub>b</sub>)²].`}},
 get lab14(){const G=GDATA.carmen,R=cnFit(G.q,G.pw.map(p=>G.pr**2-p*p)),aof=R.C*Math.pow(G.pr**2-14.7**2,R.n);return{notice:[
  `Carmen 11-1 gives n = ${R.n.toFixed(3)}, C = ${R.C.toFixed(4)}, and an absolute open flow of ${f0(aof)} Mscf/D.`,
  `Choose first and last point for the fit. The values change very little because the four points lie on a straight line.`,
  `Choose the isochronal test. The extended-flow point lies above the short-period line and the stabilised deliverability is lower.`],
  eq:`q = C (p̄² − p<sub>wf</sub>²)<sup>n</sup>;  p̄² − p<sub>wf</sub>² = A q + B q²;  AOF at p<sub>wf</sub> = 14.7 psia.`}},
 get lab15(){const PV=Math.PI*(1e6-0.09)*40*0.18/5.615,N=PV*1.2e-5*1500/1.25;return{notice:[
  `At the defaults the well can give ${f0(N)} STB over the drawdown of 1,500 psi, and the curve ends on the e<sup>−t<sub>Dd</sub></sup> shape.`,
  `Double r<sub>e</sub> to 2,000 ft. The producible oil becomes four times larger and the decline slows.`,
  `Raise k. The curve in days moves left, which is faster depletion, and the producible oil does not change.`],
  eq:`N = c<sub>t</sub> V<sub>p</sub> Δp / B;  q<sub>D</sub> = 141.2 q μ B / [k h (p<sub>i</sub> − p<sub>wf</sub>)];  t<sub>Dd</sub> = t<sub>D</sub> / {½ [(r<sub>e</sub>/r<sub>w</sub>)² − 1][ln(r<sub>e</sub>/r<sub>w</sub>) − ½]}.`}}
};
const MODSUM={
 m1:[`The pressure change spreads outward as a diffusion. The radius of investigation is √[kt/(948φμc<sub>t</sub>)].`,`Higher permeability widens the region reached; higher viscosity or compressibility narrows it.`,`Until a boundary is felt, the reservoir looks infinite and the well pressure keeps falling.`],
 m2:[`The line-source solution describes pressure at any distance for an infinite reservoir.`,`After t<sub>D</sub> = 100 at the well the solution is a straight line in log time.`,`Skin adds a constant pressure drop and leaves the slope alone.`],
 m3:[`The slope gives permeability, and the height of the line at 1 hr gives skin.`,`The window must follow storage and precede any boundary.`,`The derivative shows where the line holds.`],
 m4:[`Storage makes the first points follow a unit slope, Δp = qBt/(24C).`,`The end of storage scales with C and grows with positive skin.`,`The derivative plateau does not depend on C or on skin.`],
 m5:[`The Bourdet derivative turns each flow regime into a visible shape.`,`Type-curve matching gives k from the pressure shift, C from the time shift, and S from the curve.`,`Noise grows in the derivative, so a smoothing window is needed.`],
 m6:[`A closed boundary makes the derivative rise; a constant-pressure boundary makes it fall.`,`In pseudosteady state pressure falls linearly in time, and the slope gives pore volume.`,`A test must run long enough to see the boundary before an area can be claimed.`],
 m7:[`Superposition builds any rate history from single-rate responses.`,`A sealing fault is an image well at twice the distance and doubles the slope.`,`It relies on linear equations.`],
 m8:[`Buildup is superposition of the production and an equal injection.`,`Radial flow is the flat part of the derivative. Only those points belong in the Horner line, whose slope equals 2.303 times the derivative level.`,`The slope gives k, the pressure at 1 hr on the line gives S, and the intercept gives p*.`],
 m9:[`A fracture gives a ½ slope (linear) and sometimes a ¼ slope (bilinear) on the derivative.`,`Its geometrical skin is −ln[x<sub>f</sub>/(2.015 r<sub>w</sub>)] for infinite conductivity.`,`Spherical flow gives a −½ slope for limited entry; horizontal wells show several regimes in turn.`],
 m10:[`Dual porosity makes a dip in the derivative whose depth is set by ω and timing by λ.`,`Gas viscosity and z vary with pressure, so the diffusion equation needs pseudopressure.`,`The p² form works at moderate pressure and the pressure form at high pressure.`],
 m11:[`Oil IPR is linear above the bubble point and follows Vogel below it.`,`Gas deliverability follows q = C(p̄² − p<sub>wf</sub>²)<sup>n</sup>, with AOF at atmospheric pressure.`,`Short tests overstate deliverability; the isochronal test corrects it with an extended-flow point.`],
 m12:[`A constant-pressure well declines exponentially once the boundary is felt.`,`Producible oil is c<sub>t</sub>V<sub>p</sub>Δp/B, so it scales with the drainage area.`,`Rate-normalised pressure and material-balance time convert variable-rate data to a constant-rate response.`],
 rev:[`Match the model to the flow regimes in the derivative before reading numbers from it.`,`Each regime gives a different property: k, S, C, boundary, fracture or area.`,`Label synthetic data, and do not read a match to it as a fact about a reservoir.`]
};
