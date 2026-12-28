/* what to notice, calculation notes and key points: modules 5-8 */
(function(){const def=(k,g)=>Object.defineProperty(WN,k,{get:g,enumerable:true});
def('lab5',()=>({notice:[
 `At the defaults (⟦E_{A,bt}=0.60⟧, ratio 2) the sweep is ${f3(EAafter(0.6,2))}. Each doubling of the water injected adds ${f3(0.2749*Math.log(2))}.`,
 `Raise the ratio to 4 and then to 8. The gains stay the same size for each doubling, but each costs twice the water of the one before.`,
 `Raise ⟦E_{A,bt}⟧ to 0.80. The sweep reaches 1 sooner, at a ratio of ${f2(Math.exp(0.2/0.2749))}.`],
 eq:`E<sub>A</sub> ≈ E<sub>A,bt</sub> + 0.2749 ln(W<sub>i</sub>/W<sub>i,bt</sub>), capped at 1.`}));
def('lab5s',()=>({notice:[
 `At the book settings the first particle reaches the producer at about 181 days, but 30 of the 36 take until about 1,590 days. The long paths swing out toward the walls and the far corner.`,
 `Choose no walls. Breakthrough comes later, about 218 days, because the injected fluid can spread in every direction instead of being held in the quarter-plane next to the producer, and several particles never arrive.`,
 `Double the rate. Every time halves and every path stays the same: rate sets the clock, geometry sets the pattern.`],
 eq:`v = Σ ± q<sub>i</sub>·5.615/(2π h φ) · (r − r<sub>i</sub>)/|r − r<sub>i</sub>|², summed over the wells and their images (+ injector, − producer).`}));
def('lab6',()=>{const D=dpStats(PERMS);return{notice:[
 `The core data have a median of ${f2(D.k50)} md and a 84.1 percentile of ${f2(D.k841)} md, so the Dykstra–Parsons coefficient is ${f3(D.V)}.`,
 `The points lie close to a straight line on this scale, which is why a log-normal description works. The line fitted to all points gives ${f3(D.Vfit)}.`,
 `Move the number of layers from 284 down to 2. The Lorenz curve flattens toward the diagonal and the coefficient falls from ${f2(lorenz(PERMS).L)} to ${f2(lorenz(dpLayers(PERMS,2)).L)}. Grouping thick layers hides contrast.`],
 eq:`V<sub>DP</sub> = (k<sub>50</sub> − k<sub>84.1</sub>)/k<sub>50</sub>;  L<sub>c</sub> = (A<sub>curve</sub> − ½)/½.`}});
def('lab7',()=>{const f=(V,M)=>stilesAt(stiles(layersFromV(V,10,10,0.2),M),5);return{notice:[
 `With ⟦V=0.50⟧, 10 layers and ⟦M=1⟧ the first layer breaks through at a WOR of ${f2(stiles(layersFromV(0.5,10,10,0.2),1)[0].wor)} and about ${pc0(f(0.5,1))} of the displaceable oil is out at WOR 5.`,
 `Raise ⟦V⟧ to 0.80. At WOR 5 only ${pc0(f(0.8,1))} is recovered, because a few layers carry most of the water.`,
 `Lower ⟦V⟧ toward 0.10. The curve steepens, because all layers break through at nearly the same time.`],
 eq:`WOR<sub>j</sub> = C<sub>j</sub>/(1 − C<sub>j</sub>) (times M for a first estimate);  R<sub>j</sub> = [Σ<sub>i≤j</sub> φ<sub>i</sub>h<sub>i</sub> + Σ<sub>i>j</sub> φ<sub>i</sub>h<sub>i</sub>k<sub>i</sub>/k<sub>j</sub>]/Σ φ<sub>i</sub>h<sub>i</sub>.`}});
def('lab8',()=>({notice:[
 `At the defaults the injectivity index is ${f2(IIradial(100,20,0.5,1.02,660,0.35,0))} BWPD/psi, and the well can take ${f0(IIradial(100,20,0.5,1.02,660,0.35,0)*1500)} BWPD before reaching the parting pressure.`,
 `Raise the skin to 10. The index drops to ${f2(IIradial(100,20,0.5,1.02,660,0.35,10))}, and the line on the left plot tilts upward.`,
 `Raise the initial gas saturation. The fill-up time grows in proportion to ⟦S_{gi}-S_{gf}⟧ and falls as the injection rate rises.`],
 eq:`i<sub>w</sub> = 0.00708 k h Δp /{μ<sub>w</sub> B<sub>w</sub> [ln(r<sub>e</sub>/r<sub>w</sub>) − 0.75 + S]};  W<sub>if</sub> = φ h A<sub>s</sub> (S<sub>gi</sub> − S<sub>gf</sub>)/(5.615 B<sub>w</sub>);  t<sub>f</sub> = W<sub>if</sub>/(365.25 i<sub>w</sub>).`}));
def('lab9',()=>({notice:[
 `At the defaults the capillary number is ${CaNum(1,1,30).toExponential(1)} and the residual oil saturation is ${f3(SorCa(CaNum(1,1,30),CAP.Sref,CAP.Smin,CAP.Cs,CAP.m))}.`,
 `Raise the aqueous viscosity to 20 cp. The mobility ratio falls below 1 and sweep improves, but the residual oil moves only a little (a viscosity change gives a factor of 20 in ⟦C_a⟧ at most).`,
 `Return the viscosity to 1 cp and lower the tension to 0.001 dyn/cm. The residual oil falls to ${f3(SorCa(CaNum(1,1,0.001),CAP.Sref,CAP.Smin,CAP.Cs,CAP.m))} and recovery at 1 pore volume rises.`],
 eq:`C<sub>a</sub> = 3.528×10⁻⁶ μ u/σ;  S<sub>or</sub> = S<sub>min</sub> + (S<sub>ref</sub> − S<sub>min</sub>)/[1 + (C<sub>a</sub>/C<sub>a</sub>*)<sup>m</sup>];  M = (k<sub>rw</sub>/μ<sub>w</sub>)/(k<sub>ro</sub>/μ<sub>o</sub>).`}));
Object.assign(MODSUM,{
 m5:[`Areal sweep at breakthrough falls as mobility ratio rises. Staggered drives sweep better than direct drives.`,`After breakthrough, E<sub>A</sub> grows with the logarithm of the water injected, so each extra increment costs more water.`,`Peripheral and line floods trade fewer injectors against sweep and flexibility.`],
 m6:[`V<sub>DP</sub> and the Lorenz coefficient measure permeability contrast. High values mean early breakthrough through a few layers.`,`Stiles gives WOR = C/(1 − C) and recovery at each layer breakthrough for M = 1.`,`Crossflow, gravity and mobility ratio change the result. Simulation tests them.`],
 m7:[`II = i<sub>w</sub>/Δp. The maximum rate is II times (p<sub>frac</sub> − p<sub>r</sub>).`,`Skin and bank mobility change injectivity with time.`,`Fill-up time is W<sub>if</sub>/(365.25 i<sub>w</sub>). Intervals that need too long are excluded from net pay.`],
 m8:[`Enhanced recovery acts on sweep (mobility ratio, gels, foams) or on displacement (capillary number, wettability).`,`C<sub>a</sub> must rise by orders of magnitude before residual oil falls, so tension reduction does the work.`,`Polymer lowers M and leaves S<sub>or</sub> nearly unchanged.`]});
})();
