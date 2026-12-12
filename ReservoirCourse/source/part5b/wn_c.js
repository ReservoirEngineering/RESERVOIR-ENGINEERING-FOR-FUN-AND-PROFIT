/* what to notice, calculation notes and key points: modules 9-12 */
(function(){const def=(k,g)=>Object.defineProperty(WN,k,{get:g,enumerable:true});
const pw=mu=>{const P={...WF0,muw:mu};return{w:welge(P),np:npdAt(P,1,floodCurve(P))/(1-P.Swi),M:Mend(P)}};
def('lab10',()=>({notice:[
 `At the defaults the polymer solution has ⟦\\mu_w=1⟧ cp, the same as water, so the two curves coincide. Raise it to 5 cp. The mobility ratio falls to ${f2(pw(5).M)}, the tangent point moves to ⟦S_w^*=${f3(pw(5).w.Sf)}⟧ and recovery at 1 pore volume rises to ${pc1(pw(5).np)}.`,
 `Past about 10 cp the gain is small: at 20 cp recovery at 1 pore volume is ${pc1(pw(20).np)}. The mobility ratio is already well below 1, and the residual oil has not changed.`,
 `Raise the inaccessible pore volume from 0.10 to 0.30. The retardation factor falls, and the polymer front arrives earlier on the right plot. In the isotherm plot, the dashed chord from the origin sets the front speed. The dotted tangent is flatter than the chord, and it governs the back edge of a slug.`],
 eq:`M = (k<sub>rw</sub>/μ<sub>w</sub>)/(k<sub>ro</sub>/μ<sub>o</sub>);  R = (1 − θ) + ρ<sub>b</sub>/(φ S<sub>w</sub>) · Γ(c)/c;  t<sub>D,c</sub> = S<sub>w</sub> R.`}));
def('lab11',()=>({notice:[
 `With 4 points on the rising line the two lines cross at ${f0(slimFit(4).mmp)} psia. The plateau is ${f3(slimFit(4).pl)}.`,
 `Move to 2 or 3 points on the rising line. The plateau is then fitted to points that still lie on the rising trend, the misfit grows, and the crossing pressure shifts.`,
 `The right plot shows the sum of squared errors for each choice. The smallest misfit is at 4 points. With 5 points the fit is nearly as good and the crossing is close to 3,000 psia, which shows how much the answer depends on one point.`],
 eq:`RF = a + b p (rising line, least squares);  RF<sub>pl</sub> = mean of the plateau points;  p<sub>MMP</sub> = (RF<sub>pl</sub> − a)/b.`}));
def('lab12',()=>({notice:[
 `At the defaults (2,000 cp at 100 °F, B = 5,500 °R) the viscosity at 400 °F is ${f1(andrade(400,100,2000,5500))} cp. That is a drop by a factor of ${f1(2000/andrade(400,100,2000,5500))}.`,
 `Raise the Andrade constant B. The curve steepens, so the same temperature rise gives a larger drop in viscosity.`,
 `Double the diffusivity. The conduction length after 1 year grows from ${f1(marx(0.8,365.25))} ft to ${f1(marx(1.6,365.25))} ft, a factor of ${f2(Math.sqrt(2))}, because it depends on the square root of ⟦\\alpha t⟧.`],
 eq:`μ(T) = μ<sub>ref</sub> exp[B(1/(T + 459.67) − 1/(T<sub>ref</sub> + 459.67))];  δ<sub>T</sub> = √(4 α t).`}));
def('lab13',()=>{const S={dr:4,cx:6,cb:15,pr:70,r:10,p:0.6},e=eorEMV(S,70);return{notice:[
 `At the defaults the cost per incremental barrel is ⟦${f2(6/0.8+15)}⟧ dollars. The success case has ⟦NPV=${f1(e.ns)}⟧ million dollars and the failure case ⟦${f1(e.nf)}⟧, so ⟦EMV=${f1(e.emv)}⟧ million dollars.`,
 `Lower the probability of technical success to 0.30. The EMV falls to ⟦${f1(eorEMV({...S,p:0.3},70).emv)}⟧ million dollars, and the break-even oil price on the right plot moves up.`,
 `Move the oil price slider. The dot slides along the EMV curve and crosses zero at the break-even price.`],
 eq:`c<sub>inc</sub> = C<sub>x</sub>/ΔN + c<sub>b</sub>;  NPV = Σ (R<sub>t</sub> − C<sub>t</sub>)/(1 + r)<sup>t</sup>;  EMV = p NPV<sub>success</sub> + (1 − p) NPV<sub>failure</sub>.`}});
def('lab14',()=>{const P={...WF0},fc=floodCurve(P),A=npdAt(P,0.8,fc),e=sim1d(P,50,0.8,{cfl:0.5}).Nout,i=sim1d(P,50,0.8,{implicit:true,dt:0.1}).Nout,e2=sim1d(P,250,0.8,{cfl:0.5}).Nout;return{notice:[
 `Set the time to 0.80 pore volumes. The analytic oil produced is ${f3(A)}. With 50 cells the explicit run gives ${f3(e)} and an implicit run with 0.10 pore volume steps gives ${f3(i)}.`,
 `Raise the grid to 250 cells. The explicit answer moves to ${f3(e2)}, much closer to the analytic value, and the smeared front on the left plot narrows.`,
 `Raise the explicit step toward its stability limit and past it. Above 1 the explicit solution is no longer accurate near the front.`],
 eq:`S<sub>i</sub><sup>n+1</sup> = S<sub>i</sub><sup>n</sup> − (Δt<sub>D</sub>/Δx<sub>D</sub>)[f<sub>w</sub>(S<sub>i</sub>) − f<sub>w</sub>(S<sub>i−1</sub>)];  Δt<sub>D</sub> ≤ Δx<sub>D</sub>/f<sub>w</sub>′<sub>max</sub>.`}});
Object.assign(MODSUM,{
 m9:[`Gas floods recover most when the pressure is above the MMP, which a slimtube finds where recovery levels off.`,`Polymer lowers the mobility ratio and delays breakthrough, and it leaves the residual oil nearly unchanged.`,`Adsorption slows the polymer front and inaccessible pore volume speeds it up, so R = (1 − θ) + ρ<sub>b</sub>/(φ S<sub>w</sub>) Γ(c)/c.`],
 m10:[`Oil viscosity falls steeply with temperature, so heat turns a bad mobility ratio into a workable one.`,`Steam delivers latent and sensible heat, and conduction reaches a distance δ<sub>T</sub> = √(4 α t).`,`Steam overrides because of its low density. Producer subcool is kept positive to avoid live steam.`],
 m11:[`Screening ranges exclude methods quickly. They do not approve a project.`,`Cost per incremental barrel is capital over extra oil plus the operating and chemical cost.`,`EMV is the probability-weighted NPV. Read it with the success and failure values.`],
 m12:[`A simulator updates saturation cell by cell with upstream flux. Explicit steps are limited by Δt<sub>D</sub> ≤ Δx<sub>D</sub>/f<sub>w</sub>′<sub>max</sub>.`,`Upwind weighting smears a front. Finer grids reduce it.`,`History matching has many solutions. Forecast from several matched models and show a range.`],
 rev:[`Match each method to the efficiency or the force it acts on before you read numbers from it.`,`Compute with the equations in each module's formula sheet and keep field units.`,`Label synthetic and illustrative inputs, and do not treat a match to them as a fact about a reservoir.`]});
})();
