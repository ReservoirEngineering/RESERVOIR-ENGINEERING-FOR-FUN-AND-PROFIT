/* ============ DERIVATIONS, GLOSSARY, OUTCOMES ============ */
DER.dDiff={title:`Where the diffusivity equation comes from`,predict:`if the fluid were incompressible, how fast would a pressure change travel?`,steps:[
 [`Mass balance on a thin ring of rock at radius ⟦r⟧: the net flow in minus out equals the rate of change of the mass stored, ⟦\\dfrac1r\\dfrac{\\partial}{\\partial r}(r\\rho u)=-\\phi\\dfrac{\\partial\\rho}{\\partial t}⟧.`,`Here ⟦u⟧ is the Darcy velocity.`],
 [`Darcy's law gives ⟦u=-(k/\\mu)\\,\\partial p/\\partial r⟧.`,`Put it in the balance.`],
 [`A slightly compressible fluid has ⟦\\partial\\rho/\\partial t=\\rho c_t\\,\\partial p/\\partial t⟧, which gives ⟦\\dfrac1r\\dfrac{\\partial}{\\partial r}\\left(r\\dfrac{\\partial p}{\\partial r}\\right)=\\dfrac{\\phi\\mu c_t}{k}\\dfrac{\\partial p}{\\partial t}⟧.`,`This holds when the pressure gradients are small.`],
 [`The group ⟦k/(\\phi\\mu c_t)⟧ is the diffusivity. In field units it is ⟦0.0002637\\,k/(\\phi\\mu c_t)⟧ ft²/hr.`],
 [`The time for a change to reach distance ⟦r⟧ is ⟦t\\sim r^2/\\eta⟧. Solving gives the radius of investigation ⟦r_{inv}=\\sqrt{kt/(948\\phi\\mu c_t)}⟧.`,`If the fluid were incompressible, ⟦c_t\\to0⟧ and the speed would be infinite.`]]};
DER.dLine={title:`From the line source to the semilog line`,predict:`which part of the line-source solution do you expect to be constant in time?`,steps:[
 [`For a point sink in an infinite reservoir, the solution is ⟦p_D=-\\tfrac12\\mathrm{Ei}(-r_D^2/4t_D)⟧.`,`Ei is the exponential integral.`],
 [`For small arguments, ⟦-\\mathrm{Ei}(-x)\\approx-\\ln x-0.5772⟧.`,`Small ⟦x⟧ means large ⟦t_D/r_D^2⟧.`],
 [`So ⟦p_D=\\tfrac12[\\ln(t_D/r_D^2)+0.80907]⟧, where ⟦0.80907=\\ln4-0.5772⟧.`],
 [`Convert to base 10 and field units. The factor ⟦141.2qB\\mu/(kh)\\times\\tfrac12\\times2.303=162.6qB\\mu/(kh)⟧ is the slope.`],
 [`Skin is a pressure drop in a thin skin zone: ⟦\\Delta p_{skin}=141.2qB\\mu S/(kh)⟧. It adds to every time, which gives ⟦0.8686S⟧ inside the brackets.`]]};
DER.dStor={title:`Why storage gives a unit slope`,predict:`what supplies the rate at the first instant of a test?`,steps:[
 [`At the first instant the wellbore fluid supplies the whole rate, ⟦q=24C\\,dp/dt/B⟧ when ⟦q⟧ is in STB/D and time in hours.`,`The sandface rate is near zero.`],
 [`Integrate at constant ⟦q⟧: ⟦\\Delta p=qBt/(24C)⟧.`],
 [`Take logs: ⟦\\log\\Delta p=\\log t+\\text{const}⟧, a line of slope one. The derivative ⟦t\\,d\\Delta p/dt⟧ equals ⟦\\Delta p⟧ and lies on the same line.`],
 [`Storage ends when the formation supplies most of the rate, near ⟦t_D/C_D\\approx60+3.5S⟧.`]]};
DER.dPSS={title:`Pseudosteady state in a closed circle`,predict:`when every point in the reservoir falls at the same rate, how does the pressure depend on time?`,steps:[
 [`Material balance on the drainage volume: ⟦c_tV_p\\,dp/dt=-qB⟧.`,`This holds once the boundary is felt everywhere.`],
 [`So ⟦dp/dt=-qB/(c_tV_p)⟧, a constant. In field units the constant is ⟦0.23395\\,qB/(c_tV_p)⟧ psi/hr with ⟦q⟧ in STB/D.`],
 [`Pressure is linear in time, so on a log–log plot the derivative ⟦t\\,dp/dt⟧ has slope one.`],
 [`The rate in this regime is ⟦q=kh(\\bar p-p_{wf})/\\{141.2\\mu B[\\ln(r_e/r_w)-0.75+S]\\}⟧, which is the form behind the productivity index.`]]};
DER.dHorner={title:`The Horner plot as superposition`,predict:`what does a buildup look like to the reservoir after a long flow period?`,steps:[
 [`Treat the shut-in as production at rate ⟦q⟧ for ⟦t_p+\\Delta t⟧ plus injection at ⟦q⟧ for ⟦\\Delta t⟧.`],
 [`In the log-linear regime, ⟦p_{ws}=p_i-m[\\log(t_p+\\Delta t)-\\log\\Delta t]⟧ for each term.`,`The skin and constant terms cancel between production and injection.`],
 [`So ⟦p_{ws}=p_i-m\\log[(t_p+\\Delta t)/\\Delta t]⟧, with ⟦m=162.6qB\\mu/(kh)⟧.`],
 [`At infinite shut-in time the ratio is one, so the line gives ⟦p^*=p_i⟧ in an infinite reservoir.`],
 [`For ⟦\\Delta t\\ll t_p⟧ the same two terms, taken as the buildup minus the flowing pressure, give ⟦\\Delta p=m[\\log\\dfrac{k\\Delta t}{\\phi\\mu c_tr_w^2}-3.2275+0.8686S]⟧.`,`This form keeps the skin. The full Horner form drops it, because skin appears in both terms.`]]};
DER.dRadial={title:`Why the derivative level equals the Horner slope`,predict:`if the Horner plot is a straight line, what must the derivative do?`,steps:[
 [`In dimensionless form radial flow is ⟦p_D=\\tfrac12[\\ln t_D+0.80907+2S]⟧, so ⟦p_D'=dp_D/d\\ln t_D=\\tfrac12⟧. Multiplying by ⟦141.2qB\\mu/(kh)⟧ gives ⟦\\Delta p'=70.6qB\\mu/(kh)⟧.`],
 [`Write the Horner line with natural logs: ⟦p_{ws}=p_i-m'\\ln\\dfrac{t_p+\\Delta t}{\\Delta t}⟧, where ⟦m'=m/2.303=70.6qB\\mu/(kh)⟧ psi per natural-log unit.`],
 [`The equivalent time is ⟦t_a=t_p\\Delta t/(t_p+\\Delta t)⟧, so ⟦\\ln t_a=\\ln t_p-\\ln[(t_p+\\Delta t)/\\Delta t]⟧.`],
 [`Therefore ⟦p_{ws}=p_i+m'\\ln t_a-m'\\ln t_p⟧, a straight line in ⟦\\ln t_a⟧, and ⟦dp_{ws}/d\\ln t_a=m'⟧: a flat derivative at ⟦70.6qB\\mu/(kh)⟧.`,`This holds for every ⟦\\Delta t⟧ in radial flow.`],
 [`The derivative on ⟦\\Delta t⟧ is ⟦d p_{ws}/d\\ln\\Delta t=m'\\,t_p/(t_p+\\Delta t)⟧, so it sits on the same level only while ⟦\\Delta t\\ll t_p⟧.`,`It droops by 10% when ⟦\\Delta t\\approx t_p/9⟧. Use the equivalent-time derivative to see where radial flow ends.`]]};
DER.dFrac={title:`Linear and bilinear flow near a fracture`,predict:`what shape does flow take into a long thin plane?`,steps:[
 [`With a highly conductive fracture, the flow lines in the formation are almost parallel and normal to the fracture, so the flow is linear.`],
 [`The pressure drop in linear flow grows as ⟦\\sqrt t⟧: ⟦\\Delta p=4.06\\dfrac{qB}{hx_f}\\sqrt{\\dfrac{\\mu\\Delta t}{k\\phi c_t}}⟧.`,`On log–log the slope is ½, and the derivative is half of Δp.`],
 [`With a finite-conductivity fracture, flow occurs in the fracture and the formation at once. The pressure grows as ⟦t^{1/4}⟧, which gives the quarter slope.`],
 [`At late time the fracture acts as a larger wellbore: ⟦r_{we}=x_f/2.015⟧ and ⟦S_G=-\\ln[x_f/(2.015r_w)]⟧.`]]};
DER.dPseudo={title:`Why pseudopressure linearises the gas equation`,predict:`which two gas properties change most with pressure?`,steps:[
 [`For real gas, ⟦\\rho=pM/(zRT)⟧ and Darcy's law have ⟦\\mu⟧ and ⟦z⟧ inside the equation.`],
 [`Define ⟦m(p)=\\int_{p_0}^p\\dfrac{2p'}{\\mu z}\\,dp'⟧. Then ⟦\\partial m/\\partial r=(2p/\\mu z)\\,\\partial p/\\partial r⟧.`],
 [`The equation becomes ⟦\\dfrac1r\\dfrac{\\partial}{\\partial r}\\left(r\\dfrac{\\partial m}{\\partial r}\\right)=\\dfrac{\\phi\\mu c_t}{k}\\dfrac{\\partial m}{\\partial t}⟧, linear in ⟦m⟧ if ⟦\\mu c_t⟧ is taken at a fixed pressure.`],
 [`At low pressure ⟦\\mu z\\approx\\text{const}⟧ and ⟦m\\propto p^2⟧. At high pressure ⟦\\mu z/p\\approx\\text{const}⟧ and ⟦m\\propto p⟧.`]]};
DER.dFet={title:`The decline-curve time and rate`,predict:`why are rate and time scaled by the size of the drainage area?`,steps:[
 [`For constant pressure in a closed circle, the late rate declines exponentially in time.`,`The decay constant depends on ⟦r_{eD}⟧.`],
 [`Define ⟦t_{Dd}=t_D/\\{\\tfrac12[r_{eD}^2-1][\\ln r_{eD}-\\tfrac12]\\}⟧ so that the decline time is of order one.`],
 [`Define ⟦q_{Dd}=q_D[\\ln r_{eD}-\\tfrac12]⟧ so the rate starts near one at ⟦t_{Dd}\\to0⟧ on the late curve.`],
 [`Late curves for different ⟦r_{eD}⟧ then follow almost the same exponential, ⟦e^{-t_{Dd}}⟧ to within about ten percent in the decay constant, and differ mainly in the early transient part.`]]};
const GLOSS=[
 ['Diffusivity η','⟦\\eta=0.0002637k/(\\phi\\mu c_t)⟧ ft²/hr, the speed at which a pressure change spreads.'],
 ['Radius of investigation','Distance reached by a pressure disturbance: ⟦\\sqrt{kt/(948\\phi\\mu c_t)}⟧.'],
 ['Transient flow','Flow before any boundary is felt. The reservoir acts as if it were infinite.'],
 ['Infinite-acting radial flow (IARF)','The period when pressure falls as ⟦\\log t⟧ and the derivative is flat. It gives permeability and skin.'],
 ['Skin factor S','Dimensionless extra pressure drop near the wellbore. Positive for damage, negative for stimulation.'],
 ['Wellbore storage C','Volume of fluid released per psi in the wellbore, bbl/psi. It hides early data.'],
 ['Bourdet derivative','Derivative of pressure with respect to ⟦\\ln t⟧. It shows flow regimes as shapes.'],
 ['Type curve','A dimensionless plot of the response, used to match data and read properties.'],
 ['Pseudosteady state','Boundary-dominated flow in a closed volume, when the pressure falls at the same rate everywhere.'],
 ['Superposition','Sum of single-rate responses to give the response to a rate history in a linear system.'],
 ['Image well','A fictitious well that represents a boundary in superposition.'],
 ['Horner plot','Shut-in pressure against ⟦\\log[(t_p+\\Delta t)/\\Delta t]⟧. The straight line through the radial-flow points gives permeability from its slope and skin from its value at 1 hr.'],
 ['Radial-flow window','The flat stretch of the derivative, after the storage hump and before any boundary bend. Only these points belong in the Horner or semilog line.'],
 ['Equivalent time','⟦t_a=t_p\\Delta t/(t_p+\\Delta t)⟧, used to compare a buildup with drawdown type curves.'],
 ['p* (false pressure)','Pressure at a Horner ratio of one. It equals initial pressure only for an infinite reservoir.'],
 ['Linear flow','Flow normal to a plane, such as a fracture. The derivative has slope ½.'],
 ['Bilinear flow','Simultaneous linear flow in the fracture and the formation. The derivative has slope ¼.'],
 ['Geometrical skin','Negative skin from a fracture, ⟦-\\ln[x_f/(2.015r_w)]⟧ for infinite conductivity.'],
 ['Spherical flow','Flow to a point, in limited entry. The derivative has slope −½.'],
 ['Storativity ratio ω','Fraction of the total storage that is in the fractures of a dual-porosity reservoir.'],
 ['Interporosity flow λ','Coefficient that sets how fast the matrix feeds the fractures.'],
 ['Pseudopressure m(p)','⟦\\int2p/(\\mu z)\\,dp⟧. It linearises the gas diffusion equation.'],
 ['Productivity index','⟦PI=q/(\\bar p-p_{wf})⟧, STB/D per psi.'],
 ['Vogel equation','Empirical IPR for oil below the bubble point.'],
 ['Absolute open flow (AOF)','Gas rate extrapolated to a sandface pressure of 14.7 psia.'],
 ['Back-pressure exponent n','Exponent in ⟦q=C(\\bar p^2-p_{wf}^2)^n⟧, between 0.5 and 1.'],
 ['Isochronal test','Series of equal-length flow periods with shut-ins between, plus an extended flow period.'],
 ['Material-balance time','⟦N_p/q⟧, used to turn variable-rate data into an equivalent constant-rate response.']
];
const OUTCOMES=['Explain how a pressure disturbance spreads and estimate its radius of investigation','Use the line-source solution and its semilog form to find permeability and skin','Recognise wellbore storage, radial flow and boundaries on a derivative plot','Match data to type curves and read permeability, storage and skin','Apply superposition and image wells to variable rates and faults','Pick the radial-flow window on the derivative, then analyse a buildup with Horner, MDH and equivalent time','Identify fractures, dual porosity and limited entry from their derivative signatures','Build oil IPR and gas deliverability curves and forecast constant-pressure decline'];
