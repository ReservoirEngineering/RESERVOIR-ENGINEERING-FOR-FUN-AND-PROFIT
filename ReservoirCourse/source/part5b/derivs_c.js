DER.dRetard={title:`Where the retardation factor comes from`,predict:`if adsorption on the rock grows, does the polymer front arrive sooner or later?`,steps:[
 [`In a slice of rock the polymer is in two places. The water in the accessible pores holds ⟦\\phi S_w(1-\\theta)c⟧ per unit bulk volume, and the rock surface holds ⟦\\rho_b\\Gamma(c)⟧.`,`The polymer in solution moves with the water. Adsorbed polymer does not move.`],
 [`The flux carried past a point is ⟦u_wc⟧, so the balance is ⟦\\phi S_w(1-\\theta)\\,\\partial c/\\partial t+\\rho_b\\,\\partial\\Gamma/\\partial t+u_w\\,\\partial c/\\partial x=0⟧.`,`One dimension, no dispersion. Small changes in concentration move at a speed set by the slope ⟦d\\Gamma/dc⟧ of the isotherm.`],
 [`Injection at constant ⟦c⟧ steps the concentration from 0 to ⟦c⟧. For a Langmuir isotherm that jump travels as a sharp front. Mass balance across the jump gives ⟦v=u_w/\\left[\\phi S_w(1-\\theta)+\\rho_b\\,\\Gamma(c)/c\\right]⟧, with the chord of the isotherm in place of its tangent. Divide by ⟦u_w/(\\phi S_w)⟧, the speed of a water tracer, and the ratio is ⟦1/R⟧ with ⟦R=(1-\\theta)+\\dfrac{\\rho_b}{\\phi S_w}\\dfrac{\\Gamma(c)}{c}⟧.`,`The back edge of a slug spreads instead, with speeds set by the tangent slope ⟦d\\Gamma/dc⟧.`],
 [`Where the water saturation is ⟦S_w⟧ and all the flow is water, the polymer reaches the producer after ⟦t_{D,c}=S_wR⟧ pore volumes injected.`,`⟦f_w=1⟧ behind the oil bank.`]]};
DER.dNumDiff={title:`Why upwind weighting smears a front`,predict:`does a finer grid make the smearing larger or smaller?`,steps:[
 [`The exact saturation update is ⟦\\partial S/\\partial t_D+\\partial f_w/\\partial x_D=0⟧. The scheme replaces the derivative in ⟦x_D⟧ by the difference between neighbouring cells.`,`Upstream weighting takes ⟦f_w⟧ from the cell the water comes from.`],
 [`Expanding the neighbouring saturation in a Taylor series about the cell shows that the scheme actually solves ⟦\\partial S/\\partial t_D+\\partial f_w/\\partial x_D=D_{num}\\,\\partial^2S/\\partial x_D^2⟧ with ⟦D_{num}\\approx\\tfrac12\\,\\Delta x_D\\,f_w'\\,(1-f_w'\\Delta t_D/\\Delta x_D)⟧.`,`Leading error term only. It is a diffusion term, and it is not in the physical equation.`],
 [`The coefficient ⟦D_{num}⟧ is proportional to ⟦\\Delta x_D⟧, so halving the cell size halves the smearing. It also shrinks as the time step approaches the stability limit.`,`For an explicit step. Implicit steps add error that grows with ⟦\\Delta t_D⟧.`],
 [`Stability needs ⟦f_w'\\Delta t_D/\\Delta x_D\\le1⟧, so the largest explicit step is ⟦\\Delta t_D=\\Delta x_D/f_w'^{max}⟧.`,`Use the steepest slope of the fractional flow curve.`]]};
GLOSS.push(
 ['Minimum miscibility pressure (MMP)','Lowest pressure at which an injected gas and the oil reach multicontact miscibility, read from a slimtube as the point where recovery levels off.'],
 ['Slimtube','Long, narrow, packed tube used to measure recovery against pressure for a gas and an oil.'],
 ['Retardation factor R','Ratio by which adsorption and inaccessible pore volume change the speed of the polymer front relative to a water tracer. The front uses Γ(c)/c.'],
 ['Inaccessible pore volume','Fraction of the pore space that polymer molecules cannot enter.'],
 ['Resistance factor','Ratio of brine mobility to polymer-solution mobility in a core flood.'],
 ['Conduction length δ<sub>T</sub>','⟦\\delta_T=\\sqrt{4\\alpha t}⟧, the distance heat spreads by conduction in time t.'],
 ['Producer subcool','Saturation temperature of steam at the local pressure minus the temperature measured at the producer.'],
 ['Expected monetary value','Probability-weighted average of the outcomes of a project.'],
 ['Cost per incremental barrel','Capital over the extra oil plus the operating and chemical cost per barrel.'],
 ['Numerical diffusion','Smearing of a front caused by the finite-difference scheme, shrinking as the grid is refined.'],
 ['History matching','Adjusting uncertain model inputs until the model reproduces measured pressures and rates.']);
