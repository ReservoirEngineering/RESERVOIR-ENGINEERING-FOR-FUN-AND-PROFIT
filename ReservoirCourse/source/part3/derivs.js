/* ============ DERIVATIONS, GLOSSARY, OUTCOMES ============ */
DER.dFWL={title:`Where the oil and water lines cross`,predict:`if oil were as dense as water, would the two lines ever cross?`,steps:[
 [`Write each fluid's pressure at depth ⟦z⟧ from a measured point: ⟦p_o(z)=p_{o}+\\gamma_o(z_o-z)⟧ and ⟦p_w(z)=p_{w}+\\gamma_w(z_w-z)⟧.`,`Each line has slope ⟦-\\gamma⟧ against ⟦z⟧.`],
 [`At the free-water level the two phases have the same pressure, so ⟦p_o(z)=p_w(z)⟧.`,`This is the definition of ⟦p_c=0⟧.`],
 [`Expand: ⟦p_o+\\gamma_oz_o-\\gamma_oz=p_w+\\gamma_wz_w-\\gamma_wz⟧. Collect the ⟦z⟧ terms on one side.`],
 [`⟦z\\,(\\gamma_w-\\gamma_o)=(p_w+\\gamma_wz_w)-(p_o+\\gamma_oz_o)⟧, so ⟦z_{FWL}=\\dfrac{(p_o+\\gamma_oz_o)-(p_w+\\gamma_wz_w)}{\\gamma_o-\\gamma_w}⟧.`,`Divide by ⟦\\gamma_w-\\gamma_o⟧ and flip both signs.`],
 [`If ⟦\\gamma_o=\\gamma_w⟧ the denominator is zero: the lines are parallel and never cross. A contact needs a density contrast.`]]};
DER.dMBE={title:`The undersaturated balance from three expansions`,predict:`which term do you expect to be larger for a typical oil: expansion of the oil, or of the rock and connate water?`,steps:[
 [`Let ⟦V_h=NB_{oi}⟧ be the original oil volume. The connate water volume is ⟦V_w=V_hS_{wi}/(1-S_{wi})⟧, and the pore volume is ⟦V_p=V_h/(1-S_{wi})⟧.`,`Connate water takes up the fraction ⟦S_{wi}⟧ of the pore space.`],
 [`Oil expands by ⟦\\Delta V_o=N(B_o-B_{oi})⟧ when pressure falls by ⟦\\Delta p⟧.`,`Above the bubble point there is no free gas to consider.`],
 [`The connate water expands by ⟦\\Delta V_w=c_wV_w\\Delta p⟧, and the pore volume shrinks by ⟦\\Delta V_p=c_fV_p\\Delta p⟧. Both push fluid out of the pores.`],
 [`Sum the three: ⟦\\Delta V=N(B_o-B_{oi})+NB_{oi}\\dfrac{S_{wi}c_w+c_f}{1-S_{wi}}\\Delta p=N(E_o+E_{fw})⟧.`,`Factor ⟦V_h=NB_{oi}⟧ out of the last two terms.`],
 [`Produced fluid at reservoir conditions is ⟦F=N_pB_o+W_pB_w⟧. The reservoir stays full, so ⟦F=N(E_o+E_{fw})⟧.`]]};
DER.dGas={title:`The p/z line for a volumetric gas reservoir`,predict:`if a closed gas reservoir has produced half its gas, what fraction of the initial p/z is left?`,steps:[
 [`The hydrocarbon pore volume is fixed. Gas in place at the start, ⟦G\\,B_{gi}⟧, equals gas left, ⟦(G-G_p)\\,B_g⟧.`,`Both are volumes at reservoir conditions.`],
 [`The real-gas law gives ⟦B_g=\\dfrac{p_{sc}}{T_{sc}}\\dfrac{zT}{p}⟧ at constant temperature, so ⟦B_g\\propto z/p⟧.`],
 [`Substitute: ⟦G\\,\\dfrac{z_i}{p_i}=(G-G_p)\\dfrac{z}{p}⟧.`,`The constants cancel in the ratio.`],
 [`Solve for ⟦p/z⟧: ⟦\\dfrac{p}{z}=\\dfrac{p_i}{z_i}\\left(1-\\dfrac{G_p}{G}\\right)⟧.`],
 [`It is a straight line in ⟦G_p⟧. It starts at ⟦p_i/z_i⟧ and reaches zero at ⟦G_p=G⟧, which is why extrapolating it gives the gas in place.`,`With water influx the line bends and the extrapolation is too large.`]]};
DER.dPot={title:`Influx from a pot aquifer`,predict:`would a thicker aquifer give more water per psi, less, or the same?`,steps:[
 [`The aquifer pore volume is ⟦PV_a⟧. Its water and rock compress and expand together, so the combined compressibility is ⟦c_t=c_w+c_f⟧.`],
 [`A pressure fall of ⟦\\Delta p⟧ expands the pore fluid by ⟦\\Delta V=c_tPV_a\\Delta p⟧.`,`This is the definition of compressibility, ⟦c=-(1/V)\\,dV/dp⟧.`],
 [`Because there is no flow resistance, the aquifer pressure drops by the same ⟦\\Delta p⟧ as the reservoir. All of ⟦\\Delta V⟧ moves into the reservoir.`],
 [`So ⟦W_e=c_tPV_a\\Delta p=W_c\\Delta p⟧, with ⟦W_c=c_tPV_a⟧ in RB/psi.`,`A straight line in ⟦\\Delta p⟧, with slope ⟦W_c⟧.`],
 [`The pore volume of a sector of radius ⟦r_e⟧ around a circular reservoir of radius ⟦r_R⟧ is ⟦PV_a=\\pi(r_e^2-r_R^2)h\\phi\\,(\\theta/360)/5.615⟧ RB.`,`The 5.615 converts cubic feet to barrels.`]]};
DER.dFet={title:`Fetkovich: an aquifer that discharges through a productivity index`,predict:`if the aquifer is depleted, what happens to the influx rate for the same reservoir pressure?`,steps:[
 [`Rate: ⟦\\dfrac{dW_e}{dt}=J(p_a-p)⟧, where ⟦p_a⟧ is the average pressure in the aquifer.`],
 [`Tank balance: ⟦W_e=c_tPV_a(p_i-p_a)=W_{ei}\\left(1-\\dfrac{p_a}{p_i}\\right)⟧, so ⟦\\dfrac{dp_a}{dt}=-\\dfrac{p_i}{W_{ei}}\\dfrac{dW_e}{dt}⟧.`,`The aquifer is a tank whose pressure drops as water leaves.`],
 [`Combine: ⟦\\dfrac{dp_a}{dt}=-\\dfrac{Jp_i}{W_{ei}}(p_a-p)⟧. For a constant ⟦p⟧ over one step this is a first-order linear equation.`],
 [`Its solution is ⟦p_a-p=(p_{a,0}-p)\\,e^{-Jp_it/W_{ei}}⟧.`,`The aquifer pressure approaches the reservoir pressure exponentially, with time constant ⟦W_{ei}/(Jp_i)⟧.`],
 [`Integrate the rate over the step: ⟦\\Delta W_e=\\dfrac{W_{ei}}{p_i}(p_{a,0}-p)\\left(1-e^{-Jp_i\\Delta t/W_{ei}}\\right)⟧.`,`This is what the lab applies at each step.`]]};
const GLOSS=[
 ['Aquifer constant B','Influx constant in RB/psi that multiplies the sum of pressure pulses times ⟦W_{eD}⟧ in the van Everdingen–Hurst method.'],
 ['Solution gas ratio R_s','Gas dissolved in oil at reservoir pressure, ⟦R_s⟧ (scf/STB). It leaves solution as pressure falls below the bubble point.'],
 ['Bubble point','Pressure at which the first gas leaves solution from the oil at reservoir temperature.'],
 ['Cole plot','Plot of ⟦G_pB_g/(B_g-B_{gi})⟧ against cumulative gas (or a time function) for gas reservoirs. Its shape distinguishes tank, influx and compartment effects.'],
 ['Drive index','The fraction of production supplied by one source: depletion, gas cap, water influx or rock and water.'],
 ['E_g','Gas-cap expansion per STB of original oil, ⟦B_{oi}(B_g/B_{gi}-1)⟧.'],
 ['E_o','Expansion of oil with its original dissolved gas, ⟦(B_o-B_{oi})+(R_{si}-R_s)B_g⟧.'],
 ['F','Underground withdrawal in RB: ⟦N_p[B_o+(R_p-R_s)B_g]+W_pB_w⟧.'],
 ['Free-water level (FWL)','Depth at which oil and water pressures are equal and capillary pressure is zero.'],
 ['Gas-cap ratio m','Hydrocarbon volume of the gas cap divided by that of the oil zone, ⟦GB_{gi}/(NB_{oi})⟧.'],
 ['Gross rock volume','Volume of rock above the contact and below the top of the structure, in acre-ft.'],
 ['Hall–Yarborough','Equation-of-state-based z-factor correlation valid at the high reduced pressures common in deep gas reservoirs.'],
 ['HKW, LKO','Highest known water and lowest known oil: the shallowest and deepest depths where wells proved each fluid.'],
 ['Kay mixing rule','Pseudo-critical properties as mole-fraction averages of component values.'],
 ['Pot aquifer','Aquifer model with no flow resistance: influx equals the expansion of the aquifer water and rock.'],
 ['Schilthuis','Steady-state influx model, rate proportional to ⟦p_i-p⟧.'],
 ['Superposition','Summing the aquifer response to each pressure step to handle a changing pressure history.'],
 ['Tarner method','Step-wise forecast of solution-gas-drive recovery using the material balance and the instantaneous gas–oil ratio.'],
 ['Transition zone','Interval above the free-water level where water saturation falls from 100% to irreducible, set by the capillary curve.'],
 ['Two-phase volume factor B_t','⟦B_o+(R_{si}-R_s)B_g⟧, the reservoir volume of one STB of oil plus its original dissolved gas.'],
 ['Wichert–Aziz correction','Shift to the pseudo-critical properties that accounts for CO₂ and H₂S in sour gas.']];
const OUTCOMES=['Locate the free-water level from pressures','Explain transition zones and contact definitions','Compute gross rock volume and OOIP','Write the undersaturated and general oil balance','Read Havlena–Odeh straight-line plots','Estimate influx with pot, van Everdingen–Hurst, Fetkovich and Schilthuis models','Match a history and report drive indices','Forecast recovery with the Tarner method'];
