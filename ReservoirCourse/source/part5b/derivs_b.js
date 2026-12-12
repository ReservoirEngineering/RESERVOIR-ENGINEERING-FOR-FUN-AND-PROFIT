DER.dStiles={title:`Where the Stiles formulas come from`,predict:`when one layer breaks through, how far has the front in a layer with half its permeability moved?`,steps:[
 [`With ⟦M=1⟧ and the same pressure drop across every layer, the speed of the front in layer ⟦i⟧ is proportional to its permeability, ⟦v_i\\propto k_i⟧.`,`Piston-like displacement, no crossflow.`],
 [`When the most permeable layer ⟦j⟧ has just broken through, a tighter layer ⟦i⟧ has advanced a fraction ⟦k_i/k_j⟧ of the length.`,`Same time, speeds in the ratio of permeabilities.`],
 [`Water leaves only through the layers already flooded, and its rate is proportional to ⟦k_ih_i⟧. Oil leaves through the others. The ratio is ⟦\\mathrm{WOR}=\\sum_{i\\le j}k_ih_i/\\sum_{i>j}k_ih_i=C_j/(1-C_j)⟧.`,`⟦C_j⟧ is the fraction of total flow capacity in layers 1 to j.`],
 [`The pore volume swept is the whole volume of flooded layers plus the fraction ⟦k_i/k_j⟧ of each remaining layer, which gives ⟦R_j⟧.`]]};
GLOSS.push(
 ['Areal sweep E<sub>A</sub>','Fraction of the pattern area contacted by injected water.'],
 ['Dykstra–Parsons coefficient','⟦V_{DP}=(k_{50}-k_{84.1})/k_{50}⟧, a measure of permeability contrast.'],
 ['Lorenz coefficient','Area between the flow-capacity curve and the diagonal, relative to the area below the diagonal.'],
 ['Injectivity index','Injection rate per unit pressure difference, in BWPD/psi.'],
 ['Parting pressure','Bottomhole pressure at which the formation fractures.'],
 ['Fill-up','Water injected to replace or compress free gas before oil is displaced.'],
 ['Capillary number C<sub>a</sub>','Ratio of viscous to capillary forces. Residual oil falls only when it rises by orders of magnitude.'],
 ['Stiles method','Layer-cake model for M = 1 that gives WOR and recovery at each layer breakthrough.']);
