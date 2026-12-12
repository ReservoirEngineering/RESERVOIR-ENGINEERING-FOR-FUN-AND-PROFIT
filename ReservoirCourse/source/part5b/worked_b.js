/* worked examples for modules 5-8 */
{const Eb=0.62,r=2.8,E=EAafter(Eb,r),r95=Math.exp((0.95-Eb)/0.2749);
WK.wAreal={mod:'m5',title:`Example 6: Areal sweep after breakthrough`,
 given:`<p>A five-spot has ⟦E_{A,bt}=${Eb}⟧ at ⟦W_{i,bt}=90{,}000⟧ RB. Find the areal sweep after ⟦${f0(r*90000)}⟧ RB have been injected, and the water injected, in reservoir barrels, when the sweep reaches 0.95.</p>`,
 inputs:[IN(`Areal sweep at ${f0(r*90000)} RB`,E,0.01),IN(`Water injected for E_A = 0.95 (RB)`,r95*90000,0.02)],
 steps:[`⟦W_i/W_{i,bt}=${f0(r*90000)}/90{,}000=${f2(r)}⟧, so ⟦E_A=${Eb}+0.2749\\ln${f2(r)}=${f3(E)}⟧.`,`For 0.95: ⟦W_i/W_{i,bt}=e^{(0.95-${Eb})/0.2749}=${f2(r95)}⟧.`,`⟦W_i=${f2(r95)}\\times90{,}000=${f0(r95*90000)}⟧ RB.`],
 tip:`Each doubling adds the same sweep and costs twice as much water.`};}
{const k50=4.2,k841=2.1,V=(k50-k841)/k50;
WK.wDP={mod:'m6',title:`Example 7: Dykstra–Parsons coefficient`,
 given:`<p>A core data set plotted on log-probability paper has a median ⟦k_{50}=${k50}⟧ md and ⟦k_{84.1}=${k841}⟧ md. Find the Dykstra–Parsons coefficient, and the permeability that would give ⟦V=0.6⟧ at the same median.</p>`,
 inputs:[IN(`Dykstra–Parsons coefficient`,V,0.01),IN(`k_84.1 for V = 0.6 (md)`,k50*(1-0.6),0.01)],
 steps:[`⟦V=(${k50}-${k841})/${k50}=${f2(V)}⟧.`,`Rearranging, ⟦k_{84.1}=k_{50}(1-V)=${k50}\\times0.4=${f2(k50*0.4)}⟧ md.`],
 tip:`The coefficient is dimensionless, so it can compare reservoirs with different permeability levels.`};}
{const L=[{k:20,h:10,phi:0.2},{k:10,h:10,phi:0.2},{k:4,h:10,phi:0.2},{k:2,h:10,phi:0.2}],s=stiles(L,1),C2=s[1].C;
WK.wStiles={mod:'m6',title:`Example 8: Stiles breakthrough sequence`,
 given:`<p>Four layers of equal thickness (10 ft) and porosity have permeabilities ⟦20, 10, 4⟧ and ⟦2⟧ md and ⟦M=1⟧. When the second layer breaks through, find the water–oil ratio and the fraction of the displaceable pore volume that has been swept.</p>`,
 inputs:[IN(`WOR when layer 2 breaks through`,s[1].wor,0.01),IN(`Fraction of displaceable oil recovered`,s[1].RF,0.01)],
 steps:[`Total flow capacity: ⟦20+10+4+2=36⟧ (times 10 ft). ⟦C_2=(20+10)/36=${f3(C2)}⟧.`,`⟦\\mathrm{WOR}=C_2/(1-C_2)=${f2(s[1].wor)}⟧.`,`Swept fraction of layers 3 and 4: ⟦4/10=0.4⟧ and ⟦2/10=0.2⟧. Recovery ⟦R_2=(2+0.4+0.2)/4=${f3(s[1].RF)}⟧.`],
 tip:`Tight layers are the last to flood and dominate what is left behind.`};}
{const II=IIradial(80,25,0.7,1.02,600,0.35,3),imax=II*(3600-2200);
WK.wInj={mod:'m7',title:`Example 9: Injectivity and maximum rate`,
 given:`<p>A well has ⟦k=80⟧ md, ⟦h=25⟧ ft, ⟦\\mu_w=0.7⟧ cp, ⟦B_w=1.02⟧, ⟦r_e=600⟧ ft, ⟦r_w=0.35⟧ ft and ⟦S=3⟧. Reservoir pressure is 2,200 psi and the parting pressure is 3,600 psi. Find the injectivity index and the maximum injection rate.</p>`,
 inputs:[IN(`Injectivity index (BWPD/psi)`,II,0.01),IN(`Maximum injection rate (BWPD)`,imax,0.01)],
 steps:[`Bracket: ⟦\\ln(600/0.35)-0.75+3=${f3(Math.log(600/0.35)-0.75+3)}⟧.`,`⟦II=0.00708\\times80\\times25/(0.7\\times1.02\\times${f3(Math.log(600/0.35)+2.25)})=${f2(II)}⟧.`,`⟦i_{w,max}=${f2(II)}\\times(3600-2200)=${f0(imax)}⟧ BWPD.`],
 tip:`The same formula works for productivity if the viscosity and volume factor are those of the produced fluid.`};}
{const W=fillUp(0.18,30,30*43560,0.22,0.06,1.02),t=W/(365.25*600);
WK.wFill={mod:'m7',title:`Example 10: Fill-up time`,
 given:`<p>A 30-acre region (1 acre = 43,560 ft²) has ⟦\\phi=0.18⟧, ⟦h=30⟧ ft and ⟦B_w=1.02⟧. Free gas must come down from ⟦S_{gi}=0.22⟧ to ⟦S_{gf}=0.06⟧. Find the fill-up volume and the time at 600 STB/D.</p>`,
 inputs:[IN(`Fill-up volume (STB)`,W,0.01),IN(`Fill-up time (years)`,t,0.01)],
 steps:[`⟦A_s=30\\times43{,}560=1{,}306{,}800⟧ ft².`,`⟦W_{if}=0.18\\times30\\times1{,}306{,}800\\times0.16/(5.615\\times1.02)=${f0(W)}⟧ STB.`,`⟦t_f=${f0(W)}/(365.25\\times600)=${f2(t)}⟧ years.`],
 tip:`Doubling the injection rate halves the fill-up time but leaves the water volume unchanged.`};}
{const Ca=CaNum(5,0.8,0.02),Sor=SorCa(Ca,0.32,0.03,2e-5,1.5);
WK.wCap={mod:'m8',title:`Example 11: Capillary number and residual oil`,
 given:`<p>An aqueous solution with a viscosity of 5 cp flows at ⟦u=0.8⟧ ft/D with an interfacial tension of 0.02 dyn/cm. A desaturation curve has ⟦S_{or,ref}=0.32⟧, ⟦S_{or,min}=0.03⟧, ⟦C_a^*=2\\times10^{-5}⟧ and ⟦m=1.5⟧. Find the capillary number and the residual oil saturation.</p>`,
 inputs:[IN(`Capillary number (× 10⁻⁴)`,Ca*1e4,0.02),IN(`Residual oil saturation`,Sor,0.03)],
 steps:[`⟦C_a=3.528\\times10^{-6}\\times5\\times0.8/0.02=${(Ca).toExponential(2)}⟧, which is ${f2(Ca*1e4)} × 10⁻⁴.`,`⟦C_a/C_a^*=${f2(Ca/2e-5)}⟧ and ⟦(C_a/C_a^*)^{1.5}=${f2(Math.pow(Ca/2e-5,1.5))}⟧.`,`⟦S_{or}=0.03+(0.32-0.03)/(1+${f2(Math.pow(Ca/2e-5,1.5))})=${f3(Sor)}⟧.`],
 tip:`The curve is steep in the middle, so a ten-fold rise in the capillary number can remove most of the movable residual oil.`};}
