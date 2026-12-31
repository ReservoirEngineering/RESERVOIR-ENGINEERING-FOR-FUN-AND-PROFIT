/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
WK.wFWL={mod:'m1',title:`Example 1: Free-water level from two pressure points`,
 given:`<p>An oil well gives ⟦p=3394.5⟧ psia at ⟦z=-7272⟧ ft subsea. A water well gives ⟦p=3475.4⟧ psia at ⟦z=-7474⟧ ft. The gradients are ⟦\\gamma_o=0.320⟧ and ⟦\\gamma_w=0.465⟧ psi/ft. Find the free-water level.</p>`,
 inputs:[IN(`Depth of the FWL (ft below sea level)`,-_c1.zFWL,0.0005),IN(`Pressure at the FWL (psia)`,_c1.pFWL,0.0005)],
 steps:[`Oil line: ⟦p_o(z)=3394.5+0.320\\,(-7272-z)⟧. Water line: ⟦p_w(z)=3475.4+0.465\\,(-7474-z)⟧.`,
  `Set them equal: ⟦3394.5-2327.0-0.320z=3475.4-3476.4-0.465z⟧.`,
  `Collect ⟦z⟧: ⟦0.145\\,z=-1067.5⟧, so ⟦z_{FWL}=${_c1.zFWL.toFixed(1)}⟧ ft, which is ${(-_c1.zFWL).toFixed(1)} ft below sea level.`,
  `Put ⟦z_{FWL}⟧ in the water line: ⟦p=3475.4+0.465\\times(-7474+7361.9)=${_c1.pFWL.toFixed(1)}⟧ psia.`],
 tip:`The result lies 77 ft below the lowest known oil and 101 ft above the highest known water, which is consistent with both well observations.`};
{const pe=3.0,lam=1.5,Swi=0.20,dg=0.145,he=pe/dg,h5=_hAt(pe,lam,Swi,0.5,dg),pc=pe*Math.pow(0.3/0.8,-1/lam);
WK.wTZ={mod:'m2',title:`Example 2: Transition-zone height and contact`,
 given:`<p>A rock has ⟦p_e=${pe}⟧ psi, ⟦\\lambda=${lam}⟧ and ⟦S_{wi}=${Swi}⟧. The gradient difference is ⟦\\gamma_w-\\gamma_o=${dg}⟧ psi/ft. Find the height of the 100%-water level above the FWL, and the height at which ⟦S_w=0.50⟧.</p>`,
 inputs:[IN(`Height of the 100%-water level (ft)`,he,0.01),IN(`Height where S_w = 0.50 (ft)`,h5,0.01)],
 steps:[`The 100%-water level is where gravity matches the entry pressure: ⟦h_e=p_e/(\\gamma_w-\\gamma_o)=${pe}/${dg}=${he.toFixed(1)}⟧ ft.`,
  `For ⟦S_w=0.50⟧: ⟦S_e=(0.50-0.20)/(1-0.20)=0.375⟧.`,
  `⟦p_c=p_eS_e^{-1/\\lambda}=${pe}\\times0.375^{-1/1.5}=${pc.toFixed(2)}⟧ psi.`,
  `⟦h=p_c/(\\gamma_w-\\gamma_o)=${pc.toFixed(2)}/${dg}=${h5.toFixed(1)}⟧ ft.`],
 tip:`The contact sits ${(h5-he).toFixed(1)} ft above the top of the 100%-water zone, so a volume that places the contact at the 100%-water level would include water-bearing rock.`}}
{const A=[150,110,70,20],H=[0,2,4,6],V=trap(H,A),N=_N3(V,0.22,0.9,0.25,1.25);
WK.wVol={mod:'m3',title:`Example 3: Trapezoidal volume and oil in place`,
 given:`<p>Contour areas of 150, 110, 70 and 20 acres at 0, 2, 4 and 6 ft above the contact. ⟦\\phi=0.22⟧, ⟦N/G=0.90⟧, ⟦S_{wi}=0.25⟧, ⟦B_{oi}=1.25⟧ RB/STB. Find the gross rock volume with the trapezoidal rule and the oil in place.</p>`,
 inputs:[IN(`Gross rock volume (acre-ft)`,V,0.005),IN(`Oil in place (MMSTB)`,N/1e6,0.01)],
 steps:[`Three intervals of 2 ft: ⟦(150+110)/2\\times2=260⟧, ⟦(110+70)/2\\times2=180⟧, ⟦(70+20)/2\\times2=90⟧.`,
  `Sum: ⟦V=260+180+90=${V.toFixed(0)}⟧ acre-ft.`,
  `⟦N=7758.4\\times${V.toFixed(0)}\\times0.22\\times0.90\\times(1-0.25)/1.25=${f0(N,0)}⟧ STB.`,
  `That is ${(N/1e6).toFixed(3)} MMSTB.`],
 tip:`An odd number of intervals means Simpson's rule would need the trapezoid for one of them. Here the trapezoid is used for all three, so the choice does not arise.`}}
{const dp=3767-3402,F=751615*1.2476,Efw=_efw(4.5e-6,3.2e-6,0.335,dp),E=(1.2476-1.2435)+Efw;
WK.wKyle={mod:'m4',title:`Example 4: Kyle Field, third pressure point`,
 given:`<p>⟦p_i=3767⟧ psia, ⟦B_{oi}=1.2435⟧. At the third reading ⟦p=3402⟧ psia, ⟦N_p=751{,}615⟧ STB and ⟦B_o=1.2476⟧ RB/STB. Take ⟦S_{wi}=0.335⟧, ⟦c_w=3.2\\times10^{-6}⟧, ⟦c_f=4.5\\times10^{-6}⟧ 1/psi. Find ⟦F⟧, the expansion ⟦E_o+E_{fw}⟧, and ⟦N⟧ from this point alone.</p>`,
 inputs:[IN(`Underground withdrawal F (RB)`,F,0.005),IN(`Expansion E_o + E_fw (RB/STB)`,E,0.01),IN(`Oil in place N (MMSTB)`,F/E/1e6,0.02)],
 steps:[`⟦F=N_pB_o=751615\\times1.2476=${F.toFixed(0)}⟧ RB.`,
  `⟦E_o=1.2476-1.2435=0.0041⟧ RB/STB, and ⟦\\Delta p=3767-3402=${dp}⟧ psi.`,
  `⟦E_{fw}=1.2435\\times8.379\\times10^{-6}\\times${dp}=${Efw.toFixed(5)}⟧, so ⟦E=${E.toFixed(5)}⟧.`,
  `⟦N=F/E=${F.toFixed(0)}/${E.toFixed(5)}=${(F/E/1e6).toFixed(1)}⟧ MMSTB.`],
 tip:`Oil expansion alone would give ${(F/0.0041/1e6).toFixed(0)} MMSTB, almost double. Rock and connate water supply about half of the expansion.`}}
{const g=_gc(1e6,1100e6,50000,0.25,411281);
WK.wGC={mod:'m5',title:`Example 5: Gas-cap reservoir with water influx`,
 given:`<p>⟦N_p=1.0⟧ MMSTB, ⟦G_p=1100⟧ MMscf, ⟦W_p=50{,}000⟧ STB, ⟦m=0.25⟧. the two-phase values ⟦B_t=1.655⟧, ⟦B_{ti}=1.45⟧ RB/STB, with ⟦R_{si}=1040⟧ scf/STB, ⟦B_g=0.001584⟧, ⟦B_{gi}=0.001187⟧ RB/scf, ⟦B_w=1.0⟧, ⟦W_e=411{,}281⟧ RB. Find ⟦E_o⟧, ⟦E_g⟧ and ⟦N⟧.</p>`,
 inputs:[IN(`E_o (RB/STB)`,g.Eo,0.01),IN(`E_g (RB/STB)`,g.Eg,0.01),IN(`Oil in place N (MMSTB)`,g.N/1e6,0.01)],
 steps:[`The solution-gas term is already inside the two-phase values, so ⟦E_o=B_t-B_{ti}=1.655-1.45=0.205⟧.`,
  `⟦E_g=B_{ti}(\\ldots)=1.45\\,(0.001584/0.001187-1)=${g.Eg.toFixed(4)}⟧.`,
  `⟦F=N_p[B_t+(R_p-R_{si})B_g]+W_pB_w=${f0(g.F,0)}⟧ RB with ⟦R_p=1100⟧ scf/STB.`,
  `⟦N=(F-W_e)/(E_o+mE_g)=(${f0(g.F,0)}-411281)/${(g.Eo+0.25*g.Eg).toFixed(5)}=${f0(g.N,0)}⟧ STB.`],
 tip:`Without the aquifer the same data would give ${(_gc(1e6,1100e6,50000,0.25,0).N/1e6).toFixed(2)} MMSTB. Water influx accounts for about 23% of the withdrawal.`}}
{const E=[0.02,0.05,0.08],F=[0.5,1.2,2.0],sEF=E.reduce((a,e,i)=>a+e*F[i],0),sEE=E.reduce((a,e)=>a+e*e,0);
WK.wHO={mod:'m6',title:`Example 6: Plot A for a depletion reservoir`,
 given:`<p>A reservoir has no gas cap and no aquifer. Three history points give ⟦E_o=0.02,\\ 0.05,\\ 0.08⟧ RB/STB and ⟦F=0.5,\\ 1.2,\\ 2.0⟧ million RB. Fit a line through the origin and find ⟦N⟧.</p>`,
 inputs:[IN(`Σ E·F (million RB·RB/STB)`,sEF,0.01),IN(`Σ E² (RB/STB squared)`,sEE,0.01),IN(`N (MMSTB)`,sEF/sEE,0.01)],
 steps:[`⟦\\sum E F=0.02\\times0.5+0.05\\times1.2+0.08\\times2.0=${sEF.toFixed(3)}⟧.`,
  `⟦\\sum E^2=0.0004+0.0025+0.0064=${sEE.toFixed(4)}⟧.`,
  `Slope through the origin: ⟦N=\\sum EF/\\sum E^2=${sEF.toFixed(3)}/${sEE.toFixed(4)}=${(sEF/sEE).toFixed(2)}⟧ MMSTB.`,
  `The points are on or close to a straight line through the origin, so depletion drive alone explains the data.`],
 tip:`Dividing each point by its own E would give 25.0, 24.0 and 25.0 MMSTB, close to the fitted value. Curvature would show up as a trend in those ratios.`}}
{const pz0=6337.7,pzab=500/0.95,RF=1-pzab/pz0,G=50.9;
WK.wGas={mod:'m7',title:`Example 7: Recovery from the p/z line`,
 given:`<p>A closed gas reservoir has ⟦p_i/z_i=6337.7⟧ psia and ⟦G=50.9⟧ Bcf. It will be abandoned at ⟦p=500⟧ psia where ⟦z=0.95⟧. Find the recovery factor and the cumulative gas at abandonment.</p>`,
 inputs:[IN(`Recovery factor (%)`,RF*100,0.005),IN(`Cumulative gas G_p (Bcf)`,G*RF,0.005)],
 steps:[`⟦p/z=500/0.95=${pzab.toFixed(1)}⟧ psia.`,
  `From ⟦p/z=(p_i/z_i)(1-G_p/G)⟧: ⟦G_p/G=1-${pzab.toFixed(1)}/6337.7=${RF.toFixed(4)}⟧.`,
  `The recovery factor is ${(RF*100).toFixed(1)}%.`,
  `⟦G_p=0.9170\\times50.9=${(G*RF).toFixed(2)}⟧ Bcf.`],
 tip:`A lower abandonment pressure adds recovery quickly in a volumetric gas reservoir. A reservoir with water influx would trap gas at a higher pressure and recover less.`}}
{const P={re:18000,rR:3600,h:35,phi:0.192,theta:360},PV=potPV(P),ct=7.4e-6;
WK.wPot={mod:'m8',title:`Example 8: Pot-aquifer influx`,
 given:`<p>An aquifer has ⟦r_e=18{,}000⟧ ft, ⟦r_R=3{,}600⟧ ft, ⟦h=35⟧ ft, ⟦\\phi=0.192⟧ and ⟦\\theta=360°⟧. ⟦c_f=4.30\\times10^{-6}⟧, ⟦c_w=3.10\\times10^{-6}⟧ 1/psi. Find its pore volume, the influx per psi and the influx for a 300 psi decline.</p>`,
 inputs:[IN(`Pore volume PV_a (billion RB)`,PV/1e9,0.005),IN(`Influx per psi, c_t·PV_a (RB/psi)`,ct*PV,0.005),IN(`Influx for 300 psi (million RB)`,ct*PV*300/1e6,0.005)],
 steps:[`⟦PV_a=\\pi(18000^2-3600^2)\\times35\\times0.192/5.615=${(PV/1e9).toFixed(3)}\\times10^9⟧ RB.`,
  `⟦c_t=4.30+3.10=7.40\\times10^{-6}⟧ 1/psi, so ⟦c_tPV_a=${f0(ct*PV,0)}⟧ RB/psi.`,
  `⟦W_e=${f0(ct*PV,0)}\\times300=${f0(ct*PV*300,0)}⟧ RB.`,
  `That is ${(ct*PV*300/1e6).toFixed(3)} million RB.`],
 tip:`A decline of 300 psi gives 2.6 million RB. The aquifer is large, but its low compressibility makes each psi supply only about 8,650 RB.`}}
{const B=142.2473,tD=_V9(50).tDy,We=_V9(50).rows[1].We;
WK.wVEH={mod:'m9',title:`Example 9: Superposition for two pressure steps`,
 given:`<p>The aquifer has ⟦B=142.2473⟧ RB/psi and ⟦t_D=25.7958\\,t⟧ (t in years). Pressures are 2,500, 2,490 and 2,472 psia at 0, 0.5 and 1.0 years. For ⟦r_D=10⟧, ⟦W_{eD}=8.8351⟧ at 0.5 year and ⟦14.9926⟧ at 1.0 year. Find ⟦t_D⟧ at 1.0 year and the influx at 1.0 year.</p>`,
 inputs:[IN(`t_D at 1.0 year`,tD,0.005),IN(`Cumulative influx at 1.0 year (RB)`,We,0.005)],
 steps:[`⟦t_D=25.7958\\times1.0=${tD.toFixed(2)}⟧.`,
  `Mid-point pulses: ⟦\\Delta p_1=(2500-2490)/2=5⟧ psi and ⟦\\Delta p_2=(2500-2472)/2=14⟧ psi.`,
  `Pulse 1 acts for the full 1.0 year (⟦W_{eD}=14.9926⟧). Pulse 2 started at 0.5 year and has acted for 0.5 year (⟦W_{eD}=8.8351⟧).`,
  `⟦W_e=142.2473\\,[5\\times14.9926+14\\times8.8351]=${f0(We,0)}⟧ RB.`],
 tip:`Each pressure step is counted from the time it began. Adding a third step would add a third term measured from 1.0 year.`}}
{const J=180.26,Wei=27623597,tau=J*3192*(2184/24)/Wei,dW=(Wei/3192)*(3192-3146)*(1-Math.exp(-tau));
WK.wFet={mod:'m10',title:`Example 10: First Fetkovich step`,
 given:`<p>⟦J=180.26⟧ RB/d/psi, ⟦W_{ei}=27{,}623{,}597⟧ RB, ⟦p_i=3192⟧ psia. The first step lasts 2,184 hours, from 3,192 to 3,100 psia. Find the dimensionless exponent and the influx in step 1 (⟦p_a=p_i⟧ at the start).</p>`,
 inputs:[IN(`Exponent J·p_i·Δt/W_ei`,tau,0.005),IN(`Influx in step 1 (RB)`,dW,0.005)],
 steps:[`⟦\\Delta t=2184/24=91\\ \\text{days}⟧, so ⟦\\tau=180.26\\times3192\\times91/27{,}623{,}597=${tau.toFixed(3)}⟧.`,
  `The average reservoir pressure in the step is ⟦\\bar p=(3192+3100)/2=3146⟧ psia.`,
  `⟦W_{ei}/p_i=27{,}623{,}597/3192=8654.0⟧ RB/psi and ⟦1-e^{-\\tau}=${(1-Math.exp(-tau)).toFixed(4)}⟧.`,
  `⟦\\Delta W_e=8654.2\\times(3192-3146)\\times${(1-Math.exp(-tau)).toFixed(4)}=${f0(dW,0)}⟧ RB.`],
 tip:`Since ⟦\\tau⟧ is about 1.9 the aquifer delivers 85% of what a pot would, so even in the first step flow resistance matters.`}}
{const Ns=20,t=[1,2,3];
WK.wHM={mod:'m11',title:`Example 11: Drive indices at one step`,
 given:`<p>At one step ⟦NE_o=2.0\\times10^6⟧ RB, ⟦NmE_g=1.0\\times10^6⟧ RB and ⟦W_e=1.5\\times10^6⟧ RB. Find the withdrawal ⟦F⟧ and the three indices.</p>`,
 inputs:[IN(`Depletion index DDI`,2/4.5,0.01),IN(`Gas-cap index SDI`,1/4.5,0.01),IN(`Water index WDI`,1.5/4.5,0.01)],
 steps:[`With no rock-and-water term, ⟦F=2.0+1.0+1.5=4.5\\times10^6⟧ RB.`,
  `⟦\\mathrm{DDI}=2.0/4.5=0.444⟧.`,
  `⟦\\mathrm{SDI}=1.0/4.5=0.222⟧ and ⟦\\mathrm{WDI}=1.5/4.5=0.333⟧.`,
  `The three add to 1.000. A third of the production is supported by the aquifer at this step.`],
 tip:`If the aquifer share keeps growing, plan to manage voidage replacement and water handling rather than to maintain gas-cap pressure.`}}
{const Bo=1.278,Rs=554.8,Bg=0.0010993,Boi=1.2703,Rsi=561,N=32.07e6,Eo=(Bo-Boi)+(Rsi-Rs)*Bg,Rb=(Rsi+Rs)/2,dN=N*Eo/((Bo-Rs*Bg)+Rb*Bg);
WK.wTar={mod:'m12',title:`Example 12: First Tarner step below the bubble point`,
 given:`<p>The reservoir has ⟦N=32.07⟧ MMSTB, ⟦B_{oi}=1.2703⟧ RB/STB and ⟦R_{si}=561⟧ scf/STB. It has just reached the bubble point, so ⟦N_p=0⟧ and ⟦G_p=0⟧. At 2,400 psia: ⟦B_o=1.278⟧ RB/STB, ⟦R_s=554.8⟧ scf/STB and ⟦B_g=0.0010993⟧ RB/scf. No gas is mobile yet, so ⟦R=R_s⟧ and ⟦\\bar R=(R_{si}+R_s)/2⟧. Find ⟦E_o⟧ and the oil produced in the step.</p>`,
 inputs:[IN(`E_o (RB/STB)`,Eo,0.01),IN(`Oil produced ΔN_p (STB)`,dN,0.01)],
 steps:[`⟦E_o=(B_o-B_{oi})+(R_{si}-R_s)B_g=(1.278-1.2703)+(561-554.8)\\times0.0010993=${Eo.toFixed(5)}⟧.`,
  `⟦\\bar R=(561+554.8)/2=${Rb.toFixed(1)}⟧ scf/STB.`,
  `Denominator: ⟦(B_o-R_sB_g)+\\bar RB_g=(1.278-0.6099)+0.6133=${((Bo-Rs*Bg)+Rb*Bg).toFixed(4)}⟧.`,
  `⟦\\Delta N_p=N E_o/\\text{denominator}=32.07\\times10^6\\times${Eo.toFixed(5)}/${((Bo-Rs*Bg)+Rb*Bg).toFixed(4)}=${f0(dN,0)}⟧ STB.`],
 tip:`The lab's run reaches 374,000 STB at 2,400 psia. A step of only 22 psi recovers about 1.2% of the oil because the solution gas drives the oil out.`}}
