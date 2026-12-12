/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
{const Sw=0.18,So=0.22,Ed=(1-So-Sw)/(1-Sw),EA=0.68,EV=0.55,N=2.4e6,Np=N*Ed*EA*EV;
WK.wEff={mod:'m1',title:`Example 1: Recovery from the three efficiencies`,
 given:`<p>A reservoir holds ⟦N=2.4\\times10^{6}⟧ STB of oil in place with ⟦S_{wi}=${Sw}⟧ and ⟦S_{or}=${So}⟧. A waterflood reaches ⟦E_A=${EA}⟧ and ⟦E_V=${EV}⟧, and displaces oil in the swept rock as well as a piston would. Find the displacement efficiency and the oil produced.</p>`,
 inputs:[IN(`Displacement efficiency (fraction)`,Ed,0.01),IN(`Oil produced (STB)`,Np,0.01)],
 steps:[`⟦E_d=(1-${So}-${Sw})/(1-${Sw})=${f3(Ed)}⟧.`,`⟦E_R=${f3(Ed)}\\times${EA}\\times${EV}=${f3(Ed*EA*EV)}⟧.`,`⟦N_p=${f3(Ed*EA*EV)}\\times2.4\\times10^{6}=${f0(Np)}⟧ STB.`],
 tip:`A flood can reach the displacement ceiling and still recover little if the sweeps are low.`};}
{const P=WF0,S=0.5,f=fw(S,P),kw=0.2,ko=0.5,M=(kw/1.0)/(ko/2.01);
WK.wFw={mod:'m2',title:`Example 2: Fractional flow and mobility ratio`,
 given:`<p>At some saturation in a horizontal bed ⟦k_{rw}=0.20⟧ and ⟦k_{ro}=0.50⟧, with ⟦\\mu_w=1.0⟧ cp and ⟦\\mu_o=2.0⟧ cp. Capillary pressure and gravity are negligible. Find the water fractional flow and the mobility ratio at this saturation.</p>`,
 inputs:[IN(`Water fractional flow (fraction)`,1/(1+0.5*1.0/(0.2*2.0)),0.01),IN(`Mobility ratio M (dimensionless)`,(0.2/1.0)/(0.5/2.0),0.01)],
 steps:[`⟦\\lambda_w=0.20/1.0=0.20⟧ and ⟦\\lambda_o=0.50/2.0=0.25⟧.`,`⟦f_w=1/(1+0.5\\times1.0/(0.2\\times2.0))=${f3(1/(1+0.5/(0.4)))}⟧.`,`⟦M=0.20/0.25=${f2(0.8)}⟧.`],
 tip:`A mobility ratio below 1 means the water is the less mobile fluid and the front is stable.`};}
{const Swi=0.25,Sw=0.55,fws=0.78,m=(fws-0)/(Sw-Swi),t=1/m,Sbar=Swi+1/m;
WK.wWelge={mod:'m3',title:`Example 3: Reading the Welge tangent`,
 given:`<p>A tangent from ⟦S_{wi}=${Swi}⟧ (where ⟦f_w=0⟧) touches the fractional flow curve at ⟦S_w^*=${Sw}⟧ where ⟦f_w^*=${fws}⟧. Find the slope of the tangent, the pore volumes injected at breakthrough, and the average water saturation in the bed at breakthrough.</p>`,
 inputs:[IN(`Slope of the tangent`,m,0.01),IN(`Pore volumes at breakthrough`,t,0.01),IN(`Average saturation at breakthrough`,Sbar,0.01)],
 steps:[`⟦m=${fws}/(${Sw}-${Swi})=${f3(m)}⟧.`,`⟦t_{D,bt}=1/m=${f3(t)}⟧ pore volumes.`,`⟦\\bar S_{w,bt}=${Swi}+1/m=${f3(Sbar)}⟧.`],
 tip:`The same tangent gives the front speed, the breakthrough time and the average saturation behind the front.`};}
{const P=WF0,w=welge(P),V=wfVol(P),Wi=w.tDbt*V.PV/P.Bw,t=w.tDbt*V.PV/V.qin,Np=(w.Savg-P.Swi)*V.PV/P.Bo;
WK.wBT={mod:'m4',title:`Example 4: Breakthrough for the table case`,
 given:`<p>A one-dimensional bed is ⟦L=600⟧ ft long, ⟦A=26{,}400⟧ ft² in cross-section, with ⟦\\phi=0.22⟧, ⟦B_o=1.25⟧ and ⟦B_w=1.02⟧. Water is injected at ⟦900⟧ STB/D. For the table case the tangent has slope ⟦${f3(w.m)}⟧ and ⟦\\bar S_{w,bt}=${f3(w.Savg)}⟧, with ⟦S_{wi}=0.20⟧. Find the pore volume, the water injected at breakthrough, the time of breakthrough and the oil produced.</p>`,
 inputs:[IN(`Pore volume (RB)`,V.PV,0.005),IN(`Water injected at breakthrough (STB)`,Wi,0.01),IN(`Time of breakthrough (days)`,t,0.01),IN(`Oil produced (STB)`,Np,0.01)],
 steps:[`⟦V_p=600\\times26{,}400\\times0.22/5.615=${f0(V.PV)}⟧ RB.`,`⟦t_{D,bt}=1/${f3(w.m)}=${f3(w.tDbt)}⟧, so ⟦W_{i}=${f3(w.tDbt)}\\times${f0(V.PV)}/1.02=${f0(Wi)}⟧ STB.`,`⟦t=${f0(Wi)}/900=${f1(t)}⟧ days.`,`⟦N_p=(${f3(w.Savg)}-0.20)\\times${f0(V.PV)}/1.25=${f0(Np)}⟧ STB.`],
 tip:`Before breakthrough every barrel of water injected, in reservoir volumes, displaces one barrel of oil.`};}
{const P=WF0,S=0.65,f=fw(S,P),d=dfw(S,P),Sb=S+(1-f)/d,tD=1/d,Npd=Sb-P.Swi;
WK.wPost={mod:'m4',title:`Example 5: After breakthrough`,
 given:`<p>After breakthrough in the table case the producer saturation is ⟦S_{w2}=${S}⟧, where ⟦f_{w2}=${f4(f)}⟧ and ⟦f_w'=${f4(d)}⟧. Find the pore volumes injected, the average water saturation in the bed and the oil recovered in pore volumes (⟦S_{wi}=0.20⟧).</p>`,
 inputs:[IN(`Pore volumes injected`,tD,0.01),IN(`Average water saturation`,Sb,0.01),IN(`Oil recovered (pore volumes)`,Npd,0.01)],
 steps:[`⟦t_D=1/f_w'=1/${f4(d)}=${f3(tD)}⟧.`,`⟦\\bar S_w=${S}+(1-${f4(f)})/${f4(d)}=${f3(Sb)}⟧.`,`⟦N_{pD}=${f3(Sb)}-0.20=${f3(Npd)}⟧.`],
 tip:`After breakthrough each extra pore volume of water brings out less oil and more water.`};}
