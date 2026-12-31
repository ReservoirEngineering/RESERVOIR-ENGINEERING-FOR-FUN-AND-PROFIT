/* ============ WORKED EXAMPLES (formula and hints are added in worked_rules.js) ============ */
const IN=(l,ans,tol)=>({l,ans,tol});
{const k=35,phi=0.17,mu=0.9,ct=1.4e-5,t=72,r=rI(k,t,phi,mu,ct),tt=948*phi*mu*ct*800*800/k;
WK.wDiff={mod:'m1',title:`Example 1: How far has the disturbance travelled?`,
 given:`<p>A reservoir has ⟦k=${k}⟧ md, ⟦\\phi=${phi}⟧, ⟦\\mu=${mu}⟧ cp and ⟦c_t=1.4\\times10^{-5}⟧ psi⁻¹. Find the radius of investigation after ${t} hr, and the time for a disturbance to reach an observation well 800 ft away.</p>`,
 inputs:[IN(`Radius of investigation after 72 hr (ft)`,r,0.01),IN(`Time to reach 800 ft (hr)`,tt,0.01)],
 steps:[`Denominator: ⟦948\\phi\\mu c_t=948\\times0.17\\times0.9\\times1.4\\times10^{-5}=${(948*phi*mu*ct).toFixed(5)}⟧.`,`Radius: ⟦r_{inv}=\\sqrt{35\\times72/${(948*phi*mu*ct).toFixed(5)}}=${f0(r)}⟧ ft.`,`Time: ⟦t=948\\phi\\mu c_tr^2/k=${(948*phi*mu*ct).toFixed(5)}\\times800^2/35=${f1(tt)}⟧ hr.`],
 tip:`Quadrupling the time doubles the distance, so reaching twice as far takes four times as long.`};}
{const q=300,B=1.25,mu=1.5,k=40,h=30,m=KF.m(q,B,mu,k,h),phi=0.2,ct=1.2e-5,rw=0.3,c=Math.log10(k/(phi*mu*ct*rw*rw))-3.2275,t=10,S=3,dp=m*(Math.log10(t)+c+0.8686*S);
WK.wLS={mod:'m2',title:`Example 2: Semilog slope and pressure drop at the well`,
 given:`<p>A well flows at ⟦q=${q}⟧ STB/D in a reservoir with ⟦k=${k}⟧ md, ⟦h=${h}⟧ ft, ⟦\\mu=${mu}⟧ cp, ⟦B=${B}⟧, ⟦\\phi=${phi}⟧, ⟦c_t=1.2\\times10^{-5}⟧ psi⁻¹, ⟦r_w=${rw}⟧ ft and skin ⟦S=${S}⟧. Find the slope ⟦m⟧ and the pressure drop at the well after ${t} hr, using the straight-line form.</p>`,
 inputs:[IN(`Slope m (psi/cycle)`,m,0.005),IN(`Pressure drop at 10 hr (psi)`,dp,0.01)],
 steps:[`⟦m=162.6qB\\mu/(kh)=162.6\\times300\\times1.25\\times1.5/(40\\times30)=${f1(m)}⟧ psi/cycle.`,`⟦\\log[k/(\\phi\\mu c_tr_w^2)]=${f3(c+3.2275)}⟧.`,`⟦\\Delta p=m[\\log t+\\log(k/\\phi\\mu c_tr_w^2)-3.2275+0.8686S]=${f1(m)}\\times[1+${f3(c+3.2275)}-3.2275+2.606]=${f1(dp)}⟧ psi.`],
 tip:`The skin term adds ${f1(m*0.8686*S)} psi, about ${f0(100*m*0.8686*S/dp)}% of the total drop.`};}
{const g=fitWin(10,100);
WK.wSemi={mod:'m3',title:`Example 3: Permeability and skin from the drawdown line`,
 given:`<p>A drawdown test (q = 409 STB/D, B = 1.35, μ = 1.9 cp, h = 50 ft, φ = 0.19, c_t = 3.2×10⁻⁵ psi⁻¹, r_w = 0.3 ft) gives a straight line between 10 and 100 hr. The line has slope ⟦m=${f1(g.m)}⟧ psi/cycle and passes through ⟦\\Delta p_{1hr}=${f1(g.p1)}⟧ psi. Find ⟦k⟧ and ⟦S⟧.</p>`,
 inputs:[IN(`Permeability (md)`,g.k,0.01),IN(`Skin factor`,g.S,0.03)],
 steps:[`⟦k=162.6qB\\mu/(mh)=162.6\\times409\\times1.35\\times1.9/(${f1(g.m)}\\times50)=${f1(g.k)}⟧ md.`,`⟦\\log[k/(\\phi\\mu c_tr_w^2)]=${f3(Math.log10(g.k/(RT.phi*RT.mu*RT.ct*RT.rw**2)))}⟧.`,`⟦S=1.151[${f1(g.p1)}/${f1(g.m)}-${f3(Math.log10(g.k/(RT.phi*RT.mu*RT.ct*RT.rw**2)))}+3.2275]=${f2(g.S)}⟧.`],
 tip:`A skin of ${f1(g.S)} means moderate damage. The extra pressure drop is ${f1(0.8686*g.m*g.S)} psi at every time.`};}
{const C=0.02,phi=0.15,ct=2.5e-5,h=40,rw=0.3,CD=CDof(C,phi,ct,h,rw),S=4,tE=(60+3.5*S)*C*0+ (60+3.5*S)*CD*0,te=(60+3.5*S);
const q=400,B=1.2,mu=1.0,k=60,tEnd=te*CD/(0.0002637*k/(phi*mu*ct*rw*rw));
WK.wStor={mod:'m4',title:`Example 4: Storage coefficient and the end of storage`,
 given:`<p>A well has ⟦C=${C}⟧ bbl/psi, ⟦\\phi=${phi}⟧, ⟦c_t=2.5\\times10^{-5}⟧ psi⁻¹, ⟦h=${h}⟧ ft, ⟦r_w=${rw}⟧ ft, ⟦k=${k}⟧ md, ⟦\\mu=${mu}⟧ cp and skin ⟦S=${S}⟧. Find ⟦C_D⟧ and the time when storage ends, using ⟦t_D/C_D\\approx60+3.5S⟧.</p>`,
 inputs:[IN(`Dimensionless storage C_D`,CD,0.01),IN(`End of storage (hr)`,tEnd,0.02)],
 steps:[`⟦C_D=0.8936C/(\\phi c_thr_w^2)=0.8936\\times0.02/(0.15\\times2.5\\times10^{-5}\\times40\\times0.09)=${f0(CD)}⟧.`,`End of storage: ⟦t_D=C_D(60+3.5S)=${f0(CD)}\\times74=${f0(CD*te)}⟧.`,`Convert: ⟦t=t_D\\,\\phi\\mu c_tr_w^2/(0.0002637k)=${f2(tEnd)}⟧ hr.`],
 tip:`Halving the storage coefficient halves this time, so a downhole shut-in valve shortens the useless part of a buildup.`};}
{const Pm=0.005847,q=3200,B=1.35,mu=1.9,h=88,k=Pm*141.2*q*B*mu/h,Tm=89.74,phi=0.185,ct=4.2e-5,rw=0.3,CD=0.0002637*k/(phi*mu*ct*rw*rw*Tm),Sk=0.5*Math.log(170/CD);
WK.wType={mod:'m5',title:`Example 5: Reading a type-curve match`,
 given:`<p>Data are matched to the curve ⟦C_De^{2S}=170⟧ with ⟦p_D/\\Delta p=${Pm}⟧ psi⁻¹ and ⟦(t_D/C_D)/t=${Tm}⟧ hr⁻¹. The well has ⟦q=${q}⟧ STB/D, ⟦B=${B}⟧, ⟦\\mu=${mu}⟧ cp, ⟦h=${h}⟧ ft, ⟦\\phi=${phi}⟧, ⟦c_t=4.2\\times10^{-5}⟧ psi⁻¹ and ⟦r_w=${rw}⟧ ft. Find ⟦k⟧ and ⟦C_D⟧.</p>`,
 inputs:[IN(`Permeability (md)`,k,0.01),IN(`Dimensionless storage C_D`,CD,0.02)],
 steps:[`⟦k=141.2qB\\mu(p_D/\\Delta p)/h=141.2\\times3200\\times1.35\\times1.9\\times${Pm}/88=${f1(k)}⟧ md.`,`⟦C_D=0.0002637k/[\\phi\\mu c_tr_w^2\\,(t_D/C_D)/t]=${f0(CD)}⟧.`,`Skin: ⟦S=\\tfrac12\\ln(170/${f0(CD)})=${f2(Sk)}⟧.`],
 tip:`Try this in Lab 5: the "Snap to the best match" preset finds the same values.`};}
{const re=1500,h=35,phi=0.18,PV=Math.PI*re*re*h*phi/5.615,A=Math.PI*re*re/43560,q=250,ct=1.5e-5,m=(1/24)*q*1.25/(PV*ct);
WK.wBound={mod:'m6',title:`Example 6: Drainage area and pressure decline rate`,
 given:`<p>A closed circular drainage area has ⟦r_e=${re}⟧ ft, ⟦h=${h}⟧ ft and ⟦\\phi=${phi}⟧. The well produces ⟦q=${q}⟧ STB/D with ⟦B=1.25⟧ and ⟦c_t=1.5\\times10^{-5}⟧ psi⁻¹. Find the area in acres, the pore volume, and how fast the pressure falls in pseudosteady state.</p>`,
 inputs:[IN(`Area (acres)`,A,0.01),IN(`Pore volume (MMbbl)`,PV/1e6,0.01),IN(`Pressure decline (psi/hr)`,m,0.02)],
 steps:[`⟦A=\\pi r_e^2/43{,}560=${f1(A)}⟧ acres.`,`⟦V_p=\\pi r_e^2h\\phi/5.615=${f2(PV/1e6)}⟧ MMbbl.`,`⟦dp/dt=0.04167\\,qB/(c_tV_p)=0.04167\\times250\\times1.25/(1.5\\times10^{-5}\\times${f0(PV)})=${f3(m)}⟧ psi/hr.`],
 tip:`That is ${f1(m*24)} psi/day, so a 100-hour test would see ${f0(m*100)} psi of boundary-dominated decline.`};}
{const k=74,L=600,t=948*RT.phi*RT.mu*RT.ct*(2*L)**2/k,p300=spP(300,0),p300f=spP(300,L);
WK.wSup={mod:'m7',title:`Example 7: When does a sealing fault show up?`,
 given:`<p>A well in a reservoir with ⟦k=${k}⟧ md, ⟦\\phi=${RT.phi}⟧, ⟦\\mu=${RT.mu}⟧ cp and ⟦c_t=3.2\\times10^{-5}⟧ psi⁻¹ lies ⟦L=${L}⟧ ft from a sealing fault. When is the fault first felt (⟦r_{inv}=2L⟧)? What slope ratio do you expect once the transition is over?</p>`,
 inputs:[IN(`Time the fault is felt (hr)`,t,0.01),IN(`Ratio of the late slope to the early slope`,2,0.001)],
 steps:[`The image well is ⟦2L=${2*L}⟧ ft away.`,`⟦t=948\\phi\\mu c_t(2L)^2/k=948\\times0.19\\times1.9\\times3.2\\times10^{-5}\\times${(2*L)**2}/74=${f0(t)}⟧ hr.`,`After that two wells act, so the slope doubles: ratio 2.`],
 tip:`Try the fault slider in Lab 8 and compare the time with the readout. The two semilog lines intersect later, at about 1.8 times this time.`};}
{const R=buRadial(),g=fitBU(+R.t1.toPrecision(3),+R.t2.toPrecision(3)),lv=+R.level.toFixed(1),m=2.303*lv,k=162.6*RT.q*RT.B*RT.mu/(m*RT.h),p1=+g.p1.toFixed(1),pw=+BUILD.pwf0.toFixed(1),
 S=1.151*((p1-pw)/m-Math.log10(k/(RT.phi*RT.mu*RT.ct*RT.rw**2))+3.2275);
WK.wHorn={mod:'m8',title:`Example 8: Radial-flow window, Horner slope, permeability and skin`,
 given:`<p>A well produced for ⟦t_p=500⟧ hr at ⟦q=409⟧ STB/D (⟦B=1.35⟧, ⟦\\mu=1.9⟧ cp, ⟦h=50⟧ ft, ⟦\\phi=0.19⟧, ⟦c_t=3.2\\times10^{-5}⟧ 1/psi, ⟦r_w=0.3⟧ ft) and was shut in at ⟦p_{wf}=${f1(pw)}⟧ psia. On the log–log buildup plot the derivative on equivalent time is flat at about ⟦${f1(lv)}⟧ psi for ⟦\\Delta t⟧ from ${f1(R.t1)} to ${f0(R.t2)} hr. The Horner line through that window reads ⟦p_{1hr}=${f1(p1)}⟧ psia at ⟦\\Delta t=1⟧ hr. Find the Horner slope, the permeability and the skin.</p>`,
 inputs:[IN(`Horner slope (psi/cycle)`,m,0.01),IN(`Permeability (md)`,k,0.01),IN(`Skin`,S,0.03)],
 steps:[`In radial flow the derivative on equivalent time is the slope per natural log, so ⟦m=2.303\\times${f1(lv)}=${f2(m)}⟧ psi/cycle.`,`⟦k=162.6qB\\mu/(mh)=162.6\\times409\\times1.35\\times1.9/(${f2(m)}\\times50)=${f1(k)}⟧ md.`,`⟦S=1.151[(p_{1hr}-p_{wf})/m-\\log(k/\\phi\\mu c_tr_w^2)+3.2275]=1.151[(${f1(p1)}-${f1(pw)})/${f2(m)}-\\log(${f1(k)}/(0.19\\times1.9\\times3.2\\times10^{-5}\\times0.3^2))+3.2275]=${f2(S)}⟧.`],
 tip:`Lab 9 gives the same values when you press "Snap to radial flow". Try the window that includes the late bend and watch the slope fall and k rise.`};}
{const xf=150,rw=0.3,Sg=-Math.log(xf/(2.015*rw)),re=xf/2.015,F=1000/(0.2*xf);
WK.wFrac={mod:'m9',title:`Example 9: Fracture skin and conductivity`,
 given:`<p>A fracture with half-length ⟦x_f=${xf}⟧ ft and conductivity ⟦k_fw_f=1{,}000⟧ md·ft in a rock with ⟦k=0.2⟧ md. The wellbore radius is ⟦r_w=${rw}⟧ ft. Treat it as infinite conductivity. Find the geometrical skin and the dimensionless conductivity.</p>`,
 inputs:[IN(`Geometrical skin S_G`,Sg,0.02),IN(`Dimensionless conductivity F_CD`,F,0.01)],
 steps:[`⟦S_G=-\\ln[x_f/(2.015r_w)]=-\\ln(${xf}/${(2.015*rw).toFixed(4)})=${f2(Sg)}⟧.`,`Equivalent radius ⟦r_{we}=x_f/2.015=${f1(re)}⟧ ft.`,`⟦F_{CD}=k_fw_f/(kx_f)=1000/(0.2\\times150)=${f1(F)}⟧, above 30, so the infinite-conductivity assumption holds.`],
 tip:`A skin of ${f1(Sg)} makes this well behave as if it had a radius of ${f0(re)} ft.`};}
{const w=0.02,sep=0.5*Math.log(1/w),pr=2400,wf=800,d=(mOfP(pr)-mOfP(wf))/1e6;
WK.wDual={mod:'m10',title:`Example 10: Dual-porosity offset and gas pseudopressure`,
 given:`<p>A naturally fractured reservoir has ⟦\\omega=${w}⟧. Find the separation between its two semilog lines in dimensionless pressure. A gas well at ⟦p_r=2{,}400⟧ psia flows at ⟦p_{wf}=800⟧ psia. Using the pseudopressure table of the lab, find ⟦m(p_r)-m(p_{wf})⟧.</p>`,
 inputs:[IN(`Separation ½ ln(1/ω)`,sep,0.02),IN(`Pseudopressure difference (10⁶ psi²/cP)`,d,0.02)],
 steps:[`⟦\\tfrac12\\ln(1/0.02)=${f3(sep)}⟧.`,`Integrate ⟦2p/(\\mu z)⟧ numerically over the table: ⟦m(2400)=${f1(mOfP(2400)/1e6)}\\times10^6⟧.`,`⟦m(800)=${f1(mOfP(800)/1e6)}\\times10^6⟧, so the difference is ⟦${f1(d)}\\times10^6⟧ psi²/cP.`],
 tip:`In Lab 12 the p² and pressure forms are off by a few percent for this drawdown.`};}
{const J=1.0,pr=3500,pb=2500,pw=1000,qb=J*(pr-pb),qm=qb+J*pb/1.8,q=iprRate(pr,pb,J,pw);
WK.wIPR={mod:'m11',title:`Example 11: Composite IPR`,
 given:`<p>An oil well has ⟦PI=${J}⟧ STB/D/psi above the bubble point, ⟦\\bar p_r=${pr}⟧ psia and ⟦p_b=${pb}⟧ psia. Find the rate at the bubble point, the maximum rate, and the rate at ⟦p_{wf}=${pw}⟧ psia.</p>`,
 inputs:[IN(`Rate at p_b (STB/D)`,qb,0.005),IN(`Maximum rate q_max (STB/D)`,qm,0.01),IN(`Rate at 1,000 psia (STB/D)`,q,0.01)],
 steps:[`⟦q_b=PI(\\bar p_r-p_b)=${f0(qb)}⟧ STB/D.`,`⟦q_{max}=q_b+PI\\,p_b/1.8=${f0(qb)}+${f0(J*pb/1.8)}=${f0(qm)}⟧ STB/D.`,`⟦q=q_b+(PI\\,p_b/1.8)[1-0.2(1000/2500)-0.8(1000/2500)^2]=${f0(qb)}+${f0(J*pb/1.8)}\\times0.792=${f0(q)}⟧ STB/D.`],
 tip:`A straight line would predict ${f0(J*(pr-pw))} STB/D at 1,000 psia, so ignoring the bubble point overstates the rate by ${f0(J*(pr-pw)-q)} STB/D.`};}
{const re=1200,h=45,phi=0.17,PV=Math.PI*re*re*h*phi/5.615,dp=1800,ct=1.1e-5,B=1.3,N=PV*ct*dp/B,qi=500,D=0.0025,q=qi*Math.exp(-D*400);
WK.wRTA={mod:'m12',title:`Example 12: How much can the well deliver?`,
 given:`<p>A well at constant bottomhole pressure drains a circle of radius ⟦r_e=${re}⟧ ft with ⟦h=${h}⟧ ft, ⟦\\phi=${phi}⟧, ⟦c_t=1.1\\times10^{-5}⟧ psi⁻¹ and ⟦B=${B}⟧. The drawdown is ⟦${dp}⟧ psi. Find the producible oil. Late in life the rate falls exponentially from ⟦q_i=${qi}⟧ STB/D at ⟦D=${D}⟧ per day: what is the rate after 400 days?</p>`,
 inputs:[IN(`Producible oil N (STB)`,N,0.01),IN(`Rate after 400 days (STB/D)`,q,0.01)],
 steps:[`⟦V_p=\\pi r_e^2h\\phi/5.615=${f0(PV)}⟧ bbl.`,`⟦N=c_tV_p\\Delta p/B=1.1\\times10^{-5}\\times${f0(PV)}\\times1800/1.3=${f0(N)}⟧ STB.`,`⟦q=q_ie^{-Dt}=500\\,e^{-0.0025\\times400}=${f1(q)}⟧ STB/D.`],
 tip:`The exponential decline is the late part of the curve in Lab 15, after the boundary has been felt.`};}
