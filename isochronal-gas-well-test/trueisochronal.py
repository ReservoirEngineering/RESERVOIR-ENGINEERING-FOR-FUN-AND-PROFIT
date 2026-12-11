import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt

# =============================================================================
# INPUT
# =============================================================================

def read_isochron_data(filename):
    with open(filename,'r') as f:
        lines=[l.strip() for l in f.readlines() if l.strip()]

    p={
        'p_i':float(lines[0]),
        'k':float(lines[1]),
        'h':float(lines[2]),
        'phi':float(lines[3]),
        'S_w':float(lines[4]),
        'T_F':float(lines[5]),
        'skin':float(lines[6]),
        'r_e':float(lines[7]),
        'r_w':float(lines[8]),
        'q1':float(lines[9]),
        'q2':float(lines[10]),
        'q3':float(lines[11]),
        'q4':float(lines[12]),
        'q5':float(lines[13]),
        't1':float(lines[14]),
        't2':float(lines[15])
    }

    p['T_R']=p['T_F']+460
    p['S_g']=1-p['S_w']
    return p


def read_pvt_data(filename):
    d=np.loadtxt(filename)
    return {'p':d[:,0],'z':d[:,1],'mu':d[:,2]}


# =============================================================================
# PVT
# =============================================================================

def build_interpolators(pvt):
    z=interpolate.interp1d(pvt['p'],pvt['z'],fill_value='extrapolate')
    mu=interpolate.interp1d(pvt['p'],pvt['mu'],fill_value='extrapolate')
    return z,mu


def build_pseudopressure(pvt,z,mu):
    p=np.linspace(pvt['p'].min(),pvt['p'].max(),4000)
    integrand=2*p/(mu(p)*z(p))
    m=np.zeros_like(p)
    m[1:]=np.cumsum(0.5*(integrand[1:]+integrand[:-1])*(p[1:]-p[:-1]))
    return interpolate.interp1d(p,m,fill_value='extrapolate'), \
           interpolate.interp1d(m,p,fill_value='extrapolate')


# =============================================================================
# COMPRESSIBILITY
# =============================================================================

def total_compressibility(params,z):
    """c_t = S_g*c_g at the initial pressure, with c_g = 1/p - (1/z)(dz/dp) from the z table.

    Water and formation compressibility are neglected, as in isochron.py's default.
    """
    p=params['p_i']; h=1.0
    dzdp=(z(p+h)-z(p-h))/(2*h)
    cg=1.0/p-dzdp/z(p)
    return params['S_g']*cg


# =============================================================================
# SUPERPOSITION
# =============================================================================

def delta_m(t,rate_changes,params,mu,ct):
    if t<=0:
        return 0

    T=params['T_R']; k=params['k']; h=params['h']
    phi=params['phi']; rw=params['r_w']; skin=params['skin']

    coeff=1422*T/(k*h)
    conv=0.0002637*k/(phi*mu*ct*rw**2)

    dm=0
    for tj,dq in rate_changes:
        dt=t-tj
        if dt>1e-6:
            tD=conv*dt
            F=0.5*(np.log(tD)+0.80907)+skin   # Eq.: pD = 0.5*(ln tD + 0.80907) + s
            dm+=dq*F

    return coeff*dm


def current_rate(t,rate_changes):
    q=0
    for tj,dq in rate_changes:
        if t>=tj:
            q+=dq
    return q


# =============================================================================
# TRUE ISOCHRONAL SCHEDULE
# =============================================================================

def build_schedule(params,m_of_p,p_of_m,z,mu):

    p_i=params['p_i']
    m_i=m_of_p(p_i)

    mu0=mu(p_i)
    ct=total_compressibility(params,z)

    t1=params['t1']
    rates=[params['q1'],params['q2'],
           params['q3'],params['q4']]

    rate_changes=[]
    t=0

    key_times=[]
    key_pressures=[]

    for i,q in enumerate(rates):

        rate_changes.append((t,q))
        t+=t1

        dm=delta_m(t,rate_changes,params,mu0,ct)
        pwf=p_of_m(m_i-dm)

        key_times.append(t)
        key_pressures.append(pwf)

        if i<3:
            rate_changes.append((t,-q))
            drawdown=p_i-pwf
            target=p_i-0.02*drawdown

            while True:
                dm=delta_m(t,rate_changes,params,mu0,ct)
                pws=p_of_m(m_i-dm)
                if pws>=target:
                    break
                t+=0.1

    rate_changes.append((t,params['q5']-params['q4']))
    t+=params['t2']

    dm=delta_m(t,rate_changes,params,mu0,ct)
    key_times.append(t)
    key_pressures.append(p_of_m(m_i-dm))

    return rate_changes,t,key_times,key_pressures


# =============================================================================
# SIMULATION
# =============================================================================

def run_simulation(params,pvt):

    z,mu=build_interpolators(pvt)
    m_of_p,p_of_m=build_pseudopressure(pvt,z,mu)

    rate_changes,t_end,key_times,key_pressures= \
        build_schedule(params,m_of_p,p_of_m,z,mu)

    t=np.arange(0,t_end+0.1,0.1)
    p=np.zeros_like(t)
    q=np.zeros_like(t)

    p_i=params['p_i']
    m_i=m_of_p(p_i)
    mu0=mu(p_i)
    ct=total_compressibility(params,z)

    for i,time in enumerate(t):
        dm=delta_m(time,rate_changes,params,mu0,ct)
        p[i]=min(p_of_m(m_i-dm),p_i)
        q[i]=current_rate(time,rate_changes)

    return t,p,q,key_times,key_pressures


# =============================================================================
# DELIVERABILITY
# =============================================================================

def deliverability(params,key_pressures):

    p_i=params['p_i']
    q=[params['q1'],params['q2'],
       params['q3'],params['q4'],params['q5']]

    dp2_1=p_i**2-key_pressures[0]**2
    dp2_4=p_i**2-key_pressures[3]**2

    n=np.log(q[3]/q[0])/np.log(dp2_4/dp2_1)
    n=np.clip(n,0.5,1.0)

    C=q[0]/(dp2_1**n)

    dp2_ext=p_i**2-key_pressures[4]**2
    C_new=q[4]/(dp2_ext**n)

    p_sc=14.7
    AOF_new=C_new*(p_i**2-p_sc**2)**n

    return n,C,C_new,AOF_new


# =============================================================================
# OUTPUT
# =============================================================================

def write_results(filename,t,q,p,n,C,C_new,AOF):
    with open(filename,'w') as f:
        f.write("t_hr,q_MscfD,p_psi,n,C,C_new,AOF\n")
        f.write(f"# n={n:.6f}, C={C:.6e}, C_new={C_new:.6e}, AOF={AOF:.2f}\n")
        for ti,qi,pi in zip(t,q,p):
            f.write(f"{ti:.2f},{qi:.2f},{pi:.2f},{n:.6f},{C:.6e},{C_new:.6e},{AOF:.2f}\n")


# =============================================================================
# PLOTTING
# =============================================================================

def plot_all(t,p,q,key_times,key_pressures,
             params,n,C,C_new,AOF):

    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,8),sharex=True)

    ax1.plot(t,p,'b')
    ax1.axhline(params['p_i'],color='r',linestyle='--')

    for tk,pk in zip(key_times,key_pressures):
        ax1.plot(tk,pk,'ro')
        ax1.text(tk,pk+5,f"{pk:.0f}",fontsize=9)

    ax1.set_ylabel("Pwf (psi)")
    ax1.grid()

    ax2.step(t,q,where='post')
    ax2.set_ylabel("Rate (Mscf/D)")
    ax2.set_xlabel("Time (hr)")
    ax2.grid()

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8,8))

    p_i=params['p_i']
    q_iso=[params['q1'],params['q2'],
           params['q3'],params['q4']]
    dp2=[p_i**2-k**2 for k in key_pressures[:4]]

    plt.loglog(q_iso,dp2,'bo')
    q_line=np.logspace(2,4,100)
    plt.loglog(q_line,(q_line/C)**(1/n),'b-')

    dp2_ext=p_i**2-key_pressures[4]**2
    plt.loglog(params['q5'],dp2_ext,'rs')
    plt.loglog(q_line,(q_line/C_new)**(1/n),'r--')

    plt.loglog(AOF,
               p_i**2-14.7**2,
               marker='*',
               markersize=14,
               color='k')

    plt.text(AOF*0.85,
             (p_i**2-14.7**2)*0.9,
             f"AOF={AOF:.0f}",
             fontsize=10,
             ha='right')

    plt.xlabel("q (Mscf/D)")
    plt.ylabel("Pi^2 - Pwf^2")
    plt.grid(True,which="both")
    plt.gca().set_aspect('equal','box')
    plt.show()


# =============================================================================
# MAIN
# =============================================================================

def main():

    params=read_isochron_data("trueisochron.dat")
    pvt=read_pvt_data("../pvt-and-fluid-properties/muz.dat")

    t,p,q,key_times,key_pressures=run_simulation(params,pvt)
    n,C,C_new,AOF=deliverability(params,key_pressures)

    plot_all(t,p,q,key_times,key_pressures,
             params,n,C,C_new,AOF)

    write_results("isochron_results.csv",
                  t,q,p,n,C,C_new,AOF)

    print("\nCorrected TRUE ISOCHRONAL COMPLETE")
    print(f"n = {n:.4f}")
    print(f"C = {C_new:.6e}")
    print(f"AOF = {AOF:.0f} Mscf/D")


if __name__=="__main__":
    main()
