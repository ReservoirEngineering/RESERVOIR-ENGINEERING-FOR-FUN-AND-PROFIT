import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- DATA INPUT ---
data = [
    ['Mar-16', 49579], ['Apr-16', 40280], ['May-16', 36570], ['Jun-16', 32597],
    ['Jul-16', 28208], ['Aug-16', 27316], ['Sep-16', 23326], ['Oct-16', 22268],
    ['Nov-16', 19102], ['Dec-16', 18497], ['Jan-17', 17325], ['Feb-17', 14863],
    ['Mar-17', 14110], ['Apr-17', 13384], ['May-17', 12807], ['Jun-17', 11062],
    ['Jul-17', 10754], ['Aug-17', 10712], ['Sep-17', 11214]
]
df = pd.DataFrame(data, columns=['Month', 'BBL'])
df['Date'] = pd.to_datetime('01-' + df['Month'], format='%d-%b-%y')
# days in each PRODUCING month (current month length, not the diff lag)
df['Days'] = df['Date'].dt.days_in_month
df['q_BOPD'] = df['BBL'] / df['Days']
df['Np'] = df['BBL'].cumsum()
df['Time_days'] = (df['Date'] - df['Date'].iloc[0]).dt.days

# --- DECLINE EQUATIONS ---
def hyperbolic_decline(t, qi, Di, b):
    t = np.asarray(t, dtype=float)
    if np.isclose(b, 0):
        return qi * np.exp(-Di * t)
    return qi / (1 + b * Di * t)**(1.0 / b)

def cum_hyperbolic(qi, Di, b, t1, t2):
    """Cumulative production between times t1 and t2 (consistent units)."""
    t1 = np.asarray(t1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    if np.isclose(b, 0):
        return (qi / Di) * (np.exp(-Di * t1) - np.exp(-Di * t2))
    elif np.isclose(b, 1):
        return (qi / Di) * np.log((1 + Di * t2) / (1 + Di * t1))
    else:
        e = -(1.0 - b) / b                      # CORRECT exponent (negative)
        return (qi / (Di * (1.0 - b))) * \
               ((1 + b*Di*t1)**e - (1 + b*Di*t2)**e)   # q(t1) >= q(t2)

def time_to_econ_limit(q_start, D, b, qel):
    if np.isclose(b, 0):
        return np.log(q_start / qel) / D
    return ((q_start / qel)**b - 1) / (b * D)

# --- (3) FREE BEST-FIT HYPERBOLIC ---
t_fit = df['Time_days'].values.astype(float)
q_fit = df['q_BOPD'].values.astype(float)
p0     = [q_fit[0], 1e-3, 1.0]
bounds = ([0, 0, 0], [np.inf, 1, 3])
(qi, Di, b), _ = curve_fit(hyperbolic_decline, t_fit, q_fit, p0, bounds=bounds)

# --- (4) FORCED FIT THROUGH LAST DATA POINT ---
t_last, q_last = t_fit[-1], q_fit[-1]
def hyp_forced(t, Di, b):
    qi_f = q_last * (1 + b*Di*t_last)**(1.0/b)
    return qi_f / (1 + b*Di*t)**(1.0/b)
(Dif, bf), _ = curve_fit(hyp_forced, t_fit, q_fit, [Di, b],
                         bounds=([0, 0.01], [1, 3]))
qif = q_last * (1 + bf*Dif*t_last)**(1.0/bf)

# --- (5) FORECAST TO ECONOMIC LIMIT (preferred = free fit) ---
qel = 5.0
t_econ = time_to_econ_limit(qi, Di, b, qel)

# --- (7) MINIMUM EFFECTIVE DECLINE 10%/yr ---
a_min        = 0.10
Dmin_yr      = -np.log(1 - a_min)          # 0.10536 /yr
Dmin_day     = Dmin_yr / 365.25            # 2.884e-4 /day
t_switch     = (Di / Dmin_day - 1) / (b * Di)
q_switch     = hyperbolic_decline(t_switch, qi, Di, b)
t_after      = time_to_econ_limit(q_switch, Dmin_day, 0, qel)
life_hyp     = t_econ / 365.25
life_hyb     = (t_switch + t_after) / 365.25

# --- (6,8) RESERVES AS OF 1/1/2018 ---
cutoff   = pd.to_datetime("2018-01-01")
t_cut    = (cutoff - df['Date'].iloc[0]).days
Np_data  = df.loc[df['Date'] <= cutoff, 'BBL'].sum()

# best-fit hyperbolic reserves (cutoff -> econ limit)
res_hyp  = cum_hyperbolic(qi, Di, b, t_cut, t_econ)

# hybrid reserves (cutoff is before switch -> hyperbolic part + exponential tail)
res_hyb  = cum_hyperbolic(qi, Di, b, t_cut, t_switch) \
         + (q_switch - qel) / Dmin_day      # exponential cum, switch -> qel

# --- OUTPUT ---
print(f"Free fit:   qi={qi:.1f} BOPD, Di={Di*365.25:.3f}/yr, b={b:.3f}")
print(f"Forced fit: qi={qif:.1f} BOPD, Di={Dif*365.25:.3f}/yr, b={bf:.3f}")
print(f"Cum through last data point      : {Np_data:,.0f} BBL")
print(f"Reserves 1/1/2018  (hyperbolic)  : {res_hyp:,.0f} BBL")
print(f"Reserves 1/1/2018  (hybrid 10%)  : {res_hyb:,.0f} BBL")
print(f"t_switch={t_switch/365.25:.2f} yr, q_switch={q_switch:.1f} BOPD")
print(f"Producing life: hyperbolic={life_hyp:.1f} yr, hybrid={life_hyb:.1f} yr")