"""Decline-curve analysis workflow for one well: free and forced hyperbolic fits,
forecast to the economic limit, a hybrid decline with a minimum decline rate,
reserves at a chosen date and producing life.

Usage (from this folder):  python dcahw.py [dcahw_input.txt]
The input file names the monthly production table (columns month, oil_bbl) and
gives the economic limit, the minimum decline and the reserves date.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

SPEC = {
    'data_file': Param('monthly production table (month Mon-YY, oil_bbl)', 'dcahw_data.txt', kind=str),
    'qel': Param('economic limit, BOPD', 5.0, min=0),
    'min_decline': Param('minimum effective decline for the hybrid forecast, fraction per year', 0.10, min=0, max=0.99),
    'reserves_date': Param('date for the reserves estimate, YYYY-MM-DD', '2018-01-01', kind=str),
}
_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('dcahw_input.txt')
try:
    _in = read_parameters(_path, SPEC)
    _tab = read_table(_path.parent / _in['data_file'], ['month', 'oil_bbl'], text=['month'])
except InputError as e:
    sys.exit(f"Input error: {e}")
df = pd.DataFrame({'Month': _tab['month'], 'BBL': _tab['oil_bbl']})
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
qel = _in['qel']
t_econ = time_to_econ_limit(qi, Di, b, qel)

# --- (7) MINIMUM EFFECTIVE DECLINE 10%/yr ---
a_min        = _in['min_decline']
Dmin_yr      = -np.log(1 - a_min)          # 0.10536 /yr
Dmin_day     = Dmin_yr / 365.25            # 2.884e-4 /day
t_switch     = (Di / Dmin_day - 1) / (b * Di)
q_switch     = hyperbolic_decline(t_switch, qi, Di, b)
t_after      = time_to_econ_limit(q_switch, Dmin_day, 0, qel)
life_hyp     = t_econ / 365.25
life_hyb     = (t_switch + t_after) / 365.25

# --- (6,8) RESERVES AS OF 1/1/2018 ---
cutoff   = pd.to_datetime(_in["reserves_date"])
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
print(f"Reserves {cutoff:%m/%d/%Y} (hyperbolic) : {res_hyp:,.0f} BBL")
print(f"Reserves {cutoff:%m/%d/%Y} (hybrid {a_min:.0%}) : {res_hyb:,.0f} BBL")
print(f"t_switch={t_switch/365.25:.2f} yr, q_switch={q_switch:.1f} BOPD")
print(f"Producing life: hyperbolic={life_hyp:.1f} yr, hybrid={life_hyb:.1f} yr")