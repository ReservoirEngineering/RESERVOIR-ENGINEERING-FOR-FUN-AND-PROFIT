"""Fits seven decline-curve models to monthly production data and forecasts each
to a chosen date: exponential, harmonic, hyperbolic, power-law exponential,
stretched exponential, Duong and logistic growth.

Usage (from this folder):  python compare.py [compare_input.txt]
The input file names the monthly rate table (columns month, rate_bopd), the
smallest rate used in the fits and the forecast end date. Writes
compare_production.png and compare_forecast.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, differential_evolution
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

SPEC = {
    'data_file': Param('monthly rate table (month Mon-YY, rate_bopd)', 'compare_data.txt', kind=str),
    'min_rate': Param('rates at or below this are left out of the fits, BOPD', 1.0, min=0),
    'forecast_end': Param('forecast end date, YYYY-MM-DD', '2029-12-31', kind=str),
}
_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('compare_input.txt')
try:
    _in = read_parameters(_path, SPEC)
    _tab = read_table(_path.parent / _in['data_file'], ['month', 'rate_bopd'], text=['month'])
except InputError as e:
    sys.exit(f"Input error: {e}")
df = pd.DataFrame({'Date': _tab['month'], 'Rate_BOPD': _tab['rate_bopd']})
df['Date'] = pd.to_datetime(df['Date'], format='%b-%y')
df = df.sort_values('Date')
df['Time_months'] = (df['Date'] - df['Date'].iloc[0]).dt.days / 30.44

# Filter data for fitting (remove zero and very low values)
df_fit = df[df['Rate_BOPD'] > _in['min_rate']].copy()

# Calculate forecast end time (Dec 31, 2029)
forecast_end = pd.to_datetime(_in['forecast_end'])
max_time = (forecast_end - df['Date'].iloc[0]).days / 30.44

# Define decline curve models
def exponential_decline(t, qi, Di):
    """Exponential decline: q(t) = qi * exp(-Di * t)"""
    return qi * np.exp(-Di * t)

def harmonic_decline(t, qi, Di):
    """Harmonic decline: q(t) = qi / (1 + Di * t)"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = qi / (1 + Di * t)
        return np.where(np.isfinite(result), result, 1e-10)

def hyperbolic_decline(t, qi, Di, b):
    """Hyperbolic decline: q(t) = qi / (1 + b * Di * t)^(1/b)"""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        denominator = 1 + b * Di * t
        denominator = np.maximum(denominator, 1e-10)  # Avoid division by zero
        result = qi / (denominator**(1/np.maximum(b, 1e-10)))
        return np.where(np.isfinite(result), result, 1e-10)

def power_law_exponential(t, qi, Di, n):
    """Power-law exponential: q(t) = qi * exp(-Di * t^n)"""
    return qi * np.exp(-Di * np.power(np.maximum(t, 0), n))

def stretched_exponential(t, qi, tau, n):
    """Stretched exponential: q(t) = qi * exp(-(t/tau)^n)"""
    return qi * np.exp(-np.power(np.maximum(t, 0)/tau, n))

def duong_model(t, q1, m, a):
    """Duong (2011) model: q(t) = q1 * t^(-m) * exp[ a/(1-m) * (t^(1-m) - 1) ]

    t in months (q1 is the rate at t = 1 month); m > 1 for most shale wells.
    """
    t_safe = np.maximum(t, 0.1)  # avoid zero time
    m_safe = np.where(np.isclose(m, 1.0), 1.0 + 1e-9, m)
    return q1 * t_safe**(-m_safe) * np.exp(a / (1.0 - m_safe) * (t_safe**(1.0 - m_safe) - 1.0))

def logistic_growth_rate(t, K, n_lgm, a_lgm):
    """Logistic growth rate: q(t) = K * n_lgm * a_lgm * t^(n_lgm-1) / (a_lgm + t^n_lgm)^2"""
    t_safe = np.maximum(t, 0.1)
    numerator = K * n_lgm * a_lgm * np.power(t_safe, n_lgm - 1)
    denominator = np.power(a_lgm + np.power(t_safe, n_lgm), 2)
    return numerator / denominator

# Fitting function with bounds and error handling
def fit_model(func, t_data, q_data, param_names, initial_guess, bounds):
    """Generic function to fit decline curve models"""
    try:
        if bounds:
            popt, pcov = curve_fit(func, t_data, q_data, p0=initial_guess, 
                                 bounds=bounds, maxfev=10000)
        else:
            popt, pcov = curve_fit(func, t_data, q_data, p0=initial_guess, maxfev=10000)
        
        # Calculate R-squared
        y_pred = func(t_data, *popt)
        ss_res = np.sum((q_data - y_pred) ** 2)
        ss_tot = np.sum((q_data - np.mean(q_data)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        return popt, r_squared, True
    except Exception as e:
        print(f"Fitting failed: {e}")
        return None, 0, False

# Fit all models
results = {}
t_data = df_fit['Time_months'].values
q_data = df_fit['Rate_BOPD'].values

qi_guess = np.max(q_data)

# 1. Exponential Decline (b=0)
popt, r2, success = fit_model(exponential_decline, t_data, q_data, 
                             ['qi', 'Di'], [qi_guess, 0.05], 
                             ([0, 0], [np.inf, 1]))
if success:
    results['Exponential'] = {'params': popt, 'r2': r2, 'func': exponential_decline, 'param_names': ['qi', 'Di']}

# 2. Harmonic Decline (b=1)
popt, r2, success = fit_model(harmonic_decline, t_data, q_data, 
                             ['qi', 'Di'], [qi_guess, 0.01], 
                             ([0, 0], [np.inf, 1]))
if success:
    results['Harmonic'] = {'params': popt, 'r2': r2, 'func': harmonic_decline, 'param_names': ['qi', 'Di']}

# 3. Hyperbolic Decline
popt, r2, success = fit_model(hyperbolic_decline, t_data, q_data,
                             ['qi', 'Di', 'b'], [qi_guess, 0.01, 0.5],
                             ([0, 0, 0.01], [np.inf, 1, 1.99]))
if success:
    results['Hyperbolic'] = {'params': popt, 'r2': r2, 'func': hyperbolic_decline, 'param_names': ['qi', 'Di', 'b']}

# 4. Power-law Exponential
popt, r2, success = fit_model(power_law_exponential, t_data, q_data,
                             ['qi', 'Di', 'n'], [qi_guess, 0.001, 0.8],
                             ([0, 0, 0.1], [np.inf, 1, 2]))
if success:
    results['Power-Law Exp'] = {'params': popt, 'r2': r2, 'func': power_law_exponential, 'param_names': ['qi', 'Di', 'n']}

# 5. Stretched Exponential
popt, r2, success = fit_model(stretched_exponential, t_data, q_data,
                             ['qi', 'tau', 'n'], [qi_guess, 50, 0.5],
                             ([0, 1, 0.1], [np.inf, 500, 2]))
if success:
    results['Stretched Exp'] = {'params': popt, 'r2': r2, 'func': stretched_exponential, 'param_names': ['qi', 'tau', 'n']}

# 6. Duong Model
popt, r2, success = fit_model(duong_model, t_data, q_data,
                             ['q1', 'm', 'a'], [qi_guess, 1.0, 0.1],
                             ([0, 0.1, 0], [np.inf, 3, 1]))
if success:
    results['Duong'] = {'params': popt, 'r2': r2, 'func': duong_model, 'param_names': ['q1', 'm', 'a']}

# 7. Logistic Growth
popt, r2, success = fit_model(logistic_growth_rate, t_data, q_data,
                             ['K', 'n_lgm', 'a_lgm'], [100000, 1.2, 20],
                             ([1000, 0.5, 1], [1000000, 3, 200]))
if success:
    results['Logistic Growth'] = {'params': popt, 'r2': r2, 'func': logistic_growth_rate, 'param_names': ['K', 'n_lgm', 'a_lgm']}

# Print detailed results
print("DECLINE CURVE ANALYSIS RESULTS")
print("="*100)
print()

for model_name, result in results.items():
    params = result['params']
    param_names = result['param_names']
    r2 = result['r2']
    
    print(f"{model_name.upper()} DECLINE:")
    print("-" * 50)
    for i, (name, value) in enumerate(zip(param_names, params)):
        if name == 'qi' or name == 'q1':
            print(f"  {name:<10} = {value:>8.2f} BOPD")
        elif name == 'Di':
            print(f"  {name:<10} = {value:>8.4f} 1/month")
        elif name == 'b':
            print(f"  {name:<10} = {value:>8.4f} (dimensionless)")
        elif name == 'n' or name == 'n_lgm':
            print(f"  {name:<10} = {value:>8.4f} (dimensionless)")
        elif name == 'tau':
            print(f"  {name:<10} = {value:>8.2f} months")
        elif name == 'm':
            print(f"  {name:<10} = {value:>8.4f} (dimensionless)")
        elif name == 'a' or name == 'a_lgm':
            print(f"  {name:<10} = {value:>8.4f} (dimensionless)")
        elif name == 'K':
            print(f"  {name:<10} = {value:>8.0f} (capacity)")
        else:
            print(f"  {name:<10} = {value:>8.4f}")
    
    print(f"  R²         = {r2:>8.4f}")
    print()

# Summary table for LaTeX
print("SUMMARY TABLE FOR LATEX")
print("="*80)
print(f"{'Model':<15} {'qi/q1':<10} {'Di':<10} {'b/n/m':<10} {'tau/a/K':<12} {'R²':<8}")
print("-"*80)

for model_name, result in results.items():
    params = result['params']
    param_names = result['param_names']
    
    # Format parameters based on model
    p1 = f"{params[0]:.1f}" if len(params) > 0 else ""
    p2 = f"{params[1]:.4f}" if len(params) > 1 else ""
    p3 = f"{params[2]:.4f}" if len(params) > 2 else ""
    p4 = ""
    
    if model_name == 'Logistic Growth' and len(params) > 2:
        p4 = f"{params[0]:.0f}"  # K value
        p1 = ""  # Clear qi column for logistic
    
    print(f"{model_name:<15} {p1:<10} {p2:<10} {p3:<10} {p4:<12} {result['r2']:.4f}")

# Create time arrays for plotting
t_prod = np.linspace(0, df['Time_months'].max(), 200)
t_forecast = np.linspace(0, max_time, 500)

# Define line styles for black and white plot
line_styles = ['-', '--', '-.', ':', '-', '--', '-.']
colors = ['black'] * 7

# Plot 1: Production period only
plt.figure(figsize=(12, 8))
plt.semilogy(df['Time_months'], np.maximum(df['Rate_BOPD'], 1), 'ko', 
             markersize=4, label='Actual Data', alpha=0.7)

for i, (model_name, result) in enumerate(results.items()):
    q_pred = result['func'](t_prod, *result['params'])
    q_pred = np.maximum(q_pred, 1)
    plt.semilogy(t_prod, q_pred, color=colors[i], linestyle=line_styles[i], 
                linewidth=2, label=f"{model_name} (R²={result['r2']:.3f})")

plt.xlabel('Time (months)', fontsize=12)
plt.ylabel('Oil Rate (BOPD)', fontsize=12)
plt.title('Decline Curve Analysis - Production Period', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=9)
plt.ylim(1, None)
plt.xlim(0, df['Time_months'].max() * 1.1)
plt.tight_layout()
plt.savefig('compare_production.png', dpi=150)

# Plot 2: Full forecast period
plt.figure(figsize=(14, 8))
plt.semilogy(df['Time_months'], np.maximum(df['Rate_BOPD'], 1), 'ko', 
             markersize=4, label='Actual Data', alpha=0.7)

for i, (model_name, result) in enumerate(results.items()):
    q_pred = result['func'](t_forecast, *result['params'])
    q_pred = np.maximum(q_pred, 1)
    plt.semilogy(t_forecast, q_pred, color=colors[i], linestyle=line_styles[i], 
                linewidth=2, label=f"{model_name} (R²={result['r2']:.3f})")

# Add vertical line at end of production data
plt.axvline(x=df['Time_months'].max(), color='red', linestyle=':', alpha=0.7, 
            label='End of Production Data')

plt.xlabel('Time (months)', fontsize=12)
plt.ylabel('Oil Rate (BOPD)', fontsize=12)
plt.title(f'Decline Curve Analysis - Full Forecast to {forecast_end:%b %Y}', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=9)
plt.ylim(1, None)
plt.xlim(0, max_time)
plt.tight_layout()
plt.savefig('compare_forecast.png', dpi=150)
print('Wrote compare_production.png and compare_forecast.png')
