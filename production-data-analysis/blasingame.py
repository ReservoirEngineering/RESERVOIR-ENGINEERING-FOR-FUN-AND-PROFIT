#!/usr/bin/env python3
import sys
from pathlib import Path
from types import SimpleNamespace
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----------------------------
# Data reading and preparation
# ----------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

def read_and_prepare(path,
                     time_col='Time (Days)',
                     oil_col='Oil Volume',
                     water_col='Water Volume',
                     gas_col='Gas Volume',
                     pwf_col='Calculated Sandface Pressure',
                     cum_oil_col=None,
                     cum_gas_col=None):
    """
    Reads a CSV/flat file with two header rows (names, units) and arbitrary delimiter.
    - Auto-detects delimiter.
    - Strips whitespace in column names.
    - Ignores the units row (dropped because we coerce to numeric and then drop NaNs on time/pwf).
    - Fills missing oil/water/gas with zeros if columns are absent or values are blank.
    """
    # Auto-detect delimiter, handle units row implicitly, allow spaces/tabs/commas
    df = pd.read_csv(path, sep=None, engine='python', skip_blank_lines=True)
    df.columns = [str(c).strip() for c in df.columns]

    out = pd.DataFrame()

    # Validate required columns
    if time_col not in df.columns:
        raise ValueError(f"Column '{time_col}' not found in {path}. Got columns: {list(df.columns)}")
    if pwf_col not in df.columns:
        raise ValueError(f"Column '{pwf_col}' not found in {path}. Got columns: {list(df.columns)}")

    # Required numeric fields
    out['time'] = pd.to_numeric(df[time_col], errors='coerce')
    out['pwf']  = pd.to_numeric(df[pwf_col], errors='coerce')

    # Rates (handle missing columns or blanks as 0)
    if oil_col in df.columns:
        out['q_oil'] = pd.to_numeric(df[oil_col], errors='coerce').fillna(0.0)
    else:
        out['q_oil'] = 0.0

    if water_col in df.columns:
        out['q_water'] = pd.to_numeric(df[water_col], errors='coerce').fillna(0.0)
    else:
        out['q_water'] = 0.0

    if gas_col in df.columns:
        out['q_gas'] = pd.to_numeric(df[gas_col], errors='coerce').fillna(0.0)
    else:
        out['q_gas'] = 0.0

    # Optional cumulative columns (used only if --use-cumulative is enabled)
    if cum_oil_col and (cum_oil_col in df.columns):
        out['Nc_oil'] = pd.to_numeric(df[cum_oil_col], errors='coerce')
    if cum_gas_col and (cum_gas_col in df.columns):
        out['Nc_gas'] = pd.to_numeric(df[cum_gas_col], errors='coerce')

    # Drop the units row and any non-data rows (NaN time or NaN pwf)
    out = out.dropna(subset=['time', 'pwf']).sort_values('time').reset_index(drop=True)

    # Compute dt and clean
    out['dt'] = out['time'].diff()
    if out['dt'].iloc[1:6].notna().any():
        median_dt = out['dt'].iloc[1:6].median()
    else:
        median_dt = out['dt'].iloc[1:].median()
    out['dt'] = out['dt'].fillna(median_dt if pd.notnull(median_dt) and median_dt > 0 else 1.0)
    out = out[out['dt'] > 0].copy()

    # Total liquid
    out['q_liq'] = out['q_oil'] + out['q_water']
    return out

# -------------------------------------
# Material balance time and normalizing
# -------------------------------------
def compute_material_balance_time(df, rate_col, use_cum=False, cum_col=None):
    """
    Computes material balance time t_mb = Np / q.
    If use_cum and a valid cumulative column is provided, uses it; otherwise integrates q over dt.
    """
    q = df[rate_col].values
    if use_cum and (cum_col is not None) and (cum_col in df.columns):
        Nc = pd.to_numeric(df[cum_col], errors='coerce').values
        good = np.isfinite(Nc) & np.isfinite(q)
        # Use cumulative if it's available and non-decreasing for at least a few points
        if good.sum() >= 3:
            diffs = np.diff(Nc[good])
            if np.nanmax(diffs) >= 0:
                with np.errstate(divide='ignore', invalid='ignore'):
                    t_mb = Nc / np.where(q > 0, q, np.nan)
                return t_mb

    # Fallback: integrate rates (numerical cumulative)
    q_clean = np.where(q > 0, q, np.nan)
    cum = np.nancumsum(q_clean * df['dt'].values)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_mb = cum / q_clean
    return t_mb

def pseudo_pressure_approx(p, mu_z=1.0):
    """
    Approximate real-gas pseudopressure for constant mu*z:
        m(p) = 2 * integral of p/(mu z) dp  ~=  p^2 / (mu z)
    mu_z is the average product of gas viscosity (cp) and z-factor.
    For a rigorous gas analysis, use the full integral (for example from
    ../pvt-and-fluid-properties/REALGAS.xlsm).
    """
    return p ** 2 / mu_z

def compute_normalization(df, rate_col, pwf_col, p_res,
                          phase='liquid',
                          gas_mu_z=1.0,
                          use_pseudo_pressure_for_gas=True):
    """
    Builds normalized rate q/Δp (liquid) or q/Δm (gas) for Blasingame.
    """
    pwf = df[pwf_col].values
    q = df[rate_col].values
    if phase == 'liquid':
        dP = p_res - pwf
        dP = np.where(dP > 0, dP, np.nan)
        qn = q / dP
    elif phase == 'gas':
        if use_pseudo_pressure_for_gas:
            m_pwf = pseudo_pressure_approx(pwf, mu_z=gas_mu_z)
            m_pres = pseudo_pressure_approx(p_res, mu_z=gas_mu_z)
            dM = m_pres - m_pwf
            dM = np.where(dM > 0, dM, np.nan)
            qn = q / dM
        else:
            dP = p_res - pwf
            dP = np.where(dP > 0, dP, np.nan)
            qn = q / dP
    else:
        raise ValueError("phase must be 'liquid' or 'gas'")
    return qn

def log_derivative(x, y):
    """
    d(ln y)/d(ln x) with central differences in log space.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 5:
        return x, np.full_like(x, np.nan)
    lx = np.log(x)
    ly = np.log(y)
    dly_dlx = np.gradient(ly, lx)
    return x, dly_dlx

def build_blasingame(df, rate_col, pwf_col, p_res, phase='liquid',
                     gas_mu_z=1.0, pseudo=True,
                     use_cum=False, cum_col=None):
    """
    Computes material-balance time t_mb = Np/q and three normalized-rate diagnostics:
      F1 = q/dp           normalized rate (q/dm for gas)
      F2 = q*t_mb/dp      = Np/dp, normalized cumulative production
      F3 = q*sqrt(t_mb)/dp  flat while flow is linear (q/dp proportional to t^-1/2)
    and the log derivative d ln(F1)/d ln(t_mb), which is about -1/2 in linear flow
    and tends to -1 in boundary-dominated flow.
    These are plotted against t_mb as on a Blasingame plot, but they are not the
    Blasingame rate-integral or rate-integral-derivative functions.
    """
    t_mb = compute_material_balance_time(df, rate_col=rate_col, use_cum=use_cum, cum_col=cum_col)
    df_local = df.copy()
    df_local['t_mb'] = t_mb
    qn = compute_normalization(df_local, rate_col, pwf_col, p_res,
                               phase=phase,
                               gas_mu_z=gas_mu_z,
                               use_pseudo_pressure_for_gas=pseudo)
    df_local['qn'] = qn
    with np.errstate(invalid='ignore'):
        df_local['F1'] = df_local['qn']
        df_local['F2'] = df_local['qn'] * df_local['t_mb']
        df_local['F3'] = df_local['qn'] * np.sqrt(df_local['t_mb'])

    # Derivative of F1
    x_d, dF1 = log_derivative(df_local['t_mb'].values, df_local['F1'].values)
    df_local['dlnF1_dlnT'] = np.nan
    if len(x_d) > 0:
        mask = (df_local['t_mb'] > 0) & np.isfinite(df_local['F1']) & np.isfinite(df_local['t_mb'])
        idx = np.where(mask)[0]
        n = min(len(idx), len(dF1))
        df_local.loc[df_local.index[idx[:n]], 'dlnF1_dlnT'] = dF1[:n]
    return df_local

# --------------
# Plotting helper
# --------------
def plot_blasingame(actual_df, calc_df, outdir, phase, tag):
    os.makedirs(outdir, exist_ok=True)

    def _plot(ax, x_a, y_a, x_c, y_c, ylabel):
        ax.loglog(x_a, y_a, 'o', ms=3, alpha=0.6, label='Actual')
        if x_c is not None and y_c is not None:
            ax.loglog(x_c, y_c, '.', ms=3, alpha=0.6, label='Calculated')
        ax.set_xlabel('Material balance time, t_mb (days)')
        ax.set_ylabel(ylabel)
        ax.grid(True, which='both', ls=':')
        ax.legend()

    def _clean(df, ycol):
        m = (df['t_mb'] > 0) & np.isfinite(df['t_mb']) & np.isfinite(df[ycol]) & (df[ycol] > 0)
        return df.loc[m, 't_mb'].values, df.loc[m, ycol].values

    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    axs = axs.ravel()

    # F1
    xa1, ya1 = _clean(actual_df, 'F1')
    xc1, yc1 = (None, None) if calc_df is None else _clean(calc_df, 'F1')
    _plot(axs[0], xa1, ya1, xc1, yc1, ylabel='Normalized rate, q/Δp' if phase == 'liquid' else 'Normalized rate, q/Δm')

    # F2
    xa2, ya2 = _clean(actual_df, 'F2')
    xc2, yc2 = (None, None) if calc_df is None else _clean(calc_df, 'F2')
    _plot(axs[1], xa2, ya2, xc2, yc2, ylabel='Normalized cumulative, Np/Δp = q·t_mb/Δp' if phase == 'liquid' else 'Normalized cumulative, Gp/Δm = q·t_mb/Δm')

    # F3
    xa3, ya3 = _clean(actual_df, 'F3')
    xc3, yc3 = (None, None) if calc_df is None else _clean(calc_df, 'F3')
    _plot(axs[2], xa3, ya3, xc3, yc3, ylabel='q·√t_mb/Δp (flat in linear flow)' if phase == 'liquid' else 'q·√t_mb/Δm (flat in linear flow)')

    # Derivative
    m_d = (actual_df['t_mb'] > 0) & np.isfinite(actual_df['t_mb']) & np.isfinite(actual_df['dlnF1_dlnT'])
    axs[3].semilogx(actual_df.loc[m_d, 't_mb'], actual_df.loc[m_d, 'dlnF1_dlnT'],
                    'o', ms=3, alpha=0.6, label='Actual')
    if calc_df is not None:
        m_dc = (calc_df['t_mb'] > 0) & np.isfinite(calc_df['t_mb']) & np.isfinite(calc_df['dlnF1_dlnT'])
        axs[3].semilogx(calc_df.loc[m_dc, 't_mb'], calc_df.loc[m_dc, 'dlnF1_dlnT'],
                        '.', ms=3, alpha=0.6, label='Calculated')
    axs[3].set_xlabel('Material balance time, t_mb (days)')
    axs[3].set_ylabel('d ln(q/Δp) / d ln(t_mb)  (−1/2 linear, −1 boundary-dominated)')
    # point-to-point derivatives of daily data are noisy; show the useful range
    axs[3].axhline(-0.5, color='k', ls='--', lw=0.8)
    axs[3].axhline(-1.0, color='k', ls=':', lw=0.8)
    axs[3].set_ylim(-2.0, 1.0)
    axs[3].grid(True, which='both', ls=':')
    axs[3].legend()

    fig.suptitle(f'Normalized-rate diagnostics vs material-balance time ({phase} phase) {tag}')
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    png_path = os.path.join(outdir, f'blasingame_{phase}_{tag}.png')
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return png_path

# ----
# Main
# ----
SPEC = {
    'actual_file': Param('measured data table (tab-separated, units row)', 'actual.csv', kind=str),
    'calculated_file': Param('calculated data table (blank = none)', 'calculated.csv', kind=str),
    'outdir': Param('output folder', 'blasingame_output', kind=str),
    'p_res': Param('initial reservoir pressure, psia', min=0),
    'phase': Param('liquid or gas', 'liquid', kind=str),
    'use_total_liquid': Param('yes = oil + water for the liquid rate; no = oil only', 'no', kind=str),
    'use_cumulative': Param('yes = material-balance time from the cumulative column', 'no', kind=str),
    'gas_mu_z': Param('gas: average viscosity (cp) times z, for m(p) ~ p^2/(mu z)', 1.0, min=0),
    'gas_pseudopressure': Param('gas: yes = pseudopressure, no = linear pressure drop', 'yes', kind=str),
    'time_col': Param('time column name', 'Time (Days)', kind=str),
    'oil_col': Param('oil volume column name', 'Oil Volume', kind=str),
    'water_col': Param('water volume column name', 'Water Volume', kind=str),
    'gas_col': Param('gas volume column name', 'Gas Volume', kind=str),
    'pwf_col': Param('sandface pressure column name', 'Calculated Sandface Pressure', kind=str),
    'cum_oil_col': Param('cumulative oil column name', 'Oil Production', kind=str),
    'cum_gas_col': Param('cumulative gas column name', 'Gas Production', kind=str),
}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('blasingame_input.txt')
    try:
        d = read_parameters(path, SPEC)
        if d['phase'] not in ('liquid', 'gas'):
            raise InputError(f"{path.name}: phase must be liquid or gas")
    except InputError as e:
        sys.exit(f"Input error: {e}")
    folder = path.parent
    yes = lambda v: str(v).strip().lower() in ('yes', 'y', 'true', '1')
    args = SimpleNamespace(**d)
    args.actual = str(folder / d['actual_file'])
    args.calculated = str(folder / d['calculated_file']) if d['calculated_file'] else None
    args.use_total_liquid = yes(d['use_total_liquid'])
    args.use_cumulative = yes(d['use_cumulative'])
    args.no_gas_pseudo = not yes(d['gas_pseudopressure'])
    os.makedirs(args.outdir, exist_ok=True)

    # Read actual
    df_a = read_and_prepare(args.actual, args.time_col, args.oil_col, args.water_col,
                            args.gas_col, args.pwf_col, cum_oil_col=args.cum_oil_col, cum_gas_col=args.cum_gas_col)

    # Choose rate and cumulative columns by phase
    if args.phase == 'liquid':
        rate_col = 'q_liq' if args.use_total_liquid else 'q_oil'
        cum_col = 'Nc_oil' if ('Nc_oil' in df_a.columns) else None
    else:
        rate_col = 'q_gas'
        cum_col = 'Nc_gas' if ('Nc_gas' in df_a.columns) else None

    df_a_b = build_blasingame(df_a, rate_col=rate_col, pwf_col='pwf',
                              p_res=args.p_res, phase=args.phase,
                              gas_mu_z=args.gas_mu_z,
                              pseudo=(not args.no_gas_pseudo),
                              use_cum=args.use_cumulative, cum_col=cum_col)
    out_a_csv = os.path.join(args.outdir, 'actual_blasingame.csv')
    df_a_b.to_csv(out_a_csv, index=False)

    # Calculated
    df_c_b = None
    if args.calculated:
        df_c = read_and_prepare(args.calculated, args.time_col, args.oil_col, args.water_col,
                                args.gas_col, args.pwf_col, cum_oil_col=args.cum_oil_col, cum_gas_col=args.cum_gas_col)
        if args.phase == 'liquid':
            cum_col_c = 'Nc_oil' if ('Nc_oil' in df_c.columns) else None
        else:
            cum_col_c = 'Nc_gas' if ('Nc_gas' in df_c.columns) else None

        df_c_b = build_blasingame(df_c, rate_col=rate_col, pwf_col='pwf',
                                  p_res=args.p_res, phase=args.phase,
                                  gas_mu_z=args.gas_mu_z,
                                  pseudo=(not args.no_gas_pseudo),
                                  use_cum=args.use_cumulative, cum_col=cum_col_c)
        out_c_csv = os.path.join(args.outdir, 'calculated_blasingame.csv')
        df_c_b.to_csv(out_c_csv, index=False)

    tag = 'total_liquid' if (args.phase == 'liquid' and args.use_total_liquid) else ('oil_only' if args.phase == 'liquid' else 'gas')
    png_path = plot_blasingame(df_a_b, df_c_b, args.outdir, args.phase, tag)

    print(f'Wrote plot: {png_path}')
    print(f'Wrote CSV:  {out_a_csv}')
    if args.calculated:
        print(f'Wrote CSV:  {out_c_csv}')

if __name__ == '__main__':
    main()
