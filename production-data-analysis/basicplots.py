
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

def read_table(path):
    # Auto-detect delimiter, handle spaces/tabs/commas, keep two-row headers (units row will be dropped later)
    df = pd.read_csv(path, sep=None, engine='python', skip_blank_lines=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df

def to_numeric(series):
    if series is None:
        return None
    return pd.to_numeric(series, errors='coerce')

def extract_series(df, time_col='Time (Days)',
                   oil_col='Oil Volume', gas_col='Gas Volume', water_col='Water Volume',
                   ftp_col='Tubing Pressure', pwf_col='Calculated Sandface Pressure',
                   cum_oil_col='Oil Production', cum_gas_col='Gas Production'):
    out = {}
    if time_col not in df.columns:
        raise ValueError(f"Missing column '{time_col}'. Columns: {list(df.columns)}")
    t = to_numeric(df[time_col])
    # Drop units/non-numeric rows
    mask = t.notna()
    t = t[mask]
    df = df.loc[mask].copy()

    out['t'] = t.astype(float).values
    out['q_o'] = to_numeric(df[oil_col]).fillna(0.0).values if oil_col in df.columns else np.zeros_like(out['t'])
    out['q_g'] = to_numeric(df[gas_col]).fillna(0.0).values if gas_col in df.columns else np.zeros_like(out['t'])
    out['q_w'] = to_numeric(df[water_col]).fillna(0.0).values if water_col in df.columns else np.zeros_like(out['t'])

    out['ftp'] = to_numeric(df[ftp_col]).values if ftp_col in df.columns else None
    out['pwf'] = to_numeric(df[pwf_col]).values if pwf_col in df.columns else None

    out['No'] = to_numeric(df[cum_oil_col]).values if cum_oil_col in df.columns else None
    out['Ng'] = to_numeric(df[cum_gas_col]).values if cum_gas_col in df.columns else None

    # Sort by time
    order = np.argsort(out['t'])
    for k in out:
        if out[k] is not None:
            out[k] = out[k][order]
    return out

def cumulative_from_rates(t, q):
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    dt = np.diff(t, prepend=t[0])
    # Set first dt to a reasonable value
    if len(dt) > 5 and np.any(dt[1:6] > 0):
        base = np.median(dt[1:6][dt[1:6] > 0])
    else:
        base = 1.0
    dt[0] = base
    N = np.cumsum(np.clip(q, 0, None) * dt)
    return N

def semilogy_safe(ax, x, y, **kwargs):
    y = np.asarray(y, dtype=float)
    y_plot = y.copy()
    y_plot[y_plot <= 1.0] = np.nan
    ax.plot(x, y_plot, **kwargs)
    ax.set_yscale('log')
    ax.set_ylim(bottom=1.0)

SPEC = {
    'actual_file': Param('measured data table (tab-separated, units row)', 'actual.csv', kind=str),
    'calculated_file': Param('calculated data table (blank = none)', 'calculated.csv', kind=str),
    'outdir': Param('folder for the figures', 'figs', kind=str),
    'time_col': Param('time column name', 'Time (Days)', kind=str),
    'oil_col': Param('oil volume column name', 'Oil Volume', kind=str),
    'gas_col': Param('gas volume column name', 'Gas Volume', kind=str),
    'water_col': Param('water volume column name', 'Water Volume', kind=str),
    'ftp_col': Param('tubing pressure column name', 'Tubing Pressure', kind=str),
    'pwf_col': Param('sandface pressure column name', 'Calculated Sandface Pressure', kind=str),
    'cum_oil_col': Param('cumulative oil column name', 'Oil Production', kind=str),
    'cum_gas_col': Param('cumulative gas column name', 'Gas Production', kind=str),
    'gas_rate_unit': Param('Mcf/d or MMscf/d', 'Mcf/d', kind=str),
}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('basicplots_input.txt')
    try:
        d = read_parameters(path, SPEC)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    if d['gas_rate_unit'] not in ('Mcf/d', 'MMscf/d'):
        sys.exit(f"Input error: {path.name}: gas_rate_unit must be Mcf/d or MMscf/d")
    folder = path.parent
    args = SimpleNamespace(**d)
    args.actual = str(folder / d['actual_file'])
    args.calculated = str(folder / d['calculated_file']) if d['calculated_file'] else None

    os.makedirs(args.outdir, exist_ok=True)

    # Read actual
    df_a = read_table(args.actual)
    a = extract_series(df_a, time_col=args.time_col,
                       oil_col=args.oil_col, gas_col=args.gas_col, water_col=args.water_col,
                       ftp_col=args.ftp_col, pwf_col=args.pwf_col,
                       cum_oil_col=args.cum_oil_col, cum_gas_col=args.cum_gas_col)
    # Read calculated (optional)
    c = None
    if args.calculated is not None and os.path.exists(args.calculated):
        df_c = read_table(args.calculated)
        c = extract_series(df_c, time_col=args.time_col,
                           oil_col=args.oil_col, gas_col=args.gas_col, water_col=args.water_col,
                           ftp_col=args.ftp_col, pwf_col=args.pwf_col,
                           cum_oil_col=args.cum_oil_col, cum_gas_col=args.cum_gas_col)

    # Compute cumulatives if missing
    for d in [a] + ([c] if c is not None else []):
        if d['No'] is None:
            d['No'] = cumulative_from_rates(d['t'], d['q_o'])
        if d['Ng'] is None:
            d['Ng'] = cumulative_from_rates(d['t'], d['q_g'])

    # Gas rate scaling for plots
    gas_rate_scale = 1000.0 if args.gas_rate_unit == 'Mcf/d' else 1.0
    gas_rate_label = f"Gas rate ({args.gas_rate_unit})"
    def qg_plot(series): return series * gas_rate_scale

    # 1) Oil and gas cumulative vs time (semi-log y)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axs[0]
    semilogy_safe(ax, a['t'], a['No'], color='tab:blue', label='N_p(actual)')
    if c is not None: semilogy_safe(ax, c['t'], c['No'], color='tab:cyan', label='Oil cum (calc)')
    ax.set_xlabel('Time (days)'); ax.set_ylabel('Cumulative oil (stb)'); ax.grid(True, ls=':')
    ax.legend()

    ax = axs[1]
    semilogy_safe(ax, a['t'], a['Ng'], color='tab:red', label='G_p (actual)')
    if c is not None: semilogy_safe(ax, c['t'], c['Ng'], color='tab:orange', label='Gas cum (calc)')
    ax.set_xlabel('Time (days)'); ax.set_ylabel('Cumulative gas (MMscf)'); ax.grid(True, ls=':')
    ax.legend()
    fig.tight_layout()
    f1 = os.path.join(args.outdir, 'eagle_oil_gas_cum_vs_time.png')
    fig.savefig(f1, dpi=200)
    plt.close(fig)

    # 2) Oil and gas rates vs time (semi-log y)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axs[0]
    semilogy_safe(ax, a['t'], a['q_o'], color='tab:blue', label='Oil rate (actual)')
    if c is not None: semilogy_safe(ax, c['t'], c['q_o'], color='tab:cyan', label='Oil rate (calc)')
    ax.set_xlabel('Time (days)'); ax.set_ylabel('Oil rate (stb/d)'); ax.grid(True, ls=':')
    ax.legend()

    ax = axs[1]
    semilogy_safe(ax, a['t'], qg_plot(a['q_g']), color='tab:red', label='Gas rate (actual)')
    if c is not None: semilogy_safe(ax, c['t'], qg_plot(c['q_g']), color='tab:orange', label='Gas rate (calc)')
    ax.set_xlabel('Time (days)'); ax.set_ylabel(gas_rate_label); ax.grid(True, ls=':')
    ax.legend()
    fig.tight_layout()
    f2 = os.path.join(args.outdir, 'eagle_oil_gas_rates_vs_time_semilog.png')
    fig.savefig(f2, dpi=200)
    plt.close(fig)

    # 3) FTP and p_wf vs time (linear axes 0–6000)
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    # Actual series
    if a['ftp'] is not None:
        ax.plot(a['t'], a['ftp'], color='k', label='FTP (actual)')
    if a['pwf'] is not None:
        ax.plot(a['t'], a['pwf'], color='tab:green', label='p_wf (actual)')

    # Calculated series (optional)
    if c is not None and c['ftp'] is not None:
        ax.plot(c['t'], c['ftp'], color='0.5', linestyle='--', label='FTP (calc)')
    if c is not None and c['pwf'] is not None:
        ax.plot(c['t'], c['pwf'], color='lime', linestyle='--', label='p_wf (calc)')

    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Pressure (psia)')
    ax.set_title('FTP and p_wf vs Time')
    ax.set_ylim(0, 6000)  # linear Y-axis from 0 to 6000
    ax.grid(True, ls=':')
    ax.legend()
    fig.tight_layout()

    # Keep the original filename to avoid changing LaTeX references
    f3 = os.path.join(args.outdir, 'eagle_pressures_vs_time_semilog.png')
    fig.savefig(f3, dpi=200)
    plt.close(fig)

    # 4) Rates vs cumulative (semi-log y)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axs[0]
    semilogy_safe(ax, a['No'], a['q_o'], color='tab:blue', label='Oil (actual)')
    if c is not None: semilogy_safe(ax, c['No'], c['q_o'], color='tab:cyan', label='Oil (calc)')
    ax.set_xlabel('Cumulative oil (stb)'); ax.set_ylabel('Oil rate (stb/d)'); ax.grid(True, ls=':')
    ax.legend()

    ax = axs[1]
    semilogy_safe(ax, a['Ng'], qg_plot(a['q_g']), color='tab:red', label='Gas (actual)')
    if c is not None: semilogy_safe(ax, c['Ng'], qg_plot(c['q_g']), color='tab:orange', label='Gas (calc)')
    ax.set_xlabel('Cumulative gas (MMscf)'); ax.set_ylabel(gas_rate_label); ax.grid(True, ls=':')
    ax.legend()
    fig.tight_layout()
    f4 = os.path.join(args.outdir, 'eagle_rates_vs_cum_semilog.png')
    fig.savefig(f4, dpi=200)
    plt.close(fig)

    print("Wrote figures:")
    print(" -", f1)
    print(" -", f2)
    print(" -", f3)
    print(" -", f4)

if __name__ == '__main__':
    main()
