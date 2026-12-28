"""Bourdet pressure derivative of a drawdown test.

dp' = d(dp)/d(ln t), from the points at least L (in ln t) on each side of each
point, weighted by the distances (Bourdet, Ayoub and Pirard, 1989). dp = p_i - p_wf.

Usage (from this folder):  python bourdet-example.py [bourdet-example_input.txt]
Reads the data table named in the input file (columns Time_hr, Pwf_psi) and
writes TP1.CSV (time, pressure, derivative) and bourdet_plot.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

SPEC = {
    'data_file': Param('table with Time_hr and Pwf_psi', 'TP1.txt', kind=str),
    'p_i': Param('initial pressure, psia (blank = pressure at t = 0)', None),
    'L': Param('smoothing window, ln-time units', 0.2, min=0),
}


def bourdet_derivative(t, delta_p, L=0.2):
    """Smoothed Bourdet derivative; first point NaN, last point copies the one before."""
    der = np.zeros_like(delta_p)
    n = len(t)
    for i in range(1, n - 1):
        j = i - 1
        dln_left = np.log(t[i] / t[j])
        while j > 0 and dln_left < L:
            j -= 1
            dln_left = np.log(t[i] / t[j])
        dp_left = (delta_p[i] - delta_p[j]) / dln_left
        k = i + 1
        dln_right = np.log(t[k] / t[i])
        while k < n - 1 and dln_right < L:
            k += 1
            dln_right = np.log(t[k] / t[i])
        dp_right = (delta_p[k] - delta_p[i]) / dln_right
        der[i] = (dp_left * dln_right + dp_right * dln_left) / (dln_left + dln_right)
    der[0] = np.nan
    der[-1] = der[-2]
    return der


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('bourdet-example_input.txt')
    try:
        d = read_parameters(path, SPEC)
        tab = read_table(path.parent / d['data_file'], ['Time_hr', 'Pwf_psi'])
        t, p = tab['Time_hr'], tab['Pwf_psi']
        if d['p_i'] is None:
            if not np.any(t == 0):
                raise InputError(f"{path.name}: give p_i, since {d['data_file']} has no row at t = 0")
            d['p_i'] = float(p[t == 0][0])
    except InputError as e:
        sys.exit(f"Input error: {e}")
    delta_p = d['p_i'] - p
    mask = t > 0
    t, p, delta_p = t[mask], p[mask], delta_p[mask]
    der = bourdet_derivative(t, delta_p, d['L'])
    pd.DataFrame({'T': t, 'P': p, 'Derivative': der}).to_csv('TP1.CSV', index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.loglog(t, delta_p, color='black', label=r'$\Delta p$')
    ax.loglog(t[1:], der[1:], 'k--', label='Bourdet Derivative')
    ax.set_xlabel('Time $t$ (hours)')
    ax.set_ylabel(r'$\Delta p$ and Derivative (psi)')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    plt.savefig('bourdet_plot.png')
    late = der[np.isfinite(der)][-10:]
    print(f"p_i = {d['p_i']:g} psia, {len(t)} points, window L = {d['L']:g}")
    print(f"Derivative over the last 10 points: {late.min():.2f} to {late.max():.2f} psi")
    print("Wrote TP1.CSV and bourdet_plot.png")


if __name__ == '__main__':
    main()
