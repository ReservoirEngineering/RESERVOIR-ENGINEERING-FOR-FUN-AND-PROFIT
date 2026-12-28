"""Gas in place from a dry-gas p/z plot.

For a closed (volumetric) dry-gas reservoir, p/z falls on a straight line with
cumulative production:  p/z = (pi/zi) * (1 - Gp/G).
A least-squares line through the measured points gives the original gas in
place G as the Gp intercept, G = -intercept/slope.

Usage (from this folder):  python gaspz.py [gaspz_input.txt]
gaspz_input.txt names the gas properties and the history file. The history
table has columns p_psia and Gp_MMscf, and optionally z. Without a z column,
z comes from the DAK correlation (blackoil.py) at gamma_g and T_F.
Writes gaspz_results.txt and gaspz_plot.png.
"""
import sys
from pathlib import Path

import numpy as np

from blackoil import z_dak

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table, write_table  # noqa: E402

SPEC = {
    'history_file': Param('table with p_psia, Gp_MMscf and optionally z', 'gaspz_history.txt', kind=str),
    'gamma_g': Param('gas specific gravity, air = 1 (needed when the table has no z)', 0.0, min=0),
    'T_F': Param('reservoir temperature, degF (needed when the table has no z)', 0.0),
}


def fit_pz(gp, pz):
    """Least-squares line pz = a + b*gp. Returns a, b, R^2."""
    b, a = np.polyfit(gp, pz, 1)
    res = pz - (a + b * gp)
    r2 = 1 - np.sum(res ** 2) / np.sum((pz - pz.mean()) ** 2)
    return a, b, r2


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('gaspz_input.txt')
    try:
        d = read_parameters(path, SPEC)
        h = read_table(path.parent / d['history_file'], ['p_psia', 'Gp_MMscf'], ['z'])
        p, gp = h['p_psia'], h['Gp_MMscf']
        if 'z' in h:
            z, zsrc = h['z'], 'from the history table'
        else:
            if d['gamma_g'] <= 0 or d['T_F'] == 0:
                raise InputError(f"{path.name}: the history has no z column, so give gamma_g and T_F")
            z = np.array([z_dak(pi, d['T_F'] + 459.67, d['gamma_g']) for pi in p])
            zsrc = f"DAK, gamma_g = {d['gamma_g']}, T = {d['T_F']} F"
        if len(p) < 2 or np.any(np.diff(gp) < 0):
            raise InputError(f"{d['history_file']}: need at least 2 rows with Gp_MMscf increasing")
    except InputError as e:
        sys.exit(f"Input error: {e}")

    pz = p / z
    a, b, r2 = fit_pz(gp, pz)
    if b >= 0:
        sys.exit("p/z does not fall with production: this is not a volumetric dry-gas history "
                 "(water influx, wrong z, or bad data).")
    G = -a / b
    print(f"p/z = {a:.1f} {b:+.5f} * Gp   (R^2 = {r2:.4f})")
    print(f"Original gas in place G = {G:,.0f} MMscf = {G / 1000:.2f} Bscf")
    print(f"Fitted pi/zi = {a:.1f} psia; measured first point p/z = {pz[0]:.1f} psia")
    print(f"Recovered so far: {gp[-1] / G:.1%}")

    with open('gaspz_results.txt', 'w') as f:
        f.write("DRY GAS p/z ANALYSIS (gaspz.py)\n" + "=" * 40 + "\n")
        f.write(f"History file: {d['history_file']}; z {zsrc}\n")
        f.write(f"Fit: p/z = {a:.3f} + ({b:.6f}) * Gp   [psia, MMscf]\n")
        f.write(f"R-squared: {r2:.5f}\n")
        f.write(f"Original gas in place G: {G:,.1f} MMscf ({G / 1000:.3f} Bscf)\n")
        f.write(f"Fitted pi/zi: {a:.1f} psia (first measured p/z {pz[0]:.1f} psia)\n")
        f.write(f"Recovery factor at last point: {gp[-1] / G:.4f}\n\n")
    write_table('gaspz_table.txt', {'p_psia': p, 'z': z, 'p_over_z': pz, 'Gp_MMscf': gp,
                                    'fit_p_over_z': a + b * gp, 'RF': gp / G},
                {'p_psia': '{:.1f}', 'z': '{:.5f}', 'p_over_z': '{:.1f}', 'Gp_MMscf': '{:.1f}',
                 'fit_p_over_z': '{:.1f}', 'RF': '{:.4f}'}, comment="p/z history and fit from gaspz.py")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(gp / 1000, pz, 'o', mec='k', label='Measured')
    x = np.linspace(0, G, 50)
    ax.plot(x / 1000, a + b * x, 'r--', label=f'Fit: G = {G / 1000:.2f} Bscf, R² = {r2:.4f}')
    ax.set_xlabel('Cumulative gas production Gp (Bscf)')
    ax.set_ylabel('p/z (psia)')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title('Dry gas material balance: p/z versus Gp')
    fig.tight_layout()
    fig.savefig('gaspz_plot.png', dpi=150)
    print("Wrote gaspz_results.txt, gaspz_table.txt and gaspz_plot.png")


if __name__ == '__main__':
    main()
