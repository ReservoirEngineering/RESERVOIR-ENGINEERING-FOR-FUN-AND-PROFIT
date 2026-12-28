"""Klinkenberg correction of gas permeability.

Gas permeability measured at several mean pressures is linear in the reciprocal
mean pressure: k_g = k_L (1 + b_K / p_m). A straight line of k_g against
X = 1/p_m gives the liquid-equivalent permeability k_L as the intercept and the
slip factor b_K = slope / intercept.

Usage (from this folder):  python klink.py [data/klink.dat]
The table has a column X (1/mean pressure, 1/Pa) and one column of measured
gas permeability (m^2) per sample, named as you like. Writes klinkenberg_results.txt
and klinkenberg_plot_bw.png.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, read_table_all  # noqa: E402

M2_PER_ND = 9.869233e-22      # 1 nanodarcy in m^2 (1 mD = 1e6 nD)
PA_PER_PSI = 6894.757


def klinkenberg_fit(x, k):
    """Least-squares line k = slope*x + kL. Returns kL (m^2), bK (Pa), R^2."""
    slope, kL = np.polyfit(x, k, 1)
    r2 = 1 - np.sum((k - (slope * x + kL)) ** 2) / np.sum((k - k.mean()) ** 2)
    return kL, slope / kL, r2


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data/klink.dat')
    try:
        names, cols = read_table_all(path)
        xname = next((n for n in names if n.lower() == 'x'), None)
        if xname is None:
            raise InputError(f"{path.name}: needs a column named X (1/mean pressure, 1/Pa)")
        samples = [n for n in names if n != xname]
        if not samples:
            raise InputError(f"{path.name}: needs at least one permeability column")
    except InputError as e:
        sys.exit(f"Input error: {e}")
    X = cols[xname]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    markers, styles = ['o', 's', '^', 'D', 'v', 'P'], ['-', '--', ':', '-.']
    xfit = np.linspace(0, X.max() * 1.05, 100)
    plt.figure(figsize=(8, 6))
    lines = ["Klinkenberg analysis (klink.py)", f"Data: {path}", "",
             f"{'Sample':8s} {'k_L (m^2)':>12s} {'k_L (nD)':>10s} {'b_K (Pa)':>12s} {'b_K (psi)':>10s} {'R^2':>8s}"]
    for i, name in enumerate(samples):
        k = cols[name]
        kL, bK, r2 = klinkenberg_fit(X, k)
        plt.plot(xfit, kL * (1 + bK * xfit), styles[i % 4], color='black', linewidth=2)
        plt.plot(X, k, markers[i % 6], markersize=8, color='black', linestyle='none', label=name)
        lines.append(f"{name:8s} {kL:12.4e} {kL / M2_PER_ND:10.2f} {bK:12.4e} {bK / PA_PER_PSI:10.2f} {r2:8.5f}")
        print(f"{name}: y-intercept (Klinkenberg permeability) = {kL:.4e} m^2 = {kL / M2_PER_ND:.1f} nD; "
              f"b_K = {bK:.3e} Pa = {bK / PA_PER_PSI:.1f} psi")
    plt.xlabel(r"$2/(P_{in} + P_L)$ [Pa$^{-1}$]", fontsize=14)
    plt.ylabel(r"Effective gas permeability $k$ [m$^2$]", fontsize=14)
    plt.title("Klinkenberg Plot: Gas Permeability vs Reciprocal Mean Pressure", fontsize=15)
    plt.legend(fontsize=12)
    plt.xlim(0, xfit[-1])
    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.grid(True, linestyle=':', color='grey', alpha=0.5)
    plt.savefig("klinkenberg_plot_bw.png", dpi=300)
    Path('klinkenberg_results.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print("Wrote klinkenberg_results.txt and klinkenberg_plot_bw.png")


if __name__ == '__main__':
    main()
