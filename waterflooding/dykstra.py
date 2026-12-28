"""Dykstra-Parsons permeability-variation coefficient from core permeabilities.

V = (k50 - k84.1)/k50, read from the samples sorted from highest to lowest
permeability (percent of samples with greater permeability). Also reports V
from a log-normal fit, V = 1 - 10^(-s) with s the standard deviation of
log10 k, and the Lorenz coefficient with every sample as one layer.

Usage (from this folder):  python dykstra.py [PERMS.txt]
The table has one column, k_md. Writes dykstra.png.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, read_table  # noqa: E402


def dykstra_parsons(perms):
    """Returns dict with sorted k, percent greater, k50, k84.1, V, V_fit and Lorenz coefficient."""
    k = np.sort(np.asarray(perms, float))[::-1]
    n = len(k)
    pg = np.arange(1, n + 1) / n * 100
    i50, i84 = np.abs(pg - 50).argmin(), np.abs(pg - 84.1).argmin()
    sd = np.std(np.log10(k), ddof=1)
    x = np.r_[0, np.arange(1, n + 1) / n]
    y = np.r_[0, np.cumsum(k) / k.sum()]
    lorenz = (np.trapezoid(y, x) - 0.5) / 0.5
    return dict(k=k, pg=pg, i50=i50, i84=i84, k50=k[i50], k841=k[i84],
                V=(k[i50] - k[i84]) / k[i50], V_fit=1 - 10 ** (-sd), lorenz=lorenz)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('PERMS.txt')
    try:
        perms = read_table(path, ['k_md'])['k_md']
        if np.any(perms <= 0):
            raise InputError(f"{path.name}: permeabilities must be positive")
    except InputError as e:
        sys.exit(f"Input error: {e}")
    d = dykstra_parsons(perms)
    k, pg = d['k'], d['pg']

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    axs[0].plot(pg, np.log10(k), '.', label="Data", alpha=0.7)
    axs[0].set_xlabel('Percent Greater Permeability (%)')
    axs[0].set_ylabel('Log$_{10}$(Permeability)')
    axs[0].set_title("Dykstra-Parsons Permeability Distribution")
    axs[0].set_ylim([-0.5, axs[0].get_ylim()[1]])
    axs[0].plot(pg[[d['i50'], d['i84']]], np.log10(k[[d['i50'], d['i84']]]), 'r-', lw=2,
                label='Best Fit (p$_{50}$ to p$_{84.1}$)')
    axs[0].plot(pg[d['i50']], np.log10(d['k50']), 'ko', label='$p_{50}$')
    axs[0].plot(pg[d['i84']], np.log10(d['k841']), 'go', label='$p_{84.1}$')
    axs[0].legend()
    axs[0].grid(True)
    axs[1].hist(perms, bins=25, color="#4c72b0", edgecolor="black")
    axs[1].set_xlabel('Permeability, md')
    axs[1].set_ylabel('Count')
    axs[1].set_title('Permeability Histogram')
    axs[1].grid(axis='y')
    plt.tight_layout()
    plt.savefig('dykstra.png', dpi=150)

    print(f'Samples: {len(perms)}')
    print(f'k_50 (median permeability): {d["k50"]:.2f}')
    print(f'k_84.1 (84.1 percentile permeability): {d["k841"]:.2f}')
    print(f'Dykstra-Parsons coefficient V: {d["V"]:.3f}')
    print(f'V from a log-normal fit to all samples: {d["V_fit"]:.3f}')
    print(f'Lorenz coefficient (each sample one layer): {d["lorenz"]:.3f}')
    print('Wrote dykstra.png')


if __name__ == '__main__':
    main()
