"""Solution GOR (Rs) and oil FVF (Bo) versus pressure from Standing's correlations.

The bubble point is the pressure where Standing's Rs equals Rsi. Below it Rs and
Bo follow Standing; above it Rs = Rsi and Bo = Bob*exp(co*(Pb - p)).

Usage (from this folder):  python bors.py [bors_input.txt]
Writes Standing_rs_bo_vs_pressure.csv and Standing_rs_bo_vs_pressure.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    'API': Param('oil gravity, degAPI', min=0),
    'gamma_g': Param('solution gas specific gravity, air = 1', min=0),
    'T_F': Param('reservoir temperature, degF'),
    'Rsi': Param('initial solution GOR, scf/STB', min=0),
    'co': Param('oil compressibility above the bubble point, 1/psi', min=0),
    'p_min': Param('lowest pressure, psia', 100.0, min=0),
    'p_max': Param('highest pressure, psia', 4000.0, min=0),
    'n_points': Param('number of pressures', 100, kind=int, min=2),
}


def rs_standing(P, gamma_g, x):
    """Standing solution GOR, scf/STB; x = 0.0125 API - 0.00091 T."""
    return gamma_g * ((P / 18.2 + 1.4) * 10 ** x) ** 1.2048


def bo_standing(Rs, gamma_g, gamma_o, t_f):
    """Standing saturated oil FVF, RB/STB."""
    return 0.9759 + 0.00012 * (Rs * (gamma_g / gamma_o) ** 0.5 + 1.25 * t_f) ** 1.2


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('bors_input.txt')
    try:
        d = read_parameters(path, SPEC)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    api, gamma_g, t_f, rsi, co = d['API'], d['gamma_g'], d['T_F'], d['Rsi'], d['co']
    P = np.linspace(d['p_min'], d['p_max'], d['n_points'])
    gamma_o = 141.5 / (131.5 + api)
    x = 0.0125 * api - 0.00091 * t_f

    try:
        Pbp = brentq(lambda p: rs_standing(p, gamma_g, x) - rsi, 14.7, 20000)
    except ValueError:
        sys.exit("No bubble point between 14.7 and 20,000 psia for these inputs")
    Bo_bp = bo_standing(rsi, gamma_g, gamma_o, t_f)
    print(f'Bubblepoint Pressure (Pbp): {Pbp:.2f} psia')
    print(f'Oil FVF at bubblepoint (Bo_bp): {Bo_bp:.4f} RB/STB')

    Rs = np.where(P <= Pbp, rs_standing(P, gamma_g, x), rsi)
    Bo = np.where(P <= Pbp, bo_standing(Rs, gamma_g, gamma_o, t_f), Bo_bp * np.exp(co * (Pbp - P)))
    df = pd.DataFrame({'Pressure_psia': P, 'Rs_scf_STB': Rs, 'Bo_RB_STB': Bo})
    df.loc[np.abs(P - Pbp).argmin(), ['Rs_scf_STB', 'Bo_RB_STB']] = [rsi, Bo_bp]
    df.to_csv('Standing_rs_bo_vs_pressure.csv', index=False)
    print(df.head(12))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    a1.plot(P, Rs, 'b-', label='Rs (Standing)')
    a2.plot(P, Bo, 'r-', label='Bo (Standing)')
    for ax, yl, tl in ((a1, 'Solution GOR, Rs (scf/STB)', 'Standing solution GOR vs pressure'),
                       (a2, 'Oil FVF, Bo (RB/STB)', 'Standing oil FVF vs pressure')):
        ax.axvline(Pbp, color='gray', linestyle='--', label='Bubblepoint')
        ax.set_xlabel('Pressure (psia)')
        ax.set_ylabel(yl)
        ax.set_title(tl)
        ax.grid(True, linestyle=':')
        ax.legend()
    fig.tight_layout()
    fig.savefig('Standing_rs_bo_vs_pressure.png', dpi=150)
    print('Wrote Standing_rs_bo_vs_pressure.csv and Standing_rs_bo_vs_pressure.png')


if __name__ == '__main__':
    main()
