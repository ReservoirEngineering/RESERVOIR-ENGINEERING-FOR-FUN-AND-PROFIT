"""Bubble-point pressure from the Valko-McCain (2003) correlation.

    ln pb = 7.475 + 0.713 z + 0.0075 z^2,   z = sum of z_n (n = 1..4)
    z_n = C0n + C1n VAR_n + C2n VAR_n^2 + C3n VAR_n^3
with VAR = ln Rsb, API, separator gas gravity and temperature (degF).

Usage (from this folder):  python valko.py [valko_input.txt]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    'API': Param('stock-tank oil gravity, degAPI', min=0),
    'T_F': Param('reservoir temperature, degF'),
    'gamma_g': Param('separator gas specific gravity, air = 1', min=0),
    'Rsb': Param('solution GOR at the bubble point, scf/STB', min=0),
}


def bubblepoint_pressure(API, T, gas_gravity, Rsb):
    """Valko-McCain bubble point, psia (T in degF)."""
    C0 = [-5.48, 1.27, 4.51, -0.7835]
    C1 = [-0.0378, -0.0449, -10.84, 6.23e-3]
    C2 = [0.281, 4.36e-4, 8.39, -1.22e-5]
    C3 = [-0.0206, -4.76e-6, -2.34, 1.03e-8]
    VAR = [np.log(Rsb), API, gas_gravity, T]
    z = sum(C0[i] + C1[i] * VAR[i] + C2[i] * VAR[i] ** 2 + C3[i] * VAR[i] ** 3 for i in range(4))
    return float(np.exp(7.475 + 0.713 * z + 0.0075 * z ** 2))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('valko_input.txt')
    try:
        d = read_parameters(path, SPEC)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    pb = bubblepoint_pressure(d['API'], d['T_F'], d['gamma_g'], d['Rsb'])
    print(f"API {d['API']}, T {d['T_F']} F, gas gravity {d['gamma_g']}, Rsb {d['Rsb']} scf/STB")
    print(f'Bubblepoint Pressure (pb): {pb:.1f} psia')


if __name__ == '__main__':
    main()
