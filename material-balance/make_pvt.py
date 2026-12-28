"""Build PVT.txt for forc.py from black-oil correlations (blackoil.py).

Usage (from this folder):  python make_pvt.py [RESDAT.txt]
Reads the fluid data from RESDAT.txt (P_i, P_b, P_ab, R_si, API, GSG, T, c_o) and
writes PVT.txt with columns P Rs Bo mu_o Z Bg mu_g on a 100-psi grid plus the
bubble point. To use laboratory PVT data instead, replace PVT.txt with a table
that has the same column names (Bg in RB/scf).
"""
import sys
from pathlib import Path

from blackoil import BlackOil
from forc import read_resdat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, write_table  # noqa: E402


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('RESDAT.txt')
    try:
        r = read_resdat(path)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    fluid = BlackOil(r['API'], r['GSG'], r['T'], r['P_b'], rsi=r['R_si'], co=r['c_o'])
    pressures = sorted({float(p) for p in range(int(r['P_ab']), int(r['P_i']) + 1, 100)}
                       | {r['P_i'], r['P_b']}, reverse=True)
    cols = {'P': pressures,
            'Rs': [fluid.rs(p) for p in pressures],
            'Bo': [fluid.bo(p) for p in pressures],
            'mu_o': [fluid.mu_o(p) for p in pressures],
            'Z': [fluid.z(p) for p in pressures],
            'Bg': [fluid.bg(p) for p in pressures],
            'mu_g': [fluid.mu_g(p) for p in pressures]}
    fmt = {'P': '{:.2f}', 'Rs': '{:.3f}', 'Bo': '{:.5f}', 'mu_o': '{:.4f}',
           'Z': '{:.5f}', 'Bg': '{:.7f}', 'mu_g': '{:.5f}'}
    write_table('PVT.txt', cols, fmt,
                comment="PVT table for forc.py, built by make_pvt.py from RESDAT.txt\n"
                        "Units: P psia, Rs scf/STB, Bo RB/STB, mu_o cp, Z -, Bg RB/scf, mu_g cp")
    print(f"Wrote PVT.txt: {len(pressures)} pressures, Bob = {fluid.bob:.4f} RB/STB "
          f"at Pb = {r['P_b']:.1f} psia")


if __name__ == '__main__':
    main()
