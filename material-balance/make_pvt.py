"""Build PVT.txt for forc.py from the material-balance package's PVT correlations.

Run from this folder:  python make_pvt.py
Reads the fluid data from RESDAT.txt (P_i, P_b, P_ab, R_si, API, GSG, T) and writes
PVT.txt with columns P, Rs, Bo, mu_o, Z, Bg, mu_g on a 100-psi grid plus the bubble point.

Correlations (src/reservoir_toolkit/mbe/pvt.py): Standing Rs and saturated Bo below Pb,
Bo = Bob*exp(-co*(p - Pb)) above Pb with constant Rs = Rsi, Dranchuk-Abou-Kassem z,
Bg in RB/scf, Lee-Gonzalez-Eakin gas viscosity, and the package's labelled placeholder
oil viscosity (used only for the producing GOR).
"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "src"))
from reservoir_toolkit.mbe.pvt import pvt_at_pressure, standing_bo_saturated  # noqa: E402

CO = 1.5e-5   # oil compressibility above Pb, 1/psi (same as examples/mbe/oil_forward.json)


def read_resdat(path):
    vals = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                vals[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return vals


r = read_resdat(here / "RESDAT.txt")
pi, pb, pab, rsi = r["P_i"], r["P_b"], r["P_ab"], r["R_si"]
api, gg, tf = r["API"], r["GSG"], r["T"]
gamma_o = 141.5 / (131.5 + api)
bob = standing_bo_saturated(rsi, tf, gg, gamma_o)

pressures = sorted({float(p) for p in range(int(pab), int(pi) + 1, 100)} | {pi, pb}, reverse=True)
lines = ["P,Rs,Bo,mu_o,Z,Bg,mu_g"]
for p in pressures:
    v = pvt_at_pressure(p, pb, rsi=rsi, bo_b=bob, api=api, gamma_g=gg, temperature_f=tf,
                        oil_compressibility_per_psi=CO, gamma_o=gamma_o)
    lines.append(f"{p:.6g},{v['rs_scf_per_stb']:.3f},{v['bo_rb_per_stb']:.5f},{v['mu_o_cp']:.4f},"
                 f"{v['z_factor']:.5f},{v['bg_rb_per_scf']:.7f},{v['mu_g_cp']:.5f}")
(here / "PVT.txt").write_text("\n".join(lines) + "\n")
print(f"Wrote PVT.txt: {len(pressures)} pressures, Bob = {bob:.4f} RB/STB at Pb = {pb:.1f} psia")
