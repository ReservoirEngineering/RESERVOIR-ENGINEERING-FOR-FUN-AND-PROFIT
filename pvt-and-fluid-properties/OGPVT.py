"""
OGPVT.py - Black-oil and gas PVT properties vs pressure, plus volumetric OOIP
=============================================================================

Builds the pressure-dependent fluid properties needed for an oil material
balance (Example Problem 12.1, Reveille Field, Meehan "Integrated Reservoir
Engineering") from a handful of field measurements:

    Oil:  Pb, Rs(p), Bo(p), co(p) above Pb, mu_o(p)
    Gas:  z(p), Bg(p), mu_g(p), rho_g(p)
    OOIP at Pi

Usage
-----
    python OGPVT.py                  # reads OGPVT.inp next to this script
    python OGPVT.py myfield.inp      # reads another input file

Every input is in the input file, documented line by line. Nothing about the
reservoir is hardwired here. Outputs: a printed summary, a CSV table, and a
2x3 plot.

Correlations (oilfield units; T in deg F unless noted; p in psia)
-----------------------------------------------------------------
    Bubble point, Rs, saturated Bo ... Standing (1947)
    co and Bo above Pb ............... Vasquez and Beggs (1980)
    Dead and saturated oil viscosity . Beggs and Robinson (1975)
    Undersaturated oil viscosity ..... Vasquez and Beggs (1980)
    Gas pseudocriticals .............. Sutton (1985)
    Gas z-factor ..................... Dranchuk and Abou-Kassem (1975)
    Gas viscosity .................... Lee, Gonzalez and Eakin (1966)

The functions can also be imported by other scripts (e.g. the material-balance package):
    from OGPVT import z_dak, standing_rs, ...
"""

import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

R_GAS = 10.7316        # universal gas constant, psia-ft3/(lbmol-R)
M_AIR = 28.97          # molecular weight of air, lbm/lbmol
FT3_PER_BBL = 5.614583  # ft3 per barrel
ACREFT_TO_BBL = 7758.0  # barrels per acre-ft


# =============================================================================
# 1. INPUT
# =============================================================================
REQUIRED = ["Pi", "Pab", "dP", "T", "API", "gamma_g", "Rsi",
            "phi", "h", "A", "Swi"]
DEFAULTS = {"Pb_meas": None, "co_fixed": None, "psc": 14.7, "Tsc": 60.0,
            "out_csv": "OGPVT_output.csv", "out_plot": "OGPVT_plots.png",
            "show_plot": "yes"}
TEXT_KEYS = {"out_csv", "out_plot", "show_plot"}


def read_input(path):
    """Read 'name = value  # comment' lines into a dict of floats/strings."""
    lookup = {k.lower(): k for k in REQUIRED + list(DEFAULTS)}
    inp = dict(DEFAULTS)
    with open(path, "r") as f:
        for n, raw in enumerate(f, start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit(f"{path}, line {n}: expected 'name = value', got '{raw.strip()}'")
            name, value = (s.strip() for s in line.split("=", 1))
            key = lookup.get(name.lower())
            if key is None:
                sys.exit(f"{path}, line {n}: unknown input '{name}'")
            if value == "":
                inp[key] = None
            elif key in TEXT_KEYS:
                inp[key] = value
            else:
                try:
                    inp[key] = float(value)
                except ValueError:
                    sys.exit(f"{path}, line {n}: '{name}' must be a number, got '{value}'")

    missing = [k for k in REQUIRED if inp.get(k) is None]
    if missing:
        sys.exit(f"{path}: missing required input(s): {', '.join(missing)}")
    check_input(inp)
    return inp


def check_input(inp):
    """Stop on impossible values; warn when outside correlation ranges."""
    for k in ("phi", "Swi"):
        if not 0.0 < inp[k] < 1.0:
            sys.exit(f"Input error: {k} = {inp[k]} must be between 0 and 1")
    for k in ("Pi", "Pab", "dP", "T", "API", "gamma_g", "Rsi", "h", "A"):
        if inp[k] <= 0.0:
            sys.exit(f"Input error: {k} = {inp[k]} must be positive")
    if inp["Pab"] >= inp["Pi"]:
        sys.exit("Input error: Pab must be less than Pi")
    if not 0.55 <= inp["gamma_g"] <= 1.0:
        print(f"WARNING: gamma_g = {inp['gamma_g']} is outside the usual 0.55-1.0 range")
    if not 15.0 <= inp["API"] <= 60.0:
        print(f"WARNING: API = {inp['API']} is outside the Standing/Beggs-Robinson range")


# =============================================================================
# 2. OIL CORRELATIONS
# =============================================================================
def oil_sg(API):
    """Stock-tank oil specific gravity (water = 1)."""
    return 141.5 / (API + 131.5)


def standing_pb(Rsi, gamma_g, API, T_F):
    """Standing bubble point (psia) from initial solution GOR (scf/STB)."""
    a = 0.00091 * T_F - 0.0125 * API
    return 18.2 * ((Rsi / gamma_g) ** (1.0 / 1.2048) * 10.0 ** a - 1.4)


def standing_rs(p, gamma_g, API, T_F):
    """Standing solution GOR (scf/STB) at p <= Pb. Exact inverse of standing_pb."""
    a = 0.0125 * API - 0.00091 * T_F
    return gamma_g * ((p / 18.2 + 1.4) * 10.0 ** a) ** 1.2048


def standing_bo(Rs, gamma_g, gamma_o, T_F):
    """Standing saturated oil FVF (RB/STB), valid at p <= Pb."""
    return 0.9759 + 0.00012 * (Rs * math.sqrt(gamma_g / gamma_o) + 1.25 * T_F) ** 1.2


def vb_co_coeff(Rsb, gamma_g, API, T_F):
    """Vasquez-Beggs numerator: co(p) = coeff / p  (1/psi), p >= Pb."""
    return (-1433.0 + 5.0 * Rsb + 17.2 * T_F - 1180.0 * gamma_g + 12.61 * API) * 1.0e-5


def bo_undersaturated(p, Pb, Bob, co_coeff=None, co_fixed=None):
    """Oil FVF above Pb (RB/STB).

    Vasquez-Beggs (default): co = coeff/p, integrated -> Bo = Bob*(Pb/p)^coeff
    Constant co (if co_fixed given): Bo = Bob*exp(-co*(p - Pb))
    """
    if co_fixed is not None:
        return Bob * math.exp(-co_fixed * (p - Pb))
    return Bob * (Pb / p) ** co_coeff


def beggs_robinson_dead(API, T_F):
    """Beggs-Robinson dead-oil viscosity (cp)."""
    x = 10.0 ** (3.0324 - 0.02023 * API) * T_F ** (-1.163)
    return 10.0 ** x - 1.0


def beggs_robinson_live(mu_od, Rs):
    """Beggs-Robinson saturated (live) oil viscosity (cp) at p <= Pb."""
    a = 10.715 * (Rs + 100.0) ** (-0.515)
    b = 5.44 * (Rs + 150.0) ** (-0.338)
    return a * mu_od ** b


def vb_mu_undersaturated(p, Pb, mu_ob):
    """Vasquez-Beggs undersaturated oil viscosity (cp) at p > Pb."""
    m = 2.6 * p ** 1.187 * math.exp(-11.513 - 8.98e-5 * p)
    return mu_ob * (p / Pb) ** m


# =============================================================================
# 3. GAS CORRELATIONS
# =============================================================================
def sutton_pseudocriticals(gamma_g):
    """Sutton (1985) pseudocritical temperature (R) and pressure (psia)."""
    Tpc = 169.2 + 349.5 * gamma_g - 74.0 * gamma_g ** 2
    Ppc = 756.8 - 131.0 * gamma_g - 3.6 * gamma_g ** 2
    return Tpc, Ppc


# Dranchuk and Abou-Kassem (1975) constants A1..A11 (index 0 unused)
DAK = (None, 0.3265, -1.0700, -0.5339, 0.01569, -0.05165,
       0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210)


def _dak_residual(z, Ppr, Tpr):
    """f(z) = z - Z_DAK(rho_r(z)). The root is the z-factor."""
    A = DAK
    rho = 0.27 * Ppr / (z * Tpr)                      # reduced density
    c1 = A[1] + A[2] / Tpr + A[3] / Tpr**3 + A[4] / Tpr**4 + A[5] / Tpr**5
    c2 = A[6] + A[7] / Tpr + A[8] / Tpr**2
    c3 = A[9] * (A[7] / Tpr + A[8] / Tpr**2)
    c4 = A[10] * (1.0 + A[11] * rho**2) * (rho**2 / Tpr**3) * math.exp(-A[11] * rho**2)
    return z - (1.0 + c1 * rho + c2 * rho**2 - c3 * rho**5 + c4)


def z_dak(p, T_R, gamma_g, tol=1e-10):
    """Gas z-factor by DAK, solved by bisection on z in [0.2, 3.0].

    Bisection is slower than Newton but cannot diverge, and 100 table points
    take a fraction of a second. Valid roughly for 1.0 < Tpr < 3.0, Ppr < 30.
    """
    Tpc, Ppc = sutton_pseudocriticals(gamma_g)
    Ppr, Tpr = p / Ppc, T_R / Tpc
    if Ppr <= 0.0:
        return 1.0
    lo, hi = 0.2, 3.0
    if _dak_residual(lo, Ppr, Tpr) * _dak_residual(hi, Ppr, Tpr) > 0.0:
        raise ValueError(f"DAK root not bracketed at Ppr={Ppr:.3f}, Tpr={Tpr:.3f}")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _dak_residual(lo, Ppr, Tpr) * _dak_residual(mid, Ppr, Tpr) <= 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def bg_rb_per_scf(z, p, T_R, psc, Tsc_R):
    """Gas FVF (RB/scf) = (psc/Tsc)*z*T/p converted from ft3 to bbl.
    With psc = 14.7 psia and Tsc = 520 R this is 0.00504*z*T/p."""
    return (psc / Tsc_R) * z * T_R / p / FT3_PER_BBL


def gas_density(p, T_R, z, gamma_g):
    """Gas density (lbm/ft3) from the real-gas law."""
    return p * M_AIR * gamma_g / (z * R_GAS * T_R)


def mu_g_lge(p, T_R, z, gamma_g):
    """Lee-Gonzalez-Eakin gas viscosity (cp). T in R, density in g/cc."""
    M = M_AIR * gamma_g
    rho_gcc = gas_density(p, T_R, z, gamma_g) / 62.42796
    K = (9.379 + 0.01607 * M) * T_R**1.5 / (209.2 + 19.26 * M + T_R)
    X = 3.448 + 986.4 / T_R + 0.01009 * M
    Y = 2.447 - 0.2224 * X
    return 1.0e-4 * K * math.exp(X * rho_gcc**Y)


# =============================================================================
# 4. BUILD THE PVT TABLE
# =============================================================================
def pressure_grid(Pab, Pi, dP, Pb):
    """Evenly spaced pressures from Pab to Pi, with Pb and Pi added exactly
    so the kink at the bubble point and the initial values are on the grid."""
    p = list(np.arange(Pab, Pi, dP)) + [Pi]
    if Pab < Pb < Pi:
        p.append(Pb)
    return np.unique(np.round(p, 6))


def build_pvt_table(inp):
    """Return (dict of numpy arrays vs pressure, dict of scalar results)."""
    T_F, API, gg, Rsi = inp["T"], inp["API"], inp["gamma_g"], inp["Rsi"]
    T_R, Tsc_R = T_F + 459.67, inp["Tsc"] + 459.67
    go = oil_sg(API)

    # Bubble-point (saturated) values; Rsb = Rsi for an undersaturated oil
    Pb = standing_pb(Rsi, gg, API, T_F)
    Bob = standing_bo(Rsi, gg, go, T_F)
    mu_od = beggs_robinson_dead(API, T_F)
    mu_ob = beggs_robinson_live(mu_od, Rsi)
    co_coeff = vb_co_coeff(Rsi, gg, API, T_F)

    P = pressure_grid(inp["Pab"], inp["Pi"], inp["dP"], Pb)
    cols = ["P", "Rs", "Bo", "co", "mu_o", "z", "Bg", "mu_g", "rho_g"]
    t = {c: np.zeros_like(P) for c in cols}
    t["P"] = P

    for i, p in enumerate(P):
        if p <= Pb:                                    # saturated oil
            Rs = standing_rs(p, gg, API, T_F)
            Bo = standing_bo(Rs, gg, go, T_F)
            mu_o = beggs_robinson_live(mu_od, Rs)
            co = np.nan                                # two-phase: not defined
        else:                                          # undersaturated oil
            Rs = Rsi
            Bo = bo_undersaturated(p, Pb, Bob, co_coeff, inp["co_fixed"])
            mu_o = vb_mu_undersaturated(p, Pb, mu_ob)
            co = inp["co_fixed"] if inp["co_fixed"] is not None else co_coeff / p

        z = z_dak(p, T_R, gg)
        Bg = bg_rb_per_scf(z, p, T_R, inp["psc"], Tsc_R)

        t["Rs"][i], t["Bo"][i], t["co"][i], t["mu_o"][i] = Rs, Bo, co, mu_o
        t["z"][i], t["Bg"][i] = z, Bg
        t["mu_g"][i] = mu_g_lge(p, T_R, z, gg)
        t["rho_g"][i] = gas_density(p, T_R, z, gg)

    # Volumetric OOIP at Pi
    Boi = float(t["Bo"][-1])
    N = ACREFT_TO_BBL * inp["A"] * inp["h"] * inp["phi"] * (1.0 - inp["Swi"]) / Boi

    res = {"gamma_o": go, "T_R": T_R, "Pb": Pb, "Bob": Bob, "mu_od": mu_od,
           "mu_ob": mu_ob, "Boi": Boi, "co_i": float(t["co"][-1]),
           "mu_oi": float(t["mu_o"][-1]), "zi": float(t["z"][-1]),
           "Bgi": float(t["Bg"][-1]), "OOIP": N}
    return t, res


# =============================================================================
# 5. OUTPUT
# =============================================================================
def print_summary(inp, res):
    print("=" * 62)
    print(" OGPVT results")
    print("=" * 62)
    print(f" Oil specific gravity, gamma_o      {res['gamma_o']:10.4f}")
    print(f" Reservoir temperature              {res['T_R']:10.2f}  R")
    print(f" Bubble point, Standing             {res['Pb']:10.1f}  psia")
    if inp["Pb_meas"] is not None:
        diff = 100.0 * (res["Pb"] - inp["Pb_meas"]) / inp["Pb_meas"]
        print(f" Bubble point, measured             {inp['Pb_meas']:10.1f}  psia  ({diff:+.1f}%)")
    state = "undersaturated" if inp["Pi"] > res["Pb"] else "SATURATED (Pi <= Pb)"
    print(f" Initial state                      {state}")
    print(f" Bo at Pb                           {res['Bob']:10.4f}  RB/STB")
    print(f" Bo at Pi = {inp['Pi']:.0f} psia             {res['Boi']:10.4f}  RB/STB")
    if not math.isnan(res["co_i"]):
        src = "fixed" if inp["co_fixed"] is not None else "Vasquez-Beggs"
        label = f" co at Pi ({src})"
        print(f"{label:36s}{res['co_i']:10.3e}  1/psi")
    print(f" Dead-oil viscosity                 {res['mu_od']:10.3f}  cp")
    print(f" Oil viscosity at Pb / Pi           {res['mu_ob']:6.3f} / {res['mu_oi']:.3f}  cp")
    print(f" z at Pi                            {res['zi']:10.4f}")
    print(f" Bg at Pi                           {res['Bgi']:10.3e}  RB/scf")
    print(f" OOIP                               {res['OOIP']/1e6:10.2f}  MMSTB")
    print("=" * 62)


def write_csv(t, path):
    header = ("P_psia,Rs_scf_STB,Bo_RB_STB,co_1_psi,mu_o_cp,z,"
              "Bg_RB_scf,mu_g_cp,rho_g_lbm_ft3")
    data = np.column_stack([t[c] for c in
                            ["P", "Rs", "Bo", "co", "mu_o", "z", "Bg", "mu_g", "rho_g"]])
    np.savetxt(path, data, delimiter=",", header=header, comments="",
               fmt=["%.2f", "%.2f", "%.5f", "%.4e", "%.4f", "%.5f",
                    "%.4e", "%.5f", "%.4f"])


def make_plots(t, res, path, show):
    P, Pb = t["P"], res["Pb"]
    panels = [("Rs", "Rs (scf/STB)", "Solution GOR, Standing"),
              ("Bo", "Bo (RB/STB)", "Oil FVF, Standing / Vasquez-Beggs"),
              ("mu_o", "Oil viscosity (cp)", "Oil viscosity, Beggs-Robinson / V-B"),
              ("z", "z-factor", "Gas z-factor, DAK"),
              ("Bg", "Bg (RB/scf)", "Gas FVF"),
              ("mu_g", "Gas viscosity (cp)", "Gas viscosity, Lee-Gonzalez-Eakin")]
    fig, axs = plt.subplots(3, 2, figsize=(11, 11))
    for ax, (key, ylabel, title) in zip(axs.ravel(), panels):
        ax.plot(P, t[key], lw=1.8)
        ax.axvline(Pb, color="gray", ls="--", lw=1)
        ax.set_xlabel("Pressure (psia)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0, 0].annotate(f"Pb = {Pb:.0f} psia", xy=(Pb, t["Rs"].min()),
                       xytext=(-90, 10), textcoords="offset points", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    inp_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "OGPVT.inp")
    if not os.path.isfile(inp_path):
        sys.exit(f"Input file not found: {inp_path}")
    inp = read_input(inp_path)
    out_dir = os.path.dirname(os.path.abspath(inp_path))

    t, res = build_pvt_table(inp)
    print_summary(inp, res)

    csv_path = os.path.join(out_dir, inp["out_csv"])
    png_path = os.path.join(out_dir, inp["out_plot"])
    write_csv(t, csv_path)
    make_plots(t, res, png_path, show=str(inp["show_plot"]).lower() in ("yes", "y", "true", "1"))
    print(f" Table written to {csv_path}")
    print(f" Plots written to {png_path}")


if __name__ == "__main__":
    main()
