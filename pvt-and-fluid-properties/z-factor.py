"""Gas z-factor: Dranchuk-Abou-Kassem (DAK), with Sutton pseudocriticals for the
hydrocarbons, Kay's rule for N2, CO2 and H2S, and the Wichert-Aziz sour-gas
correction.

Usage (from this folder):
    python z-factor.py [z-factor_input.txt]   # z at one pressure, or a table
    python z-factor.py --check                 # benchmark values
The input file gives temperature, gas gravity and the non-hydrocarbon mole
fractions, and either one pressure (p) or a range (p_min, p_max, n_points).
A range writes z-factor_table.txt.
"""
import math
from math import exp
from typing import Tuple
from dataclasses import dataclass

# --------------------------
# Correlations and helpers
# --------------------------

def sutton_pseudocriticals(gamma_g: float) -> Tuple[float, float]:
    """
    Sutton (1985) pseudocritical properties for sweet gas.
    Inputs:
      gamma_g: gas gravity (air = 1).
    Returns:
      Tpc (Rankine), Ppc (psia).
    """
    Tpc = 169.2 + 349.5 * gamma_g - 74.0 * gamma_g**2       # Rankine
    Ppc = 756.8 - 131.0 * gamma_g - 3.6 * gamma_g**2        # psia
    return Tpc, Ppc

def wichert_aziz_correction(Tpc_R: float, Ppc_psia: float,
                            yH2S: float, yCO2: float) -> Tuple[float, float, float]:
    """
    Wichert-Aziz (1972) correction of pseudocriticals for H2S and CO2.
    Inputs:
      Tpc_R, Ppc_psia: pseudocriticals of the whole gas before correction.
      yH2S, yCO2: mole fractions.
    Returns:
      (Tpc_corr_R, Ppc_corr_psia, epsilon_R)
    Equations:
      A = yH2S + yCO2,  B = yH2S
      epsilon [R] = 120*(A^0.9 - A^1.6) + 15*(B^0.5 - B^4)
      Tpc' = Tpc - epsilon
      Ppc' = Ppc * Tpc' / (Tpc + B*(1 - B)*epsilon)
    """
    A = yH2S + yCO2
    B = yH2S
    eps = 120.0 * (A**0.9 - A**1.6) + 15.0 * (B**0.5 - B**4)
    Tpcp = Tpc_R - eps
    Ppcp = Ppc_psia * Tpcp / (Tpc_R + B * (1.0 - B) * eps)
    return Tpcp, Ppcp, eps

def mixture_pseudocriticals(gamma_g: float, yH2S: float, yCO2: float,
                            yN2: float) -> Tuple[float, float]:
    """
    Pseudocriticals of a gas that contains N2, CO2 and H2S.
    The hydrocarbon part gets Sutton (1985) pseudocriticals from its own gravity,
    and the non-hydrocarbons are mixed in with Kay's rule using their true
    critical properties (Tc in R, Pc in psia):
        N2: 227.3, 493.0   CO2: 547.6, 1071.0   H2S: 672.4, 1306.0
    For a sweet gas with no N2 this is the same as Sutton applied to gamma_g.
    """
    y_hc = 1.0 - yH2S - yCO2 - yN2
    if y_hc <= 0:
        raise ValueError("H2S + CO2 + N2 must be less than 1.")
    # gas gravities of the pure non-hydrocarbons: N2 0.967, CO2 1.52, H2S 1.18
    gamma_hc = (gamma_g - 0.967 * yN2 - 1.52 * yCO2 - 1.18 * yH2S) / y_hc
    if gamma_hc <= 0.55:
        raise ValueError(f"Hydrocarbon gas gravity is {gamma_hc:.3f}; check the gravity and composition.")
    Tpc_hc, Ppc_hc = sutton_pseudocriticals(gamma_hc)
    Tpc = y_hc * Tpc_hc + 227.3 * yN2 + 547.6 * yCO2 + 672.4 * yH2S
    Ppc = y_hc * Ppc_hc + 493.0 * yN2 + 1071.0 * yCO2 + 1306.0 * yH2S
    return Tpc, Ppc

def F_to_R(TF: float) -> float:
    return TF + 459.67

# --------------------------
# Dranchuk–Abou-Kassem (DAK) Z-correlation
# --------------------------

@dataclass
class DAKCoeffs:
    a1: float = 0.3265
    a2: float = -1.0700
    a3: float = -0.5339
    a4: float = 0.01569
    a5: float = -0.05165
    a6: float = 0.5475
    a7: float = -0.7361
    a8: float = 0.1844
    a9: float = 0.1056
    a10: float = 0.6134
    a11: float = 0.7210

def Z_DAK(Tpr: float, Ppr: float, coeffs: DAKCoeffs = DAKCoeffs()) -> float:
    """
    Gas z-factor from Dranchuk and Abou-Kassem (1975).
    With the reduced density rho_r = 0.27*Ppr/(z*Tpr):
      z = 1 + (A1 + A2/Tpr + A3/Tpr^3 + A4/Tpr^4 + A5/Tpr^5)*rho_r
            + (A6 + A7/Tpr + A8/Tpr^2)*rho_r^2
            - A9*(A7/Tpr + A8/Tpr^2)*rho_r^5
            + A10*(1 + A11*rho_r^2)*(rho_r^2/Tpr^3)*exp(-A11*rho_r^2)
    Solved for rho_r by Newton's method with bisection as a safeguard.
    Valid for roughly 0.2 <= Ppr < 30 and 1.0 < Tpr <= 3.0.
    """
    if Tpr <= 0 or Ppr < 0:
        return float('nan')
    if Ppr == 0:
        return 1.0

    A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11 = (
        coeffs.a1, coeffs.a2, coeffs.a3, coeffs.a4, coeffs.a5,
        coeffs.a6, coeffs.a7, coeffs.a8, coeffs.a9, coeffs.a10, coeffs.a11
    )
    c1 = A1 + A2/Tpr + A3/Tpr**3 + A4/Tpr**4 + A5/Tpr**5
    c2 = A6 + A7/Tpr + A8/Tpr**2
    c3 = A9 * (A7/Tpr + A8/Tpr**2)

    def z_of_rho(rho: float) -> float:
        return (1.0 + c1*rho + c2*rho**2 - c3*rho**5
                + A10*(1.0 + A11*rho**2)*(rho**2/Tpr**3)*math.exp(-A11*rho**2))

    def f(rho: float) -> float:
        # zero when z from DAK equals z from the definition of rho_r
        return z_of_rho(rho) * rho * Tpr - 0.27 * Ppr

    # bracket: f(0) < 0; increase hi until f(hi) > 0
    lo, hi = 0.0, 0.27 * Ppr / Tpr      # ideal-gas density as the first guess
    while f(hi) <= 0:
        hi *= 2.0
        if hi > 50:
            return float('nan')
    rho = 0.27 * Ppr / Tpr
    for _ in range(100):
        fr = f(rho)
        if fr > 0:
            hi = rho
        else:
            lo = rho
        h = 1e-7 * max(rho, 1e-3)
        dfr = (f(rho + h) - f(rho - h)) / (2 * h)
        rho_new = rho - fr / dfr if dfr != 0 else 0.5 * (lo + hi)
        if not (lo < rho_new < hi):
            rho_new = 0.5 * (lo + hi)
        if abs(rho_new - rho) < 1e-12 * max(rho, 1.0):
            rho = rho_new
            break
        rho = rho_new
    return 0.27 * Ppr / (rho * Tpr)

# --------------------------
# Main routine
# --------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, write_table  # noqa: E402

SPEC = {
    'T_F': Param('temperature, degF'),
    'gamma_g': Param('gas specific gravity of the whole gas, air = 1', min=0.0),
    'yH2S': Param('mole fraction H2S', 0.0, min=0.0, max=1.0),
    'yCO2': Param('mole fraction CO2', 0.0, min=0.0, max=1.0),
    'yN2': Param('mole fraction N2', 0.0, min=0.0, max=1.0),
    'p': Param('pressure, psia (for a single value)', None, min=0.0),
    'p_min': Param('lowest pressure of a table, psia', None, min=0.0),
    'p_max': Param('highest pressure of a table, psia', None, min=0.0),
    'n_points': Param('number of pressures in the table', 20, kind=int, min=2),
}


def z_at(p_psia, T_F, Tpc, Ppc):
    """z-factor at one pressure, given (sour-corrected) pseudocriticals."""
    return Z_DAK(F_to_R(T_F) / Tpc, p_psia / Ppc)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('z-factor_input.txt')
    try:
        d = read_parameters(path, SPEC)
        if d['yH2S'] + d['yCO2'] + d['yN2'] > 1.0 + 1e-9:
            raise InputError(f"{path.name}: yH2S + yCO2 + yN2 cannot exceed 1")
        single = d['p'] is not None
        table = d['p_min'] is not None and d['p_max'] is not None
        if not single and not table:
            raise InputError(f"{path.name}: give p, or p_min and p_max")
        Tpc_R, Ppc_psia = mixture_pseudocriticals(d['gamma_g'], d['yH2S'], d['yCO2'], d['yN2'])
    except (InputError, ValueError) as e:
        sys.exit(f"Input error: {e}")

    Tpc_c, Ppc_c, eps_R = wichert_aziz_correction(Tpc_R, Ppc_psia, d['yH2S'], d['yCO2'])
    TR = F_to_R(d['T_F'])
    print("Z-factor via Sutton + Kay + Wichert-Aziz + DAK")
    print(f"T = {d['T_F']:.2f} F ({TR:.2f} R), gas gravity = {d['gamma_g']:.4f}, "
          f"yH2S = {d['yH2S']:.4f}, yCO2 = {d['yCO2']:.4f}, yN2 = {d['yN2']:.4f}")
    print(f"Pseudocriticals before Wichert-Aziz: Tpc = {Tpc_R:.2f} R, Ppc = {Ppc_psia:.2f} psia")
    print(f"Wichert-Aziz epsilon = {eps_R:.2f} R; corrected Tpc = {Tpc_c:.2f} R, Ppc = {Ppc_c:.2f} psia")
    print(f"Pseudoreduced temperature Tpr = {TR / Tpc_c:.4f}")
    if single:
        z = z_at(d['p'], d['T_F'], Tpc_c, Ppc_c)
        print(f"At p = {d['p']:.1f} psia: Ppr = {d['p'] / Ppc_c:.4f}, z = {z:.5f}")
    if table:
        import numpy as np
        ps = np.linspace(d['p_min'], d['p_max'], d['n_points'])
        zs = [z_at(p, d['T_F'], Tpc_c, Ppc_c) for p in ps]
        write_table('z-factor_table.txt', {'p_psia': ps, 'Ppr': ps / Ppc_c, 'z': zs},
                    {'p_psia': '{:.1f}', 'Ppr': '{:.4f}', 'z': '{:.5f}'},
                    comment=f"z-factor (DAK) at {d['T_F']} F, gas gravity {d['gamma_g']}, "
                            f"yH2S {d['yH2S']}, yCO2 {d['yCO2']}, yN2 {d['yN2']}")
        print(f"Wrote z-factor_table.txt ({len(ps)} pressures, z from {min(zs):.4f} to {max(zs):.4f})")

def check():
    """Benchmarks: python z-factor.py --check"""
    Tpc, Ppc = mixture_pseudocriticals(0.65, 0.0, 0.0, 0.0)
    z = Z_DAK(F_to_R(200.0) / Tpc, 2000.0 / Ppc)
    print(f"Sweet gas, gg 0.65, 2000 psia, 200 F: z = {z:.4f} (expected about 0.897)")
    # Wichert-Aziz paper example: 20% H2S, 10% CO2 gives epsilon of about 29.8 R
    _, _, eps = wichert_aziz_correction(400.0, 670.0, 0.20, 0.10)
    print(f"Wichert-Aziz epsilon for yH2S 0.20, yCO2 0.10: {eps:.1f} R (expected about 29.8)")

if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        main()
