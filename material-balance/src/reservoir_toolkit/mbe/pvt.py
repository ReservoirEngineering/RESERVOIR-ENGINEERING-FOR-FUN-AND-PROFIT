"""Validated black-oil PVT correlations used by the forward MBE model.

The correlations are deliberately small, deterministic functions.  They do not
perform calculations on import and use RB/scf for gas FVF throughout this
package.
"""
from __future__ import annotations

import math

from .analysis import CaseError, positive


def standing_pb_from_rsi(api: float, gamma_g: float, temperature_f: float, rsi: float) -> float:
    """Standing bubble point correlation, psia, from solution GOR at Pb."""
    a = 0.0125 * api - 0.00091 * temperature_f
    term = (rsi / gamma_g) ** (1.0 / 1.2048) / 10.0**a
    return 18.2 * (term - 1.4)


def standing_rs(pressure_psia: float, api: float, gamma_g: float, temperature_f: float) -> float:
    """Standing saturated solution GOR correlation, scf/STB."""
    a = 0.0125 * api - 0.00091 * temperature_f
    return gamma_g * ((pressure_psia / 18.2 + 1.4) * 10.0**a) ** 1.2048


def standing_bo_saturated(rs: float, temperature_f: float, gamma_g: float, gamma_o: float) -> float:
    """Standing saturated oil FVF correlation, RB/STB."""
    term = rs * math.sqrt(gamma_g / gamma_o) + 1.25 * temperature_f
    return 0.9759 + 0.00012 * term**1.2


def sutton_pseudocriticals(gamma_g: float) -> tuple[float, float]:
    """Sutton pseudocritical temperature (R) and pressure (psia)."""
    return (169.2 + 349.5 * gamma_g - 74.0 * gamma_g**2,
            756.8 - 131.0 * gamma_g - 3.6 * gamma_g**2)


def z_dak(pressure_psia: float, temperature_r: float, gamma_g: float) -> float:
    """Dranchuk-Abou-Kassem z-factor from the standard 11-coefficient EOS.

    DAK defines reduced density as ``rho_r = 0.27*Ppr/(z*Tpr)`` and the
    compressibility factor as ``z = 1 + c1*rho_r + c2*rho_r**2 -
    c3*rho_r**5 + c4``.  The positive reduced-density root is found with a
    bracketed bisection method; unlike the legacy implementation, this keeps
    the 0.27 relationship, fifth-order term, and exponential term explicit.
    """
    p = positive(pressure_psia, "pressure_psia")
    t = positive(temperature_r, "temperature_r")
    gg = positive(gamma_g, "gas_specific_gravity")
    tpc, ppc = sutton_pseudocriticals(gg)
    ppr, tpr = p / ppc, t / tpc
    coefficients = (0.3265, -1.0700, -0.5339, 0.01569, -0.05165,
                    0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210)
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 = coefficients
    c1 = a1 + a2 / tpr + a3 / tpr**3 + a4 / tpr**4 + a5 / tpr**5
    c2 = a6 + a7 / tpr + a8 / tpr**2
    c3 = a9 * (a7 / tpr + a8 / tpr**2)

    def residual(rhor: float) -> float:
        exponential = math.exp(-a11 * rhor**2)
        c4 = a10 * (1.0 + a11 * rhor**2) * rhor**2 / tpr**3 * exponential
        z_from_density = 1.0 + c1 * rhor + c2 * rhor**2 - c3 * rhor**5 + c4
        z_from_density -= 0.27 * ppr / (rhor * tpr)
        return z_from_density

    # Start from z=1, then expand/shrink around that density until the
    # physically relevant root is bracketed.  Bracketing from rho=0 can catch
    # a mathematically valid but nonphysical low-density crossing at some
    # states.
    guess = 0.27 * ppr / tpr
    lower, upper = guess * 0.5, guess * 1.5
    f_lower, f_upper = residual(lower), residual(upper)
    for _ in range(80):
        if math.isfinite(f_lower) and math.isfinite(f_upper) and f_lower * f_upper <= 0.0:
            break
        if not math.isfinite(f_lower) or f_lower > 0.0:
            lower *= 0.5
            f_lower = residual(lower)
        if not math.isfinite(f_upper) or f_upper < 0.0:
            upper *= 1.5
            f_upper = residual(upper)
    else:
        raise CaseError("DAK reduced-density root could not be bracketed")
    for _ in range(160):
        middle = 0.5 * (lower + upper)
        f_middle = residual(middle)
        if not math.isfinite(f_middle):
            upper = middle
        elif abs(f_middle) < 1.0e-13 or (upper - lower) < 1.0e-13 * max(1.0, middle):
            rhor = middle
            break
        elif f_lower * f_middle <= 0.0:
            upper, f_upper = middle, f_middle
        else:
            lower, f_lower = middle, f_middle
    else:
        raise CaseError("DAK reduced-density root did not converge")
    z = 0.27 * ppr / (rhor * tpr)
    if not math.isfinite(z) or z <= 0.0:
        raise CaseError("DAK returned a nonpositive z-factor")
    return z


def bg_from_z(z_factor: float, pressure_psia: float, temperature_r: float) -> float:
    """Gas FVF in RB/scf using 14.7 psia and 60 F standard conditions.

    ``0.00504`` converts the ideal-gas ft3/scf expression to RB/scf.  The
    legacy ``0.0282793`` coefficient returns ft3/scf and is not interchangeable
    with the oil material-balance units.
    """
    z = positive(z_factor, "z_factor")
    p = positive(pressure_psia, "pressure_psia")
    t = positive(temperature_r, "temperature_r")
    return 0.00504 * z * t / p


def gas_density_gcc(pressure_psia: float, temperature_r: float, z_factor: float, gamma_g: float) -> float:
    rho_lbm_ft3 = 28.97 * gamma_g * pressure_psia / (z_factor * 10.73 * temperature_r)
    return rho_lbm_ft3 / 62.4279606


def mu_g_lee(pressure_psia: float, temperature_r: float, z_factor: float, gamma_g: float) -> float:
    """Lee-Gonzalez-Eakin gas viscosity, cP."""
    molecular_weight = 28.97 * gamma_g
    rho_g = gas_density_gcc(pressure_psia, temperature_r, z_factor, gamma_g)
    k = ((9.379 + 0.01607 * molecular_weight) * temperature_r**1.5 /
         (209.2 + 19.26 * molecular_weight + temperature_r))
    x = 3.448 + 986.4 / temperature_r + 0.01009 * molecular_weight
    y = 2.447 - 0.2224 * x
    return 1.0e-4 * k * math.exp(min(50.0, x * rho_g**y))


def mu_o_placeholder(pressure_psia: float, bubble_point_psia: float, mu_ob: float = 0.7) -> float:
    """Explicitly labeled legacy placeholder oil viscosity model, cP.

    Viscosity is used only for the approximate relative-permeability GOR.  It
    is not presented as a validated oil-viscosity correlation.
    """
    p = positive(pressure_psia, "pressure_psia")
    pb = positive(bubble_point_psia, "bubble_point_psia")
    mu = positive(mu_ob, "mu_ob")
    if p >= pb:
        return mu * (1.0 + 0.05 * (p - pb) / pb)
    return mu * (pb / p) ** 0.6


def pvt_at_pressure(pressure_psia: float, bubble_point_psia: float, *, rsi: float,
                    bo_b: float, api: float, gamma_g: float, temperature_f: float,
                    oil_compressibility_per_psi: float, gamma_o: float) -> dict[str, float]:
    """Return validated PVT values at one pressure."""
    p = positive(pressure_psia, "pressure_psia")
    if p >= bubble_point_psia:
        rs = rsi
        bo = bo_b * math.exp(-oil_compressibility_per_psi * (p - bubble_point_psia))
    else:
        rs = standing_rs(p, api, gamma_g, temperature_f)
        bo = standing_bo_saturated(rs, temperature_f, gamma_g, gamma_o)
    z = z_dak(p, temperature_f + 459.67, gamma_g)
    bg = bg_from_z(z, p, temperature_f + 459.67)
    return {"rs_scf_per_stb": rs, "bo_rb_per_stb": bo, "bg_rb_per_scf": bg,
            "z_factor": z, "mu_o_cp": mu_o_placeholder(p, bubble_point_psia),
            "mu_g_cp": mu_g_lee(p, temperature_f + 459.67, z, gamma_g)}
