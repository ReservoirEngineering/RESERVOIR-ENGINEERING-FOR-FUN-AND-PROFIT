"""Black-oil PVT correlations shared by the material-balance codes.

Used by make_pvt.py (builds PVT.txt for forc.py), matbal.py, gaspz.py and
matbal_synthetic.py, so every code in this folder uses the same fluid model.

  Rs, Pb, saturated Bo   Standing
  Bo above Pb            Bob*exp(-co*(p - Pb)) for a constant co, or the
                         integrated Vasquez-Beggs form Bob*(Pb/p)^A with co = A/p
  z-factor               Dranchuk-Abou-Kassem, Sutton pseudocriticals
  Bg                     0.00504 z T / p, RB/scf (T in degR, p in psia)
  oil viscosity          Beggs-Robinson (dead and saturated), Vasquez-Beggs above Pb
  gas viscosity          Lee-Gonzalez-Eakin

Units: psia, degF, scf/STB, RB/STB, RB/scf, cp.
"""
from __future__ import annotations

import math

BG_COEF = 0.00504   # RB/scf per (z T / p); 14.7 psia and 60 F standard conditions


def standing_rs(p, api, gamma_g, t_f):
    """Standing solution GOR at a saturated pressure p, scf/STB."""
    a = 0.0125 * api - 0.00091 * t_f
    return gamma_g * ((p / 18.2 + 1.4) * 10.0 ** a) ** 1.2048


def standing_pb(rsi, api, gamma_g, t_f):
    """Standing bubble point from the solution GOR, psia."""
    a = 0.0125 * api - 0.00091 * t_f
    return 18.2 * ((rsi / gamma_g) ** (1 / 1.2048) / 10.0 ** a - 1.4)


def standing_bo(rs, gamma_g, gamma_o, t_f):
    """Standing saturated oil FVF, RB/STB."""
    return 0.9759 + 0.00012 * (rs * math.sqrt(gamma_g / gamma_o) + 1.25 * t_f) ** 1.2


def sutton_pseudocriticals(gamma_g):
    """Sutton pseudocritical temperature (degR) and pressure (psia)."""
    return (169.2 + 349.5 * gamma_g - 74.0 * gamma_g ** 2,
            756.8 - 131.0 * gamma_g - 3.6 * gamma_g ** 2)


def z_dak(p, t_r, gamma_g):
    """Dranchuk-Abou-Kassem z-factor (11-coefficient form), bracketed bisection
    on reduced density rho_r = 0.27 Ppr / (z Tpr)."""
    tpc, ppc = sutton_pseudocriticals(gamma_g)
    ppr, tpr = p / ppc, t_r / tpc
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 = (
        0.3265, -1.0700, -0.5339, 0.01569, -0.05165,
        0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210)
    c1 = a1 + a2 / tpr + a3 / tpr ** 3 + a4 / tpr ** 4 + a5 / tpr ** 5
    c2 = a6 + a7 / tpr + a8 / tpr ** 2
    c3 = a9 * (a7 / tpr + a8 / tpr ** 2)

    def f(rho):
        c4 = a10 * (1 + a11 * rho ** 2) * rho ** 2 / tpr ** 3 * math.exp(-a11 * rho ** 2)
        return 1 + c1 * rho + c2 * rho ** 2 - c3 * rho ** 5 + c4 - 0.27 * ppr / (rho * tpr)

    guess = 0.27 * ppr / tpr
    lo, hi = 0.5 * guess, 1.5 * guess
    flo, fhi = f(lo), f(hi)
    for _ in range(80):
        if flo * fhi <= 0:
            break
        if flo > 0:
            lo *= 0.5
            flo = f(lo)
        if fhi < 0:
            hi *= 1.5
            fhi = f(hi)
    else:
        raise ValueError(f"DAK z-factor: no root bracketed at {p} psia, {t_r} degR")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-13 or hi - lo < 1e-13 * mid:
            break
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.27 * ppr / (mid * tpr)


def mu_gas_lge(p, t_r, z, gamma_g):
    """Lee-Gonzalez-Eakin gas viscosity, cp."""
    m = 28.97 * gamma_g
    rho = m * p / (z * 10.73 * t_r) / 62.4279606     # g/cc
    k = (9.379 + 0.01607 * m) * t_r ** 1.5 / (209.2 + 19.26 * m + t_r)
    x = 3.448 + 986.4 / t_r + 0.01009 * m
    y = 2.447 - 0.2224 * x
    return 1e-4 * k * math.exp(x * rho ** y)


def mu_oil_beggs_robinson(rs, api, t_f):
    """Beggs-Robinson saturated (live) oil viscosity, cp."""
    x = t_f ** -1.163 * math.exp(6.9824 - 0.04658 * api)
    mu_od = 10 ** x - 1
    a = 10.715 * (rs + 100) ** -0.515
    b = 5.44 * (rs + 150) ** -0.338
    return a * mu_od ** b


class BlackOil:
    """Fluid properties versus pressure for one oil.

    api, gamma_g, t_f  oil gravity (API), gas gravity (air = 1), temperature (degF)
    pb                 bubble point, psia
    rsi                solution GOR at Pb, scf/STB. None: Standing Rs at Pb.
                       When given, Standing Rs below Pb is scaled so Rs(Pb) = rsi.
    co                 undersaturated oil compressibility, 1/psi. None: Vasquez-Beggs.
    """

    def __init__(self, api, gamma_g, t_f, pb, rsi=None, co=None):
        self.api, self.gamma_g, self.t_f, self.pb = api, gamma_g, t_f, pb
        self.t_r = t_f + 459.67
        self.gamma_o = 141.5 / (131.5 + api)
        rs_pb = standing_rs(pb, api, gamma_g, t_f)
        self.rsi = rs_pb if rsi is None else rsi
        self._scale = self.rsi / rs_pb
        self.bob = standing_bo(self.rsi, gamma_g, self.gamma_o, t_f)
        self.co_const = co
        # Vasquez-Beggs: co = A / p
        self.a_vb = (-1433 + 5 * self.rsi + 17.2 * t_f - 1180 * gamma_g + 12.61 * api) / 1e5
        self.tpc, self.ppc = sutton_pseudocriticals(gamma_g)

    def rs(self, p):
        return self.rsi if p >= self.pb else self._scale * standing_rs(max(p, 14.7), self.api, self.gamma_g, self.t_f)

    def bo(self, p):
        if p <= self.pb:
            return standing_bo(self.rs(p), self.gamma_g, self.gamma_o, self.t_f)
        if self.co_const is not None:
            return self.bob * math.exp(-self.co_const * (p - self.pb))
        return self.bob * (self.pb / p) ** self.a_vb

    def co(self, p):
        """Undersaturated oil compressibility at p, 1/psi."""
        return self.co_const if self.co_const is not None else self.a_vb / p

    def z(self, p):
        return z_dak(p, self.t_r, self.gamma_g)

    def bg(self, p):
        """Gas FVF, RB/scf."""
        return BG_COEF * self.z(p) * self.t_r / p

    def mu_g(self, p):
        return mu_gas_lge(p, self.t_r, self.z(p), self.gamma_g)

    def mu_o(self, p):
        mu_b = mu_oil_beggs_robinson(self.rs(p), self.api, self.t_f)
        if p <= self.pb:
            return mu_b
        m = 2.6 * p ** 1.187 * math.exp(-11.513 - 8.98e-5 * p)
        return mu_b * (p / self.pb) ** m
