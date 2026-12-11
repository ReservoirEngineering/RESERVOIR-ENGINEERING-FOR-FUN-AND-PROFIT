#!/usr/bin/env python3
"""
STEHFEST.py -- Laplace-space well-test solutions of Chapter 13 (PTA Theory),
inverted to the time domain with the Stehfest algorithm.

    f(t) ~= (ln 2 / t) * sum_{k=1}^{N} V_k * f^(u = k ln 2 / t)          Eq. (13.35)

Notation follows Chapter 13: u is the Laplace variable and a hat (^) marks a
Laplace-space quantity, e.g. p^_D(u).

What is in this file
--------------------
stehfest(F, t, N)         invert ANY Laplace-space function F(u)      Eqs. 13.35-13.36
stehfest_weights(N)       the V_k weights (exact fractions, cached)   Eq. 13.36
RadialModel(...)          radial flow to a well from ONE general solution, Eq. 13.49
    well  = "finite"  finite-radius well                            Eq. 13.52
            "line"    line source                                   Eq. 13.54
    outer = "infinite", "closed" (no-flow circle, Eq. 13.90) or
            "constant_pressure" (constant-pressure circle, Eq. 13.91; Sec. 13.14)
    skin, CD     skin S and wellbore storage C_D                    Eq. 13.76
    omega, lam   dual porosity, Warren-Root PSS                     Eqs. 13.129-13.130
  methods
    .pressure(tD, rD=1)    p_D at the well (rD = 1) or at radius rD (interference)
    .derivative(tD, rD=1)  Bourdet derivative dp_D/d(ln t_D)        Eq. 13.133
    .rate(tD)              q_D, well at constant pressure           Eq. 13.103
    .cumulative(tD)        Q_D, well at constant pressure           Eq. 13.105
                           (= van Everdingen-Hurst W_eD of Chapter 11)
bourdet_type_curve(...)   p_D and p_D' vs t_D/C_D for one C_D e^{2S} (Fig. 13.6)
line_source_exact(tD)     exponential-integral solution             Eq. 13.55
validate()                self-check against exact results (prints a table)
main()                    demo: CSV + figures, including Figs. 13.4 and 13.6

Usage
-----
    python STEHFEST.py              # demo: writes CSV + PNG figures
    python STEHFEST.py --show       # same, and opens the figure windows
    python STEHFEST.py --validate   # accuracy self-check

    from STEHFEST import stehfest, RadialModel
    f = stehfest(lambda u: 1.0 / (u + 1.0), [0.5, 1.0, 2.0])      # -> exp(-t)
    well = RadialModel(outer="closed", reD=1000, skin=2.0, CD=100.0)
    pwD, dpwD = well.pressure(tD), well.derivative(tD)

Dimensionless variables (Eqs. 13.41-13.43; oilfield units, t in hours)
----------------------------------------------------------------------
    r_D = r / r_w           t_D = 0.0002637 k t / (phi mu c_t r_w^2)
    p_D = k h (p_i - p) / (141.2 q B mu)      so the line source is -0.5 Ei
    C_D = 0.8936 C / (phi c_t h r_w^2)        (C in bbl/psi)
    q_D and Q_D for a well at constant pressure as defined in Sec. 13.13

Accuracy notes
--------------
* Smooth responses come out to ~1e-6 at N = 12. Sharp features in the
  derivative (storage hump, dual-porosity dip) are good to ~0.2-0.4 %.
* Errors in F(u) are amplified by about sum|V_k|: 3e7 at N = 12 and 1e10 at
  N = 16. N = 14-16 is ~10x more accurate for the solutions in this file; N = 12
  is the safer default for any F(u) known less precisely. N = 8 or 10 (common,
  Sec. 13.6) is less accurate here: worst-case error 8e-4 (N = 8) and 1e-4
  (N = 10) vs 5e-5 (N = 12). Above N = 18 a warning is issued.
* As Sec. 13.6 notes, Stehfest cannot follow oscillating or discontinuous f(t).
* Values that are tiny compared with their own scale (line source at
  t_D/r_D^2 < 0.1, where p_D < 0.03) carry an absolute error of ~1e-7.
* Bessel-function ratios are formed with exponentially scaled functions
  (k0e, i0e, ...), as p. 189 advises, so nothing overflows or underflows.
* Negative skin with wellbore storage breaks the finite-radius formula.
  Use the equivalent wellbore radius r_we = r_w e^{-S} (Eq. 13.72), which is
  what bourdet_type_curve() does.
"""
import argparse
import warnings
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np
from scipy.special import expi, i0e, i1e, k0e, k1e

__all__ = ["stehfest", "stehfest_weights", "RadialModel", "bourdet_type_curve",
           "line_source_exact", "validate", "plot_ramey_type_curve",
           "plot_bourdet_type_curve", "plot_outer_boundaries", "plot_dual_porosity",
           "plot_constant_pressure_well", "PD_FACTOR", "N_DEFAULT"]

PD_FACTOR = 1.0   # 1 = book definition of p_D (Eq. 13.43). The original script used 2.
N_DEFAULT = 12    # number of Stehfest terms (even)
LN2 = np.log(2.0)


# =============================================================================
# 1. Stehfest inversion of any F(u)                         Eqs. 13.35-13.36
# =============================================================================
@lru_cache(maxsize=None)
def stehfest_weights(N=N_DEFAULT):
    """Stehfest weights V_1..V_N (Eq. 13.36), computed once per N with exact fractions.

    V_i = (-1)^(N/2+i) * sum_k  k^(N/2) (2k)! / [(N/2-k)! k! (k-1)! (i-k)! (2k-i)!]
    with k from floor((i+1)/2) to min(i, N/2).
    """
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 2 or N % 2:
        raise ValueError(f"N must be an even integer >= 2, got {N!r}")
    N = int(N)
    if N > 18:
        warnings.warn(f"N = {N}: round-off grows quickly above N ~ 18 in double "
                      "precision; results may be inaccurate.", stacklevel=3)
    n2 = N // 2
    V = []
    for i in range(1, N + 1):
        acc = Fraction(0)
        for k in range((i + 1) // 2, min(i, n2) + 1):
            acc += Fraction(k**n2 * factorial(2 * k),
                            factorial(n2 - k) * factorial(k) * factorial(k - 1)
                            * factorial(i - k) * factorial(2 * k - i))
        V.append((-1) ** (n2 + i) * acc)
    # Exact identities: inverting F = 1/u must give 1, inverting F = 1 must give 0
    if sum(V) != 0 or sum(v / i for i, v in enumerate(V, start=1)) != 1:
        raise ArithmeticError("Stehfest weights failed their exact self-check")
    w = np.array([float(v) for v in V])
    w.flags.writeable = False
    return w


def stehfest(F, t, N=N_DEFAULT):
    """Invert the Laplace transform F(u) at time(s) t with N terms (Eq. 13.35).

    F should accept a NumPy array of u values (all evaluations are done in one
    call). Scalar-only functions also work; they are vectorized automatically.
    Returns an array shaped like t (a float if t is a scalar).
    """
    t_arr = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        raise ValueError("all times must be finite and > 0")
    V = stehfest_weights(N)
    u = np.multiply.outer(LN2 / t_arr, np.arange(1, N + 1))   # shape t.shape + (N,)
    try:
        Fu = np.asarray(F(u), dtype=float)
        if Fu.shape != u.shape:
            raise ValueError
    except (TypeError, ValueError):
        Fu = np.vectorize(F, otypes=[float])(u)
    f = (LN2 / t_arr) * (Fu @ V)
    return f.item() if np.ndim(f) == 0 else f


def line_source_exact(tD, rD=1.0, pd_factor=PD_FACTOR):
    """Exponential-integral solution, p_D = -0.5 Ei(-rD^2 / (4 tD))   (Eq. 13.55)."""
    tD = np.asarray(tD, dtype=float)
    return -0.5 * pd_factor * expi(-rD**2 / (4.0 * tD))


# =============================================================================
# 2. General radial model in Laplace space                          Eq. 13.49
# =============================================================================
_OUTER = ("infinite", "closed", "constant_pressure")
_WELL = ("finite", "line")


@dataclass
class RadialModel:
    """Radial flow to a well in Laplace space (all variables dimensionless).

    General solution (Eq. 13.49):  p^_D(u, r_D) = A K0(r_D z) + B I0(r_D z),
    with z = sqrt(u f(u)) and f(u) = 1 unless dual porosity (Eq. 13.129).
    The outer boundary fixes B/A, the well fixes A. Exponentially scaled
    Bessel functions are used throughout, so no ratio of huge or tiny numbers
    is ever formed (p. 189).
    """
    outer: str = "infinite"
    reD: float = np.inf
    well: str = "finite"
    skin: float = 0.0
    CD: float = 0.0
    omega: float = 1.0
    lam: float = 0.0
    pd_factor: float = PD_FACTOR

    def __post_init__(self):
        if self.outer not in _OUTER:
            raise ValueError(f"outer must be one of {_OUTER}, got {self.outer!r}")
        if self.well not in _WELL:
            raise ValueError(f"well must be one of {_WELL}, got {self.well!r}")
        if self.outer == "infinite":
            if np.isfinite(self.reD):
                raise ValueError("reD is only used with a bounded outer boundary")
        elif not (np.isfinite(self.reD) and self.reD > 1.0):
            raise ValueError("a bounded reservoir needs a finite reD > 1")
        if self.CD < 0.0:
            raise ValueError("CD must be >= 0")
        if not 0.0 < self.omega <= 1.0:
            raise ValueError("omega must be in (0, 1]")
        if self.omega < 1.0 and self.lam <= 0.0:
            raise ValueError("dual porosity (omega < 1) needs lam > 0")
        if self.skin < 0.0 and self.CD > 0.0 and self.well == "finite":
            warnings.warn("negative skin with wellbore storage breaks the finite-"
                          "radius solution; use the equivalent wellbore radius "
                          "(Eq. 13.72), e.g. bourdet_type_curve()", stacklevel=3)

    # ---- building blocks ---------------------------------------------------
    def _f(self, u):
        """Dual-porosity function f(u) (Eq. 13.129); 1 for a single-porosity reservoir."""
        if self.omega == 1.0:
            return 1.0
        w, lam = self.omega, self.lam
        return (w * (1.0 - w) * u + lam) / ((1.0 - w) * u + lam)

    def _check_rD(self, rD):
        if not 1.0 <= rD <= self.reD:
            raise ValueError("rD must satisfy 1 <= rD <= reD")

    def _pD_unit(self, u, rD=1.0):
        """p^_D at rD for a constant unit rate: no skin, no storage, factor 1.

        Finite radius (Eqs. 13.52, 13.90, 13.91, 13.122):
            p^ = [K0(rD z) + c I0(rD z)] / (u z [K1(z) - c I1(z)])
        Line source (Eq. 13.54 and its bounded versions):
            p^ = [K0(rD z) + c I0(rD z)] / u
        with c = B/A = 0 (infinite), K1(z_e)/I1(z_e) (closed) or
        -K0(z_e)/I0(z_e) (constant pressure), z_e = reD z.
        """
        z = np.sqrt(u * self._f(u))
        x = rD * z
        bounded = self.outer != "infinite"
        if bounded:
            ze = z * self.reD
            # c = ratio * exp(-2 z_e); the exponential is folded in below
            ratio = (k1e(ze) / i1e(ze) if self.outer == "closed"
                     else -k0e(ze) / i0e(ze))
        if self.well == "finite":
            num = k0e(x) * np.exp(-(rD - 1.0) * z)
            den = k1e(z)
            if bounded:
                num = num + ratio * i0e(x) * np.exp(-(2.0 * self.reD - rD - 1.0) * z)
                den = den - ratio * i1e(z) * np.exp(-2.0 * (self.reD - 1.0) * z)
            return num / (u * z * den)
        num = k0e(x) * np.exp(-x)
        if bounded:
            num = num + ratio * i0e(x) * np.exp(-(2.0 * self.reD - rD) * z)
        return num / u

    # ---- Laplace-space solutions ---------------------------------------------
    def pD_hat(self, u, rD=1.0):
        """Laplace-space p^_D for a constant rate, including skin and storage.

        Well (Eq. 13.76):  p^_wf,D = A / (u [1 + u C_D A]),  A = S + u p^_D,unit
        For an infinite reservoir u p^_D,unit = K0^1(sqrt(u)) (Eqs. 13.74-13.75);
        Sec. 13.11 notes the same transform works for any finite-radius solution.
        Radius rD > 1: p^_D = u q^_sf p^_D,unit(rD), q^_sf = 1/u - C_D u p^_wf,D.
        """
        A = self.skin + u * self._pD_unit(u, 1.0)
        pwf = A / (u * (1.0 + self.CD * u * A))
        if rD == 1.0:
            return self.pd_factor * pwf
        qsf = 1.0 / u - self.CD * u * pwf          # sandface rate (storage unloading)
        return self.pd_factor * u * qsf * self._pD_unit(u, rD)

    def qD_hat(self, u):
        """Laplace-space q^_D at constant wellbore pressure (Eq. 13.103, with skin).

        q^_D = 1 / (u A), A = S + u p^_D,unit; for S = 0 and an infinite
        reservoir this is K1(sqrt(u)) / (sqrt(u) K0(sqrt(u))). Storage has no effect.
        """
        A = self.skin + u * self._pD_unit(u, 1.0)
        return 1.0 / (u * A)

    # ---- time-domain results -------------------------------------------------
    def pressure(self, tD, rD=1.0, N=N_DEFAULT):
        """Dimensionless pressure p_D(t_D) at radius rD (rD = 1 is the well)."""
        self._check_rD(rD)
        return stehfest(lambda u: self.pD_hat(u, rD), tD, N)

    def derivative(self, tD, rD=1.0, N=N_DEFAULT):
        """Bourdet derivative dp_D/d(ln t_D) = t_D dp_D/dt_D   (Eq. 13.133).

        Done in Laplace space: L{dp_D/dt_D} = u p^_D(u) since p_D(0) = 0 (Sec. 13.5),
        so no numerical differencing is needed.
        """
        self._check_rD(rD)
        return np.asarray(tD, float) * stehfest(lambda u: u * self.pD_hat(u, rD), tD, N)

    def _check_constant_pressure(self):
        if self.well == "line":
            raise ValueError("a well at constant pressure needs well='finite'")
        if self.CD > 0.0:
            warnings.warn("wellbore storage has no effect at constant wellbore "
                          "pressure; CD is ignored", stacklevel=3)

    def rate(self, tD, N=N_DEFAULT):
        """Dimensionless rate q_D(t_D) for a well at constant pressure (Eq. 13.103)."""
        self._check_constant_pressure()
        return stehfest(self.qD_hat, tD, N)

    def cumulative(self, tD, N=N_DEFAULT):
        """Dimensionless cumulative Q_D(t_D) = q^_D / u inverted (Eq. 13.105)."""
        self._check_constant_pressure()
        return stehfest(lambda u: self.qD_hat(u) / u, tD, N)


def bourdet_type_curve(tD_over_CD, CDe2S, N=N_DEFAULT):
    """p_D and Bourdet derivative vs t_D/C_D for one value of C_D e^{2S} (Fig. 13.6).

    Uses the equivalent wellbore radius r_we = r_w e^{-S} (Eq. 13.72): in r_we
    units t_D e^{2S} and C_D e^{2S} replace t_D and C_D and the skin disappears,
    so the curve depends only on t_D/C_D and C_D e^{2S}. Negative skins work.
    """
    m = RadialModel(CD=CDe2S)
    tDa = np.asarray(tD_over_CD, dtype=float) * CDe2S
    return m.pressure(tDa, N=N), m.derivative(tDa, N=N)


# =============================================================================
# 3. Self-check against exact results
# =============================================================================
def validate(N=N_DEFAULT, verbose=True):
    """Compare against exact results from Chapter 13. True if every check passes."""
    f = PD_FACTOR
    rows = []

    def check(name, approx, exact, tol):
        err = float(np.max(np.abs(np.asarray(approx) - exact) / np.abs(exact)))
        rows.append((name, err, tol, err <= tol))

    t = np.logspace(-2, 2, 41)
    check("13.35  F = 1/u        -> 1", stehfest(lambda u: 1 / u, t, N), 1.0, 1e-8)
    check("13.35  F = 1/u^2      -> t", stehfest(lambda u: u**-2.0, t, N), t, 1e-5)
    check("13.35  F = 1/sqrt(u)  -> 1/sqrt(pi t)", stehfest(lambda u: u**-0.5, t, N),
          1 / np.sqrt(np.pi * t), 1e-5)
    check("13.35  F = 1/(u+1)    -> exp(-t), t <= 1",
          stehfest(lambda u: 1 / (u + 1), t[t <= 1], N), np.exp(-t[t <= 1]), 1e-4)

    td = np.logspace(0, 8, 33)
    line = RadialModel(well="line")
    check("13.54 vs 13.55  line source, rD = 1", line.pressure(td, N=N),
          line_source_exact(td), 1e-5)
    check("13.54 vs 13.55  line source, rD = 10", line.pressure(100 * td, rD=10, N=N),
          line_source_exact(100 * td, rD=10), 1e-5)

    r, tl = 100.0, np.logspace(5, 7, 9)
    r2 = r * r
    pss = f * (2 * (tl + 0.25) / (r2 - 1)
               - (3 * r2**2 - 4 * r2**2 * np.log(r) - 2 * r2 - 1) / (4 * (r2 - 1) ** 2))
    closed = RadialModel(outer="closed", reD=r)
    check("13.90  closed reD = 100, late time = exact PSS", closed.pressure(tl, N=N),
          pss, 1e-5)
    check("13.90  closed, derivative = 2 tD/(reD^2 - 1)", closed.derivative(tl, N=N),
          f * 2 * tl / (r2 - 1), 1e-4)

    cp = RadialModel(outer="constant_pressure", reD=r)
    check("13.91  constant-p reD = 100, pwD -> ln reD", cp.pressure(1e7, N=N),
          f * np.log(r), 1e-5)
    check("13.125 constant-p, rD = 10, pD -> ln(reD/rD)", cp.pressure(1e7, rD=10.0, N=N),
          f * np.log(r / 10.0), 1e-5)

    S, CD = 5.0, 1e3
    wbs = RadialModel(CD=CD, skin=S)
    te = np.array([1e-2, 1e-1])
    check("13.76  storage, early pwD = tD/CD (unit slope)", wbs.pressure(te, N=N),
          f * te / CD, 1e-4)
    tl = np.logspace(10, 12, 5)                # long after storage has died out
    check("13.76 -> 13.78  IARF with skin, late time", wbs.pressure(tl, N=N),
          f * 0.5 * (np.log(tl) + 0.80907 + 2 * S), 1e-5)
    check("13.133 storage + skin, late derivative = 1/2", wbs.derivative(tl, N=N),
          f * 0.5, 1e-5)
    p_tc, _ = bourdet_type_curve(1e5, 100.0 * np.exp(-4.0), N=N)   # C_D = 100, S = -2
    check("13.72  type curve, S = -2 -> Eq. 13.78", p_tc,
          f * 0.5 * (np.log(1e7) + 0.80907 - 4.0), 1e-4)

    dp, hom = RadialModel(omega=0.01, lam=1e-6), RadialModel()
    te = np.array([1.0, 3.0])                  # fissure-only period
    check("13.130 dual porosity, early p(t) = p_hom(t/omega)", dp.pressure(te, N=N),
          hom.pressure(te / 0.01, N=N), 1e-4)
    check("13.130 dual porosity, late  p(t) = p_hom(t)", dp.pressure(1e10, N=N),
          hom.pressure(1e10, N=N), 1e-5)
    w = dp.omega
    check("13.130 dual porosity, derivative minimum",
          dp.derivative(np.logspace(4, 5.5, 301), N=N).min(),
          f * 0.5 * (1 + w ** (1 / (1 - w)) - w ** (w / (1 - w))), 3e-3)

    check("13.105 closed aquifer reD = 5, Q_D -> (reD^2 - 1)/2",
          RadialModel(outer="closed", reD=5.0).cumulative(1e3, N=N), 12.0, 1e-5)
    te = np.array([1e-5, 1e-4])
    check("13.105 infinite, early Q_D = 2 sqrt(t/pi) + t/2",
          hom.cumulative(te, N=N), 2 * np.sqrt(te / np.pi) + te / 2, 1e-4)
    tw = np.logspace(-2, 3, 26)                # Edwardson et al. (1962) fit, ~1e-3
    mid, late = tw <= 200, tw > 200
    edw = np.empty_like(tw)
    edw[mid] = ((1.12838 * tw[mid]**0.5 + 1.19328 * tw[mid] + 0.269872 * tw[mid]**1.5
                 + 0.00855294 * tw[mid]**2) / (1 + 0.616599 * tw[mid]**0.5 + 0.0413008 * tw[mid]))
    edw[late] = (-4.29881 + 2.02566 * tw[late]) / np.log(tw[late])
    check("13.105 infinite Q_D vs Edwardson W_eD fit", hom.cumulative(tw, N=N), edw, 1e-3)

    tiny = np.logspace(-8, -4, 5)
    finite = all(np.all(np.isfinite(RadialModel(outer=o, reD=rr).pressure(tiny, N=N)))
                 for o, rr in [("infinite", np.inf), ("closed", 1e6), ("constant_pressure", 1e6)])
    rows.append(("robustness: no NaN for tD = 1e-8..1e-4, reD to 1e6", 0.0, 0.0, finite))

    if verbose:
        print(f"Stehfest self-check, N = {N}, PD_FACTOR = {PD_FACTOR:g} (Eq. 13.43)")
        print(f"{'Eq.    check':<55}{'max rel err':>12}{'tolerance':>11}  result")
        for name, err, tol, ok in rows:
            print(f"{name:<55}{err:12.1e}{tol:11.0e}  {'PASS' if ok else 'FAIL'}")
    return all(ok for *_, ok in rows)


# =============================================================================
# 4. Plotting: type curves labelled in the style of Fig. 13.4
# =============================================================================
# Every label is placed by _Labeler, which checks it against the plot frame,
# every plotted curve and every label already drawn. A label that cannot be
# placed cleanly slides along its curve; right-edge labels are spread apart
# and shrunk if needed; anything that still does not fit goes into a small
# legend, so every curve stays identified with any choice of parameters.
T_LABEL = "Dimensionless Time, $t_D$"
PD_LABEL = "Dimensionless Pressure & Derivative, $p_D$, $p_D'$"
# The curve sets drawn in the book, so the demo figures match the text exactly:
BOOK_S = (0, 5, 10, 20)                           # Fig. 13.4 (p. 202): 4 skins
BOOK_CD = (0, 1e2, 1e3, 1e4, 1e5)                 # Fig. 13.4: 5 storage values, 20 curves
BOOK_CDE2S = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0,  # Fig. 13.6 (p. 204): the 11 curves used
              1e1, 1e2, 1e4, 1e10, 1e30)          # for the match in Sec. 13.18.1, Fig. 13.7
_S_COLORS = ["black", "tab:red", "tab:green", "orange", "tab:blue", "tab:purple",
             "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]
_FAMILY = ["tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:red", "tab:brown",
           "tab:pink", "tab:olive", "tab:cyan", "tab:gray"]
_STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 1)),
           (0, (3, 1, 1, 1)), (0, (6, 2, 1, 2, 1, 2))]


def _num(v, style="auto"):
    """Number as mathtext.

    "auto":  0.05, 250, 10^{4}         (plain from 0.01 to 9999)
    "pow":   10^{2}, 3\\times10^{-3}    (always powers of ten, as in Fig. 13.6)
    "mixed": 10^{2}, 50, 500, 10^{4}    (powers of ten as 10^n, others plain, as in Fig. 13.4)
    """
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0**e
    if style == "mixed" and np.isclose(m, 1.0):
        return f"10^{{{e}}}"
    if style in ("auto", "mixed") and -2 <= e <= 3:
        return f"{v:g}"
    if np.isclose(m, 1.0):
        return f"10^{{{e}}}"
    return f"{m:.3g}\\times10^{{{e}}}"


def _palette(n, base):
    """The base colours if they suffice, otherwise n colours from viridis."""
    import matplotlib.pyplot as plt
    if n <= len(base):
        return list(base[:n])
    cmap = plt.get_cmap("viridis")
    return [cmap(0.9 * i / max(n - 1, 1)) for i in range(n)]


def _loglog(ax, xlim, ylim, equal_decades=False):
    """Log-log axes, optionally with equal-length decades (traditional type curves)."""
    from matplotlib.ticker import LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal_decades:
        ax.set_box_aspect(np.log10(ylim[1] / ylim[0]) / np.log10(xlim[1] / xlim[0]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10.0, numticks=30))
        axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=30))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", ls="-", lw=0.5, alpha=0.35)
    ax.grid(True, which="minor", ls=":", lw=0.4, alpha=0.3)


def _fit_height(fig, ax, width=8.0):
    """Give an equal-decade axes box the full figure width (height follows the decades)."""
    aspect = ax.get_box_aspect()
    if aspect:
        fig.set_size_inches(width, float(np.clip(1.0 + 0.88 * width * aspect, 3.0, 9.0)))


def _auto_ylim(curves, decades=None, floor=None):
    """Upper limit at the next decade above the data; lower limit `decades` below or `floor`."""
    top = max(np.nanmax(c[np.isfinite(c) & (c > 0)]) for c in curves)
    hi = 10.0 ** np.ceil(np.log10(top))
    lo = floor if floor is not None else hi / 10.0**decades
    return lo, hi


class _Labeler:
    """Collision-aware curve labels for one log-log axes (use after the final layout)."""

    def __init__(self, ax, pad=1.5):
        self.ax = ax
        ax.figure.canvas.draw()
        self.r = ax.figure.canvas.get_renderer()
        self.px = ax.figure.dpi / 72.0                     # pixels per point
        self.pad = pad * self.px
        self.frame = ax.get_window_extent(self.r)
        self.pts = np.empty((0, 2))                        # every curve, densified (pixels)
        self.fam = np.empty(0, dtype=object)               # family of each point
        self.boxes, self.edges, self.missing = [], [], []

    def track(self, x, y, family=None):
        """Register a plotted curve so labels keep clear of it.

        Curves of one family (a curve and its derivative, or one storage bundle)
        may touch each other; a label is only placed where its own family is
        clearly apart from every other family.
        """
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 2:
            return
        f = self.frame
        p = self.ax.transData.transform(np.column_stack([x[ok], y[ok]]))
        p[:, 0] = np.clip(p[:, 0], f.x0 - 20, f.x1 + 20)
        p[:, 1] = np.clip(p[:, 1], f.y0 - 20, f.y1 + 20)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        si = np.linspace(0.0, s[-1], int(s[-1] / 1.5) + 2)
        dense = np.column_stack([np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])])
        self.pts = np.vstack([self.pts, dense])
        fam = np.empty(len(dense), dtype=object)
        fam[:] = [family if family is not None else object()] * len(dense)
        self.fam = np.concatenate([self.fam, fam])

    def _size(self, text, fontsize, **kw):
        t = self.ax.figure.text(0, 0, text, fontsize=fontsize, **kw)
        bb = t.get_window_extent(self.r)
        t.remove()
        return bb.width, bb.height

    def _free(self, anchor, ang, u0, u1, v0, v1):
        """Box (in text coordinates u, v around `anchor`, rotated by ang) is clear?"""
        c, s, p = np.cos(ang), np.sin(ang), self.pad
        lu = np.array([u0 - p, u1 + p, u1 + p, u0 - p])
        lv = np.array([v0 - p, v0 - p, v1 + p, v1 + p])
        cx, cy = anchor[0] + lu * c - lv * s, anchor[1] + lu * s + lv * c
        f = self.frame
        if cx.min() < f.x0 or cx.max() > f.x1 or cy.min() < f.y0 or cy.max() > f.y1:
            return None
        box = (cx.min(), cy.min(), cx.max(), cy.max())
        for b in self.boxes:
            if not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]):
                return None
        d = self.pts - anchor
        u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
        if np.any((u >= u0 - p) & (u <= u1 + p) & (v >= v0 - p) & (v <= v1 + p)):
            return None
        return box

    def inline(self, x, y, text, color, prefer=0.5, above=True, offset=3.0, fontsize=8,
               legend=True, ls="-", family=None, min_gap=5.0, min_slope=None, **kw):
        """Label along the curve, rotated to follow it, at the free spot nearest `prefer`
        (0 = left end, 1 = right end of the part of the curve inside the plot).

        With `family`, only spots where other families are at least `min_gap`
        points away qualify; with `min_slope`, only spots where the log-log slope
        is at least that steep (e.g. the unit-slope storage line)."""
        from matplotlib.transforms import offset_copy
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(y) & (y > 0)
        lx, ly = np.log10(x[ok]), np.log10(y[ok])
        (xa, xb), (ya, yb) = np.log10(self.ax.get_xlim()), np.log10(self.ax.get_ylim())
        vis = (lx >= xa) & (lx <= xb) & (ly >= ya) & (ly <= yb)
        if vis.sum() >= 2:
            w, h = self._size(text, fontsize, **kw)
            a, b = lx[vis].min(), lx[vis].max()
            fr = np.linspace(0.0, 1.0, 61)
            sgn = 1.0 if above else -1.0
            others = (self.pts[np.array([f != family for f in self.fam], dtype=bool)]
                      if family is not None else None)
            for f in fr[np.argsort(np.abs(fr - prefer), kind="stable")]:
                xc = a + f * (b - a)
                yc, yn = np.interp([xc, xc + 0.01], lx, ly)
                if min_slope is not None and (yn - yc) / 0.01 < min_slope:
                    continue
                p0, p1 = self.ax.transData.transform([(10**xc, 10**yc), (10**(xc + 0.01), 10**yn)])
                if others is not None and len(others) and \
                        np.min(np.hypot(*(others - p0).T)) < min_gap * self.px:
                    continue
                ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
                nrm = np.array([-np.sin(ang), np.cos(ang)])
                box = self._free(p0 + sgn * offset * self.px * nrm, ang, -w / 2, w / 2,
                                 *((0.0, h) if above else (-h, 0.0)))
                if box is None:
                    continue
                tr = offset_copy(self.ax.transData, fig=self.ax.figure, units="points",
                                 x=sgn * offset * nrm[0], y=sgn * offset * nrm[1])
                self.ax.text(10**xc, 10**yc, text, transform=tr, rotation=np.degrees(ang),
                             rotation_mode="anchor", ha="center",
                             va="bottom" if above else "top", color=color,
                             fontsize=fontsize, **kw)
                self.boxes.append(box)
                return True
        if legend:
            self.missing.append((text, color, ls))
        return False

    def point(self, spots, text, color, fontsize=8, legend=True, ls="-", **kw):
        """Horizontal label at the first free spot of [(x, y, ha, va), ...]."""
        w, h = self._size(text, fontsize, **kw)
        for x0, y0, ha, va in spots:
            u0, u1 = {"left": (0, w), "right": (-w, 0), "center": (-w / 2, w / 2)}[ha]
            v0, v1 = {"bottom": (0, h), "top": (-h, 0), "center": (-h / 2, h / 2)}[va]
            box = self._free(self.ax.transData.transform((x0, y0)), 0.0, u0, u1, v0, v1)
            if box is None:
                continue
            self.ax.text(x0, y0, text, ha=ha, va=va, color=color, fontsize=fontsize, **kw)
            self.boxes.append(box)
            return True
        if legend:
            self.missing.append((text, color, ls))
        return False

    def auto(self, x, y, text, color, prefer=0.85, ls="-", family=None, **kw):
        """Right-edge label if the curve ends inside the plot, otherwise along the curve."""
        (xa, xb), (ya, yb) = np.log10(self.ax.get_xlim()), np.log10(self.ax.get_ylim())
        ye = y[-1]
        if np.isfinite(ye) and ye > 0 and ya <= np.log10(ye) <= yb and np.log10(x[-1]) >= xb - 0.01:
            self.edges.append((ye, text, color, ls, kw))
        else:
            self.inline(x, y, text, color, prefer=prefer, ls=ls, family=family, **kw)

    def _place_edges(self, fontsize, min_fontsize, header):
        if not self.edges:
            return
        ya, yb = np.log10(self.ax.get_ylim())
        items = sorted(self.edges, key=lambda it: it[0])
        n, fs = len(items), fontsize
        while True:                                        # shrink the font until they fit
            sep = 1.3 * fs * self.px / self.frame.height * (yb - ya)
            if n * sep <= (yb - ya) or fs <= min_fontsize:
                break
            fs -= 0.5
        if n * sep > (yb - ya):                            # too many: list them in a legend
            self.missing += [(t, c, ls) for _, t, c, ls, _ in items]
            return
        end = np.log10([it[0] for it in items])
        pos = end.copy()
        for _ in range(2000):                              # push overlapping labels apart
            moved = False
            for i in range(n - 1):
                gap = pos[i + 1] - pos[i]
                if gap < sep - 1e-9:
                    pos[i] -= (sep - gap) / 2
                    pos[i + 1] += (sep - gap) / 2
                    moved = True
            pos = np.clip(pos, ya + sep / 2, yb - sep / 2)
            if not moved:
                break
        tr = self.ax.get_yaxis_transform()                 # x: axes fraction, y: data
        for (ye, text, color, ls, kw), yl in zip(items, pos):
            self.ax.plot([1.0, 1.02], [ye, 10**yl], transform=tr, color=color, lw=0.6,
                         clip_on=False)
            self.ax.text(1.025, 10**yl, text, transform=tr, color=color, fontsize=fs,
                         va="center", ha="left", **kw)
        if header:
            self.ax.text(1.025, 10**min(yb, pos.max() + 1.6 * sep), header, transform=tr,
                         fontsize=fs, va="center", ha="left")

    def finish(self, header=None, fontsize=8, min_fontsize=6):
        """Draw the queued right-edge labels, then a legend for anything that did not fit."""
        self._place_edges(fontsize, min_fontsize, header)
        if self.missing:                                   # merge into the existing key
            from matplotlib.lines import Line2D
            handles = [Line2D([], [], color=c, ls=ls) for _, c, ls in self.missing]
            labels = [t.replace("\n", ", ") for t, _, _ in self.missing]
            title, old = None, self.ax.get_legend()
            if old is not None:
                handles = list(old.legend_handles) + handles
                labels = [t.get_text() for t in old.get_texts()] + labels
                title = old.get_title().get_text() or None
                old.remove()
            self.ax.legend(handles, labels, loc="best", fontsize=fontsize - 1, title=title,
                           title_fontsize=fontsize - 1, ncol=1 if len(labels) <= 9 else 2,
                           framealpha=0.9)


def _style_key(ax, entries, **kw):
    """Small legend that explains line styles only (like the book's storage key)."""
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color="0.3", ls=ls) for _, ls in entries],
              [t for t, _ in entries], fontsize=8, **kw)


# ---- figure builders: draw now, label after the layout is final -------------
def _draw_ramey(ax, S_values, CD_values, tD, N, ylim, equal_decades=True):
    S_values, CD_values = sorted(S_values), sorted(CD_values)
    colors = dict(zip(S_values, _palette(len(S_values), _S_COLORS)))
    styles = {cd: _STYLES[i % len(_STYLES)] for i, cd in enumerate(CD_values)}
    curves = {(S, cd): RadialModel(CD=cd, skin=S).pressure(tD, N=N)
              for S in S_values for cd in CD_values}
    for (S, cd), p in curves.items():
        ax.plot(tD, p, color=colors[S], ls=styles[cd], lw=1.2)
    ylim = ylim or _auto_ylim(curves.values(), decades=3)
    _loglog(ax, (tD[0], tD[-1]), ylim, equal_decades)
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel("Dimensionless Pressure, $p_D$")      # the book's axis title
    _style_key(ax, [(f"$C_D$ = ${_num(cd, 'mixed')}$", styles[cd]) for cd in CD_values],
               title="Wellbore storage", title_fontsize=8, loc="lower right")

    def label():
        L = _Labeler(ax)
        for (S, cd), p in curves.items():
            L.track(tD, p, family=("cd", cd))           # a storage bundle is one family
        cd0 = CD_values[0]
        for S in S_values:                       # skin at the right end (one per colour)
            L.auto(tD, curves[S, cd0], f"S={S:g}", colors[S], fontweight="bold")
        for S in S_values:                       # "C_D = 0" at the left, as in Fig. 13.4
            if cd0 == 0:
                L.inline(tD, curves[S, 0], "$C_D=0$", "k", prefer=0.0, fontsize=7.5,
                         legend=False, family=("cd", 0))
        for cd in CD_values:                     # storage along the top of each bundle
            if cd > 0:
                L.inline(tD, curves[S_values[-1], cd], f"$C_D={_num(cd, 'mixed')}$", "k",
                         prefer=0.0, fontsize=7.5, legend=False, family=("cd", cd),
                         min_slope=0.6)                  # only on the unit-slope part
        L.finish()
    return label


def _draw_bourdet(ax, values, x, N, ylim, equal_decades=True):
    values = sorted(values)
    colors = _palette(len(values), [])
    curves = [(v, *bourdet_type_curve(x, v, N=N), c) for v, c in zip(values, colors)]
    for v, p, d, c in curves:
        ax.plot(x, p, color=c, lw=1.3)
        ax.plot(x, d, color=c, lw=1.0, ls="--")
    ylim = ylim or (1e-2, max(1e3, _auto_ylim([p for _, p, _, _ in curves], 3)[1]))
    _loglog(ax, (x[0], x[-1]), ylim, equal_decades)
    ax.set_xlabel("Dimensionless Time / Storage, $t_D/C_D$")
    ax.set_ylabel(PD_LABEL)
    _style_key(ax, [("$p_D$", "-"), ("$p_D'$ (Eq. 13.133)", "--")], loc="upper left")

    def label():
        L = _Labeler(ax)
        for v, p, d, _ in curves:
            L.track(x, p, family=v)
            L.track(x, d, family=v)
        for v, p, _, c in curves:
            L.auto(x, p, f"${_num(v, 'pow')}$", c, prefer=0.9, family=v)
        L.finish(header="$C_De^{2S}$")
    return label


def _draw_boundary(ax, reD_values, outer, tD, N, ylim):
    reD_values = sorted(reD_values)
    colors = _palette(len(reD_values), _FAMILY)
    inf = RadialModel()
    p_inf, d_inf = inf.pressure(tD, N=N), inf.derivative(tD, N=N)
    curves = []
    for r, c in zip(reD_values, colors):
        m = RadialModel(outer=outer, reD=r)
        p, d = m.pressure(tD, N=N), m.derivative(tD, N=N)
        ax.plot(tD, p, color=c, lw=1.6)
        ax.plot(tD[d > 0], d[d > 0], color=c, lw=1.1, ls="--")
        curves.append((r, p, d, c))
    ax.plot(tD, p_inf, "k-", lw=1.0)
    ax.plot(tD, d_inf, "k--", lw=0.9)
    _loglog(ax, (tD[0], tD[-1]), ylim or (1e-2, 1e3), equal_decades=True)
    ax.set_ylabel("Dimensionless Pressure\n& Derivative, $p_D$, $p_D'$")
    _style_key(ax, [("$p_D$", "-"), ("$p_D'$ (Eq. 13.133)", "--")], loc="upper left")

    def label():
        L = _Labeler(ax)
        for r, p, d, _ in curves:
            L.track(tD, p, family=r)
            L.track(tD[d > 0], d[d > 0], family=r)
        L.track(tD, p_inf, family="inf")
        L.track(tD, d_inf, family="inf")
        for r, p, _, c in curves:
            L.auto(tD, p, f"$r_{{eD}}={_num(r)}$", c, prefer=0.9, family=r)
        L.auto(tD, p_inf, "Infinite", "k", prefer=0.95, family="inf")
        L.finish()
    return label


def _draw_dual_porosity(ax, cases, tD, N, ylim):
    inf = RadialModel()
    p_h, d_h = inf.pressure(tD, N=N), inf.derivative(tD, N=N)
    ax.plot(tD, p_h, "k-", lw=1.2)
    ax.plot(tD, d_h, "k--", lw=1.0)
    colors = _palette(len(cases), ["tab:blue", "tab:orange", "tab:green", "tab:purple",
                                   "tab:red", "tab:brown"])
    curves = []
    for (w, lam), c in zip(cases, colors):
        m = RadialModel(omega=w, lam=lam)
        p, d = m.pressure(tD, N=N), m.derivative(tD, N=N)
        ax.plot(tD, p, color=c, lw=1.4)
        ax.plot(tD, d, color=c, lw=1.0, ls="--")
        curves.append((w, lam, p, d, c))
    _loglog(ax, (tD[0], tD[-1]), ylim or (1e-2, 1e2))
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(PD_LABEL)
    _style_key(ax, [("$p_D$", "-"), ("$p_D'$", "--")], loc="upper left")

    def label():
        L = _Labeler(ax)
        L.track(tD, p_h, family="hom")
        L.track(tD, d_h, family="hom")
        for w, lam, p, d, _ in curves:
            L.track(tD, p, family=(w, lam))
            L.track(tD, d, family=(w, lam))
        for w, lam, p, d, c in curves:           # name each derivative dip
            i = int(np.argmin(d))
            t0, d0 = tD[i], d[i]
            L.point([(t0, d0 / 1.15, "center", "top"), (t0 * 1.6, d0, "left", "center"),
                     (t0 / 1.6, d0, "right", "center"), (t0, d0 * 1.15, "center", "bottom")],
                    f"$\\omega={_num(w)}$\n$\\lambda={_num(lam, 'pow')}$", c, ls="--")
        L.inline(tD, p_h, "Homogeneous", "k", prefer=0.0, above=False, fontsize=8,
                 family="hom")
        L.finish()
    return label


def _draw_constant_pressure(ax, reD_values, tD, N, ylim):
    reD_values = sorted(reD_values)
    colors = _palette(len(reD_values), _FAMILY)
    models = [(None, RadialModel(), "k")] + [
        (r, RadialModel(outer="closed", reD=r), c) for r, c in zip(reD_values, colors)]
    curves = []
    for r, m, c in models:
        Q, q = m.cumulative(tD, N=N), m.rate(tD, N=N)
        ax.plot(tD, Q, color=c, lw=1.4)
        ax.plot(tD[q > 0], q[q > 0], color=c, lw=1.0, ls="--")
        curves.append((r, Q, q, c))
    _loglog(ax, (tD[0], tD[-1]), ylim or (1e-2, 1e3))
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel("Dimensionless Cumulative $Q_D$ & Rate $q_D$")
    _style_key(ax, [("$Q_D$ (Eq. 13.105)", "-"), ("$q_D$ (Eq. 13.103)", "--")],
               loc="lower right")

    def label():
        L = _Labeler(ax)
        for r, Q, q, _ in curves:
            L.track(tD, Q, family=r)
            L.track(tD[q > 0], q[q > 0], family=r)
        for r, Q, _, c in curves:
            L.auto(tD, Q, "Infinite" if r is None else f"$r_{{eD}}={_num(r)}$", c,
                   prefer=0.9, family=r)
        L.finish()
    return label


def _finish(fig, jobs):
    fig.tight_layout()
    for job in jobs:
        job()
    return fig


# ---- public plotting functions ------------------------------------------------
def plot_ramey_type_curve(S_values=BOOK_S, CD_values=BOOK_CD, tD=None, ylim=None,
                          N=N_DEFAULT, title=None, equal_decades=True):
    """p_wD vs t_D for every (S, C_D) pair (Eq. 13.76), labelled like Fig. 13.4.

    The defaults draw exactly the book's figure: the same 20 curves, axes from
    10^2 to 10^8 and 10^-1 to 10^2, and decades of equal length on both axes,
    so field data plotted at the same scale can be laid over it (Sec. 13.18.1).
    equal_decades=False lets the plot fill the figure instead.

    Returns (fig, ax). Example:
        fig, ax = plot_ramey_type_curve(S_values=[0, 3, 8], CD_values=[0, 500, 5e3])
        fig.savefig("my_ramey.png", dpi=200, bbox_inches="tight")
    """
    import matplotlib.pyplot as plt
    tD = np.logspace(2, 8, 200) if tD is None else np.asarray(tD, float)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    job = _draw_ramey(ax, S_values, CD_values, tD, N, ylim, equal_decades)
    _fit_height(fig, ax)
    ax.set_title(title or "Ramey type curve: wellbore storage and skin (Eq. 13.76)", fontsize=10)
    return _finish(fig, [job]), ax


def plot_bourdet_type_curve(CDe2S_values=BOOK_CDE2S, tD_over_CD=None, ylim=None,
                            N=N_DEFAULT, title=None, equal_decades=True):
    """p_D and p_D' vs t_D/C_D for each C_D e^{2S} (Eqs. 13.72, 13.76, 13.133), as in Fig. 13.6.

    The defaults draw exactly the book's figure: the same 11 curves (10^-3 to
    10^30), axes from 10^-2 to 10^6 and 10^-2 to 10^3, and equal decades, so it
    can serve as the overlay for type-curve matching (Sec. 13.18.1, Fig. 13.7).

    Returns (fig, ax)."""
    import matplotlib.pyplot as plt
    x = np.logspace(-2, 6, 250) if tD_over_CD is None else np.asarray(tD_over_CD, float)
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    job = _draw_bourdet(ax, CDe2S_values, x, N, ylim, equal_decades)
    _fit_height(fig, ax)
    ax.set_title(title or "Bourdet type curve (Eqs. 13.72, 13.76, 13.133)", fontsize=10)
    return _finish(fig, [job]), ax


def plot_outer_boundaries(reD_values=(10, 100, 1000, 1e4), tD=None, ylim=None,
                          N=N_DEFAULT, title=None):
    """Closed (Eq. 13.90) and constant-pressure (Eq. 13.91) circles, with p_D'.

    Returns (fig, (ax_closed, ax_constant_pressure))."""
    import matplotlib.pyplot as plt
    tD = np.logspace(-2, 9, 600) if tD is None else np.asarray(tD, float)
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 7.6), sharex=True)
    jobs = [_draw_boundary(axs[0], reD_values, "closed", tD, N, ylim),
            _draw_boundary(axs[1], reD_values, "constant_pressure", tD, N, ylim)]
    axs[0].set_title("(a) Closed circle, Eq. 13.90", fontsize=10)
    axs[1].set_title("(b) Constant-pressure circle, Eq. 13.91 (Sec. 13.14)", fontsize=10)
    axs[1].set_xlabel(T_LABEL)
    fig.suptitle(title or "Finite-radius well, bounded circular reservoirs", fontsize=11)
    return _finish(fig, jobs), axs


def plot_dual_porosity(cases=((0.1, 1e-4), (0.01, 1e-6), (0.01, 1e-8)), tD=None,
                       ylim=None, N=N_DEFAULT, title=None):
    """p_D and p_D' for Warren-Root dual porosity, one curve per (omega, lambda).

    Returns (fig, ax)."""
    import matplotlib.pyplot as plt
    tD = np.logspace(0, 10, 300) if tD is None else np.asarray(tD, float)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    job = _draw_dual_porosity(ax, cases, tD, N, ylim)
    ax.set_title(title or "Dual porosity, Eqs. 13.129-13.130", fontsize=10)
    return _finish(fig, [job]), ax


def plot_constant_pressure_well(reD_values=(2, 4, 8, 16), tD=None, ylim=None,
                                N=N_DEFAULT, title=None):
    """Q_D and q_D for a well at constant pressure, infinite and closed outer circles.

    Returns (fig, ax)."""
    import matplotlib.pyplot as plt
    tD = np.logspace(-2, 4, 200) if tD is None else np.asarray(tD, float)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    job = _draw_constant_pressure(ax, reD_values, tD, N, ylim)
    ax.set_title(title or "Well at constant pressure, Eqs. 13.103 and 13.105", fontsize=10)
    return _finish(fig, [job]), ax


# =============================================================================
# 5. Demo: CSV and figures (book parameters)
# =============================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Chapter 13 Laplace solutions + Stehfest")
    parser.add_argument("--validate", action="store_true", help="run the self-check only")
    parser.add_argument("--show", action="store_true", help="open the figure windows")
    parser.add_argument("-N", type=int, default=N_DEFAULT, help="Stehfest terms (even)")
    parser.add_argument("--outdir", default=".", help="folder for CSV and PNG output")
    args = parser.parse_args(argv)
    if args.validate:
        raise SystemExit(0 if validate(args.N) else 1)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    N = args.N
    save = dict(dpi=200, bbox_inches="tight")

    # ------------------------------------------------------------- inputs ----
    td = np.logspace(-2, 9, 600)                 # dimensionless time range
    re_list = [10.0, 100.0, 1000.0, 10000.0]     # outer radii r_eD

    # ------------------------------------------------- CSV: Sec. 13.12 ----
    cols = {"tD": td,
            "pD_line_exact": line_source_exact(td),                       # Eq. 13.55
            "pD_line_stehfest": RadialModel(well="line").pressure(td, N=N)}  # Eq. 13.54
    cases = [("infinite", RadialModel())]
    cases += [(f"closed_reD{int(r)}", RadialModel(outer="closed", reD=r)) for r in re_list]
    cases += [(f"constp_reD{int(r)}", RadialModel(outer="constant_pressure", reD=r))
              for r in re_list]
    for name, m in cases:
        cols[f"pD_{name}"] = m.pressure(td, N=N)
        cols[f"dpD_{name}"] = m.derivative(td, N=N)
    csv = out / "pd_vs_td_bounded.csv"
    np.savetxt(csv, np.column_stack(list(cols.values())), delimiter=",",
               header=",".join(cols), comments="", fmt="%.10e")
    print(f"Wrote {csv}  ({len(td)} rows, N = {N}, PD_FACTOR = {PD_FACTOR:g})")
    show = ["tD", "pD_line_exact", "pD_line_stehfest", "pD_infinite", "dpD_infinite",
            "pD_closed_reD100", "pD_constp_reD100"]
    print("\nOne row per decade (line Stehfest is unreliable where p_D < ~1e-3):")
    print("".join(f"{c:>19}" for c in show))
    for d in range(-2, 10):
        i = int(np.argmin(np.abs(np.log10(td) - d)))
        print("".join(f"{cols[c][i]:19.6g}" for c in show))

    # ------------------------------------------------------------ figures ----
    fig, _ = plot_outer_boundaries(re_list, td, N=N, title="Finite-radius well, bounded "
                                   f"circular reservoirs (Stehfest N = {N})")
    fig.savefig(out / "fig1_outer_boundaries.png", **save)

    x = np.logspace(-1, 4, 200)                  # validation: Eq. 13.54 vs Eq. 13.55
    fig, (ax, ax_err) = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.3]})
    ax.plot(x, line_source_exact(x), "k-", lw=2.2, label="Line source, exact (Eq. 13.55)")
    xm = x[::8]
    ax.plot(xm, RadialModel(well="line").pressure(xm, N=N), "o", ms=4, mfc="none",
            color="tab:red", label="Line source, Stehfest (Eq. 13.54)")
    for rD, c in zip([1.0, 10.0, 100.0], ["tab:blue", "tab:green", "tab:orange"]):
        ax.plot(x, RadialModel().pressure(x * rD**2, rD=rD, N=N), color=c, lw=1.3,
                label=f"Finite radius (Eq. 13.52), $r_D={int(rD)}$")
    _loglog(ax, (1e-1, 1e4), (1e-2, 1e1))
    ax.set_ylabel("Dimensionless Pressure, $p_D$")
    ax.set_title("Validation: Stehfest vs exact line source; interference $r_D$",
                 fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    err = np.abs(RadialModel(well="line").pressure(x, N=N) / line_source_exact(x) - 1)
    ax_err.loglog(x, err, color="tab:red", lw=1.2)
    ax_err.set_xlabel("Dimensionless Time / Radius$^2$, $t_D/r_D^2$")
    ax_err.set_ylabel("Relative Error")
    ax_err.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "fig2_validation_line_source.png", **save)

    fig, _ = plot_ramey_type_curve(N=N, title="Ramey type curve: wellbore storage and "
                                   "skin, Eq. 13.76 (reproduces Fig. 13.4)")
    fig.savefig(out / "fig3_ramey_type_curve.png", **save)

    fig, _ = plot_bourdet_type_curve(N=N, title="Bourdet type curve, Eqs. 13.72 + 13.76 + "
                                     "13.133 (reproduces Fig. 13.6)")
    fig.savefig(out / "fig4_bourdet_type_curve.png", **save)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    jobs = [_draw_dual_porosity(ax, ((0.1, 1e-4), (0.01, 1e-6), (0.01, 1e-8)),
                                np.logspace(0, 10, 300), N, None),
            _draw_constant_pressure(ax2, (2, 4, 8, 16), np.logspace(-2, 4, 200), N, None)]
    ax.set_title("(a) Dual porosity, Eqs. 13.129-13.130", fontsize=10)
    ax2.set_title("(b) Well at constant pressure, Eqs. 13.103 and 13.105", fontsize=10)
    _finish(fig, jobs)
    fig.savefig(out / "fig5_dual_porosity_constant_pressure.png", **save)

    print(f"Wrote figures to {out.resolve()}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
