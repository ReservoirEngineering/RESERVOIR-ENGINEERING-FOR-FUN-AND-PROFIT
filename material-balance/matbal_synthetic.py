"""Synthetic pressure and production history for practising with matbal.py.

Forward model with daily steps:
  * Oil rate follows an Arps hyperbolic decline (qi, Di, b).
  * Above Pb the producing GOR equals Rsi. Below Pb, or with a gas cap,
    GOR = Rs + (krg/kro)(mu_o Bo)/(mu_g Bg), with the oil-zone saturation
    So = (1 - Swi)(1 - Np/N) Bo/Boi and Corey relative permeabilities.
  * Average reservoir pressure is solved each day from the full material balance
    F = N*[Eo + m*Eg + (1 + m)*Efw], so the noise-free history fits it exactly.
Surveys are then sampled about every survey_days (+/- survey_jitter) and noise
is added: pressure +/- sigma_p psi, and oil, gas and water period-average rates
+/- sigma_qo, sigma_qg, sigma_qw (fractions, 1 standard deviation).

Usage (from this folder):
    python matbal_synthetic.py [input_file] [output_folder]
Defaults: matbal_synthetic_input.txt, written to this folder. Writes the three
matbal.py input files (matbal_pvt.txt, matbal_pressure.txt,
matbal_production.txt) and matbal_truth.txt with the true N and m.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from blackoil import BlackOil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, write_table  # noqa: E402

SPEC = {
    # reservoir
    'N': Param('true oil in place, STB', min=0),
    'm': Param('true gas cap ratio (0 = no gas cap; needs p_i = Pb)', 0.0, min=0),
    'p_i': Param('initial pressure, psia (use Pb when there is a gas cap)', min=0),
    'Swi': Param('connate water saturation, fraction', 0.2, min=0, max=0.99),
    'cw': Param('water compressibility, 1/psi', 3e-6, min=0),
    'cf': Param('formation compressibility, 1/psi', 4e-6, min=0),
    # fluid
    'API': Param('oil gravity, degAPI', min=0),
    'gamma_g': Param('gas specific gravity, air = 1', min=0),
    'T_F': Param('reservoir temperature, degF'),
    'Pb': Param('bubble point pressure, psia', min=0),
    # production
    'qi': Param('initial oil rate, STB/d', min=0),
    'Di': Param('initial decline rate, 1/year', min=0),
    'b': Param('Arps b exponent (0 < b <= 1)', 0.5, min=1e-6, max=1),
    'wor_i': Param('initial water-oil ratio, STB/STB', 0.001, min=0),
    'wor_growth': Param('water-oil ratio growth rate, 1/year', 0.3, min=0),
    'years': Param('length of the history, years', 10.0, min=0.5),
    # gas-oil relative permeability (Corey)
    'Sgc': Param('critical gas saturation', 0.05, min=0, max=1),
    'Sorg': Param('residual oil saturation to gas', 0.15, min=0, max=1),
    'krg_max': Param('gas end point', 0.6, min=0, max=1),
    'kro_max': Param('oil end point', 0.9, min=0, max=1),
    'n_g': Param('gas Corey exponent', 2.2, min=0),
    'n_o': Param('oil Corey exponent', 3.0, min=0),
    # sampling and noise
    'survey_days': Param('average days between surveys', 182.6, min=1),
    'survey_jitter': Param('surveys vary by up to +/- this many days', 24.0, min=0),
    'sigma_p': Param('pressure noise, psi (1 sd)', 7.0, min=0),
    'sigma_qo': Param('oil rate noise, fraction (1 sd)', 0.04, min=0),
    'sigma_qg': Param('gas rate noise, fraction (1 sd)', 0.05, min=0),
    'sigma_qw': Param('water rate noise, fraction (1 sd)', 0.10, min=0),
    'seed': Param('random seed (same seed, same data)', 11, kind=int),
}


def relperm(sg, c):
    span = 1 - c['Swi'] - c['Sgc'] - c['Sorg']
    sgn = min(max((sg - c['Sgc']) / span, 0.0), 1.0)
    son = min(max((1 - c['Swi'] - sg - c['Sorg']) / (1 - c['Swi'] - c['Sorg']), 0.0), 1.0)
    return c['krg_max'] * sgn ** c['n_g'], max(c['kro_max'] * son ** c['n_o'], 1e-6)


def simulate(c):
    """True daily history: t, P, Np, Gp, Wp (STB, scf, STB)."""
    N, m, pi = c['N'], c['m'], c['p_i']
    if m > 0 and pi > c['Pb'] + 1:
        raise InputError("a gas cap (m > 0) needs p_i equal to Pb")
    pb = min(c['Pb'], pi)
    fl = BlackOil(c['API'], c['gamma_g'], c['T_F'], pb)
    boi, bgi, rsi = fl.bo(pi), fl.bg(pi), fl.rsi
    ce = (c['cw'] * c['Swi'] + c['cf']) / (1 - c['Swi'])

    def et(p):
        eo = fl.bo(p) - boi + (rsi - fl.rs(p)) * fl.bg(p)
        eg = boi * (fl.bg(p) / bgi - 1)
        return eo + m * eg + (1 + m) * boi * ce * (pi - p)

    t = np.arange(int(c['years'] * 365.25) + 6, dtype=float)
    P, Np, Gp, Wp = (np.zeros_like(t) for _ in range(4))
    P[0] = pi
    gor = rsi
    for i in range(1, len(t)):
        ty = t[i] / 365.25
        qo = c['qi'] / (1 + c['b'] * c['Di'] * ty) ** (1 / c['b'])
        Np[i] = Np[i - 1] + qo
        Wp[i] = Wp[i - 1] + qo * c['wor_i'] * math.exp(c['wor_growth'] * ty)
        Gp[i] = Gp[i - 1] + qo * gor

        def resid(p):
            f = Np[i] * fl.bo(p) + (Gp[i] - Np[i] * fl.rs(p)) * fl.bg(p) + Wp[i]
            return f - N * et(p)
        if resid(300.0) * resid(pi + 1.0) > 0:
            raise InputError(f"production too large for N: reservoir pressure falls below 300 psia "
                             f"on day {t[i]:.0f}; lower qi or raise N")
        P[i] = brentq(resid, 300.0, pi + 1.0)
        p = P[i]
        if p >= fl.pb and m == 0:
            gor = rsi
        else:
            so = (1 - c['Swi']) * (1 - Np[i] / N) * fl.bo(p) / boi
            krg, kro = relperm(max(1 - c['Swi'] - so, 0.0), c)
            gor = fl.rs(p) + krg / kro * fl.mu_o(p) * fl.bo(p) / (fl.mu_g(p) * fl.bg(p))
    return t, P, Np, Gp, Wp, fl


def main():
    inp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('matbal_synthetic_input.txt')
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('.')
    try:
        c = read_parameters(inp, SPEC)
        t, P, Np, Gp, Wp, fl = simulate(c)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    rng = np.random.default_rng(c['seed'])

    dates = [0.0]
    while True:
        nxt = dates[-1] + c['survey_days'] + rng.uniform(-c['survey_jitter'], c['survey_jitter'])
        if nxt > t[-1]:
            break
        dates.append(float(round(nxt)))
    dates = np.array(dates)
    pm = np.interp(dates, t, P) + rng.normal(0, c['sigma_p'], len(dates))
    dt = np.diff(dates)
    rate = lambda cum, sd: np.diff(np.interp(dates, t, cum)) / dt * (1 + rng.normal(0, sd, len(dt)))
    qo, qg, qw = rate(Np, c['sigma_qo']), rate(Gp, c['sigma_qg']), rate(Wp, c['sigma_qw'])

    out.mkdir(parents=True, exist_ok=True)
    write_table(out / 'matbal_pressure.txt', {'t_days': dates, 'p_psia': pm},
                {'t_days': '{:.0f}', 'p_psia': '{:.1f}'},
                comment="Average reservoir pressure surveys (synthetic, from matbal_synthetic.py)")
    z = np.zeros(1)
    write_table(out / 'matbal_production.txt',
                {'t_days': dates, 'qo_stbd': np.r_[z, qo], 'qg_scfd': np.r_[z, qg], 'qw_bwpd': np.r_[z, qw]},
                {'t_days': '{:.0f}', 'qo_stbd': '{:.1f}', 'qg_scfd': '{:.0f}', 'qw_bwpd': '{:.2f}'},
                comment="Average rates over the period ending at t_days (synthetic, from matbal_synthetic.py)")
    (out / 'matbal_pvt.txt').write_text(
        "# Fluid and rock inputs for matbal.py\n"
        f"API     = {c['API']}         # oil gravity, degAPI\n"
        f"gamma_g = {c['gamma_g']}        # gas specific gravity, air = 1\n"
        f"T_F     = {c['T_F']}       # reservoir temperature, degF\n"
        f"Pb      = {c['Pb']}   # bubble point pressure, psia\n"
        f"Rsi     = {fl.rsi:.0f}         # solution GOR at Pb, scf/STB (-999 = Standing)\n"
        "co      = -999        # oil compressibility, 1/psi (-999 = Vasquez-Beggs)\n"
        f"cw      = {c['cw']:.1e}      # water compressibility, 1/psi\n"
        f"cf      = {c['cf']:.1e}      # formation compressibility, 1/psi\n"
        f"Swi     = {c['Swi']}         # connate water saturation\n"
        "m       = -999        # gas cap ratio (-999 = estimate it if saturated)\n", encoding='utf-8')
    (out / 'matbal_truth.txt').write_text(
        f"True values used by matbal_synthetic.py ({inp.name}, seed {c['seed']})\n"
        f"N = {c['N'] / 1e6:.2f} MMSTB\nm = {c['m']}\n"
        f"Noise: pressure {c['sigma_p']} psi; rates oil {c['sigma_qo']:.0%}, "
        f"gas {c['sigma_qg']:.0%}, water {c['sigma_qw']:.0%} (1 sd)\n"
        f"True pressure at the end: {P[-1]:.1f} psia; Np = {Np[-1] / 1e6:.3f} MMSTB "
        f"({Np[-1] / c['N']:.1%} of N)\n", encoding='utf-8')
    below = dates[np.interp(dates, t, P) < fl.pb]
    print(f"{len(dates)} surveys; pressure {P[0]:.0f} -> {P[-1]:.0f} psia; "
          f"Np = {Np[-1] / 1e6:.2f} MMSTB ({Np[-1] / c['N']:.1%} of N)"
          + (f"; below Pb from day {below[0]:.0f}" if len(below) and c['m'] == 0 else ""))
    print(f"Wrote matbal_pvt.txt, matbal_pressure.txt, matbal_production.txt, matbal_truth.txt in {out}")


if __name__ == '__main__':
    main()
