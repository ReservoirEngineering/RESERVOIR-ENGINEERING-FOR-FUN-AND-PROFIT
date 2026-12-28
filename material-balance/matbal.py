"""
Material balance analysis for an oil reservoir (Havlena-Odeh formulation):
oil in place N, and the gas cap ratio m when there is a gas cap, from a
pressure and production history.

Chooses the method from the initial state:
  1. Undersaturated (Pi > Pb): F = N*(Eo + Efw), straight line through the origin.
     Valid above AND below the bubble point with Pi as the reference state,
     because Eo includes the liberated-gas term (Rsi - Rs)*Bg. A gas cap
     cannot exist when Pi > Pb, so m = 0.
  2. Saturated, m known (m >= 0 in the input):
     F = N*(Eo + m*Eg + (1+m)*Efw), straight line through the origin.
  3. Saturated, m unknown (m = -999):
     F = N*(Eo + Efw) + (m*N)*(Eg + Efw), two-variable least squares through
     the origin; the F/Eo vs Eg/Eo plot is drawn for display. When Eg/Eo barely
     changes over the history, N and m cannot be separated: the code says so
     and prints N for a range of assumed m instead.
A Campbell plot (F/Et versus Np) checks for water influx.

Usage (from this folder):  python matbal.py [case_folder]
The case folder (default: this folder) holds three plain-text files:
  matbal_pvt.txt         fluid and rock inputs, one 'name = value' per line
  matbal_pressure.txt    average reservoir pressure surveys: t_days  p_psia
  matbal_production.txt  average rates over the period ENDING at t_days:
                         t_days  qo_stbd  qg_scfd  qw_bwpd
The analysis is done at the pressure-survey times; cumulative production is
interpolated to those times, so the two tables need not share dates.
Results go to the case folder: matbal_results.txt, matbal_table.txt and
matbal_*.png. PVT correlations are in blackoil.py.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

from blackoil import BlackOil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

SHOW_PLOTS = False          # True to pop up plot windows as well as saving PNGs
SATURATED_TOL_PSI = 25.0    # Pi within this of Pb (or below it) -> saturated

PVT_SPEC = {
    'API': Param('oil gravity, degAPI', min=0),
    'gamma_g': Param('gas specific gravity, air = 1', min=0),
    'T_F': Param('reservoir temperature, degF'),
    'Pb': Param('bubble point pressure, psia', min=0),
    'Rsi': Param('solution GOR at Pb, scf/STB (-999 = Standing)', -999.0),
    'co': Param('undersaturated oil compressibility, 1/psi (-999 = Vasquez-Beggs)', -999.0),
    'cw': Param('water compressibility, 1/psi', min=0),
    'cf': Param('formation compressibility, 1/psi', 0.0, min=0),
    'Swi': Param('connate water saturation, fraction', 0.2, min=0, max=0.99),
    'm': Param('gas cap ratio (-999 = estimate it; ignored if undersaturated)', -999.0),
}


def read_case(case_dir):
    folder = Path(case_dir)
    d = read_parameters(folder / 'matbal_pvt.txt', PVT_SPEC)
    p = read_table(folder / 'matbal_pressure.txt', ['t_days', 'p_psia'])
    q = read_table(folder / 'matbal_production.txt', ['t_days', 'qo_stbd', 'qg_scfd'], ['qw_bwpd'])
    q.setdefault('qw_bwpd', np.zeros_like(q['t_days']))
    for name, tab in (('matbal_pressure.txt', p), ('matbal_production.txt', q)):
        if np.any(np.diff(tab['t_days']) <= 0):
            raise InputError(f"{name}: t_days must increase down the table")
    return d, p, q


def cumulative_from_rates(t, rate):
    """Rates are averages over the period ending at t[i]."""
    cum = np.zeros_like(t)
    for i in range(1, len(t)):
        cum[i] = cum[i - 1] + rate[i] * (t[i] - t[i - 1])
    return cum


def mbe_terms(pvt, P, Np, Gp, Wp, Pi, Swi, cw, cf, Bw=1.0):
    Boi, Bgi, Rsi = pvt.bo(Pi), pvt.bg(Pi), pvt.rsi
    rows = []
    for p, np_, gp, wp in zip(P, Np, Gp, Wp):
        Bo, Bg, Rs = pvt.bo(p), pvt.bg(p), pvt.rs(p)
        F = np_ * Bo + (gp - np_ * Rs) * Bg + wp * Bw
        Eo = (Bo - Boi) + (Rsi - Rs) * Bg
        Eg = Boi * (Bg / Bgi - 1.0)
        Efw = Boi * (cw * Swi + cf) / (1.0 - Swi) * (Pi - p)
        rows.append(dict(P=p, Z=pvt.z(p), Bo=Bo, Bg=Bg, Rs=Rs, Np=np_, Gp=gp,
                         Wp=wp, F=F, Eo=Eo, Eg=Eg, Efw=Efw,
                         Rp=gp / np_ if np_ > 0 else float('nan')))
    return rows, Boi, Bgi


def fit_through_origin(x, y):
    """y = b*x. Returns b, R^2 (centered), standard error of b."""
    b = np.sum(x * y) / np.sum(x * x)
    res = y - b * x
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(res ** 2) / ss_tot if ss_tot > 0 else float('nan')
    dof = max(len(x) - 1, 1)
    se = math.sqrt(np.sum(res ** 2) / dof / np.sum(x * x))
    return b, r2, se


def fit_two_terms(x1, x2, y):
    """y = a*x1 + b*x2 (no intercept). Returns a, b, R^2, std errors."""
    X = np.column_stack([x1, x2])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(res ** 2) / ss_tot
    dof = max(len(y) - 2, 1)
    cov = np.sum(res ** 2) / dof * np.linalg.inv(X.T @ X)
    return coef[0], coef[1], r2, np.sqrt(np.diag(cov))


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _finish(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"  saved {os.path.basename(path)}")


def plot_straight_line(Et, F, P, Pb, N, r2, outdir, label):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    above = P > Pb
    ax.scatter(Et[above] , F[above] / 1e6, s=50, edgecolors='k',
               label='Above Pb')
    if (~above).any():
        ax.scatter(Et[~above], F[~above] / 1e6, s=50, marker='s',
                   edgecolors='k', label='Below Pb')
    xl = np.linspace(0, Et.max() * 1.05, 50)
    ax.plot(xl, N * xl / 1e6, 'r--',
            label=f'N = {N / 1e6:.1f} MMSTB, R² = {r2:.4f}')
    ax.set_xlabel(f'Total expansion, {label} (RB/STB)')
    ax.set_ylabel('F, underground withdrawal (MM RB)')
    ax.set_title('Material balance straight line (through origin)')
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    _finish(fig, os.path.join(outdir, 'matbal_F_vs_Et.png'))


def plot_campbell(Np, ratio, N, outdir):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(Np / 1e6, ratio / 1e6, 'o-', mec='k')
    ax.axhline(N / 1e6, color='r', ls='--', label=f'N = {N / 1e6:.1f} MMSTB')
    ax.set_xlabel('Np (MMSTB)')
    ax.set_ylabel('F / Et (MMSTB)')
    ax.set_title('Campbell plot: flat = volumetric, rising = water influx')
    ax.grid(alpha=0.3)
    ax.legend()
    _finish(fig, os.path.join(outdir, 'matbal_campbell.png'))


def plot_havlena_odeh_gascap(x, y, N, mN, r2, outdir):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y / 1e6, s=50, edgecolors='k')
    xl = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xl, (N + mN * xl) / 1e6, 'r--',
            label=f'N = {N / 1e6:.1f} MMSTB, m = {mN / N:.3f}\nR² = {r2:.4f}')
    ax.set_xlabel('(Eg + Efw) / (Eo + Efw)')
    ax.set_ylabel('F / (Eo + Efw) (MMSTB)')
    ax.set_title('Gas cap: intercept = N, slope = mN')
    ax.grid(alpha=0.3)
    ax.legend()
    _finish(fig, os.path.join(outdir, 'matbal_gascap_HO.png'))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(case_dir='.'):
    try:
        d, ptab, qtab = read_case(case_dir)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    tp, Pmeas = ptab['t_days'], ptab['p_psia']
    tq, qo, qg, qw = qtab['t_days'], qtab['qo_stbd'], qtab['qg_scfd'], qtab['qw_bwpd']

    Pi = Pmeas[0]
    Swi, cw, cf = d['Swi'], d['cw'], d['cf']
    Pb_in = d['Pb']
    saturated = Pi <= Pb_in + SATURATED_TOL_PSI
    Pb = min(Pb_in, Pi) if saturated else Pb_in
    pvt = BlackOil(d['API'], d['gamma_g'], d['T_F'], Pb,
                   rsi=d['Rsi'] if d['Rsi'] > 0 else None,
                   co=d['co'] if d['co'] > 0 else None)

    # cumulative production at production report times, then at survey times
    Np_q = cumulative_from_rates(tq, qo)
    Gp_q = cumulative_from_rates(tq, qg)
    Wp_q = cumulative_from_rates(tq, qw)
    keep = (tp >= tq[0]) & (tp <= tq[-1])
    t, P = tp[keep], Pmeas[keep]
    Np = np.interp(t, tq, Np_q)
    Gp = np.interp(t, tq, Gp_q)
    Wp = np.interp(t, tq, Wp_q)

    rows, Boi, Bgi = mbe_terms(pvt, P, Np, Gp, Wp, Pi, Swi, cw, cf)
    F = np.array([r['F'] for r in rows])
    Eo = np.array([r['Eo'] for r in rows])
    Eg = np.array([r['Eg'] for r in rows])
    Efw = np.array([r['Efw'] for r in rows])
    use = Np > 0

    print(f"Initial pressure {Pi:.1f} psia, bubble point {Pb_in:.1f} psia")
    print(f"Boi = {Boi:.4f} RB/STB, Bgi = {Bgi:.6f} RB/scf, Rsi = {pvt.rsi:.1f} scf/STB")

    res = dict(case=None, N=None, m=None, G=None, r2=None, seN=None, sem=None,
               N_above=None)
    if not saturated:
        # ---------- undersaturated: no gas cap possible ----------
        res['case'] = 'Undersaturated (Pi > Pb): F = N(Eo + Efw)'
        if d['m'] > 0:
            print("NOTE: m > 0 in input ignored - a gas cap cannot exist when Pi > Pb.")
        Et = Eo + Efw
        N, r2, se = fit_through_origin(Et[use], F[use])
        res.update(N=N, r2=r2, seN=se, m=0.0)
        ab = use & (P > Pb)
        if ab.sum() >= 2:
            res['N_above'] = fit_through_origin(Et[ab], F[ab])[0]
        Et_label = 'Eo + Efw'
    else:
        Et_base = Eo + Efw
        if d['m'] >= 0:
            m = d['m']
            res['case'] = f'Saturated, m = {m:g} (input): F = N(Eo + mEg + (1+m)Efw)'
            Et = Eo + m * Eg + (1 + m) * Efw
            N, r2, se = fit_through_origin(Et[use], F[use])
            res.update(N=N, r2=r2, seN=se, m=m)
        else:
            res['case'] = 'Saturated, m estimated: F = N(Eo+Efw) + mN(Eg+Efw)'
            N, mN, r2, se2 = fit_two_terms(Et_base[use], (Eg + Efw)[use], F[use])
            m = mN / N
            x = (Eg + Efw)[use] / Et_base[use]
            y = F[use] / Et_base[use]
            plot_havlena_odeh_gascap(x, y, N, mN, r2, case_dir)
            # N and m can only be separated if Eg/Eo changes over the history
            spread = (x.max() - x.min()) / x.mean()
            rel_se_N = se2[0] / abs(N) if N else float('inf')
            resolvable = N > 0 and m >= 0 and rel_se_N < 0.15 and spread > 0.25
            # N for a range of assumed m, so the user can see the trade-off
            table = []
            for mt in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                Et_m = (Eo + mt * Eg + (1 + mt) * Efw)[use]
                Nm, r2m, _ = fit_through_origin(Et_m, F[use])
                table.append((mt, Nm, r2m))
            res['m_table'] = table
            print(f"Eg/Eo varies only {spread:.0%} over the history.")
            print("  Assumed m     N (MMSTB)    R²")
            for mt, Nm, r2m in table:
                print(f"  {mt:9.2f} {Nm / 1e6:12.1f} {r2m:9.4f}")
            if not resolvable:
                print("WARNING: N and m cannot be separated from these data - "
                      "Eo and Eg move together, so many (N, m) pairs fit equally "
                      "well. Enter m from geology/logs in matbal_pvt.txt and rerun.")
                res.update(case=res['case'] + '  [NOT RESOLVABLE - see N vs m table]',
                           N=float('nan'), m=float('nan'), r2=r2, seN=float('nan'))
                res['G'] = float('nan')
                write_outputs(case_dir, d, pvt, Pi, Pb, Boi, Bgi, saturated, res,
                              t, rows, np.full(len(t), np.nan))
                return res
            res.update(N=N, r2=r2, seN=se2[0], m=m,
                       sem=abs(m) * math.hypot(se2[1] / mN if mN else 0,
                                               se2[0] / N))
            Et = Eo + m * Eg + (1 + m) * Efw
        Et_label = 'Eo + mEg + (1+m)Efw'
        res['G'] = res['m'] * res['N'] * Boi / Bgi

    ratio = np.where(Et > 0, F / np.where(Et > 0, Et, 1), np.nan)
    plot_straight_line(Et[use], F[use], P[use], Pb, res['N'], res['r2'],
                       case_dir, Et_label)
    plot_campbell(Np[use], ratio[use], res['N'], case_dir)

    # Campbell trend check: compare the last third with the first third
    r = ratio[use]
    k = max(len(r) // 3, 1)
    drift = (np.nanmean(r[-k:]) - np.nanmean(r[:k])) / res['N']
    if drift > 0.10:
        print(f"WARNING: F/Et rises {drift:.0%} over the history - "
              "possible water influx; N is overstated.")
    elif drift < -0.10:
        print(f"WARNING: F/Et falls {-drift:.0%} - check PVT, cf, or whether "
              "pressures are true reservoir averages.")

    print("\nRESULT:", res['case'])
    print(f"  N  = {res['N'] / 1e6:.2f} MMSTB  (±{res['seN'] / 1e6:.2f}, 1 s.e.)")
    if res['N_above']:
        print(f"  N from points above Pb only = {res['N_above'] / 1e6:.2f} MMSTB")
    if saturated:
        print(f"  m  = {res['m']:.3f}" + (f"  (±{res['sem']:.3f})" if res['sem'] else ''))
        print(f"  G  = {res['G'] / 1e9:.2f} Bscf (free gas in cap)")
    print(f"  R² = {res['r2']:.4f}")

    write_outputs(case_dir, d, pvt, Pi, Pb, Boi, Bgi, saturated, res, t, rows, Et)
    return res


def write_outputs(case_dir, d, pvt, Pi, Pb, Boi, Bgi, saturated, res, t, rows, Et):
    with open(os.path.join(case_dir, 'matbal_results.txt'), 'w') as f:
        f.write("MATERIAL BALANCE ANALYSIS\n" + "=" * 60 + "\n\n")
        f.write("INPUT DATA\n" + "-" * 30 + "\n")
        f.write(f"API gravity                {d['API']:10.2f}\n")
        f.write(f"Gas specific gravity       {d['gamma_g']:10.4f}\n")
        f.write(f"Reservoir temperature      {d['T_F']:10.1f} degF\n")
        f.write(f"Bubble point (input)       {d['Pb']:10.1f} psia\n")
        f.write(f"Water compressibility      {d['cw']:10.2e} 1/psi\n")
        f.write(f"Formation compressibility  {d['cf']:10.2e} 1/psi\n")
        f.write(f"Connate water saturation   {d['Swi']:10.3f}\n")
        co_src = 'input' if d['co'] > 0 else 'Vasquez-Beggs at Pi'
        f.write(f"Oil compressibility        {pvt.co(Pi):10.2e} 1/psi ({co_src})\n\n")
        f.write("INITIAL CONDITIONS\n" + "-" * 30 + "\n")
        f.write(f"Initial pressure           {Pi:10.1f} psia\n")
        f.write(f"Bubble point used          {Pb:10.1f} psia\n")
        f.write(f"Reservoir state            {'saturated' if saturated else 'undersaturated'}\n")
        f.write(f"Boi                        {Boi:10.4f} RB/STB\n")
        f.write(f"Bgi                        {Bgi:10.6f} RB/scf\n")
        f.write(f"Rsi                        {pvt.rsi:10.1f} scf/STB\n")
        f.write(f"Pseudo-critical P, T       {pvt.ppc:10.1f} psia, {pvt.tpc:.1f} degR\n\n")
        f.write("RESULT\n" + "-" * 30 + "\n")
        f.write(f"Method: {res['case']}\n")
        if res.get('m_table'):
            f.write("N for assumed gas cap ratios:\n      m    N (MMSTB)      R²\n")
            for mt, Nm, r2m in res['m_table']:
                f.write(f"  {mt:5.2f} {Nm / 1e6:12.1f} {r2m:9.4f}\n")
            if math.isnan(res['N']):
                f.write("N and m cannot be separated from these data; enter m in matbal_pvt.txt.\n")
        f.write(f"N (OOIP)                   {res['N'] / 1e6:10.2f} MMSTB  (s.e. {res['seN'] / 1e6:.2f})\n")
        if res['N_above']:
            f.write(f"N, above-Pb points only    {res['N_above'] / 1e6:10.2f} MMSTB\n")
        if saturated:
            f.write(f"Gas cap ratio m            {res['m']:10.3f}\n")
            f.write(f"Gas cap free gas G         {res['G'] / 1e9:10.2f} Bscf\n")
        f.write(f"R-squared                  {res['r2']:10.4f}\n")

    with open(os.path.join(case_dir, 'matbal_table.txt'), 'w') as f:
        hdr = (f"{'Time':>7} {'P':>8} {'Z':>7} {'Bo':>7} {'Bg':>9} {'Rs':>6} "
               f"{'Np':>10} {'Gp':>12} {'Rp':>6} {'F':>11} {'Eo':>9} {'Eg':>9} "
               f"{'Efw':>9} {'Et':>9} {'F/Et':>10}\n")
        units = (f"{'days':>7} {'psia':>8} {'':>7} {'RB/STB':>7} {'RB/scf':>9} "
                 f"{'scf/STB':>6} {'STB':>10} {'scf':>12} {'scf/STB':>6} {'RB':>11} "
                 f"{'RB/STB':>9} {'RB/STB':>9} {'RB/STB':>9} {'RB/STB':>9} {'MMSTB':>10}\n")
        f.write(hdr + units + "-" * len(hdr) + "\n")
        for ti, r, et in zip(t, rows, Et):
            ratio = r['F'] / et / 1e6 if et > 0 else float('nan')
            f.write(f"{ti:7.0f} {r['P']:8.1f} {r['Z']:7.4f} {r['Bo']:7.4f} "
                    f"{r['Bg']:9.6f} {r['Rs']:6.1f} {r['Np']:10.0f} {r['Gp']:12.0f} "
                    f"{r['Rp']:6.0f} {r['F']:11.0f} {r['Eo']:9.5f} {r['Eg']:9.5f} "
                    f"{r['Efw']:9.5f} {et:9.5f} {ratio:10.2f}\n")
    print("  wrote matbal_results.txt and matbal_table.txt")


if __name__ == '__main__':
    import matplotlib
    if not SHOW_PLOTS:
        matplotlib.use('Agg')
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
