#!/usr/bin/env python3
"""
ddbu_generate.py  --  synthetic drawdown and buildup test from the Stehfest radial model

Usage:   python ddbu_generate.py [input_file]        (default: ddbu_input.txt)

Model (STEHFEST.py, Laplace solution inverted with the Stehfest algorithm):
  well with wellbore storage C and skin S, in an infinite reservoir (re = 999999),
  a closed circle, or a constant-pressure circle.  For S < 0 the solution is run in the
  equivalent-wellbore frame, r_we = r_w exp(-S) (Eq. 13.72).
  Buildup = drawdown response at (t_prod + dt) minus the same response at dt (a rate change of
  -q), which is the exact surface shut-in for the storage model, afterflow included.

Writes (stem = input file name without extension):
  <stem>_drawdown.dat   t, p_wf, dp, dp'            <stem>_dd_semilog.png (MDH-style), <stem>_dd_loglog.png
  <stem>_buildup.dat    dt, p_ws, dp_shutin, dp', Horner ratio, equivalent time
                        <stem>_horner.png, <stem>_bu_loglog.png
dp' is the Bourdet derivative d(dp)/d(ln t) with window L.  The data are SYNTHETIC.
Log-log plots use whole decades with equal inches per decade on both axes.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from STEHFEST import RadialModel

INF_RE = 999999.0

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "title": Param("plot title", "Synthetic drawdown and buildup", kind=str),
    "p_i": Param("initial pressure, psia", min=0),
    "phi": Param("porosity, fraction", min=0, max=1),
    "k": Param("permeability, md", min=0),
    "skin": Param("skin factor"),
    "re": Param("drainage radius, ft (999999 = infinite reservoir)", min=0),
    "rw": Param("wellbore radius, ft", min=0),
    "h": Param("net pay, ft", min=0),
    "ct": Param("total compressibility, 1/psi", min=0),
    "Bo": Param("formation volume factor, RB/STB", min=0),
    "mu": Param("viscosity, cp", min=0),
    "C": Param("wellbore storage, bbl/psi (0 = none)", 0.0, min=0),
    "q": Param("constant rate, STB/D", min=0),
    "t_prod": Param("production (drawdown) time, hr", min=0),
    "t_shut": Param("shut-in time, hr", min=0),
    "boundary": Param("closed or constant_pressure (ignored when re = 999999)", "closed", kind=str),
    "npts": Param("output points per period", 150, kind=int, min=10),
    "t_first": Param("first time, hr", 0.001, min=0),
    "L": Param("Bourdet smoothing window, ln-time units", 0.1, min=0),
    "N": Param("Stehfest terms (even)", 12, kind=int, min=2),
    "noise_psi": Param("gauge noise, psi (Gaussian)", 0.0, min=0),
    "seed": Param("random seed for the noise", 1, kind=int),
}


def read_input(path):
    """Read 'name = value' lines (see utilities/textinput.py)."""
    try:
        d = read_parameters(path, SPEC)
        if d["boundary"] not in ("closed", "constant_pressure"):
            raise InputError(f"{Path(path).name}: boundary must be closed or constant_pressure")
        if d["N"] % 2:
            raise InputError(f"{Path(path).name}: N (Stehfest terms) must be even")
    except InputError as e:
        raise SystemExit(f"Input error: {e}")
    return d


def make_model(d):
    """Return (model, tD(t), pressure scale in psi per unit p_D)."""
    S = d["skin"]
    rwe = d["rw"] * np.exp(-S) if S < 0 else d["rw"]      # equivalent wellbore radius for S < 0
    s_in = 0.0 if S < 0 else S
    CD = 0.8936 * d["C"] / (d["phi"] * d["ct"] * d["h"] * rwe ** 2)
    if d["re"] >= INF_RE:
        m = RadialModel(outer="infinite", skin=s_in, CD=CD)
    else:
        outer = "closed" if d["boundary"] == "closed" else "constant_pressure"
        m = RadialModel(outer=outer, reD=d["re"] / rwe, skin=s_in, CD=CD)
    tD = lambda t: 0.0002637 * d["k"] * np.asarray(t) / (d["phi"] * d["mu"] * d["ct"] * rwe ** 2)
    f = 141.2 * d["q"] * d["Bo"] * d["mu"] / (d["k"] * d["h"])
    return m, tD, f


def bourdet(t, dp, L):
    """Smoothed Bourdet derivative d(dp)/d(ln t); NaN at the two ends."""
    n = len(t)
    der = np.full(n, np.nan)
    lt = np.log(t)
    for i in range(1, n - 1):
        j = i - 1
        while j > 0 and lt[i] - lt[j] < L:
            j -= 1
        k = i + 1
        while k < n - 1 and lt[k] - lt[i] < L:
            k += 1
        dl, dr = lt[i] - lt[j], lt[k] - lt[i]
        der[i] = ((dp[i] - dp[j]) / dl * dr + (dp[k] - dp[i]) / dr * dl) / (dl + dr)
    return der


def logspace_incl(a, b, n):
    x = np.logspace(np.log10(a), np.log10(b), n)
    x[-1] = b
    return x


def loglog_axes(ax, x, ys):
    """Whole-decade limits, equal inches per decade on x and y."""
    x = np.asarray(x); y = np.concatenate([np.asarray(v)[np.isfinite(v) & (np.asarray(v) > 0)] for v in ys])
    x0, x1 = np.floor(np.log10(x.min())), np.ceil(np.log10(x.max()))
    y0, y1 = np.floor(np.log10(y.min())), np.ceil(np.log10(y.max()))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(10 ** x0, 10 ** x1); ax.set_ylim(10 ** y0, 10 ** y1)
    ax.set_box_aspect((y1 - y0) / (x1 - x0))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10.0, numticks=30))
        axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=30))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", lw=0.5, alpha=0.4); ax.grid(True, which="minor", ls=":", lw=0.4, alpha=0.3)
    return (y1 - y0) / (x1 - x0)


def loglog_fig(t, dp, dpd, xl, title, path, dpd2=None, win=None, plateau=None, lab=(r"$\Delta p'$", r"$\Delta p'$ on equivalent time")):
    w = 8.0
    fig, ax = plt.subplots(figsize=(w, 6))
    ok = np.isfinite(dpd) & (dpd > 0)
    ax.plot(t, dp, "-", color="#1f4fd8", lw=2, label=r"$\Delta p$")
    ax.plot(t[ok], dpd[ok], "-", color="#d62728", lw=2, label=lab[0])
    ys = [dp, dpd]
    if dpd2 is not None:
        ok2 = np.isfinite(dpd2) & (dpd2 > 0)
        ax.plot(t[ok2], dpd2[ok2], "--", color="#e68a00", lw=2, label=lab[1]); ys.append(dpd2)
    asp = loglog_axes(ax, t, ys)
    if plateau is not None:
        ax.axhline(plateau, color="gray", lw=1, ls=":", label=f"radial-flow level {plateau:.1f} psi")
    if win is not None:
        ax.axvspan(win[0], win[1], color="#2ca02c", alpha=0.15, label="radial-flow window (Horner line)")
    fig.set_size_inches(w, float(np.clip(1.2 + 0.85 * w * asp, 3.5, 10)))
    ax.set_xlabel(xl); ax.set_ylabel("pressure change (psi)"); ax.set_title(title + " (synthetic)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def write_dat(path, header, cols, names):
    with open(path, "w") as fh:
        for ln in header:
            fh.write("# " + ln + "\n")
        fh.write("# " + "\t".join(names) + "\n")
        for row in zip(*cols):
            fh.write("\t".join("nan" if not np.isfinite(v) else f"{v:.9g}" for v in row) + "\n")


def main():
    inp = Path(sys.argv[1] if len(sys.argv) > 1 else "ddbu_input.txt")
    d = read_input(inp)
    stem = inp.with_suffix("")
    rng = np.random.default_rng(d["seed"])
    m, tD, f = make_model(d)
    N, L = d["N"], d["L"]
    dpD = lambda t: np.array([m.pressure(tD(x), N=N) for x in np.atleast_1d(t)]).ravel()
    tp, ts = d["t_prod"], d["t_shut"]

    # ---- drawdown ----
    t = logspace_incl(d["t_first"], tp, d["npts"])
    dp = f * dpD(t)
    if d["noise_psi"] > 0:
        dp = dp + rng.normal(0, d["noise_psi"], len(dp))
    pwf = d["p_i"] - dp
    dpd = bourdet(t, dp, L)
    hdr = [d["title"] + "  --  SYNTHETIC DATA (Stehfest radial model)",
           f"p_i={d['p_i']} phi={d['phi']} k={d['k']} S={d['skin']} re={d['re']} rw={d['rw']} h={d['h']} ct={d['ct']} Bo={d['Bo']} mu={d['mu']} C={d['C']} q={d['q']} boundary={d['boundary'] if d['re'] < INF_RE else 'infinite'}",
           f"drawdown for {tp} hr; dp' = d(dp)/d(ln t), Bourdet window L={L}"]
    write_dat(f"{stem}_drawdown.dat", hdr, [t, pwf, dp, dpd], ["t_hr", "pwf_psia", "dp_psi", "dp_prime_psi"])

    # ---- buildup (superposition of -q at the shut-in time) ----
    dt = logspace_incl(d["t_first"], ts, d["npts"])
    pwf_s = float(d["p_i"] - f * dpD(tp)[0])                      # flowing pressure at shut-in (noise-free)
    dpws = f * (dpD(tp + dt) - dpD(dt))                  # p_i - p_ws
    pws = d["p_i"] - dpws
    if d["noise_psi"] > 0:
        pws = pws + rng.normal(0, d["noise_psi"], len(pws))
    dps = pws - pwf_s                                     # shut-in pressure change
    dpsd = bourdet(dt, dps, L)
    horner = (tp + dt) / dt
    teq = tp * dt / (tp + dt)
    dpse = bourdet(teq, dps, L)                           # derivative on equivalent time = d(dp)/d ln(t_eq)
    hdr2 = [d["title"] + "  --  SYNTHETIC BUILDUP DATA",
            f"t_prod={tp} hr  shut-in {ts} hr  p_wf(shut-in)={pwf_s:.4f} psia  p_i={d['p_i']}",
            "dp_shutin = p_ws - p_wf(dt=0); dp' = d(dp_shutin)/d(ln dt); dp'_teq = d(dp_shutin)/d(ln t_eq) (its radial-flow plateau equals the Horner slope / 2.303); Bourdet window L; Horner ratio=(t_prod+dt)/dt; teq=t_prod*dt/(t_prod+dt)"]
    write_dat(f"{stem}_buildup.dat", hdr2, [dt, pws, dps, dpsd, dpse, horner, teq],
              ["dt_hr", "pws_psia", "dp_shutin_psi", "dp_prime_psi", "dp_prime_teq_psi", "horner_ratio", "t_equiv_hr"])

    # ---- IARF line on the buildup: window where the equivalent-time derivative sits on the 70.6 q B mu/(k h) plateau ----
    plateau = 70.6 * d["q"] * d["Bo"] * d["mu"] / (d["k"] * d["h"])
    ok = np.isfinite(dpse) & (np.abs(dpse / plateau - 1) < 0.06)
    # keep only the longest contiguous run (the hump crossing the plateau is not IARF)
    best, start = (0, 0), None
    for i, v in enumerate(list(ok) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            best = max(best, (i - start, start)); start = None
    run = np.zeros(len(ok), bool)
    if best[0]:
        run[best[1]:best[1] + best[0]] = True
    ok = run
    fit = None
    if ok.sum() >= 5:
        x = np.log10(horner[ok]); y = pws[ok]
        b, a = np.polyfit(x, y, 1); m_h = abs(b)
        k_est = 162.6 * d["q"] * d["mu"] * d["Bo"] / (m_h * d["h"])
        p1 = a + b * np.log10((tp + 1) / 1.0)
        S_est = 1.151 * ((p1 - pwf_s) / m_h - np.log10(k_est / (d["phi"] * d["mu"] * d["ct"] * d["rw"] ** 2)) + 3.2275)
        fit = dict(a=a, b=b, m=m_h, dp_plateau=float(np.mean(dpse[ok])), k=k_est, S=S_est, pstar=a, lo=dt[ok].min(), hi=dt[ok].max())

    # ---- plots ----
    # drawdown semilog (MDH-style): p_wf against log t
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.semilogx(t, pwf, "-", color="#1f4fd8", lw=2)
    ax.set_xlabel("time t (hr)"); ax.set_ylabel("flowing pressure $p_{wf}$ (psia)")
    ax.set_title(d["title"] + ": drawdown, semilog (synthetic)"); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{stem}_dd_semilog.png", dpi=150); plt.close(fig)
    loglog_fig(t, dp, dpd, "time t (hr)", d["title"] + ": drawdown log-log", f"{stem}_dd_loglog.png")

    # Horner plot
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.semilogx(horner, pws, "-", color="#1f4fd8", lw=2, label="buildup")
    if fit:
        xs = np.array([1.0, horner.max()])
        ax.semilogx(xs, fit["a"] + fit["b"] * np.log10(xs), "--", color="#d62728", lw=1.6,
                    label=f"line: m = {fit['m']:.1f} psi/cycle, p* = {fit['pstar']:.1f} psia")
        ax.semilogx(horner[ok], pws[ok], "o", ms=3, color="#d62728")
    ax.set_xlim(horner.max() * 1.5, 1.0)                  # Horner ratio decreases to the right
    ax.set_xlabel(r"Horner ratio $(t_p+\Delta t)/\Delta t$"); ax.set_ylabel("shut-in pressure $p_{ws}$ (psia)")
    ax.set_title(d["title"] + ": Horner plot (synthetic)"); ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{stem}_horner.png", dpi=150); plt.close(fig)
    loglog_fig(dt, dps, dpsd, r"shut-in time $\Delta t$ (hr)", d["title"] + ": buildup log-log", f"{stem}_bu_loglog.png",
               dpd2=dpse, win=(fit["lo"], fit["hi"]) if fit else None, plateau=plateau,
               lab=(r"$\Delta p'$ on $\Delta t$", r"$\Delta p'$ on equivalent time"))

    # ---- summary ----
    print(f"model: {'infinite' if d['re']>=INF_RE else d['boundary']}  C_D={0.8936*d['C']/(d['phi']*d['ct']*d['h']*d['rw']**2):.4g}")
    print(f"p_wf at end of drawdown {pwf[-1]:.3f} psia; p_wf at shut-in {pwf_s:.3f}; final p_ws {pws[-1]:.3f}")
    print(f"derivative plateau 70.6qB mu/kh = {plateau:.2f} psi")
    if fit:
        print(f"Horner line over dt {fit['lo']:.3g}-{fit['hi']:.3g} hr: m={fit['m']:.2f} psi/cycle  k={fit['k']:.2f} md (input {d['k']})  S={fit['S']:.2f} (input {d['skin']})  p*={fit['pstar']:.2f}")
    else:
        print("no IARF window found on the buildup derivative (boundary or storage dominates)")
    print("wrote", ", ".join(f"{stem.name}_{s}" for s in ["drawdown.dat", "buildup.dat", "dd_semilog.png", "dd_loglog.png", "horner.png", "bu_loglog.png"]))


if __name__ == "__main__":
    main()
