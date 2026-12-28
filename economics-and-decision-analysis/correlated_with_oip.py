"""Correlated porosity and oil saturation via a Gaussian copula, and their effect on OOIP.

Run: python correlated_with_oip.py [input file]   (default correlated_with_oip_input.txt)

Extends correlated.py to the oil-in-place calculation of OIPCALC.py (course version of the
book's OIP.py; Meehan, Integrated Reservoir Engineering (RESBOOK), Sec. 22.13.1: inputs
p. 376, OIP.py listing p. 377):
    OOIP = 7758 * A * h * phi * So / Bo   (STB)
A is uniform, h and Bo are triangular, as in OIPCALC.py. phi and So are a lognormal and a
beta here, linked by a Gaussian copula; OIPCALC.py samples them independently from normals
(truncated normals in the book) with the same means and SDs.

The model runs with rho = 0 and with the input rho using the same seed, so the correlation
is the only difference. Saves correlated_with_oip.png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from correlated import DIST_SPEC, InputError, Param, correlated_samples, marginals, read_parameters

SPEC = {
    "n": Param("number of samples", 10000, kind=int, min=10),
    "rho": Param("Gaussian-copula correlation between phi and So", min=-1, max=1),
    "seed": Param("random seed; the same seed is used for both runs", 42, kind=int),
    "A_min": Param("area, uniform minimum, acres", min=0),
    "A_max": Param("area, uniform maximum, acres", min=0),
    "h_min": Param("net thickness, triangular minimum, ft", min=0),
    "h_mode": Param("net thickness, triangular most likely, ft", min=0),
    "h_max": Param("net thickness, triangular maximum, ft", min=0),
    "Bo_min": Param("oil FVF, triangular minimum, rb/STB", min=0),
    "Bo_mode": Param("oil FVF, triangular most likely, rb/STB", min=0),
    "Bo_max": Param("oil FVF, triangular maximum, rb/STB", min=0),
    **DIST_SPEC,
    "plot_file": Param("output plot", "correlated_with_oip.png", kind=str),
}


def check(c):
    if not c["A_min"] < c["A_max"]:
        raise InputError("A_min must be less than A_max")
    for v in ("h", "Bo"):
        if not c[f"{v}_min"] <= c[f"{v}_mode"] <= c[f"{v}_max"] or c[f"{v}_min"] == c[f"{v}_max"]:
            raise InputError(f"{v}: need {v}_min <= {v}_mode <= {v}_max with {v}_min < {v}_max")


def simulate_oip(c, rho, phi_dist, so_dist):
    """phi, So and OOIP (STB). Same seed -> same A, h, Bo, so only rho differs."""
    n = c["n"]
    rng = np.random.default_rng(c["seed"])
    phi, So = correlated_samples(n, rho, phi_dist, so_dist, rng)
    A = rng.uniform(c["A_min"], c["A_max"], n)                       # acres
    h = rng.triangular(c["h_min"], c["h_mode"], c["h_max"], n)       # ft
    Bo = rng.triangular(c["Bo_min"], c["Bo_mode"], c["Bo_max"], n)   # rb/STB
    return phi, So, 7758 * A * h * phi * So / Bo


def main(path="correlated_with_oip_input.txt"):
    c = read_parameters(path, SPEC)
    check(c)
    phi_dist, so_dist = marginals(c)
    rho_in, n = c["rho"], c["n"]
    results = {}
    for rho in (0.0, rho_in):
        phi, So, oip = simulate_oip(c, rho, phi_dist, so_dist)
        p90, p50, p10 = np.percentile(oip, [10, 50, 90]) / 1e6
        results[rho] = (phi, So, oip)
        print(f"rho={rho:.1f}: Spearman(phi,So)={spearmanr(phi, So)[0]:.3f}  "
              f"OIP P90={p90:.2f} P50={p50:.2f} P10={p10:.2f} MMSTB  P10/P90={p10 / p90:.3f}")

    phi, So, _ = results[rho_in]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    ax1.scatter(phi, So, s=2, alpha=0.4)
    ax1.set(xlabel="Porosity, phi (lognormal)", ylabel="Oil saturation, So (beta)",
            title=f"Correlated samples (rho = {rho_in})")
    for rho, (_, _, oip) in results.items():
        ax2.plot(np.sort(oip) / 1e6, np.arange(1, n + 1) / n, lw=2, label=f"rho = {rho}")
    ax2.set(xlabel="OIP (MMSTB)", ylabel="Cumulative probability",
            title="OIP CDF: independent vs correlated")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(c["plot_file"])
    plt.close(fig)
    print("Saved", c["plot_file"])
    return results


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "correlated_with_oip_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
