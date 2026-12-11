"""Correlated porosity and oil saturation via a Gaussian copula, and their effect on OOIP.

Extends correlated.py to the oil-in-place calculation of OIPCALC.py (course version of the
book's OIP.py; Meehan, Integrated Reservoir Engineering (RESBOOK), Sec. 22.13.1: inputs
p. 376, OIP.py listing p. 377):
    OOIP = 7758 * A * h * phi * So / Bo   (STB)
A ~ U(800, 1200) acres, h ~ Tri(10, 15, 25) ft and Bo ~ Tri(1.1, 1.2, 1.3) rb/STB, as in
OIPCALC.py. phi and So are a lognormal and a beta here, linked by a Gaussian copula;
OIPCALC.py samples them independently from normals (truncated normals in the book) with
the same means and SDs (phi 0.21 +/- 0.025, So 0.75 +/- 0.05).

The model runs with rho = 0 and rho = 0.6 using the same seed, so the correlation is the
only difference. Copula steps:
    1. draw correlated normals Z1, Z2 with correlation rho
    2. U = Phi(Z)        -> correlated uniforms
    3. X = F^-1(U)       -> any marginal distribution we like
The rank (Spearman) correlation of the output is (6/pi)*arcsin(rho/2), about 0.58 for rho = 0.6.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm, beta, spearmanr

N = 10000
RHO = 0.6
SEED = 42


def lognormal_from_mean_sd(mean, sd):
    """Frozen lognormal with the given arithmetic mean and standard deviation."""
    s = np.sqrt(np.log(1 + (sd / mean) ** 2))
    return lognorm(s=s, scale=mean * np.exp(-s**2 / 2))


def beta_from_mean_sd(mean, sd):
    """Frozen beta (bounded 0-1) with the given mean and standard deviation."""
    k = mean * (1 - mean) / sd**2 - 1
    return beta(mean * k, (1 - mean) * k)


# Marginals: same means and SDs as OIPCALC.py and Sec. 22.13.1
PHI_DIST = lognormal_from_mean_sd(0.21, 0.025)
SO_DIST = beta_from_mean_sd(0.75, 0.05)


def correlated_samples(n, rho, dist_x, dist_y, rng):
    """Return n paired samples from dist_x and dist_y with Gaussian-copula correlation rho."""
    z1, e = rng.standard_normal((2, n))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * e      # corr(z1, z2) = rho
    return dist_x.ppf(norm.cdf(z1)), dist_y.ppf(norm.cdf(z2))


def simulate_oip(rho, n=N, seed=SEED):
    """OOIP (STB) with OIPCALC.py inputs. Same seed -> same A, h, Bo, so only rho differs."""
    rng = np.random.default_rng(seed)
    phi, So = correlated_samples(n, rho, PHI_DIST, SO_DIST, rng)
    A = rng.uniform(800, 1200, n)                 # acres
    h = rng.triangular(10, 15, 25, n)             # ft
    Bo = rng.triangular(1.1, 1.2, 1.3, n)         # rb/STB
    return phi, So, 7758 * A * h * phi * So / Bo


def main():
    results = {}
    for rho in (0.0, RHO):
        phi, So, oip = simulate_oip(rho)
        p90, p50, p10 = np.percentile(oip, [10, 50, 90]) / 1e6
        results[rho] = (phi, So, oip)
        print(f"rho={rho:.1f}: Spearman(phi,So)={spearmanr(phi, So)[0]:.3f}  "
              f"OIP P90={p90:.2f} P50={p50:.2f} P10={p10:.2f} MMSTB  P10/P90={p10 / p90:.3f}")

    phi, So, _ = results[RHO]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    ax1.scatter(phi, So, s=2, alpha=0.4)
    ax1.set(xlabel="Porosity, phi (lognormal)", ylabel="Oil saturation, So (beta)",
            title=f"Correlated samples (rho = {RHO})")
    for rho, (_, _, oip) in results.items():
        ax2.plot(np.sort(oip) / 1e6, np.arange(1, N + 1) / N, lw=2, label=f"rho = {rho}")
    ax2.set(xlabel="OIP (MMSTB)", ylabel="Cumulative probability",
            title="OIP CDF: independent vs correlated")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("correlated_with_oip.png")
    plt.show()


if __name__ == "__main__":
    main()
