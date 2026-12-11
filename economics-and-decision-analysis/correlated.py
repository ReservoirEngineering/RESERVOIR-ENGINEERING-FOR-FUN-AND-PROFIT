"""Correlated porosity and oil saturation samples via a Gaussian copula (book inputs).

Reproduces the example in Meehan, Integrated Reservoir Engineering: From Fundamentals
to Field Development (RESBOOK), Sec. 22.13.3 "Copulas: Modeling Partial Dependencies",
subsection "Gaussian Copula: A Simple Example" (p. 378); compare Fig. 22.11 (p. 379).

    1. draw correlated standard normals Z1, Z2 with correlation rho
    2. U = Phi(Z)        -> correlated uniforms
    3. X = F^-1(U)       -> any marginal distribution we like
The rank (Spearman) correlation of the output is (6/pi)*arcsin(rho/2), about 0.58 for rho = 0.6.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm, beta, spearmanr

N = 10000
RHO = 0.6
SEED = None   # None = new random draw each run; set an integer (e.g. 42) to repeat a run

# --- Inputs: as in the book's correlated.py, linked from p. 378 (the printed text gives
# only phi lognormal, So beta, rho = 0.6; Figs. 22.11-22.12 match these parameters) ---
# Illustrative inputs from the book, not physical values: about half of the phi
# samples are above 1.0 (median = 1), and the mean So is about 0.29.
PHI_DIST = lognorm(s=0.2, scale=1)
SO_DIST = beta(2, 5)
PLOT_FILE = "correlated_original.png"


def correlated_samples(n, rho, dist_x, dist_y, rng):
    """Return n paired samples from dist_x and dist_y with Gaussian-copula correlation rho."""
    z1, e = rng.standard_normal((2, n))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * e      # corr(z1, z2) = rho
    return dist_x.ppf(norm.cdf(z1)), dist_y.ppf(norm.cdf(z2))


def main():
    rng = np.random.default_rng(SEED)
    phi, So = correlated_samples(N, RHO, PHI_DIST, SO_DIST, rng)

    print("First 5 phi:", np.round(phi[:5], 4))
    print("First 5 So: ", np.round(So[:5], 4))
    print(f"Mean phi = {phi.mean():.3f}, mean So = {So.mean():.3f}")
    print(f"Spearman(phi, So) = {spearmanr(phi, So)[0]:.3f}  (input rho = {RHO})")

    plt.scatter(phi, So, s=2, alpha=0.4)
    plt.xlabel("phi (lognormal)")
    plt.ylabel("So (beta)")
    plt.title("Correlated random samples")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_FILE)
    plt.show()


if __name__ == "__main__":
    main()
