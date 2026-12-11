"""Correlated porosity and oil saturation samples via a Gaussian copula (realistic inputs).

Same method as correlated.py, which reproduces the example in Meehan, Integrated
Reservoir Engineering (RESBOOK), Sec. 22.13.3, "Gaussian Copula: A Simple Example"
(p. 378); only the inputs differ.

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


def lognormal_from_mean_sd(mean, sd):
    """Frozen lognormal with the given arithmetic mean and standard deviation."""
    s = np.sqrt(np.log(1 + (sd / mean) ** 2))
    return lognorm(s=s, scale=mean * np.exp(-s**2 / 2))


def beta_from_mean_sd(mean, sd):
    """Frozen beta (bounded 0-1) with the given mean and standard deviation."""
    k = mean * (1 - mean) / sd**2 - 1
    return beta(mean * k, (1 - mean) * k)


# --- Inputs: realistic physical values ---
# Means and SDs from the book's oil-in-place example, Sec. 22.13.1 (p. 376), where
# the book uses truncated normals; here a lognormal (phi) and a beta (So) match them.
PHI_DIST = lognormal_from_mean_sd(0.21, 0.025)   # porosity
SO_DIST = beta_from_mean_sd(0.75, 0.05)          # oil saturation
PLOT_FILE = "correlated_realistic.png"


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
