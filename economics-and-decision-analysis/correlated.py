"""Correlated porosity and oil saturation samples via a Gaussian copula.

Run: python correlated.py [input file]      (default correlated_input.txt, the book inputs)
     python correlated_realistic.py          (same method, realistic inputs)

Reproduces the example in Meehan, Integrated Reservoir Engineering: From Fundamentals
to Field Development (RESBOOK), Sec. 22.13.3 "Copulas: Modeling Partial Dependencies",
subsection "Gaussian Copula: A Simple Example" (p. 378); compare Fig. 22.11 (p. 379).

    1. draw correlated standard normals Z1, Z2 with correlation rho
    2. U = Phi(Z)        -> correlated uniforms
    3. X = F^-1(U)       -> any marginal distribution we like
The rank (Spearman) correlation of the output is (6/pi)*arcsin(rho/2), about 0.58 for rho = 0.6.

Porosity is lognormal and oil saturation is beta. Give each one either by its shape
parameters (phi_s and phi_scale; So_a and So_b) or by its mean and standard deviation
(phi_mean and phi_sd; So_mean and So_sd), not both.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta, lognorm, norm, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

DIST_SPEC = {
    "phi_s": Param("lognormal porosity: standard deviation of ln(phi)", None, min=1e-9),
    "phi_scale": Param("lognormal porosity: median", None, min=1e-9),
    "phi_mean": Param("lognormal porosity: arithmetic mean, fraction", None, min=1e-9),
    "phi_sd": Param("lognormal porosity: standard deviation, fraction", None, min=1e-9),
    "So_a": Param("beta oil saturation: shape a", None, min=1e-9),
    "So_b": Param("beta oil saturation: shape b", None, min=1e-9),
    "So_mean": Param("beta oil saturation: mean, fraction", None, min=1e-9, max=0.999999),
    "So_sd": Param("beta oil saturation: standard deviation, fraction", None, min=1e-9),
}
SPEC = {
    "n": Param("number of samples", 10000, kind=int, min=10),
    "rho": Param("Gaussian-copula correlation between phi and So", min=-1, max=1),
    "seed": Param("random seed (blank = new draw each run)", None, kind=int),
    **DIST_SPEC,
    "plot_file": Param("output scatter plot", "correlated.png", kind=str),
}


def lognormal_from_mean_sd(mean, sd):
    """Frozen lognormal with the given arithmetic mean and standard deviation."""
    s = np.sqrt(np.log(1 + (sd / mean) ** 2))
    return lognorm(s=s, scale=mean * np.exp(-s**2 / 2))


def beta_from_mean_sd(mean, sd):
    """Frozen beta (bounded 0-1) with the given mean and standard deviation."""
    k = mean * (1 - mean) / sd**2 - 1
    if k <= 0:
        raise InputError(f"So_sd = {sd} is too large for a beta with mean {mean}; "
                         f"it must be below {np.sqrt(mean * (1 - mean)):.4f}")
    return beta(mean * k, (1 - mean) * k)


def _pair(c, label, shape, moments):
    """Return which pair of names was given for one distribution."""
    has_shape = [c[k] is not None for k in shape]
    has_mom = [c[k] is not None for k in moments]
    if all(has_shape) and not any(has_mom):
        return "shape"
    if all(has_mom) and not any(has_shape):
        return "moments"
    raise InputError(f"{label}: give either {' and '.join(shape)} or {' and '.join(moments)} (one pair, both values)")


def marginals(c):
    """Frozen porosity (lognormal) and oil-saturation (beta) distributions from the inputs."""
    if _pair(c, "porosity", ("phi_s", "phi_scale"), ("phi_mean", "phi_sd")) == "shape":
        phi = lognorm(s=c["phi_s"], scale=c["phi_scale"])
    else:
        phi = lognormal_from_mean_sd(c["phi_mean"], c["phi_sd"])
    if _pair(c, "oil saturation", ("So_a", "So_b"), ("So_mean", "So_sd")) == "shape":
        so = beta(c["So_a"], c["So_b"])
    else:
        so = beta_from_mean_sd(c["So_mean"], c["So_sd"])
    return phi, so


def correlated_samples(n, rho, dist_x, dist_y, rng):
    """Return n paired samples from dist_x and dist_y with Gaussian-copula correlation rho."""
    z1, e = rng.standard_normal((2, n))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * e      # corr(z1, z2) = rho
    return dist_x.ppf(norm.cdf(z1)), dist_y.ppf(norm.cdf(z2))


def main(path="correlated_input.txt"):
    c = read_parameters(path, SPEC)
    phi_dist, so_dist = marginals(c)
    rng = np.random.default_rng(c["seed"])
    phi, So = correlated_samples(c["n"], c["rho"], phi_dist, so_dist, rng)

    print("First 5 phi:", np.round(phi[:5], 4))
    print("First 5 So: ", np.round(So[:5], 4))
    print(f"Mean phi = {phi.mean():.3f}, mean So = {So.mean():.3f}")
    print(f"Spearman(phi, So) = {spearmanr(phi, So)[0]:.3f}  (input rho = {c['rho']})")
    if phi.max() > 1:
        print(f"Note: {np.mean(phi > 1):.0%} of the porosity samples are above 1.0 "
              "(illustrative inputs, not physical values).")

    plt.scatter(phi, So, s=2, alpha=0.4)
    plt.xlabel("phi (lognormal)")
    plt.ylabel("So (beta)")
    plt.title("Correlated random samples")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(c["plot_file"])
    plt.close()
    print("Saved", c["plot_file"])
    return phi, So


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "correlated_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
