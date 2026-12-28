"""Mean-variance portfolio weights for several levels of risk aversion.

For each risk-aversion factor lambda the weights w maximize

    w . m  -  lambda * w . Sigma . w

subject to sum(w) = 1 and w >= 0 (no short positions), where m holds the expected
values and Sigma = (sd sd^T) * corr is the covariance matrix.

The earlier version solved the unconstrained problem, w = Sigma^-1 m / (2 lambda),
and then divided by sum(w). Lambda cancels in that division, so every lambda gave
the same weights. Here the constraints are part of the optimization, so a small
lambda puts most of the weight on the highest expected value and a large lambda
spreads it to reduce the variance.

Run: python weights.py [input file]      (default weights_input.txt)

The input file names a projects table (project, mean, sd), an optional correlation
table (blank = independent projects) and the list of lambdas.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

SPEC = {
    "projects": Param("projects table: project, mean, sd", "weights_projects.txt", kind=str),
    "correlations": Param("correlation matrix table (blank = independent)", None, kind=str),
    "lambdas": Param("risk-aversion factors, comma separated", "0.01, 0.03, 0.07, 0.12", kind=str),
}


def mean_variance_weights(m, Sigma, lam):
    """Exact solution of: max w.m - lam*w.Sigma.w, with sum(w) = 1 and w >= 0.

    The Karush-Kuhn-Tucker conditions are solved for every possible set of assets
    held (fine for a handful of assets); the feasible solution with the highest
    objective is returned.
    """
    n = len(m)
    best_w, best_obj = None, -np.inf
    for k in range(1, n + 1):
        for held in itertools.combinations(range(n), k):
            idx = list(held)
            S = Sigma[np.ix_(idx, idx)]
            # stationarity on the held assets: 2*lam*S w - nu*1 = m_held, and sum(w) = 1
            A = np.zeros((k + 1, k + 1))
            A[:k, :k] = 2.0 * lam * S
            A[:k, k] = -1.0
            A[k, :k] = 1.0
            b = np.append(m[idx], 1.0)
            try:
                sol = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                continue
            w = np.zeros(n)
            w[idx] = sol[:k]
            if np.any(w < -1e-12):
                continue
            w = np.clip(w, 0.0, None)
            obj = w @ m - lam * w @ Sigma @ w
            if obj > best_obj + 1e-12:
                best_w, best_obj = w, obj
    return best_w


def read_inputs(path):
    """Return project names, means, standard deviations, covariance matrix and lambdas."""
    path = Path(path)
    c = read_parameters(path, SPEC)
    t = read_table(path.parent / c["projects"], ["project", "mean", "sd"], text=["project"])
    names, m, sd = t["project"], t["mean"], t["sd"]
    if np.any(sd < 0):
        raise InputError(f"{c['projects']}: standard deviations must not be negative")
    corr = np.identity(len(names))
    if c["correlations"]:
        ct = read_table(path.parent / c["correlations"], ["project", *names], text=["project"])
        if ct["project"] != names:
            raise InputError(f"{c['correlations']}: rows must be the projects in the same order: {' '.join(names)}")
        corr = np.column_stack([ct[n] for n in names])
        if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1) or np.abs(corr).max() > 1:
            raise InputError(f"{c['correlations']}: must be symmetric with 1 on the diagonal and values from -1 to 1")
        if np.linalg.eigvalsh(corr).min() < -1e-10:
            raise InputError(f"{c['correlations']}: these correlations cannot occur together (matrix not positive semidefinite)")
    try:
        lams = [float(x) for x in c["lambdas"].replace(",", " ").split()]
    except ValueError:
        raise InputError(f"{path.name}: lambdas must be numbers, found '{c['lambdas']}'") from None
    if not lams or min(lams) <= 0:
        raise InputError(f"{path.name}: give one or more positive lambdas")
    return names, m, sd, np.outer(sd, sd) * corr, lams


def main(path="weights_input.txt"):
    names, m, sd, Sigma, lams = read_inputs(path)
    print("Projects:", ", ".join(f"{n} (mean {a:g}, sd {b:g})" for n, a, b in zip(names, m, sd)))
    rows = []
    for lam in lams:
        w = mean_variance_weights(m, Sigma, lam)
        mu_p = w.dot(m)
        var_p = w.dot(Sigma).dot(w)
        rows.append(w)
        print(f"lambda: {lam:.4g}  weights: {np.round(w, 3)}  mean: {mu_p:.2f}  stdev: {np.sqrt(var_p):.2f}")
    return rows


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "weights_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
