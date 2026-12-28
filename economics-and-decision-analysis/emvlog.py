"""Monte Carlo project NPV with lognormal price and reserves, and exponential utility.

Run: python emvlog.py [input file]      (default emvlog_input.txt)

Each trial draws an oil price and a reserves volume, produces a fraction of the
reserves evenly over a fixed number of years, and discounts the yearly margin
(price - lifting cost) against the up-front capex. Money is in $MM, volumes in MMbbl.

P10, P50 and P90 follow the petroleum (exceedance) convention throughout:
P90 is the low case (90% chance of exceeding it), P10 the high case
(10% chance of exceeding it), so P90 <= P50 <= P10.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "n_trials": Param("number of Monte Carlo trials", 20000, kind=int, min=100),
    "seed": Param("random seed (blank = new draw each run)", None, kind=int),
    "price_p50": Param("oil price median, $/bbl", min=0),
    "price_sigma": Param("standard deviation of ln(price)", min=0),
    "reserves_p50": Param("reserves median, MMbbl", min=0),
    "reserves_p10_p90": Param("reserves P10/P90 ratio (high case over low case)", min=1),
    "produced_fraction": Param("fraction of reserves produced in the evaluation period", 0.8, min=0, max=1),
    "years": Param("years of level production", 5, kind=int, min=1),
    "capex": Param("up-front capital, $MM", min=0),
    "lifting_cost": Param("lifting cost, $/bbl", 0.0, min=0),
    "discount_rate": Param("annual discount rate, fraction", 0.10, min=0),
    "risk_aversion": Param("risk-aversion coefficient a, 1/$", 1.5e-9, min=0),
}


def sample_lognormal_from_p50_p1090(p50, p10_to_p90, rng):
    """One lognormal sample from its P50 and the ratio P10/P90 (high case over low case).

    For a lognormal, P10/P90 = exp(2 * 1.2816 * sigma), so sigma = ln(ratio) / 2.563.
    """
    ratio = p10_to_p90
    if ratio < 1.0:
        raise ValueError("P10/P90 must be at least 1 (P10 is the high case).")
    sigma = np.log(ratio) / 2.563
    mu = np.log(p50)
    return np.exp(rng.normal(mu, sigma))


def simulate_project(c, rng=None):
    """Return NPVs ($MM) and the summary EMV, P50, P10, P90, P(loss) and CE."""
    if rng is None:
        rng = np.random.default_rng(c["seed"])
    a, disc, years = c["risk_aversion"], c["discount_rate"], c["years"]
    npvs = []
    utils = []
    for _ in range(c["n_trials"]):
        price = np.exp(rng.normal(np.log(c["price_p50"]), c["price_sigma"]))
        reserves = sample_lognormal_from_p50_p1090(c["reserves_p50"], c["reserves_p10_p90"], rng)
        annual_bbl = c["produced_fraction"] * reserves / years
        annual_margin = max(price - c["lifting_cost"], 0.0) * annual_bbl
        cashflows = [-c["capex"]] + [annual_margin] * years
        npv = sum(cf / ((1 + disc)**t) for t, cf in enumerate(cashflows))
        npvs.append(npv)
        if a > 0:
            utils.append(1.0 - np.exp(-a * npv * 1e6))
    npvs = np.array(npvs)
    emv = np.mean(npvs)
    # exceedance convention: P90 is exceeded 90% of the time, so it is the 10th percentile
    p90 = np.percentile(npvs, 10)
    p50 = np.percentile(npvs, 50)
    p10 = np.percentile(npvs, 90)
    prob_loss = np.mean(npvs < 0.0)
    ce = -np.log(1.0 - np.mean(utils)) / a / 1e6 if a > 0 else emv
    return npvs, {"EMV": emv, "P50": p50, "P10": p10, "P90": p90, "P_loss": prob_loss, "CE": ce}


def main(path="emvlog_input.txt"):
    c = read_parameters(path, SPEC)
    _, r = simulate_project(c)
    print(f"EMV={r['EMV']:.1f} P90={r['P90']:.1f} P50={r['P50']:.1f} P10={r['P10']:.1f} "
          f"P(loss)={r['P_loss']:.2f} CE={r['CE']:.1f}  ($MM; P90 low, P10 high)")
    return r


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "emvlog_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
