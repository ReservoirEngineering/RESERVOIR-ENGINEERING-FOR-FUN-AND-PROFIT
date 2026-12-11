# economics-and-decision-analysis

Decision trees, Monte Carlo, value of information, payout and spacing economics.

## Files

- `EMV.py` - decision tree with expected monetary value and exponential utility (certainty equivalent).
- `emvlog.py` - Monte Carlo project NPV using lognormal inputs and exponential utility. P90 is the low case and P10 the high case, for the inputs and the results.
- `BAYES.py` - Bayesian update after a test, value of the test (gross and net) and value of perfect information. Unit tests are in `tests/` (`python -m unittest discover tests`).
- `DICE_CODE.py` - two-dice simulation compared with the exact probabilities, as a first Monte Carlo example.
- `correlated.py` - correlated random variables from a Gaussian copula with lognormal and beta marginals.
- `correlated_realistic.py` - the same method with realistic porosity and oil-saturation inputs.
- `correlated_with_oip.py` - correlated inputs carried into an oil-in-place calculation.
- `farmout.py` - expected value of a farmout with a carry, for the farmor, the farminee and the no-farmout case, in a small window with input checks. Needs tkinter.
- `OIPCALC.py` - Monte Carlo oil-in-place volumetrics from distributions for area, thickness, porosity, saturation and Bo, with Sobol or Latin hypercube sampling and convergence and sensitivity checks. Writes `oip_results/` (including `report.html`). Needs SciPy 1.15 or newer.
- `real_option_deferral.py` - binomial-tree value of the option to defer a development.
- `payout.xlsx` - decline-curve payout economics: rate, revenue after taxes and royalty, costs, cumulative cash flow and payout.
- `rate_accel.xlsx` - gas spacing and rate-acceleration economics, with cumulative gas for 40 to 640 acre spacing and monthly cash flow. Large file (about 19 MB).
- `econexample.py` - single-well economics example: monthly cash flow, NPV, IRR and payout. Inputs are at the top of the script; writes three `economic_forecast_*.csv` files. Needs `numpy-financial`.
- `12thman.xlsm` - facilities-optimization model for the 12th Man Field (contains macros).
- `econexample.xlsx` - spreadsheet version of the single-well economics example.
- `ECON.xlsm` - single-well economics in Excel, with cash flow, summary and input sheets.
- `COMPARE-A-B-C-D.xlsx` - cash flows for Projects A to D, with NPV, IRR and payout compared.

## Where it is used in the book

- Chapter 22, Sec. 22.13.1: `OIPCALC.py` (the book's listing on p. 377 calls it `OIP.py`) and `correlated_with_oip.py`.
- Chapter 22, Sec. 22.13.3: `correlated.py` (p. 378, Fig. 22.11) and `correlated_realistic.py`.

Run each script from inside this folder. The full index is in the [main README](../README.md).
