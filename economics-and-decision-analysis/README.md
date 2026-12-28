# economics-and-decision-analysis

Decision trees, Monte Carlo, value of information, payout and spacing economics.

Run each code from this folder. Inputs are plain-text files already set up with examples (see `../utilities/textinput.py`): `name = value` settings and, for `OIPCALC.py`, tables with a header row. Pass another file to run your own case, for example `python EMV.py my_case.txt`. `python -m unittest discover -s tests` runs 22 checks.

## Files

- `EMV.py` - appraise-or-not decision tree with expected monetary value and exponential utility (certainty equivalent). Reads `EMV_input.txt` (probabilities, outcome values, appraisal cost, risk-aversion coefficient).
- `emvlog.py` - Monte Carlo project NPV using lognormal price and reserves, and exponential utility. P90 is the low case and P10 the high case, for the inputs and the results. Reads `emvlog_input.txt`.
- `BAYES.py` - Bayesian update after a test, value of the test (gross and net) and value of perfect information. Reads `BAYES_input.txt` (prior 0.35: the test is not worth its cost) or, with `python BAYES.py BAYES_input_030.txt`, the course example (prior 0.30: worth buying). Its functions are also tested in `tests/test_bayes.py`.
- `DICE_CODE.py` - two-dice simulation compared with the exact probabilities, as a first Monte Carlo example. Reads `DICE_CODE_input.txt` (number of rolls, seed); writes `DICE_CODE.png`.
- `correlated.py` - correlated porosity and oil saturation from a Gaussian copula with lognormal and beta marginals: the book's example. Reads `correlated_input.txt`; each distribution is given by its shape parameters or by its mean and standard deviation. Writes `correlated.png`.
- `correlated_realistic.py` - the same code with realistic porosity and oil-saturation inputs, `correlated_realistic_input.txt`.
- `correlated_with_oip.py` - correlated inputs carried into an oil-in-place calculation, run with and without the correlation. Reads `correlated_with_oip_input.txt`; writes `correlated_with_oip.png`.
- `farmout.py` - expected value of a farmout with a carry, for the farmor, the farminee and the no-farmout case, in a small window with input checks. The inputs are typed into the window (the defaults are shown there), so it has no input file. Needs tkinter.
- `OIPCALC.py` - Monte Carlo oil-in-place volumetrics from distributions for area, thickness, porosity, saturation and Bo, with Sobol or Latin hypercube sampling and convergence and sensitivity checks. Reads `OIPCALC_input.txt` (settings), which names `OIPCALC_distributions.txt` (one row per input: `name kind parameters`) and, optionally, a correlation table (`var1 var2 rho`; see `OIPCALC_correlations_example.txt`). An input can also be `empirical <file>`, a one-column table of observed values. Writes `oip_results/` (including `report.html`). Needs SciPy 1.15 or newer. The older JSON configuration (`--config`) still works.
- `real_option_deferral.py` - binomial-tree value of the option to defer a development, with the develop-or-wait decision at each node. Reads `real_option_deferral_input.txt`.
- `weights.py` - mean-variance portfolio weights from expected values, standard deviations and a correlation matrix, for several risk-aversion levels. The weights sum to 1 and are not negative. Reads `weights_input.txt`, which names the projects table `weights_projects.txt` (columns `project mean sd`), an optional correlation matrix (see `weights_correlations_example.txt`) and the risk-aversion factors. The same three projects are used in the Part 7B portfolio lab. (Moved here from `utilities/`.)
- `econexample.py` - single-well economics example: hyperbolic-to-exponential decline, monthly cash flow, NPV, IRR and payout, matching `econexample.xlsx`. Reads `econexample_input.txt` (each input notes its Excel cell); writes three `economic_forecast_*.csv` files and `economic_forecast_rate.png`. `numpy-financial` is used only as a backup IRR solver and is no longer required.
- `payout.xlsx` - decline-curve payout economics: rate, revenue after taxes and royalty, costs, cumulative cash flow and payout.
- `rate_accel.xlsx` - gas spacing and rate-acceleration economics, with cumulative gas for 40 to 640 acre spacing and monthly cash flow. Large file (about 19 MB).
- `12thman.xlsm` - facilities-optimization model for the 12th Man Field (contains macros).
- `econexample.xlsx` - spreadsheet version of the single-well economics example.
- `ECON.xlsm` - single-well economics in Excel, with cash flow, summary and input sheets.
- `COMPARE-A-B-C-D.xlsx` - cash flows for Projects A to D, with NPV, IRR and payout compared.

## Examples

- `python EMV.py`: EMV $137.0 MM with appraisal and $95.0 MM without; with a = 1.5e-9 per dollar the certainty equivalents are $124.7 MM and $83.3 MM, so appraise.
- `python BAYES.py`: EV $58.5 MM without the test, $64.7 MM with it before its cost; net value of testing −$1.8 MM (so skip the test), EVPI $32.5 MM. `python BAYES.py BAYES_input_030.txt`: EVSI $10.65 MM, net value $2.65 MM (buy the test), EVPI $35.0 MM. A test is worth most when the decision is close.
- `python weights.py` puts all the capital in project A at λ = 0.01 and moves it toward B as λ grows (A 0.282, B 0.718 at λ = 0.12). With A and B correlated at 0.5, diversifying helps less and at λ = 0.12 the split is A 0.167, B 0.833.
- `python emvlog.py`: EMV $422.6 MM, P90 $37.2 MM, P50 $352.1 MM, P10 $898.7 MM, P(loss) 0.07, CE $341.9 MM.
- `python real_option_deferral.py`: developing now is worth $20.0 MM; the option to wait two years is worth $82.4 MM.
- `python correlated_with_oip.py`: correlating φ and So (ρ = 0.6) leaves P50 near 16.5 MMSTB but widens P10/P90 from 1.98 to 2.08.
- `python OIPCALC.py`: mean OIP 17.0 MMSTB, P90 11.7, P50 16.5, P10 23.1 MMSTB (16,384 Sobol samples, seed 42).

## Where it is used in the book

- Chapter 22, Sec. 22.13.1: `OIPCALC.py` (the book's listing on p. 377 calls it `OIP.py`) and `correlated_with_oip.py`.
- Chapter 22, Sec. 22.13.3: `correlated.py` (p. 378, Fig. 22.11) and `correlated_realistic.py`.

The full index is in the [main README](../README.md).
