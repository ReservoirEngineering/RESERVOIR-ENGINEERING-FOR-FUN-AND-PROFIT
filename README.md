# RESERVOIR-ENGINEERING-FOR-FUN-AND-PROFIT
Files to share along with the book which has not yet been published. The code itself has no copyright and may be freely used with NO NEED TO ATTRIBUTION. Given that, there are no guarantees or warranties of any kind as to accuracy or reliability and the author assumes no responsibility for how such codes are used or misused. Do not bother the author with questions about this code. The author used ai tools to clean up the format of this code as the author writes super sloppy code. The author also occasionally used ai to write the I/O and or graphics sections of the code.The author may or may not have checked those portions carefully as long as they worked.

## Where things are

Each folder holds the code, data and figures for one topic. Scripts write their output files into whichever folder you run them from, so run each script from inside its own folder (for example `cd well-testing` and then `python STEHFEST.py`).

Several codes were replaced with improved versions in December 2026. `UPDATES.md` lists what changed and how each one was checked.

| Folder | What is in it |
|---|---|
| [`introduction/`](introduction) | Historical illustrations used in the introduction |
| [`pvt-and-fluid-properties/`](pvt-and-fluid-properties) | Oil and gas fluid properties, gas z-factor, equation-of-state comparison |
| [`rock-properties/`](rock-properties) | Rock compressibility correlations and sphere-packing illustrations |
| [`material-balance/`](material-balance) | Material balance: oil and gas in place and gas cap size from production history, aquifer influx, oil forecast |
| [`well-testing/`](well-testing) | Pressure-transient solutions and test data |
| [`isochronal-gas-well-test/`](isochronal-gas-well-test) | Isochronal gas well test analysis, with its input, output and plots |
| [`streamlines/`](streamlines) | Streamline plots for an injector and producer pair |
| [`waterflooding/`](waterflooding) | Buckley-Leverett waterflood and Dykstra-Parsons heterogeneity |
| [`flow-fundamentals/`](flow-fundamentals) | Reference figures and notes on flow geometry, vector calculus and drainage shape |
| [`production-data-analysis/`](production-data-analysis) | Decline-curve analysis of production data |
| [`economics-and-decision-analysis/`](economics-and-decision-analysis) | Decision trees, Monte Carlo, value of information, payout and spacing economics |
| [`utilities/`](utilities) | General helper code |

`ReservoirCourse/` is a separate project (the interactive reservoir course) and is not part of the book files.

## Where each code is used in the book

| Book reference | File |
|---|---|
| Chapter 12, Example Problem 12.1, Table 12.1 | `pvt-and-fluid-properties/OGPVT.py`, `OGPVT.inp` |
| Chapter 13, Eqs. 13.35-13.133, Figs. 13.4, 13.6, 13.7 | `well-testing/STEHFEST.py` |
| Chapter 13, Example 13.0 (pp. 209-211), Eq. 13.144 | `streamlines/stream.py` |
| Chapter 22, Sec. 22.13.1 (pp. 376-377) | `economics-and-decision-analysis/OIPCALC.py` (printed in the book as `OIP.py`), `correlated_with_oip.py` |
| Chapter 22, Sec. 22.13.3 (p. 378), Fig. 22.11 | `economics-and-decision-analysis/correlated.py`, `correlated_realistic.py` |

Codes not in this table have no chapter reference in their source yet. Add a row as each one is tied to the manuscript.

### introduction
- `shipping-manifest-1764.png` - color copy of a 1764 bill of lading (shipping manifest) listing cargo in barrels (bbl).
- `punchedcard.jpg` - computer punched cards. Photo by José Antonio González Nieto, cropped by Eyesinthefire, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Special:Redirect/page/188996531).

### pvt-and-fluid-properties
- `OGPVT.py` - oil and gas PVT properties versus pressure (DAK z-factor, Bg, Bo, Rs, gas and oil viscosity, compressibility). Reads its inputs from `OGPVT.inp` and writes `OGPVT_output.csv` and `OGPVT_plots.png`.
- `OGPVT.inp` - inputs for `OGPVT.py`; the default values are those of Table 12.1.
- `z-factor.py` - gas z-factor from the Dranchuk-Abou-Kassem (DAK) correlation, with Sutton pseudocriticals for the hydrocarbons, Kay's rule for N2, CO2 and H2S, and the Wichert-Aziz sour-gas correction. Reads its inputs from `z-factor_input.txt` (one pressure or a range); `python z-factor.py --check` prints benchmark values.
- `HY.ipynb` - gas z-factor using Sutton pseudocriticals, the Wichert-Aziz sour-gas correction and the Hall-Yarborough correlation, as a Jupyter/Colab notebook. Run all cells; it writes `HYout.png` and `HYout.csv`.
- `muz.dat` - table of pressure, z-factor and gas viscosity. Read by `isochronal-gas-well-test/isochron.py`.
- `VDW.xlsx` - ideal-gas pressure compared with van der Waals pressure at different volumes.
- `phase-envelope-single-component.pdf` - pressure-temperature phase diagram for a single component.
- `bors.py` - solution gas-oil ratio (Rs) and oil formation volume factor (Bo) versus pressure from Standing's correlations, with the bubble point solved from Rsi. Reads `bors_input.txt`; writes `Standing_rs_bo_vs_pressure.csv`.
- `valko.py` - bubble-point pressure from the Valkó-McCain correlation. Reads `valko_input.txt`.
- `tpcppc.py` - pseudocritical temperature and pressure versus gas gravity, comparing correlations. Writes `tpcppc.png`.
- `hermite.py` - PCHIP (Hermite) interpolation of real-gas pseudopressure m(p). Reads `mofp.dat` and writes the fitted equations, an Excel formula and a plot.
- `spline.txt` - Excel VBA function for spline interpolation.
- `mofp.dat` - pressure (psia) and real-gas pseudopressure m(p), input for `hermite.py`.
- `data/realgas.dat` - real-gas pressure, z-factor, viscosity, density and pseudopressure table, exported from the Example sheet of `REALGAS.xlsm`.
- `spline-example.xlsm` - example of spline interpolation for p from p/z, using the macro in `spline.txt` (contains macros).
- `REALGAS.xlsm` - real-gas pseudopressure calculations (contains macros).
- `HALL-Y_EXCEL_MACROS.txt` - Excel VBA for the Hall-Yarborough z-factor (with Sutton pseudocriticals and the Wichert-Aziz correction) and gas Bg, with instructions for use in a worksheet.

### rock-properties
- `newmanhall.py` - rock (pore volume) compressibility versus porosity using Newman's correlations for limestone and sandstone, plotted with Hall's curve. Reads `newmanhall_input.txt`; writes `newmanhall.png`.
- `sphere-packing-*.png` - illustrations of packed spheres (three spheres from above and in a cylinder, stacked spheres, and a unit cell), used to explain porosity.
- `klink.py` - Klinkenberg correction of gas permeability (k_L and slip factor for each sample). Reads `data/klink.dat` and writes `klinkenberg_results.txt` and `klinkenberg_plot_bw.png`.
- `data/klink.dat` - input for `klink.py`: 1/mean pressure (X) and measured gas permeability for three samples (A, B, C), with a header row.
- `pore_example_3_spheres.xlsx` - porosity calculation for the three-sphere packing example.

### material-balance
All inputs are plain-text files (`name = value` lines, or tables with a header row) already set up with a worked example. Run each code from this folder. Equations are in `ENGINEERING_SCOPE.md`; `python -m unittest discover -s tests` runs 14 checks.
- `matbal.py` - oil in place N and gas cap ratio m from a pressure and production history (Havlena-Odeh), above and below the bubble point, with rock and water compressibility and a Campbell plot for water influx. Reads `matbal_pvt.txt`, `matbal_pressure.txt` and `matbal_production.txt`; `python matbal.py examples/matbal_gascap` runs the gas cap case.
- `matbal_synthetic.py` - makes a noisy pressure and production history for a reservoir with known N and m (inputs in `matbal_synthetic_input.txt`), to practise with `matbal.py`. `matbal_truth.txt` holds the true values.
- `forc.py` - material-balance production forecast (Np, Gp and producing GOR versus pressure). Reads `RESDAT.txt` (reservoir and fluid inputs) and `PVT.txt` (PVT table), and writes `FORC.txt` and two plots.
- `RESDAT.txt`, `PVT.txt` - inputs for `forc.py`. `FORC.txt` is the output for these inputs.
- `make_pvt.py` - rebuilds `PVT.txt` from `RESDAT.txt` with the correlations in `blackoil.py`.
- `gaspz.py` - gas in place from a dry-gas p/z plot. Reads `gaspz_input.txt` and `gaspz_history.txt`.
- `pot.py` - pot-aquifer water influx for a linear pressure decline or a measured pressure history. Reads `pot_input.txt` (and `pot_pressure.txt` if named there).
- `blackoil.py` - fluid properties shared by these codes: Standing Rs, Pb and Bo, Vasquez-Beggs co, DAK z-factor, Bg in RB/scf, Beggs-Robinson and Lee-Gonzalez-Eakin viscosities.

### well-testing
- `STEHFEST.py` - Stehfest numerical inversion of the Chapter 13 Laplace-space solutions: finite-radius or line-source well, skin, wellbore storage, infinite, closed or constant-pressure outer boundary, dual porosity and the Bourdet derivative. Writes `pd_vs_td_bounded.csv` and five figures, including Figs. 13.4 and 13.6. `python STEHFEST.py --validate` runs 21 checks against Chapter 13 results.
- `ptadata1.txt` - pressure-transient test data (time, flowing pressure, pressure change and test phase).
- `bourdet-example.py` - Bourdet pressure derivative of the data in `TP1.txt` (time, pressure); writes `TP1.CSV` (time, pressure, derivative) and a plot.
- `TP1.txt` - input for `bourdet-example.py`. `TP1.CSV` is its output.
- `DDBUdata.txt` - drawdown and buildup test data (time in hours, flowing pressure).
- `TYPE_CURVE_EXAMPLE_DD.txt` - drawdown data for the type-curve-matching example.
- `EI.txt` - Excel VBA functions for the exponential integral.
- `Laplace_theorems.pdf` - properties of Laplace transforms, with notes on their use in well testing, Stehfest inversion and the line-source solution.
- `PE281.pdf` - one-page link to Rosalind Archer's PE281 lecture notes, Applied Mathematics in Reservoir Engineering (Stanford University, 2000), published at https://web.stanford.edu/class/energy281/ArcherLectureNotes
- `EXP-INT.xlsm` - exponential-integral and line-source solution spreadsheet (contains macros).
- `type_curve_match.xlsx` - spreadsheet showing type-curve matching for the data in `TYPE_CURVE_EXAMPLE_DD.txt`.

### isochronal-gas-well-test
- `isochron.py` - isochronal gas well test analysis. Run it with `python isochron.py --legacy isochron.dat --pvt ../pvt-and-fluid-properties/muz.dat` (or `--config` with a JSON file). Writes its results to `results/`.
- `isochron.dat` - input: reservoir and test parameters.
- `results/` - example output from `isochron.py`: `summary.json` (C, n, AOF and fit), `time_history.csv`, `stage_endpoints.csv`, and the plots `deliverability.png` (with the AOF) and `pressure_and_rate.png`.
- `trueisochronal.py` - true isochronal gas well test: simulates the test and finds C, n and the AOF. Reads `trueisochron.dat` and `../pvt-and-fluid-properties/muz.dat`; writes `isochron_results.csv`.
- `trueisochron.dat` - input for `trueisochronal.py`, one value per line: initial pressure, k, h, porosity, Sw, temperature (F), skin, re, rw, rates q1 to q5 and times t1, t2.

### streamlines
- `stream.py` - streamlines and fluid movement between an injector and a producer, using image wells for no-flow boundaries, with optional animation. `python stream.py --book --no-show` runs the book case; with no options it opens a menu for custom cases. Writes `stream_generalized_output/`.
- `streamline.py` - streamline plot for several injectors and producers, with the injection front and the fraction of injected fluid captured. Writes `streamline_results/`.

### flow-fundamentals
- `linear-1d-flow-block.png` - linear flow geometry: cross-section A, length L, rate q.
- `vector-calculus-operators.pdf` - gradient, divergence, curl and Laplacian, and how they appear in Darcy's law.
- `drainage-shape-factors.pdf` - table of shape factors C_A for common drainage areas and the flow-rate equation that uses them.

### waterflooding
- `waterflood.py` - Buckley-Leverett fractional flow, Welge tangent construction, breakthrough and oil recovery. Reads `waterflood.in` and writes `waterflood.out` and five plots.
- `dykstra.py` - Dykstra-Parsons permeability-variation coefficient and plot. Reads `PERMS.txt`.
- `PERMS.txt` - core permeabilities (md), one per line, input for `dykstra.py`.
- `waterflood.in` - input for `waterflood.py`, one value per line in the order the script reads them. The last two values are inputs for another program that uses the same file; `waterflood.py` ignores them.

### production-data-analysis
- `compare.py` - fits seven decline-curve models (exponential, harmonic, hyperbolic, power-law exponential, stretched exponential, Duong, logistic growth) to monthly production data. The data are in the script.
- `dcahw.py` - decline-curve analysis workflow (hyperbolic and hybrid declines, producing life). The data are in the script.
- `DCAHW.xlsx` - decline-curve-analysis homework and solution.
- `basicplots.py` - plots of the EAGLE production data: rates, cumulatives and pressures versus time. Run `python basicplots.py --actual actual.csv --calculated calculated.csv`; writes figures to `figs/`.
- `blasingame.py` - Blasingame rate-transient diagnostic plots. Run `python blasingame.py --actual actual.csv --calculated calculated.csv --p-res <initial reservoir pressure, psia>`; writes `blasingame_output/`.
- `actual.csv` - EAGLE well daily production and pressure data (tab-separated, with a units row).
- `calculated.csv` - EAGLE well rates, calculated sandface pressures and cumulatives (tab-separated, with a units row).
- `dataset_1_well_3.xlsx` - the original SPE workbook (well data, deviation survey, production and calculated data) that `actual.csv` and `calculated.csv` were taken from.

The EAGLE data are from the SPE Data Repository, which asks that they be referenced as: SPE Data Repository: Data Set: 1, Well Number: 3. From URL: https://www.spe.org/en/industry/berg/

### economics-and-decision-analysis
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

### utilities
- `textinput.py` - reads the plain-text input files (`name = value` parameter files and tables with a header row) used by the codes, with clear messages for missing or misspelled names.
- `weights.py` - mean-variance portfolio weights from expected values, standard deviations and a correlation matrix, for several risk-aversion levels. The weights sum to 1 and are not negative.

## Old file names

The files used to sit together in the top folder. Where each one went:

| Old name | New location |
|---|---|
| `1dflow.png` | `flow-fundamentals/linear-1d-flow-block.png` |
| `3 from above.png` | `rock-properties/sphere-packing-3-spheres-top-view.png` |
| `3 in a cylinder.png` | `rock-properties/sphere-packing-3-spheres-in-cylinder.png` |
| `3phase-color.pdf` | `pvt-and-fluid-properties/phase-envelope-single-component.pdf` |
| `4stacked.png` | `rock-properties/sphere-packing-stacked-spheres.png` |
| `better stacked.png` | `rock-properties/sphere-packing-unit-cell.png` |
| `GradCurl.pdf` | `flow-fundamentals/vector-calculus-operators.pdf` |
| `SHAPE.pdf` | `flow-fundamentals/drainage-shape-factors.pdf` |
| `SIMPLETREE.py` | `economics-and-decision-analysis/real_option_deferral.py` |
| `DICE CODE.py` | removed (copy of `DICE_CODE.py`) |
| `SIMPLE__TREE.py` | removed (identical copy of `EMV.py`) |
| `BAYES.py`, `DICE_CODE.py`, `EMV.py`, `OIPCALC.py`, `correlated.py`, `emvlog.py`, `farmout.py`, `payout.xlsx`, `rate_accel.xlsx` | `economics-and-decision-analysis/` (same name) |
| `OGPVT.py`, `VDW.xlsx`, `muz.dat`, `z-factor.py` | `pvt-and-fluid-properties/` (same name) |
| `HY.py` | `pvt-and-fluid-properties/HY.ipynb` (updated version, as a notebook) |
| `zfactHALLYARB.py` | removed (did not run; `HY.ipynb` has the corrected Hall-Yarborough code) |
| `newmanhall.py` | `rock-properties/` (same name) |
| `MBE.py` | replaced by `material-balance/forc.py` (forecast) and `material-balance/matbal.py` (history analysis) |
| `STEHFEST.py`, `ptadata1.txt` | `well-testing/` (same name) |
| `isochron.py`, `isochron.dat` | `isochronal-gas-well-test/` (same name) |
| `isochronal_output.dat`, `isochron.png`, `isochronAOF.png` | replaced by `isochronal-gas-well-test/results/` (output of the updated code) |
| `stream.py`, `streamline.py` | `streamlines/` (same name) |
| `weights.py` | `utilities/` (same name) |
| `Unconventional Reservoirs.html` | removed (course draft, not a book file) |
| `reservoir_lab_kit.zip` | removed (copy of `ReservoirCourse/kit/`) |
