# Updates

## December 2026

These codes were replaced with improved versions from the PETE 323 extra-credit work. Each keeps its old file name unless noted, so it sits where the old one was. The previous versions remain in the GitHub history.

| File | What changed | Extra-credit project | How it was checked |
|---|---|---|---|
| `well-testing/STEHFEST.py` | Rewritten to follow Chapter 13: one general radial solution with skin, wellbore storage, infinite, closed or constant-pressure boundary, dual porosity, constant-pressure well and the Bourdet derivative. p_D now follows Eq. 13.43 (the old values were twice that). Reproduces Figs. 13.4 and 13.6. | 04 | 21 self-checks against Chapter 13 results (`--validate`) |
| `isochronal-gas-well-test/isochron.py` | Generalized: legacy (`isochron.dat`) or JSON input, input checks, CSV/JSON results. The drawdown term was corrected from `0.5 ln(tD) + 0.80907 + s` to `0.5 (ln tD + 0.80907) + s`. | 01 | Before the correction it reproduced the old fit (n = 1.0204, C = 1.0446e-3). With it: n = 1.0176, C = 1.1336e-3, AOF 8,123 Mscf/d (was 7,873). |
| `isochronal-gas-well-test/results/` | Replaces `isochronal_output.dat`, `isochron.png` and `isochronAOF.png` with the output of the corrected code. | - | Generated on 1 Dec 2026 |
| `rock-properties/newmanhall.py` | Cleaner, documented version. | 02 | Curves identical to the old version |
| `streamlines/stream.py` | Book case as a preset, menu for custom cases, saved settings, result files, optional animation. | 03 | Runs with `--book --no-show` |
| `streamlines/streamline.py` | Several injectors and producers, injection front, fraction of injected fluid captured. | 05 | Runs |
| `pvt-and-fluid-properties/OGPVT.py`, `OGPVT.inp` (new) | Corrected DAK z-factor, Bg units, oil viscosity and compressibility; bubble point kept on the pressure grid; inputs in `OGPVT.inp` with Table 12.1 defaults. | 10 | Runs; results differ from the old version on purpose |
| `pvt-and-fluid-properties/HY.ipynb` (replaces `HY.py`) | Corrected Hall-Yarborough and Wichert-Aziz equations; bracketed solver. | 07 | z = 0.8977 at 2000 psia, 200 F, gas gravity 0.65, matching an independent calculation (old `HY.py`: 0.924) |
| `economics-and-decision-analysis/BAYES.py`, `tests/` (new) | Clearer output; the value of the test is shown as gross EVSI (6.175) and net value (-1.825). | 09 | Same results as the old version; 8 unit tests pass |
| `economics-and-decision-analysis/OIPCALC.py` | Sobol or Latin hypercube sampling, convergence and sensitivity checks, saved results and report. Same input distributions. | 08 | Runs |
| `economics-and-decision-analysis/farmout.py` | Window-based calculator with input checks and the no-farmout case. Uses a different cost-sharing model: with the default inputs, farmor 34.3 and farminee 8.7 $MM (old version: 46.1 and 17.5). | 06 | Calculation checked without the window |
| `economics-and-decision-analysis/correlated.py`, `correlated_realistic.py` (new), `correlated_with_oip.py` (new) | Cleaned copula example with the same inputs, plus a realistic-input version and an oil-in-place example. | 11 | All run |
| `material-balance/` (replaces `MBE.py`) | Rewritten as a small package with JSON case files: oil forward depletion (the `MBE.py` case), oil in place from F versus Eo history, and gas in place from p/z. Bg is now in RB/scf (0.00504 zT/p). The old code used 0.0282793 zT/p, which is ft³/scf, next to Bo in RB/STB without the 5.615 conversion. | 12 | 13 unit tests pass and the 3 example cases run. Same Np and Gp as `MBE.py` above the bubble point. Below it the results differ because of the Bg units: at about 1,823 psia, Np = 4.03 MMSTB (old: 10.74). |
| `economics-and-decision-analysis/correlated.py`, `correlated_realistic.py` | Plot files renamed to match their scripts: `correlated.png` and `correlated_realistic.png` (they were `correlated_original.png` and `correlated.png`). | - | Output file names only |

Removed: `pvt-and-fluid-properties/zfactHALLYARB.py`, which did not run (`HY.ipynb` has the corrected Hall-Yarborough code).


All codes were run from their own folders on 1 Dec 2026 with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. `farmout.py` opens a tkinter window, so its calculation was checked separately, and `HY.ipynb` was run cell by cell. The material-balance package was added and run on 11 Dec 2026 with the same versions.

## December 2026, second batch

Added the book codes that were missing from the repository, with their input files, in their topic folders, including the two new folders `waterflooding/` and `production-data-analysis/`. Each was run from its folder. Two one-line fixes were needed: `valko.py` was missing `import numpy as np`, and `bourdet-example.py` opened `TP1.TXT`, which fails on Linux because the file is `TP1.txt`. `forc.py` reproduces the `FORC.txt` supplied with it exactly. `econexample.py` needs `numpy-financial`, now in `requirements.txt`. Later in the same batch the remaining inputs (`mofp.dat`, `data/klink.dat`, `waterflood.in`) and the codes `trueisochronal.py`, `basicplots.py`, `blasingame.py` and `pot.py` were added, with the EAGLE data (`actual.csv`, `calculated.csv`), the new `introduction/` folder and the book's spreadsheets. All of these codes run. Two more one-line fixes: `klink.py` now skips the header row of `data/klink.dat`, and `trueisochronal.py` reads `muz.dat` from `../pvt-and-fluid-properties/` instead of keeping a second copy.

## December 2026, bug fixes

| File | What was wrong | Fix | How it was checked |
|---|---|---|---|
| `pvt-and-fluid-properties/z-factor.py` | The DAK equation was not the published form (z = 1.005 at 2000 psia, 200 F, gas gravity 0.65); the Wichert-Aziz epsilon used a simplified form; the N2 fraction was asked for but not used. | Published DAK equation solved for reduced density; full Wichert-Aziz epsilon = 120(A^0.9 - A^1.6) + 15(B^0.5 - B^4); N2, CO2 and H2S mixed into the pseudocriticals with Kay's rule (Sutton for the hydrocarbon part). | `python z-factor.py --check`: z = 0.8974 (expected about 0.897); epsilon = 29.8 R for 20% H2S, 10% CO2 (Wichert-Aziz example). Same z as the DAK in `OGPVT.py` at 45 pressures, temperatures and gravities. |
| `utilities/weights.py` | Lambda cancelled when the unconstrained weights were divided by their sum, so all four lambdas gave the same weights. | Weights maximize w.m - lambda w.Sigma.w with sum(w) = 1 and w >= 0, solved exactly. | Same weights as SciPy's SLSQP optimizer for all four lambdas. Weights now go from all in the first asset (lambda 0.01) to 28/72 (lambda 0.12). |
| `economics-and-decision-analysis/emvlog.py` | The input P10/P90 ratio used the petroleum convention (P10 high), but the printed P10 and P90 used the statistical one (P10 low). | Petroleum (exceedance) convention throughout: P90 low, P10 high. | NPV P90 = 37.2, P50 = 352.1, P10 = 898.7 ($ million); EMV and CE unchanged. |
| `isochronal-gas-well-test/trueisochronal.py` | Drawdown term was 0.5 ln tD + 0.80907 + s (the error already fixed in `isochron.py`), and total compressibility was hardwired as 1e-5 Sg, about 40 times too small. | 0.5 (ln tD + 0.80907) + s; ct = Sg cg with cg = 1/p - (1/z) dz/dp from `muz.dat` at the initial pressure, as in `isochron.py`. | Runs. AOF 33,385 Mscf/d (was 26,682); n = 0.996. |
| `material-balance/forc.py`, `PVT.txt`, `RESDAT.txt`, `FORC.txt`, `make_pvt.py` (new) | The material balance had the wrong sign, so below the bubble point Np stayed at 2.53 MMSTB while gas saturation rose to 0.68; the instantaneous producing GOR was used where the cumulative GOR belongs; Sorg was ignored; `PVT.txt` was not physical above the bubble point (Rs and Bo fell with pressure); `RESDAT.txt` gave two gas endpoints (kRGMAX 0.601 and KRGMAX 0.8) and no oil endpoint. | Standard MBE signs; Tarner-type steps with Gp increased by the average producing GOR times the oil produced in each step; Corey curves with Sorg; `PVT.txt` rebuilt by `make_pvt.py` from the material-balance package's correlations; `RESDAT.txt` now has KROMAX 0.8 and KRGMAX 0.601, as in the package's `oil_forward` case. | Same reservoir as `examples/mbe/oil_forward.json`. OOIP 32.07 MMSTB in both. Np at the bubble point 276,794 STB (package 276,536). Np at 400 psia 9.22 MMSTB (package 9.07 with 50-psi steps, 8.91 with 100-psi steps); Gp 14.24 vs 14.25 Bscf. |
| `waterflooding/waterflood.py` | Oil recovered at breakthrough used (Swf - Swi)/(1 - Swi) times the movable oil instead of Welge's average saturation; pore volume in reservoir barrels was labelled STB and Bo was never used; "% of OOIP" divided by the movable oil. | Np = (Sw_avg - Swi) PV / Bo with Welge's Sw_avg; water injected = Wi_D PV / Bw; time from the reservoir injection rate qt Bw; OOIP = (1 - Swi) PV / Bo; surface water-oil ratio. | Oil produced at breakthrough equals the water injected in reservoir volumes (0.449 PV), and the pre- and post-breakthrough curves join. Recovery at breakthrough 223,053 STB, 56% of OOIP. |
| `production-data-analysis/compare.py` | The "Duong" model was q1 t^-m exp(-a(t - 1)), not Duong's equation. | q = q1 t^-m exp[a/(1 - m)(t^(1-m) - 1)] (Duong, 2011). | Duong fit R^2 0.915 (was 0.841), m = 1.33. |
| `production-data-analysis/blasingame.py` | The gas pseudopressure approximation multiplied by mu/z (m(p) ~ (mu/z) p^2); it should divide by mu z. | m(p) ~ p^2/(mu z); the option is now `--gas-mu-z` (average mu times z). | Same plots as before with the default of 1.0; runs for oil and gas. |
| `production-data-analysis/blasingame.py` (labels) | The plots called q t_mb/dp and q sqrt(t_mb)/dp "Blasingame F2 and F3", which they are not, and the derivative panel was unreadable (point-to-point spikes to +/-1200). | Labels now say what is plotted: normalized rate q/dp, normalized cumulative Np/dp (= q t_mb/dp, since t_mb = Np/q), and q sqrt(t_mb)/dp, which is flat in linear flow. The derivative panel shows -2 to +1 with reference lines at -1/2 (linear flow) and -1 (boundary-dominated flow). | Same values; late-time derivative clusters about -1. |
| `economics-and-decision-analysis/econexample.py` | The switch from hyperbolic to exponential decline (time, month, cumulative) was typed in from the spreadsheet, so changing a decline input left the old switch point. | Calculated from the inputs with the spreadsheet's formulas. | Same values as before: 18.231 years, month 219, 493,025 bbl. |

## December 2026, material balance with plain-text inputs

Every material-balance code now reads plain-text input files: parameter files with one `name = value` per line (with `#` comments for units) and tables with a row of column names. The shared reader is `utilities/textinput.py`; it stops with a clear message for a missing, misspelled or non-numeric value. No code has values typed into it any more.

| File | What changed | How it was checked |
|---|---|---|
| `material-balance/matbal.py`, `matbal_pvt.txt`, `matbal_pressure.txt`, `matbal_production.txt` (new) | Oil in place and gas cap ratio from history (Havlena-Odeh). Chooses the method from the initial state: F = N(Eo + Efw) when undersaturated, above and below the bubble point; F = N[Eo + mEg + (1+m)Efw] with a gas cap. Includes rock and water compressibility, a Campbell plot, and a check that reports when N and m cannot be separated. Replaces the package's `oil_simple` case. | Recovers N = 90 MMSTB to 0.2% from a noise-free synthetic history, and 91.3 MMSTB from the noisy example. Gas cap case with m given: 89.2 MMSTB. |
| `material-balance/matbal_synthetic.py`, `matbal_synthetic_input.txt`, `examples/matbal_gascap/` (new) | Noisy synthetic histories with known N and m, surveys about six months apart, for practice and testing. | Used by the tests above. |
| `material-balance/gaspz.py`, `gaspz_input.txt`, `gaspz_history.txt` (new) | Dry-gas p/z analysis, with z from the table or from DAK. Replaces the package's `gas_volumetric` case. | G = 60.1 Bscf from a synthetic history with G = 60 Bscf. |
| `material-balance/blackoil.py` (new) | One set of fluid correlations for all the material-balance codes: the package's validated DAK z-factor, Standing, Vasquez-Beggs, and Beggs-Robinson oil viscosity in place of the package's placeholder. | DAK z = 0.904807 and 0.861902 at the package's benchmark states. |
| `material-balance/forc.py`, `RESDAT.txt` | Reads `RESDAT.txt` as `name = value` lines and `PVT.txt` as a table; optional `c_w` and `c_f` (rock and water expansion, default 0 as in the book); volume-conservation check at every pressure, reported in `FORC.txt`. | With the old `PVT.txt` the forecast table is identical to the previous `FORC.txt`. Largest volume error 3e-8 RB. |
| `material-balance/make_pvt.py`, `PVT.txt`, `FORC.txt` | Uses `blackoil.py`; the oil compressibility is read from `RESDAT.txt` (`c_o`) instead of being typed into the code. `PVT.txt` now has Beggs-Robinson oil viscosity. | Np changes by less than 1% at every pressure: 9.593 MMSTB at 200 psia (was 9.588). |
| `material-balance/pot.py`, `pot_input.txt`, `pot_pressure.txt` (new) | Inputs read from `pot_input.txt`; accepts a measured pressure table as well as a linear decline; writes `pot_output.txt` and `pot_aquifer.png` instead of opening a window. | Same influx as before: 3.4616 MMRB at 200 days. Matches a hand calculation. |
| `material-balance/` package removed (`src/`, `examples/mbe/`, `pyproject.toml`, old `tests/`) | Its forecast duplicated `forc.py` (Np at 400 psia 9.07 vs 9.22 MMSTB) and its JSON inputs did not match the rest of the repository. Its DAK and conservation check were carried over. | New `tests/test_material_balance.py`: 14 checks pass. |

## December 2026, PVT codes with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `pvt-and-fluid-properties/z-factor.py`, `z-factor_input.txt` (new) | Inputs come from `z-factor_input.txt` instead of being typed at the keyboard. Gives z at one pressure, or a table over a pressure range (`z-factor_table.txt`). | `--check`: z = 0.8974 and epsilon = 29.8 R, as before. Same z as `material-balance/blackoil.py` to 6 decimals. |
| `pvt-and-fluid-properties/bors.py`, `bors_input.txt` (new) | Inputs moved from the top of the script to `bors_input.txt`; the two plots are saved to `Standing_rs_bo_vs_pressure.png` instead of opening windows. | Identical CSV. |
| `pvt-and-fluid-properties/valko.py`, `valko_input.txt` (new) | Inputs moved from the last lines of the script to `valko_input.txt`. Coefficients checked against Valko and McCain (2003). | Same bubble point, 2155.3 psia. |
| `pvt-and-fluid-properties/OGPVT.py`, `OGPVT.inp` | Uses the shared reader `utilities/textinput.py` (names are now case-sensitive; blank optional values still allowed). `show_plot` now defaults to no. | Identical output and CSV. |
| `pvt-and-fluid-properties/hermite.py`, `mofp.dat` | `mofp.dat` has a header row (`p_psia`, `m_psia2_cp`) and is read with the shared table reader; the plot is saved, not shown. | Identical fit. |
| `pvt-and-fluid-properties/tpcppc.py` | Saves `tpcppc.png` instead of opening a window. | Runs. |
| `utilities/textinput.py` | A blank value (`name =`) means "not given", for optional inputs. | Test added. |
| `material-balance/blackoil.py`, `PVT.txt`, `FORC.txt` | Beggs-Robinson dead-oil constant written in its published form, 10^(3.0324 - 0.02023 API), and gas constant 10.7316, so the fluid properties match `OGPVT.py`. | Forecast unchanged at the reported precision (Np 9.593 MMSTB at 200 psia). New `pvt-and-fluid-properties/tests/`: 7 checks pass, including OGPVT against blackoil. |

`HY.ipynb` keeps its inputs in its first cell, as notebooks usually do. `muz.dat` keeps its format until the isochronal codes that read it are updated.

## December 2026, rock properties with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `rock-properties/klink.py`, `data/klink.dat` | Reads the table with the shared reader (any number of sample columns); reports the slip factor b_K and k_L in nD as well as m², and writes `klinkenberg_results.txt`; plot saved, not shown; axis range follows the data. | Same intercepts as before (A 1.6290e-20 m², 16.5 nD). |
| `rock-properties/newmanhall.py`, `newmanhall_input.txt` (new) | Prints each correlation at the porosity in `newmanhall_input.txt`; saves `newmanhall.png` instead of opening a window. | Hall 3.65e-6 and Newman sandstone 2.74e-6 1/psi at 20% porosity, as in the course. New `rock-properties/tests/`: 4 checks pass. |
| `utilities/textinput.py` | `read_table_all` reads every column of a table. | Used by `klink.py`. |
| `pvt-and-fluid-properties/tpcppc.py` | The Standing curve is labelled as his gas-condensate correlation; the docstring gives his natural-gas version too. | Runs. |
| `pvt-and-fluid-properties/bors_input.txt` | Gas gravity 0.895, the book's example crude (was 0.898). | Bubble point 1,682 psia, Bob 1.2646 RB/STB. |

## December 2026, streamlines

| File | What changed | How it was checked |
|---|---|---|
| `streamlines/stream.py`, `stream_input.txt`, `stream_wells.txt` (new) | Reads plain-text inputs instead of a console menu and JSON settings. Now handles any number of injectors and producers with their own rates (from a wells table), so it replaces `streamline.py`. Fronts are drawn per injector; arrival times and the capturing producer are written to `capture_times.txt`; the animation is saved as a GIF; at most about 40 front outlines are drawn on long runs. | Example 13.0 unchanged: breakthrough 180.9106 days, 30 of 36 captured at 1589.3048 days; every particle's arrival time within 5e-5 days of the previous version. New `streamlines/tests/`: 6 checks, including flux around each well equal to its rate, no flow across the walls, and the exact breakthrough of an isolated pair (218.14 days; computed 218.12). |
| `streamlines/streamline.py` | Removed: merged into `stream.py`. It stopped at a fixed 1,000 days, before the 30-of-36 target of Example 13.0 is reached, and used fixed steps near the wells. | Breakthrough agreed with `stream.py` (180.66 vs 180.91 days). |
| `utilities/textinput.py` | Tables may have text columns (such as well names). | All test suites pass. |

## December 2026, waterflooding with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `waterflooding/waterflood.py`, `waterflood.in` | `waterflood.in` holds one `name = value` per line instead of bare numbers read by position; read with the shared reader. The plots are saved without opening windows. The two unused values at the end of the old file (0.9 and 0.45, for another program) are noted in a comment. | Identical `waterflood.out`. Front saturation and breakthrough pore volume agree with an exact Welge calculation to 4 decimals, also at a mobility ratio of 10. |
| `waterflooding/dykstra.py`, `PERMS.txt` | `PERMS.txt` has a header row (`k_md`) and is read with the shared reader. Also reports V from a log-normal fit and the Lorenz coefficient; plot saved as `dykstra.png`. | Same V = 0.407; V_fit = 0.502 and Lorenz 0.330 equal the course's Lab 6. The course data generated from `PERMS.txt` is unchanged. New `waterflooding/tests/`: 4 checks pass. |

## December 2026, well testing with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `well-testing/bourdet-example.py`, `bourdet-example_input.txt` (new), `TP1.txt` | The initial pressure (4,500 psia) and smoothing window (0.2) are read from `bourdet-example_input.txt` instead of being typed into the code; a blank `p_i` takes the pressure at t = 0. `TP1.txt` has a header row (`Time_hr`, `Pwf_psi`). The plot is saved without opening a window. | Identical `TP1.CSV`. The course data generated from `TP1.txt` is unchanged. |
| `well-testing/ddbu_generate.py` | Uses the shared reader, so a misspelled or missing name is reported with the file and line; checks `boundary` and that `N` is even. | Identical drawdown and buildup files. The Horner fit recovers k = 74.1 md and S = 2.36 (inputs 74.2 and 2.4). |
| `well-testing/STEHFEST.py` | Unchanged: it has no case inputs (it reproduces the book's figures, with command-line options). | New `well-testing/tests/`: 4 checks pass, including its 21 Chapter 13 checks. |

## December 2026, isochronal gas well test

| File | What changed | How it was checked |
|---|---|---|
| `isochronal-gas-well-test/isochron.py`, `isochron_input.txt`, `trueisochron_input.txt`, `isochron_rates.txt` (new) | Reads one plain-text case file (`name = value`) and a rates table instead of the 16-number `isochron.dat` or a JSON file. New `test = true`: each shut-in lasts until the pressure has recovered to within a set fraction of the drawdown, so `isochron.py` now also does what `trueisochronal.py` did. `test = stages` takes any schedule from a table. | Modified example unchanged: n = 1.01755, AOF = 8,123.26 Mscf/day. True example: same schedule as `trueisochronal.py` (flows end at 2.0, 10.4, 21.4, 33.4 and 57.4 hr) and the same pressures within 0.04 psi. New `isochronal-gas-well-test/tests/`: 4 checks, including n = 1 for constant z and viscosity. |
| `isochronal-gas-well-test/trueisochronal.py`, `isochron.dat`, `trueisochron.dat` | Removed: merged into `isochron.py`. `trueisochronal.py` fitted n from only the first and fourth points and clipped it to 0.5-1; `isochron.py` regresses all isochronal points (n = 0.99646 instead of 0.99551 for the same pressures; AOF 33,501 instead of 33,385 Mscf/day). | Regression through the old code's own points gives 0.99646. |
| `pvt-and-fluid-properties/muz.dat` | Header row `p_psia z mu_cp`. | The course data generated from it is unchanged. |

## December 2026, production data analysis with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `production-data-analysis/dcahw.py`, `dcahw_input.txt`, `dcahw_data.txt` (new) | The production data, economic limit, minimum decline and reserves date move from the script to an input file and a data table. | Same fits, reserves and producing life. The hyperbolic reserves agree with a numerical integral of the fitted decline. |
| `production-data-analysis/compare.py`, `compare_input.txt`, `compare_data.txt` (new) | The production data, the smallest rate used and the forecast end date move to an input file and a data table; the two plots are saved (`compare_production.png`, `compare_forecast.png`) instead of opening windows. | Identical fits and summary table. |
| `production-data-analysis/basicplots.py`, `blasingame.py`, `basicplots_input.txt`, `blasingame_input.txt` (new) | Settings move from command-line options to input files; `blasingame_input.txt` gives the initial pressure from the SPE workbook (5,000 psi). | Identical Blasingame tables. New `production-data-analysis/tests/`: 4 checks pass. |

## December 2026, economics with plain-text inputs

| File | What changed | How it was checked |
|---|---|---|
| `economics-and-decision-analysis/EMV.py`, `emvlog.py`, `BAYES.py`, `real_option_deferral.py` and their `_input.txt` files (new) | The probabilities, values, costs and risk-aversion coefficient move from the scripts to `name = value` files. `real_option_deferral.py` also prints the value of waiting and the develop-or-wait decision at each node, and stops if the risk-neutral probability falls outside 0-1. | Identical results: EMV 137.0 and 95.0, CE 124.69 and 83.35; emvlog EMV 422.6 (seed 42); option value 82.389; BAYES output unchanged and `tests/test_bayes.py` passes. |
| `economics-and-decision-analysis/DICE_CODE.py`, `DICE_CODE_input.txt` (new) | Number of rolls and seed in an input file; prints simulated against exact probabilities and saves `DICE_CODE.png` instead of opening a window. | Simulated frequencies within 0.004 of the exact values for 200,000 rolls. |
| `economics-and-decision-analysis/correlated.py`, `correlated_realistic.py`, `correlated_with_oip.py` and their `_input.txt` files (new) | Inputs move to files; each distribution is given by its shape parameters or by its mean and SD. `correlated_realistic.py` now runs `correlated.py`'s code with its own input file, so the method lives in one place. The plots are saved, not shown. | With the same seed, the same samples, means and Spearman correlations as before; `correlated_with_oip.py` gives the same P90/P50/P10. |
| `economics-and-decision-analysis/econexample.py`, `econexample_input.txt` (new) | The 18 Excel inputs (each noting its cell) and the NPV rates move to an input file; the rate plot is saved as `economic_forecast_rate.png`. `numpy-financial` is now imported only if the main IRR solver fails. | Identical summary and inputs CSV files; the cash-flow CSV differs only in writing 8600 as 8600.0. |
| `economics-and-decision-analysis/OIPCALC.py`, `OIPCALC_input.txt`, `OIPCALC_distributions.txt`, `OIPCALC_correlations_example.txt` (new) | Reads plain-text settings and a distribution table (`name kind parameters`, including `empirical <file>`) and an optional correlation table, by default `OIPCALC_input.txt` or `--input <file>`. The JSON `--config` still works. | Same OIP statistics as the built-in defaults (seed 42). The mean agrees within 0.5% with the exact mean of the product of independent inputs. New `tests/test_economics.py`: 12 checks; 20 in the folder pass. |
| `requirements.txt` | `numpy-financial` marked optional. | |
| `economics-and-decision-analysis/farmout.py` | Unchanged: its inputs are typed into its window. | |

## December 2026, utilities and the course's file list

| File | What changed | How it was checked |
|---|---|---|
| `utilities/weights.py`, `weights_input.txt`, `weights_projects.txt`, `weights_correlations_example.txt` (new) | The projects (mean, SD), an optional correlation matrix and the risk-aversion factors move to plain-text files. Correlation matrices that are not symmetric or cannot occur together are rejected. | Identical weights. New `utilities/tests/`: 4 checks, including a brute-force grid search for the best weights and checks of `textinput.py`. |
| `ReservoirCourse/units-constants.html` | The two tables of files named in the book's appendix gain a column giving each file's place in the repository now (for example `OIP.py` is `economics-and-decision-analysis/OIPCALC.py`, `RESDAT1.txt` is `material-balance/RESDAT.txt`). The garbled introduction and the `\ fbox` residue in the captions are fixed. `Type_Curve_Matching.mp4` is marked as not in the repository yet. | Every linked path exists. |
| `README.md` | The old-file-name table updated for `streamline.py`, `trueisochronal.py` and `isochron.dat`. | |
| `flow-fundamentals/`, `introduction/` | No change: figures and PDFs only, no code. | |

## December 2026, type-curve video, two Bayes cases, weights.py moved

| File | What changed | How it was checked |
|---|---|---|
| `ReservoirCourse/source/part4/body_b.html` (Part 4, module 5), `units-constants.html`, `well-testing/README.md`, `README.md` | Link to the book's type-curve-matching screencast on YouTube (https://youtu.be/_HuxedBiotI), which replaces `Type_Curve_Matching.mp4`. | Page QA: no errors. |
| `economics-and-decision-analysis/BAYES_input_030.txt` (new) | The course's example (prior 0.30), next to `BAYES_input.txt` (prior 0.35). The test is worth buying at 0.30 (net +2.65) and not at 0.35 (net −1.8); the Part 7B module 6 box shows both. | New test checks both files. |
| `economics-and-decision-analysis/weights.py`, `weights_input.txt`, `weights_projects.txt`, `weights_correlations_example.txt` | Moved from `utilities/`, since it is a portfolio-economics code. New "Run it yourself" box in Part 7B module 7. | Identical weights; they match the Part 7B lab with independent projects. Its tests moved to `tests/test_economics.py` (22 checks pass); `utilities/tests/` keeps 2 checks of `textinput.py`. |

## December 2026, all course parts marked Available

| File | What changed | How it was checked |
|---|---|---|
| `ReservoirCourse/index.html` | Parts 5A to 7C relabeled from "Draft" to "Available", like Parts 1 to 4. | |
| `ReservoirCourse/source/part4`, `part5a`, `part5b`, `part7a`, `part7b`, `part7c` (`build.js`) and the six live pages | The 45 "From the field" boxes that still said "Add your own story here" are left out of the built pages. Writing a story in place of the placeholder and rebuilding brings the box back. Boxes that already hold stories (for example Carthage Field in Part 7A) are unchanged. | No placeholder text remains on any live page; page QA on the six rebuilt parts shows no errors and all checkpoints working. |

## How to run

Python 3.10 or newer. Install the packages once with `pip install -r requirements.txt`, then run each code from inside its folder, as described in `README.md`.

## Adding updates

1. Put the new version in place of the old one, with the same file name, and add any input files it needs next to it. Keep the folder and file name the same where you can, since the book may link to them. Git keeps the old version, so don't save copies such as `_old` or `_v2`.
2. Run it from its folder (and its tests, if it has any).
3. Update its entry in `README.md` and in its folder's `README.md`, and add a row to this file saying what changed and how it was checked.

## Adding a new file

Put it in the topic folder it belongs to, list it in that folder's `README.md` and in the main `README.md`, and add it to the "Where each code is used in the book" table if the book refers to it. If running it creates output files that shouldn't be committed, add them to `.gitignore`.
