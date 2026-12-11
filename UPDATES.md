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

Known issue: `pvt-and-fluid-properties/z-factor.py` gives z = 1.005 at 2000 psia, 200 F and gas gravity 0.65; the correct DAK value is about 0.897.

All codes were run from their own folders on 1 Dec 2026 with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. `farmout.py` opens a tkinter window, so its calculation was checked separately, and `HY.ipynb` was run cell by cell. The material-balance package was added and run on 11 Dec 2026 with the same versions.

## December 2026, second batch

Added the book codes that were missing from the repository, with their input files, in their topic folders, including the two new folders `waterflooding/` and `production-data-analysis/`. Each was run from its folder. Two one-line fixes were needed: `valko.py` was missing `import numpy as np`, and `bourdet-example.py` opened `TP1.TXT`, which fails on Linux because the file is `TP1.txt`. `forc.py` reproduces the `FORC.txt` supplied with it exactly. `econexample.py` needs `numpy-financial`, now in `requirements.txt`. Later in the same batch the remaining inputs (`mofp.dat`, `data/klink.dat`, `waterflood.in`) and the codes `trueisochronal.py`, `basicplots.py`, `blasingame.py` and `pot.py` were added, with the EAGLE data (`actual.csv`, `calculated.csv`), the new `introduction/` folder and the book's spreadsheets. All of these codes run. Two more one-line fixes: `klink.py` now skips the header row of `data/klink.dat`, and `trueisochronal.py` reads `muz.dat` from `../pvt-and-fluid-properties/` instead of keeping a second copy. Known issue, to be fixed: `trueisochronal.py` still uses the drawdown term `0.5 ln(tD) + 0.80907 + s` that was corrected in `isochron.py` to `0.5 (ln tD + 0.80907) + s`.

## How to run

Python 3.10 or newer. Install the packages once with `pip install -r requirements.txt`, then run each code from inside its folder, as described in `README.md`.

## Adding updates

1. Put the new version in place of the old one, with the same file name, and add any input files it needs next to it. Keep the folder and file name the same where you can, since the book may link to them. Git keeps the old version, so don't save copies such as `_old` or `_v2`.
2. Run it from its folder (and its tests, if it has any).
3. Update its entry in `README.md` and in its folder's `README.md`, and add a row to this file saying what changed and how it was checked.

## Adding a new file

Put it in the topic folder it belongs to, list it in that folder's `README.md` and in the main `README.md`, and add it to the "Where each code is used in the book" table if the book refers to it. If running it creates output files that shouldn't be committed, add them to `.gitignore`.
