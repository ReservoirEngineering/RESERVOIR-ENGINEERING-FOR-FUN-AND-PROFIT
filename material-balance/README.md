# Material balance

Python codes for material balance: oil and gas in place from production history, gas cap size, aquifer influx, and a production forecast versus pressure. Equations, assumptions and units are in [`ENGINEERING_SCOPE.md`](ENGINEERING_SCOPE.md).

Run every code from this folder (`cd material-balance`). Each one reads plain-text input files that are already here with a worked example, so `python forc.py` (for example) runs straight away. To try your own case, copy and edit the input files, or name your own file on the command line. No code needs editing.

## The codes

| Code | What it does | Inputs | Writes |
|---|---|---|---|
| `matbal.py` | Oil in place N (and gas cap ratio m) from a pressure and production history, Havlena-Odeh method. Undersaturated, saturated, with or without a gas cap. Campbell plot to check for water influx. | `matbal_pvt.txt`, `matbal_pressure.txt`, `matbal_production.txt` | `matbal_results.txt`, `matbal_table.txt`, `matbal_*.png` |
| `matbal_synthetic.py` | Makes a realistic, noisy history for a reservoir with a known N and m, to practise with `matbal.py`. | `matbal_synthetic_input.txt` | the three `matbal.py` input files and `matbal_truth.txt` |
| `forc.py` | Production forecast for a solution-gas-drive reservoir: Np, Gp and producing GOR versus pressure down to abandonment. | `RESDAT.txt`, `PVT.txt` | `FORC.txt`, `NP_GP_vs_P.png`, `RP_vs_P.png` |
| `make_pvt.py` | Builds `PVT.txt` for `forc.py` from black-oil correlations. | `RESDAT.txt` | `PVT.txt` |
| `gaspz.py` | Gas in place from a dry-gas p/z plot. | `gaspz_input.txt`, `gaspz_history.txt` | `gaspz_results.txt`, `gaspz_table.txt`, `gaspz_plot.png` |
| `pot.py` | Pot-aquifer water influx for a boundary pressure history. | `pot_input.txt` (and optionally `pot_pressure.txt`) | `pot_output.txt`, `pot_aquifer.png` |
| `blackoil.py` | Shared fluid properties (Standing Rs, Pb and Bo, Vasquez-Beggs co, DAK z-factor, Bg in RB/scf, Beggs-Robinson oil and Lee-Gonzalez-Eakin gas viscosity). Used by the codes above; not run on its own. | - | - |

`examples/matbal_gascap/` holds a second `matbal.py` case: a saturated reservoir with a gas cap. Run it with `python matbal.py examples/matbal_gascap`.

## Input files

All inputs are plain text, in two kinds of file (the reader is `../utilities/textinput.py`).

**Parameter files** have one `name = value` per line. `#` starts a comment, so units and notes sit next to each value:

```text
# Pot aquifer inputs
p_i   = 3192.0     # initial pressure, psia
phi   = 0.192      # porosity, fraction
c_f   = 4.30e-6    # rock compressibility, 1/psi
```

**Table files** have a row of column names and then one row per line. Columns are separated by spaces, tabs or commas, so a block copied from Excel works. Columns are found by name, so their order does not matter:

```text
# Average reservoir pressure surveys
t_days   p_psia
0        3096.6
165      3003.1
```

A missing value, a misspelled name or a value that is not a number stops the run with a message that names the file and line, for example `matbal_pvt.txt, line 4: unknown name 'Rs_i'. Did you mean 'Rsi'?`. Names are case-sensitive.

## Examples

**Oil in place from history.** `python matbal.py` analyses the synthetic history in this folder: an undersaturated reservoir (true N = 90 MMSTB) that falls below its bubble point after about five years, with surveys about every six months and realistic measurement noise (pressure ±7 psi, rates ±4-10%). Result: N = 91.3 MMSTB (90.2 from the points above the bubble point only).

**Gas cap.** `python matbal.py examples/matbal_gascap` is a saturated reservoir with N = 90 MMSTB and m = 0.5. With `m = 0.5` entered in `matbal_pvt.txt` it finds N = 89.2 MMSTB. With `m = -999` (estimate m) it reports that N and m cannot be separated, because Eg/Eo changes by only 10% over the history, and prints N for a range of m instead. That is the usual situation in practice: m has to come from geology and logs.

**Make your own history.** `python matbal_synthetic.py` rebuilds the example files from `matbal_synthetic_input.txt`. Change N, m, the rates, the survey spacing or the noise, then rerun `matbal.py` and see how well it recovers the true values (in `matbal_truth.txt`).

**Forecast.** `python make_pvt.py` then `python forc.py` reproduces the book's forecast: OOIP 32.07 MMSTB, and Np = 9.59 MMSTB at the 200 psia abandonment pressure. Set `c_w` and `c_f` in `RESDAT.txt` to include rock and water expansion (the book's case neglects them). `PVT.txt` can be replaced by laboratory data with the same column names.

**Gas in place.** `python gaspz.py` fits p/z versus Gp for a synthetic dry-gas history and finds G = 60.1 Bscf (true value 60).

**Aquifer.** `python pot.py` gives the influx for a 2 psi/day decline over 200 days: We = 3.46 MMRB. Remove the `#` in front of `pressure_file` in `pot_input.txt` to use the measured pressures in `pot_pressure.txt` instead.

## Checks

```text
python -m unittest discover -s tests -v
```

runs 14 checks: the input reader's error messages, DAK z-factor benchmarks, the book forecast and its volume-conservation check, `matbal.py` recovering N exactly from noise-free synthetic data (with and without a gas cap) and within 5% from the noisy example, `gaspz.py` recovering G, and the pot aquifer against a hand calculation.

## History

The JSON-based package that was here before (`reservoir_toolkit`, with the cases `oil_forward`, `oil_simple` and `gas_volumetric`) was replaced in December 2026: `forc.py` does the forecast (the two agreed within 2%), `matbal.py` does the history analysis with a gas cap, rock and water compressibility, and `gaspz.py` does the p/z analysis. The package and the original `MBE.py` remain in the GitHub history. See `../UPDATES.md`.
