# PETE 323 — Material Balance (MBE)

A small, reusable Python package for **material-balance analysis only**. This is the standalone MBE calculation module prepared for sharing and potential future integration into a larger reservoir-engineering toolkit.

**No desktop GUI or unfinished engineering modules are included.** This is an academic computation tool, not a field-certified reservoir simulator.

## Supported workflows

| Mode | JSON case | Output | Main assumptions |
|---|---|---|---|
| `oil_forward` | `examples/mbe/oil_forward.json` | Stepwise cumulative oil, gas, and producing GOR as reservoir pressure declines | Closed-tank solution-gas drive; no gas cap, aquifer, or injection; oil viscosity is a placeholder |
| `oil_simple` | `examples/mbe/oil_simple.json` | Original oil in place from `F` versus `Eo` history | No gas cap, influx, or injection; user supplies measured PVT history |
| `gas_volumetric` | `examples/mbe/gas_volumetric.json` | OGIP from `p/z` versus cumulative gas production | Closed volumetric dry gas; user supplies z-factor observations |

The program validates units and key physical constraints, provides engineering notes, and exports `summary.json` and `calculations.csv` (plus `diagnostic.png` when `matplotlib` is available).

## Quick start — Windows PowerShell

Run these from this folder (`material-balance/`).

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[plots]'
python -m unittest discover -s tests -v
python -m reservoir_toolkit.cli mbe run --case examples/mbe/oil_forward.json --out outputs/oil_forward
python -m reservoir_toolkit.cli mbe run --case examples/mbe/oil_simple.json --out outputs/oil_history
python -m reservoir_toolkit.cli mbe run --case examples/mbe/gas_volumetric.json --out outputs/gas
```

On macOS/Linux, activate `.venv/bin/activate` instead. You can omit the `plots` extra and use `--no-plots` if you do not need the figure.

**To test a different case:** copy one of the three example JSON files, edit the documented quantities and units, and pass its path to `--case`. No source edits are needed.

## Validation and reproducibility

- The version used for this standalone package had **13 passing unit tests** before extraction; run the tests locally for confirmation.
- Reference forward case: OOIP ~32.068 MMSTB; bubble point ~2,422.613 psia; at the 50-psi pressure step, `Np` ~9.0698 MMSTB and `Gp` ~14.2478 Bscf at 400 psia.
- Material-balance volume residuals are checked at every pressure step; conservation checks do not independently establish physical forecast accuracy.
- Forward depletion results depend on pressure-step size. Oil viscosity in the forward model is explicitly a placeholder; producing-GOR estimates are illustrative.
- DAK z-factor and Standing correlations are in `src/reservoir_toolkit/mbe/pvt.py`; see `ENGINEERING_SCOPE.md` for engineering assumptions and unit conventions.

## Project files

```text
src/reservoir_toolkit/cli.py           # Command-line entry point
src/reservoir_toolkit/mbe/analysis.py  # Gas and oil history MBE
src/reservoir_toolkit/mbe/forward.py   # Oil forward depletion
src/reservoir_toolkit/mbe/pvt.py       # PVT correlations for forward model
src/reservoir_toolkit/mbe/output.py    # CSV, JSON, optional PNG exports
examples/mbe/                       # Three editable example cases
tests/                              # Regression and validation tests
ENGINEERING_SCOPE.md                # Equations, assumptions, limits
```

## Relation to the original `MBE.py`

This package replaces the book's original `MBE.py`, which remains in the GitHub history. The `oil_forward` example is the same reservoir case. Above the bubble point both give the same `Np` and `Gp`. Below it they differ, because the original used `Bg = 0.0282793 zT/p` (ft³/scf) alongside `Bo` in RB/STB, while this package uses `Bg = 0.00504 zT/p` (RB/scf). See `ENGINEERING_SCOPE.md`.

## Material-balance forecast script

Separate from the package, this folder also holds the forecast script used in the book:

- `forc.py` - material-balance production forecast (Np, Gp and producing GOR versus pressure). Run it with `python forc.py`.
- `RESDAT.txt` - reservoir and fluid inputs for `forc.py`, one name and value per line.
- `PVT.txt` - PVT table for `forc.py` (columns P, Rs, Bo, mu_o, Z, Bg, mu_g), built by `python make_pvt.py` from the package's PVT correlations.
- `make_pvt.py` - rebuilds `PVT.txt` from the fluid data in `RESDAT.txt`.
- `FORC.txt` - output of `forc.py` for these inputs. Running it also writes `NP_GP_vs_P.png` and `RP_vs_P.png`.

## Aquifer script

- `pot.py` - pot-aquifer water influx for a linear pressure decline. Inputs are at the top of the script.
