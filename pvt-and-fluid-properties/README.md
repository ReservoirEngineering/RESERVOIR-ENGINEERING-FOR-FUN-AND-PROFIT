# pvt-and-fluid-properties

Oil and gas fluid properties, gas z-factor, equation-of-state comparison.

## Files

- `OGPVT.py` - oil and gas PVT properties versus pressure (DAK z-factor, Bg, Bo, Rs, gas and oil viscosity, compressibility). Reads its inputs from `OGPVT.inp` and writes `OGPVT_output.csv` and `OGPVT_plots.png`.
- `OGPVT.inp` - inputs for `OGPVT.py`; the default values are those of Table 12.1.
- ⚠ `z-factor.py` (gives wrong z, see KI-1 in `KNOWN_ISSUES.md`) - gas z-factor using Sutton pseudocriticals, the Wichert-Aziz sour-gas correction and the DAK correlation. Asks for pressure and gas properties when run.
- `HY.ipynb` - gas z-factor using Sutton pseudocriticals, the Wichert-Aziz sour-gas correction and the Hall-Yarborough correlation, as a Jupyter/Colab notebook. Run all cells; it writes `HYout.png` and `HYout.csv`.
- `muz.dat` - table of pressure, z-factor and gas viscosity. Read by `isochronal-gas-well-test/isochron.py`.
- `VDW.xlsx` - ideal-gas pressure compared with van der Waals pressure at different volumes.
- `phase-envelope-single-component.pdf` - pressure-temperature phase diagram for a single component.

## Where it is used in the book

- Chapter 12: `OGPVT.py` and `OGPVT.inp` (Example Problem 12.1, Reveille Field; default inputs from Table 12.1).

Run each script from inside this folder. Known problems are listed in [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md); the full index is in the [main README](../README.md).
