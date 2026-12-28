# pvt-and-fluid-properties

Oil and gas fluid properties, gas z-factor, equation-of-state comparison.

Run every code from this folder. Inputs are plain-text files already set up with an example: parameter files with one `name = value` per line (`#` for comments; an optional value can be left blank) and tables with a row of column names. The reader is `../utilities/textinput.py`. `python -m unittest discover -s tests` runs 7 checks, including a comparison with the fluid properties in `../material-balance/blackoil.py`.

## Files

- `OGPVT.py` - oil and gas PVT properties versus pressure (DAK z-factor, Bg, Bo, Rs, gas and oil viscosity, compressibility) and volumetric OOIP. Reads `OGPVT.inp` (or another file named on the command line) and writes `OGPVT_output.csv` and `OGPVT_plots.png`.
- `OGPVT.inp` - inputs for `OGPVT.py`; the default values are those of Table 12.1.
- `z-factor.py` - gas z-factor from the Dranchuk-Abou-Kassem (DAK) correlation, with Sutton pseudocriticals for the hydrocarbons, Kay's rule for N2, CO2 and H2S, and the Wichert-Aziz sour-gas correction. Reads temperature, gas gravity, composition and one pressure or a pressure range from `z-factor_input.txt`; a range writes `z-factor_table.txt`. `python z-factor.py --check` prints benchmark values.
- `HY.ipynb` - gas z-factor using Sutton pseudocriticals, the Wichert-Aziz sour-gas correction and the Hall-Yarborough correlation, as a Jupyter/Colab notebook. Its inputs are in the first cell (the usual place for a notebook). Run all cells; it writes `HYout.png` and `HYout.csv`.
- `muz.dat` - table of pressure (psia), z-factor and gas viscosity (cp), with the header row `p_psia z mu_cp`. Read by `isochronal-gas-well-test/isochron.py` and the course's Part 4.
- `VDW.xlsx` - ideal-gas pressure compared with van der Waals pressure at different volumes.
- `phase-envelope-single-component.pdf` - pressure-temperature phase diagram for a single component.
- `bors.py` - solution gas-oil ratio (Rs) and oil formation volume factor (Bo) versus pressure from Standing's correlations, with the bubble point solved from Rsi. Reads `bors_input.txt`; writes `Standing_rs_bo_vs_pressure.csv` and `.png`.
- `valko.py` - bubble-point pressure from the Valkó-McCain correlation. Reads `valko_input.txt`.
- `tpcppc.py` - pseudocritical temperature and pressure versus gas gravity, comparing correlations. No inputs; writes `tpcppc.png`.
- `hermite.py` - PCHIP (Hermite) interpolation of real-gas pseudopressure m(p). Reads `mofp.dat` (columns `p_psia`, `m_psia2_cp`) and writes the fitted equations, an Excel formula and a plot.
- `spline.txt` - Excel VBA function for spline interpolation.
- `mofp.dat` - pressure (psia) and real-gas pseudopressure m(p) (psia²/cp), with a header row; input for `hermite.py`.
- `data/realgas.dat` - real-gas pressure, z-factor, viscosity, density and pseudopressure table, exported from the Example sheet of `REALGAS.xlsm`.
- `spline-example.xlsm` - example of spline interpolation for p from p/z, using the macro in `spline.txt` (contains macros).
- `REALGAS.xlsm` - real-gas pseudopressure calculations (contains macros).
- `HALL-Y_EXCEL_MACROS.txt` - Excel VBA for the Hall-Yarborough z-factor (with Sutton pseudocriticals and the Wichert-Aziz correction) and gas Bg, with instructions for use in a worksheet.

## Where it is used in the book

- Chapter 12: `OGPVT.py` and `OGPVT.inp` (Example Problem 12.1, Reveille Field; default inputs from Table 12.1).

Run each script from inside this folder. The full index is in the [main README](../README.md).
