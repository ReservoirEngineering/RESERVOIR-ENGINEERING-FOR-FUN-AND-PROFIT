# production-data-analysis

Decline-curve analysis and rate-transient diagnostics of production data.

Run each code from this folder. Inputs are plain-text files already set up with examples (see `../utilities/textinput.py`); the EAGLE data stay in the SPE's tab-separated format. `python -m unittest discover -s tests` runs 4 checks.

## Files

- `dcahw.py` - decline-curve analysis workflow: free and forced hyperbolic fits, forecast to the economic limit, hybrid decline with a minimum decline rate, reserves at a date and producing life. Reads `dcahw_input.txt` and `dcahw_data.txt`.
- `dcahw_input.txt`, `dcahw_data.txt` - its settings (economic limit, minimum decline, reserves date) and 19 months of oil production (columns `month`, `oil_bbl`).
- `DCAHW.xlsx` - decline-curve-analysis homework and solution.
- `compare.py` - fits seven decline-curve models (exponential, harmonic, hyperbolic, power-law exponential, stretched exponential, Duong, logistic growth) and forecasts each to a date. Reads `compare_input.txt` and `compare_data.txt`; writes `compare_production.png` and `compare_forecast.png`.
- `compare_input.txt`, `compare_data.txt` - its settings and 67 months of oil rate (columns `month`, `rate_bopd`).
- `basicplots.py` - plots of the EAGLE production data: rates, cumulatives and pressures versus time. Reads `basicplots_input.txt`; writes figures to `figs/`.
- `blasingame.py` - Blasingame rate-transient diagnostic plots (material-balance time, normalized rate, integral and derivative functions) for liquid or gas. Reads `blasingame_input.txt` (data files, initial reservoir pressure, phase); writes `blasingame_output/`.
- `basicplots_input.txt`, `blasingame_input.txt` - their settings, including the column names of the data files.
- `actual.csv` - EAGLE well daily production and pressure data (tab-separated, with a units row).
- `calculated.csv` - EAGLE well rates, calculated sandface pressures and cumulatives (tab-separated, with a units row).
- `dataset_1_well_3.xlsx` - the original SPE workbook (well data, deviation survey, production and calculated data) that `actual.csv` and `calculated.csv` were taken from. Its well-data sheet gives an initial pressure estimate of 5,000 psi, used in `blasingame_input.txt`.

## Examples

- `python dcahw.py`: free fit qi = 1,583 BOPD, Di = 1.84/yr, b = 0.67; reserves from 1 January 2018 of 389,634 bbl (hyperbolic) or 358,823 bbl (with a 10% terminal decline).
- `python compare.py`: R² from 0.853 (exponential) to 0.915 (Duong); the end-2029 rate forecasts range from zero to 14 BOPD.

The EAGLE data are from the SPE Data Repository, which asks that they be referenced as: SPE Data Repository: Data Set: 1, Well Number: 3. From URL: https://www.spe.org/en/industry/berg/

Run each script from inside this folder. The full index is in the [main README](../README.md).
