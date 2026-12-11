# production-data-analysis

Decline-curve analysis of production data.

## Files

- `compare.py` - fits seven decline-curve models (exponential, harmonic, hyperbolic, power-law exponential, stretched exponential, Duong, logistic growth) to monthly production data. The data are in the script.
- `dcahw.py` - decline-curve analysis workflow (hyperbolic and hybrid declines, producing life). The data are in the script.
- `DCAHW.xlsx` - decline-curve-analysis homework and solution.
- `basicplots.py` - plots of the EAGLE production data: rates, cumulatives and pressures versus time. Run `python basicplots.py --actual actual.csv --calculated calculated.csv`; writes figures to `figs/`.
- `blasingame.py` - Blasingame rate-transient diagnostic plots. Run `python blasingame.py --actual actual.csv --calculated calculated.csv --p-res <initial reservoir pressure, psia>`; writes `blasingame_output/`.
- `actual.csv` - EAGLE well daily production and pressure data (tab-separated, with a units row).
- `calculated.csv` - EAGLE well rates, calculated sandface pressures and cumulatives (tab-separated, with a units row).
- `dataset_1_well_3.xlsx` - the original SPE workbook (well data, deviation survey, production and calculated data) that `actual.csv` and `calculated.csv` were taken from.

The EAGLE data are from the SPE Data Repository, which asks that they be referenced as: SPE Data Repository: Data Set: 1, Well Number: 3. From URL: https://www.spe.org/en/industry/berg/

Run each script from inside this folder. The full index is in the [main README](../README.md).
