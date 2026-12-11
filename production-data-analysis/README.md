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

Run each script from inside this folder. The full index is in the [main README](../README.md).
