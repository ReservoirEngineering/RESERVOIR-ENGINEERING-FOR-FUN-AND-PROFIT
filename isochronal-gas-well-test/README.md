# isochronal-gas-well-test

Isochronal gas well test analysis, with its input, output and plots.

## Files

- `isochron.py` - isochronal gas well test analysis. Run it with `python isochron.py --legacy isochron.dat --pvt ../pvt-and-fluid-properties/muz.dat` (or `--config` with a JSON file). Writes its results to `results/`.
- `isochron.dat` - input: reservoir and test parameters.
- `results/` - example output from `isochron.py`: `summary.json` (C, n, AOF and fit), `time_history.csv`, `stage_endpoints.csv`, and the plots `deliverability.png` (with the AOF) and `pressure_and_rate.png`.
- `trueisochronal.py` - true isochronal gas well test: simulates the test and finds C, n and the AOF. Reads `trueisochron.dat` and `../pvt-and-fluid-properties/muz.dat`; writes `isochron_results.csv`.
- `trueisochron.dat` - input for `trueisochronal.py`, one value per line: initial pressure, k, h, porosity, Sw, temperature (F), skin, re, rw, rates q1 to q5 and times t1, t2.

Run each script from inside this folder. The full index is in the [main README](../README.md).
