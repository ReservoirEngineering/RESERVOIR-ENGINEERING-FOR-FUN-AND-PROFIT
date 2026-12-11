# isochronal-gas-well-test

Isochronal gas well test analysis, with its input, output and plots.

## Files

- `isochron.py` - isochronal gas well test analysis. Run it with `python isochron.py --legacy isochron.dat --pvt ../pvt-and-fluid-properties/muz.dat` (or `--config` with a JSON file). Writes its results to `results/`.
- `isochron.dat` - input: reservoir and test parameters.
- `results/` - example output from `isochron.py`: `summary.json` (C, n, AOF and fit), `time_history.csv`, `stage_endpoints.csv`, and the plots `deliverability.png` (with the AOF) and `pressure_and_rate.png`.

Run each script from inside this folder. Known problems are listed in [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md); the full index is in the [main README](../README.md).
