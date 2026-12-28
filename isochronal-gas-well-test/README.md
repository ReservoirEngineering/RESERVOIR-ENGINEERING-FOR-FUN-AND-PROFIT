# isochronal-gas-well-test

Isochronal gas well test: simulate the test, then find C, n and the absolute open flow (AOF).

Run the code from this folder. Its inputs are plain-text files already set up with two examples (see `../utilities/textinput.py`). `python -m unittest discover -s tests` runs 4 checks, including n = 1 exactly when z and viscosity are constant.

## Files

- `isochron.py` - simulates the bottomhole pressure of a gas well through a test schedule (superposition of the radial-flow solution in pseudopressure, with z and viscosity from a table), then fits q = C (p_i² − p_wf²)^n to the end-of-flow points and extrapolates the AOF. Runs a **modified** isochronal test (shut-ins of a set length), a **true** isochronal test (each shut-in lasts until the pressure has recovered to within a set fraction of the drawdown, 2% by default) or any schedule from a table of stages. Writes `summary.json`, `time_history.csv`, `stage_endpoints.csv`, `pressure_and_rate.png` and `deliverability.png` to its output folder.
- `isochron_input.txt` - modified isochronal example (5 md, skin 4): reservoir, gas properties, test and output folder, one `name = value` per line.
- `trueisochron_input.txt` - true isochronal example (15 md, skin 1).
- `isochron_rates.txt` - the four isochronal rates (Mscf/day), used by both examples.
- `results/`, `results_true/` - output of the two examples.

The gas properties come from `../pvt-and-fluid-properties/muz.dat` (pressure, z, viscosity). Instead of a table, `assumed_z` and `assumed_mu` give constant properties for a what-if case. For any other schedule set `test = stages` and name a table (`stages_file`) with columns `name duration_hr rate_mscfd role`, where role is `isochronal`, `extended`, `shutin` or `other`.

## Examples

- `python isochron.py`: modified test, n = 1.018, AOF = 8,123 Mscf/day.
- `python isochron.py trueisochron_input.txt`: true test; shut-ins of 6.4, 9.0 and 10.0 hr; n = 0.996, AOF = 33,501 Mscf/day.

The model is infinite-acting radial flow with Darcy flow only (no wellbore storage, boundaries or turbulence), so n stays close to 1. All data are synthetic.

`trueisochronal.py` and the positional input files `isochron.dat` and `trueisochron.dat` were merged into `isochron.py` in December 2026; they remain in the GitHub history.

Run each script from inside this folder. The full index is in the [main README](../README.md).
