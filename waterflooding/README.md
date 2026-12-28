# waterflooding

Buckley-Leverett waterflood and Dykstra-Parsons heterogeneity.

Run each code from this folder. Inputs are plain-text files already set up with the book's examples (see `../utilities/textinput.py`). `python -m unittest discover -s tests` runs 4 checks, including the Welge tangent against an exact calculation.

## Files

- `waterflood.py` - Buckley-Leverett fractional flow (Corey relative permeability, end points 1 and 1), Welge tangent construction, breakthrough, and oil recovery, water-oil ratio and rates after breakthrough for a linear system. Reads `waterflood.in` and writes `waterflood.out` and eight plots (`01_fw_curve.png` to `07_saturations.png`).
- `waterflood.in` - input for `waterflood.py`, one `name = value` per line: saturations, Corey exponents, length, area, porosity, formation volume factors, viscosities and injection rate.
- `dykstra.py` - Dykstra-Parsons permeability-variation coefficient from core data (and V from a log-normal fit, and the Lorenz coefficient), with plots. Reads `PERMS.txt` and writes `dykstra.png`.
- `PERMS.txt` - 284 core permeabilities (md), one per line under the header `k_md`. Also the source of the core data in the course's Part 5B (Lab 6).

## Examples

- `python waterflood.py`: front saturation 0.499, breakthrough after 0.449 pore volumes (303.7 days), 56% of the oil in place recovered at breakthrough.
- `python dykstra.py`: k50 = 3.00 md, k84.1 = 1.78 md, V = 0.407 (0.502 from a log-normal fit), Lorenz coefficient 0.330.

Run each script from inside this folder. The full index is in the [main README](../README.md).
