# waterflooding

Buckley-Leverett waterflood and Dykstra-Parsons heterogeneity.

## Files

- `waterflood.py` - Buckley-Leverett fractional flow, Welge tangent construction, breakthrough and oil recovery. Reads `waterflood.in` and writes `waterflood.out` and five plots.
- `dykstra.py` - Dykstra-Parsons permeability-variation coefficient and plot. Reads `PERMS.txt`.
- `PERMS.txt` - core permeabilities (md), one per line, input for `dykstra.py`.
- `waterflood.in` - input for `waterflood.py`, one value per line in the order the script reads them. The last two values are inputs for another program that uses the same file; `waterflood.py` ignores them.

Run each script from inside this folder. The full index is in the [main README](../README.md).
