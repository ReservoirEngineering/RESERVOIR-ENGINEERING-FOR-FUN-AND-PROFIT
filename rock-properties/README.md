# rock-properties

Rock compressibility correlations and sphere-packing illustrations.

Run every code from this folder. Inputs are plain-text files already set up with an example (see `../utilities/textinput.py`). `python -m unittest discover -s tests` runs 4 checks.

## Files

- `newmanhall.py` - rock (pore volume) compressibility versus porosity using Newman's correlations for limestone and sandstone, plotted with Hall's curve. Prints each at the porosity in `newmanhall_input.txt` and writes `newmanhall.png`.
- `sphere-packing-*.png` - illustrations of packed spheres (three spheres from above and in a cylinder, stacked spheres, and a unit cell), used to explain porosity.
- `klink.py` - Klinkenberg correction of gas permeability: liquid-equivalent permeability (m² and nD) and slip factor b_K for each sample. Reads `data/klink.dat` and writes `klinkenberg_results.txt` and `klinkenberg_plot_bw.png`.
- `data/klink.dat` - input for `klink.py`: 1/mean pressure (X, 1/Pa) and measured gas permeability (m²) for three samples (A, B, C), with a header row. Any number of sample columns may be used.
- `pore_example_3_spheres.xlsx` - porosity calculation for the three-sphere packing example.

Run each script from inside this folder. The full index is in the [main README](../README.md).
