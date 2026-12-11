# rock-properties

Rock compressibility correlations and sphere-packing illustrations.

## Files

- `newmanhall.py` - rock (pore volume) compressibility versus porosity using Newman's correlations for limestone and sandstone, plotted with Hall's curve.
- `sphere-packing-*.png` - illustrations of packed spheres (three spheres from above and in a cylinder, stacked spheres, and a unit cell), used to explain porosity.
- `klink.py` - Klinkenberg correction of gas permeability. Reads `data/klink.dat` and writes `klinkenberg_plot_bw.png`.
- `data/klink.dat` - input for `klink.py`: 1/mean pressure (X) and measured gas permeability for three samples (A, B, C), with a header row.
- `pore_example_3_spheres.xlsx` - porosity calculation for the three-sphere packing example.

Run each script from inside this folder. The full index is in the [main README](../README.md).
