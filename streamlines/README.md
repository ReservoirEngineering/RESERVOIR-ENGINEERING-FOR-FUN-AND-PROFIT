# streamlines

Streamline plots for an injector and producer pair.

## Files

- `stream.py` - streamlines and fluid movement between an injector and a producer, using image wells for no-flow boundaries, with optional animation. `python stream.py --book --no-show` runs the book case; with no options it opens a menu for custom cases. Writes `stream_generalized_output/`.
- `streamline.py` - streamline plot for several injectors and producers, with the injection front and the fraction of injected fluid captured. Writes `streamline_results/`.

## Where it is used in the book

- Chapter 13: `stream.py` (Example 13.0, pp. 209-211; Eq. 13.144).

Run each script from inside this folder. Known problems are listed in [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md); the full index is in the [main README](../README.md).
