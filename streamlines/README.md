# streamlines

Streamlines and fluid fronts between injection and production wells.

Run the code from this folder. Its inputs are plain-text files already set up with the book's Example 13.0 (see `../utilities/textinput.py`). `python -m unittest discover -s tests` runs 6 checks, including the exact breakthrough time of an isolated injector-producer pair.

## Files

- `stream.py` - streamlines, fronts and particle arrival times for any number of injectors and producers, each with its own rate, in a uniform reservoir (book Eq. 13.144), with no walls, a vertical wall, a horizontal wall or two walls at a corner (made with image wells). Reports breakthrough and the arrival of every particle, compares the fronts with and without the walls, and can save an animation. Each run writes a new folder under `stream_output/`.
- `stream_input.txt` - case settings for `stream.py` (reservoir, walls, particles, stop condition, output); the supplied values are Example 13.0.
- `stream_wells.txt` - wells table for `stream.py`: name, type (I or P), x and y in ft, rate in bbl/day. Add rows for more wells.

## Examples

- `python stream.py` runs Example 13.0: breakthrough at 180.9 days, 30 of 36 particles captured at 1,589.3 days.
- Set `boundary = none` to remove the faults: breakthrough comes later (about 218 days with 36 particles; 218.1 days, the exact value, with 72).
- Add rows to `stream_wells.txt` for a pattern, for example two injectors and two producers at the corners of a square.

## Where it is used in the book

- Chapter 13: `stream.py` (Example 13.0, pp. 209-211; Eq. 13.144).

`streamline.py`, an earlier multi-well version, was merged into `stream.py` in December 2026; it remains in the GitHub history.

Run each script from inside this folder. The full index is in the [main README](../README.md).
