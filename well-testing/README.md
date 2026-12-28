# well-testing

Pressure-transient solutions and test data.

Run each code from this folder. Inputs are plain-text files already set up with an example (see `../utilities/textinput.py`). `python -m unittest discover -s tests` runs 4 checks, including the 21 Chapter 13 checks of `STEHFEST.py`. `STEHFEST.py` takes no case file: it reproduces the book's figures, with command-line options `--validate`, `--show`, `-N` and `--outdir`.

## Files

- `STEHFEST.py` - Stehfest numerical inversion of the Chapter 13 Laplace-space solutions: finite-radius or line-source well, skin, wellbore storage, infinite, closed or constant-pressure outer boundary, dual porosity and the Bourdet derivative. Writes `pd_vs_td_bounded.csv` and five figures, including Figs. 13.4 and 13.6. `python STEHFEST.py --validate` runs 21 checks against Chapter 13 results.
- `ptadata1.txt` - pressure-transient test data (time, flowing pressure, pressure change and test phase).
- `bourdet-example.py` - Bourdet pressure derivative of a drawdown. Reads `bourdet-example_input.txt` (data file, initial pressure, smoothing window L) and the data table; writes `TP1.CSV` (time, pressure, derivative) and `bourdet_plot.png`.
- `bourdet-example_input.txt` - input for `bourdet-example.py`.
- `TP1.txt` - drawdown data for `bourdet-example.py` (columns `Time_hr`, `Pwf_psi`); also used by the course's Part 4, Lab 6. `TP1.CSV` is the script's output.
- `DDBUdata.txt` - drawdown and buildup test data (time in hours, flowing pressure).
- `TYPE_CURVE_EXAMPLE_DD.txt` - drawdown data for the type-curve-matching example. The book's screencast of the match is on YouTube: https://youtu.be/_HuxedBiotI
- `EI.txt` - Excel VBA functions for the exponential integral.
- `Laplace_theorems.pdf` - properties of Laplace transforms, with notes on their use in well testing, Stehfest inversion and the line-source solution.
- `PE281.pdf` - one-page link to Rosalind Archer's PE281 lecture notes, Applied Mathematics in Reservoir Engineering (Stanford University, 2000), published at https://web.stanford.edu/class/energy281/ArcherLectureNotes
- `EXP-INT.xlsm` - exponential-integral and line-source solution spreadsheet (contains macros).
- `type_curve_match.xlsx` - spreadsheet showing type-curve matching for the data in `TYPE_CURVE_EXAMPLE_DD.txt`.

## Where it is used in the book

- Chapter 13: `STEHFEST.py` (Eqs. 13.35-13.133; reproduces Figs. 13.4 and 13.6, see also Fig. 13.7).

Run each script from inside this folder. The full index is in the [main README](../README.md).

## ddbu_generate.py — synthetic drawdown and buildup

`python ddbu_generate.py ddbu_input.txt` reads `name = value` lines (see `ddbu_input.txt`; the shared reader reports misspelled or missing names) and writes
`*_drawdown.dat` (t, p_wf, Δp, Δp′), `*_buildup.dat` (Δt, p_ws, Δp shut-in, Δp′, Horner ratio, equivalent time),
and four plots: drawdown semilog, drawdown log-log, Horner (with the IARF line, k, S and p*), buildup log-log.
Log-log plots use whole decades with equal inches per decade. Stehfest N = 12; `re = 999999` gives the infinite
reservoir; negative skin runs in the equivalent-wellbore frame r_we = r_w·e^(−S). All output is synthetic.
