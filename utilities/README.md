# utilities

General helper code.

## Files

- `textinput.py` - reads the plain-text input files used by the book's codes: parameter files with one `name = value` per line (`#` for comments) and tables with a row of column names. A missing value, a misspelled name or a value that is not a number stops the run with a message giving the file and line. Codes in the topic folders import it; it is not run on its own.
- `weights.py` - mean-variance portfolio weights from expected values, standard deviations and a correlation matrix, for several risk-aversion levels. The weights sum to 1 and are not negative. Reads `weights_input.txt`, which names the projects table `weights_projects.txt` (columns `project mean sd`), an optional correlation matrix (see `weights_correlations_example.txt`) and the risk-aversion factors. The same three projects are used in the Part 7B portfolio lab.

`python -m unittest discover -s tests` runs 4 checks, including a brute-force check of the weights.

Example: `python weights.py` puts all the capital in project A at λ = 0.01 and moves it toward B as λ grows (A 0.282, B 0.718 at λ = 0.12). With A and B correlated at 0.5, diversifying helps less and at λ = 0.12 the split is A 0.167, B 0.833.

Run each script from inside this folder. The full index is in the [main README](../README.md).
