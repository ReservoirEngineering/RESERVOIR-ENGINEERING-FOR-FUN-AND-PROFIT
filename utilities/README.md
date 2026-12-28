# utilities

General helper code.

## Files

- `textinput.py` - reads the plain-text input files used by the book's codes: parameter files with one `name = value` per line (`#` for comments) and tables with a row of column names. A missing value, a misspelled name or a value that is not a number stops the run with a message giving the file and line. Codes in the topic folders import it; it is not run on its own.
- `weights.py` - mean-variance portfolio weights from expected values, standard deviations and a correlation matrix, for several risk-aversion levels. The weights sum to 1 and are not negative.

Run each script from inside this folder. The full index is in the [main README](../README.md).
