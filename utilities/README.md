# utilities

General helper code.

## Files

- `textinput.py` - reads the plain-text input files used by the book's codes: parameter files with one `name = value` per line (`#` for comments) and tables with a row of column names. A missing value, a misspelled name or a value that is not a number stops the run with a message giving the file and line. Codes in the topic folders import it; it is not run on its own.

`python -m unittest discover -s tests` runs 2 checks of `textinput.py`. The portfolio code `weights.py` moved to `../economics-and-decision-analysis/`.

The full index is in the [main README](../README.md).
