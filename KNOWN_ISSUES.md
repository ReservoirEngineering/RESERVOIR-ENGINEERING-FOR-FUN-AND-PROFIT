# Known issues

Problems found in the book codes that have not been fixed yet. Each file listed here is marked ⚠ in `README.md` and in its folder's README.

When an issue is fixed, delete its row here, remove the ⚠ marks, and add a row to `UPDATES.md` saying what changed and how it was checked.

| ID | File | Problem | Found | Status |
|---|---|---|---|---|
| KI-1 | `pvt-and-fluid-properties/z-factor.py` | Gives z = 1.005 at 2000 psia, 200 °F and gas gravity 0.65; the correct DAK value is about 0.897. Use `OGPVT.py` or `HY.ipynb` for z-factors until this is fixed. | Dec 2026 | Open |
| KI-2 | `economics-and-decision-analysis/correlated.py`, `correlated_realistic.py` | Plot file names are swapped in spirit: `correlated.py` writes `correlated_original.png` and `correlated_realistic.py` writes `correlated.png`, so running both is confusing. | Dec 2026 | Open (minor) |

## Adding an issue

Add a row with the next ID, the file, what goes wrong (inputs and wrong vs. expected result if known), the month found, and `Open`. Then put ⚠ next to the file in `README.md` and in its folder README, with "see KI-n".
