# well-testing

Pressure-transient solutions and test data.

## Files

- `STEHFEST.py` - Stehfest numerical inversion of the Chapter 13 Laplace-space solutions: finite-radius or line-source well, skin, wellbore storage, infinite, closed or constant-pressure outer boundary, dual porosity and the Bourdet derivative. Writes `pd_vs_td_bounded.csv` and five figures, including Figs. 13.4 and 13.6. `python STEHFEST.py --validate` runs 21 checks against Chapter 13 results.
- `ptadata1.txt` - pressure-transient test data (time, flowing pressure, pressure change and test phase).

## Where it is used in the book

- Chapter 13: `STEHFEST.py` (Eqs. 13.35-13.133; reproduces Figs. 13.4 and 13.6, see also Fig. 13.7).

Run each script from inside this folder. Known problems are listed in [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md); the full index is in the [main README](../README.md).
