"""Correlated porosity and oil saturation via a Gaussian copula (realistic inputs).

Run: python correlated_realistic.py [input file]   (default correlated_realistic_input.txt)

Same method and code as correlated.py, which reproduces the example in Meehan,
Integrated Reservoir Engineering (RESBOOK), Sec. 22.13.3, "Gaussian Copula: A Simple
Example" (p. 378); only the inputs differ: porosity mean 0.21, SD 0.025 (lognormal) and
oil saturation mean 0.75, SD 0.05 (beta), from the oil-in-place example of Sec. 22.13.1.
"""
import sys

from correlated import InputError, main

if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "correlated_realistic_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
