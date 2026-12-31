"""Figures 22.11 and 22.12 of the book: Gaussian-copula samples of porosity and oil saturation.

Run: python correlated_figures.py [input file]    (default correlated_input.txt)
Writes correlated.png (Fig. 22.11, scatter) and copula.png (Fig. 22.12, PDFs and CDFs).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from correlated import InputError, main  # noqa: E402

try:
    phi, So = main(sys.argv[1] if len(sys.argv) > 1 else "correlated_input.txt")
except InputError as exc:
    sys.exit(f"Input error: {exc}")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for row, (x, name) in enumerate(((phi, "phi"), (So, "So"))):
    ax[row, 0].hist(x, bins=40, density=True, color="skyblue", edgecolor="black")
    ax[row, 0].set_title(f"PDF of {name}")
    ax[row, 0].set_ylabel("Probability Density")
    ax[row, 1].hist(x, bins=40, density=True, cumulative=True, color="lightgreen", edgecolor="black")
    ax[row, 1].set_title(f"CDF of {name}")
    ax[row, 1].set_ylabel("Cumulative Probability")
    for col in (0, 1):
        ax[row, col].set_xlabel(name)
        ax[row, col].grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("copula.png", dpi=150)
print("Saved copula.png")
