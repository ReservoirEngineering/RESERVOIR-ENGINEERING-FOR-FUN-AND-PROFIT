"""Roll two dice many times and compare the histogram of sums with the exact probabilities.

Run: python DICE_CODE.py [input file]      (default DICE_CODE_input.txt)

A first Monte Carlo example: the simulated frequencies approach the exact values
(1, 2, ..., 6, ..., 2, 1)/36 as the number of rolls grows. Saves DICE_CODE.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "n_rolls": Param("number of rolls of the two dice", 3000, kind=int, min=1),
    "seed": Param("random seed (blank = new draw each run)", None, kind=int),
    "plot_file": Param("output plot", "DICE_CODE.png", kind=str),
}

SUMS = np.arange(2, 13)                                   # 2 through 12 -> 11 values
EXACT = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]) / 36  # exact probabilities


def roll(n, rng):
    """Return n sums of two fair dice."""
    return rng.integers(1, 7, n) + rng.integers(1, 7, n)


def main(path="DICE_CODE_input.txt"):
    c = read_parameters(path, SPEC)
    S = roll(c["n_rolls"], np.random.default_rng(c["seed"]))
    freq = np.array([(S == s).mean() for s in SUMS])
    print(" sum  simulated  exact")
    for s, f, e in zip(SUMS, freq, EXACT):
        print(f"{s:4d}  {f:9.4f}  {e:.4f}")
    print(f"Largest difference: {np.abs(freq - EXACT).max():.4f} with {c['n_rolls']} rolls")

    plt.hist(S, bins=np.arange(2, 14) - 0.5, edgecolor="black", density=True,
             color="green", label="Simulation")
    plt.plot(SUMS, EXACT, "r*", markersize=16, label="Exact probabilities")
    plt.xlabel("Sum of two dice", fontsize=14)
    plt.ylabel("Probability", fontsize=14)
    plt.title(f"Histogram of dice sums ({c['n_rolls']} rolls) with exact values", fontsize=14)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(c["plot_file"], dpi=120)
    print("Saved", c["plot_file"])
    return freq


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "DICE_CODE_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
