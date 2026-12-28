#!/usr/bin/env python3
"""Three-piece cubic Hermite (PCHIP) fit of real-gas pseudopressure m(p).

Usage (from this folder):  python hermite.py [mofp.dat]
The input table has columns p_psia and m_psia2_cp. Writes the fitted equations
(mofp_hermite_equations.txt), a single Excel formula (mofp_excel_formula.txt)
and a plot (mofp_hermite_fit.png).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import read_table  # noqa: E402

try:
    from scipy.interpolate import PchipInterpolator
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

def load_mofp(filename="mofp.dat"):
    """Read pressure (p_psia) and pseudopressure (m_psia2_cp) from a table file."""
    tab = read_table(filename, ["p_psia", "m_psia2_cp"])
    P, M = list(tab["p_psia"]), list(tab["m_psia2_cp"])
    if len(P) < 4:
        raise ValueError(f"Need at least 4 rows of p_psia and m_psia2_cp in {filename}")
    P = np.array(P, dtype=float)
    M = np.array(M, dtype=float)

    # Sort by P and remove duplicates by averaging
    idx = np.argsort(P)
    P = P[idx]
    M = M[idx]
    # Consolidate duplicates
    unique_P = []
    unique_M = []
    i = 0
    n = len(P)
    while i < n:
        j = i + 1
        while j < n and np.isclose(P[j], P[i]):
            j += 1
        unique_P.append(np.mean(P[i:j]))
        unique_M.append(np.mean(M[i:j]))
        i = j
    return np.array(unique_P), np.array(unique_M)

def choose_knots(P, q1=1/3, q2=2/3):
    Pmin, Pmax = float(P.min()), float(P.max())
    K1 = float(np.quantile(P, q1))
    K2 = float(np.quantile(P, q2))
    # Ensure strictly increasing and within bounds
    K1 = max(min(K1, Pmax - 1e-12), Pmin + 1e-12)
    K2 = max(min(K2, Pmax - 1e-12), K1 + 1e-12)
    return [Pmin, K1, K2, Pmax]

def estimate_m_and_s(P, M, knots):
    """
    Return m(knots) and dm/dP(knots).
    If scipy is available, use PCHIP (shape-preserving) for both value and slope.
    Otherwise, use linear interpolation for m and central-difference slopes for s, then interpolate s.
    """
    K = np.array(knots, dtype=float)
    if SCIPY_OK:
        pchip = PchipInterpolator(P, M)
        mk = pchip(K)
        dk = pchip.derivative()(K)
        return mk, dk
    # Fallback
    mk = np.interp(K, P, M)
    # Central-difference slopes at data points
    slopes = np.empty_like(P)
    slopes[0] = (M[1] - M[0]) / (P[1] - P[0])
    slopes[-1] = (M[-1] - M[-2]) / (P[-1] - P[-2])
    slopes[1:-1] = (M[2:] - M[:-2]) / (P[2:] - P[:-2])
    dk = np.interp(K, P, slopes)
    return mk, dk

def hermite_segment_to_power(Pa, Pb, ma, mb, sa, sb):
    """
    Convert cubic Hermite (values and slopes at ends) on [Pa, Pb]
    to power-basis polynomial: a*P^3 + b*P^2 + c*P + d.
    """
    h = Pb - Pa
    x = np.poly1d([1.0, 0.0])            # variable P
    t = (x - Pa) / h
    H00 = 2*t**3 - 3*t**2 + 1
    H10 = t**3 - 2*t**2 + t
    H01 = -2*t**3 + 3*t**2
    H11 = t**3 - t**2
    poly = H00*ma + H10*(h*sa) + H01*mb + H11*(h*sb)
    # Ensure we return 4 coefficients [a,b,c,d]
    deg = poly.order
    vec = poly.c
    if deg < 3:
        vec = np.concatenate([np.zeros(3 - deg), vec])
    a, b, c, d = vec[0], vec[1], vec[2], vec[3]
    return float(a), float(b), float(c), float(d)

def build_three_piece_hermite(P, M, knots=None):
    if knots is None:
        knots = choose_knots(P)
    if len(knots) != 4 or not (knots[0] < knots[1] < knots[2] < knots[3]):
        raise ValueError("knots must be a strictly increasing list of 4 values")
    mk, dk = estimate_m_and_s(P, M, knots)
    pieces = []
    for i in range(3):
        Pa, Pb = knots[i], knots[i+1]
        ma, mb = mk[i], mk[i+1]
        sa, sb = dk[i], dk[i+1]
        a,b,c,d = hermite_segment_to_power(Pa, Pb, ma, mb, sa, sb)
        pieces.append({
            "lo": Pa, "hi": Pb,
            "a": a, "b": b, "c": c, "d": d
        })
    return knots, pieces

def eval_pieces(pieces, X):
    X = np.asarray(X, dtype=float)
    Y = np.full_like(X, np.nan)
    for seg in pieces:
        mask = (X >= seg["lo"]) & (X <= seg["hi"])
        if not np.any(mask):
            continue
        x = X[mask]
        Y[mask] = ((seg["a"]*x + seg["b"])*x + seg["c"])*x + seg["d"]
    return Y

def format_coeff(c):
    # Scientific notation with 12 significant digits
    return f"{c:.12e}"

def pieces_text(pieces):
    lines = []
    for i, seg in enumerate(pieces, 1):
        lines.append(f"Segment {i}: P in [{seg['lo']:.6g}, {seg['hi']:.6g}]")
        lines.append(f"  m(P) = {format_coeff(seg['a'])}*P^3 + {format_coeff(seg['b'])}*P^2 + {format_coeff(seg['c'])}*P + {format_coeff(seg['d'])}")
    return "\n".join(lines)

def excel_formula(pieces, cell="A2"):
    # Single nested IF Excel formula with numeric knot bounds embedded
    f1 = f"{format_coeff(pieces[0]['a'])}*{cell}^3+{format_coeff(pieces[0]['b'])}*{cell}^2+{format_coeff(pieces[0]['c'])}*{cell}+{format_coeff(pieces[0]['d'])}"
    f2 = f"{format_coeff(pieces[1]['a'])}*{cell}^3+{format_coeff(pieces[1]['b'])}*{cell}^2+{format_coeff(pieces[1]['c'])}*{cell}+{format_coeff(pieces[1]['d'])}"
    f3 = f"{format_coeff(pieces[2]['a'])}*{cell}^3+{format_coeff(pieces[2]['b'])}*{cell}^2+{format_coeff(pieces[2]['c'])}*{cell}+{format_coeff(pieces[2]['d'])}"
    k1 = pieces[0]["hi"]
    k2 = pieces[1]["hi"]
    return f"=IF({cell}<={k1:.12g}, {f1}, IF({cell}<={k2:.12g}, {f2}, {f3}))"

def main():
    P, M = load_mofp(sys.argv[1] if len(sys.argv) > 1 else "mofp.dat")
    # Build 3-piece Hermite fit
    knots, pieces = build_three_piece_hermite(P, M)
    # Evaluate fit on the data for error report
    Mfit = eval_pieces(pieces, P)
    rmse = np.sqrt(np.nanmean((Mfit - M)**2))
    rel_rmse = rmse / max(1.0, np.nanmean(np.abs(M)))
    # Print equations
    print("\nThree-piece cubic Hermite fit (C1-continuous):")
    print(pieces_text(pieces))
    print(f"\nKnots: {', '.join(f'{k:.6g}' for k in knots)}")
    print(f"RMSE: {rmse:.6g}  (relative ~ {rel_rmse:.6%})")
    # Excel formula
    excel = excel_formula(pieces, cell="A2")
    print("\nExcel formula (assumes pressure in cell A2):")
    print(excel)
    # Save to files
    with open("mofp_hermite_equations.txt", "w") as f:
        f.write("Three-piece cubic Hermite fit (C1-continuous):\n")
        f.write(pieces_text(pieces) + "\n")
        f.write(f"\nKnots: {', '.join(f'{k:.12g}' for k in knots)}\n")
        f.write(f"RMSE: {rmse:.12g}  (relative ~ {rel_rmse:.6%})\n")
    with open("mofp_excel_formula.txt", "w") as f:
        f.write(excel + "\n")
    # Plot
    # Dense grid per segment for smooth line
    Xs = []
    for seg in pieces:
        Xs.append(np.linspace(seg["lo"], seg["hi"], 400))
    X = np.concatenate(Xs)
    Y = eval_pieces(pieces, X)

    plt.figure(figsize=(8,5))
    plt.plot(P, M, 'o', markersize=3, markerfacecolor='none',
             markeredgecolor='C0', label='Original data')
    plt.plot(X, Y, '-', linewidth=1.2, color='C1', label='Hermite 3-piece fit')
    plt.xlabel("Pressure, P")
    plt.ylabel("Pseudo-pressure, m(P)")
    plt.title("Three-piece cubic Hermite fit to m(P)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mofp_hermite_fit.png", dpi=160)
    print("\nWrote mofp_hermite_equations.txt, mofp_excel_formula.txt and mofp_hermite_fit.png")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
        sys.exit(1)