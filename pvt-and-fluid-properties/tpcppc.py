"""Pseudocritical temperature and pressure versus gas gravity: three correlations
compared. No inputs; writes tpcppc.png (the comparison figure).

The Standing curve is his correlation for gas-condensate fluids,
Tpc = 187 + 330 g - 71.5 g^2 and Ppc = 706 - 51.7 g - 11.1 g^2. His natural-gas
version is Tpc = 168 + 325 g - 12.5 g^2 and Ppc = 677 + 15 g - 37.5 g^2.

Usage (from this folder):  python tpcppc.py
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

# --- Correlation Functions (Unchanged) ---
def standing_correlation_new(gamma_g):
    """Standing pseudocriticals for gas-condensate fluids (R, psia)."""
    T_pc = 187 + 330 * gamma_g - 71.5 * gamma_g**2
    P_pc = 706 - 51.7 * gamma_g - 11.1 * gamma_g**2
    return T_pc, P_pc

def sutton_correlation(gamma_g):
    T_pc = 169.2 + 349.5 * gamma_g - 74.0 * gamma_g**2
    P_pc = 756.8 - 131.0 * gamma_g - 3.6 * gamma_g**2
    return T_pc, P_pc

def elsharkawy_1996_correlation(gamma_g):
    T_pc = 149.18 + 358.14 * gamma_g - 66.976 * gamma_g**2
    P_pc = 787.06 - 147.34 * gamma_g - 7.916 * gamma_g**2
    return T_pc, P_pc

# --- Data Generation (Unchanged) ---
gamma_g_range = np.linspace(0.59, 1.0, 100)
standing_results = np.array([standing_correlation_new(gg) for gg in gamma_g_range])
sutton_results = np.array([sutton_correlation(gg) for gg in gamma_g_range])
elsharkawy_1996_results = np.array([elsharkawy_1996_correlation(gg) for gg in gamma_g_range])

# --- Plotting for Publication ---
fig, ax1 = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('white')

# Primary Y-axis (P_pc) on the left
ax1.set_xlabel('Gas Specific Gravity, γg (air=1)')
ax1.set_ylabel('Pseudo-Critical Pressure, P_pc (psia)', color='k')
ax1.set_ylim(620, 700)
line1 = ax1.plot(gamma_g_range, standing_results[:, 1], color='k', linestyle='-', label='Standing (1947), gas-condensate fluids')
line2 = ax1.plot(gamma_g_range, sutton_results[:, 1], color='k', linestyle='--', label='Sutton (1985)')
line3 = ax1.plot(gamma_g_range, elsharkawy_1996_results[:, 1], color='k', linestyle=':', label='El-Sharkawy (1996)')
ax1.tick_params(axis='y', labelcolor='k')

# Secondary Y-axis (T_pc) on the right
ax2 = ax1.twinx()
ax2.set_ylabel('Pseudo-Critical Temperature, T_pc (°R)', color='k')
ax2.set_ylim(300, 480)
ax2.plot(gamma_g_range, standing_results[:, 0], color='k', linestyle='-')
ax2.plot(gamma_g_range, sutton_results[:, 0], color='k', linestyle='--')
ax2.plot(gamma_g_range, elsharkawy_1996_results[:, 0], color='k', linestyle=':')
ax2.tick_params(axis='y', labelcolor='k')

# Add the in-plot text annotations with your new coordinates
ax1.text(0.61, 635, 'P$_{pc}$', fontsize=12, va='center', ha='center', backgroundcolor='white')
ax2.text(0.97, 425, 'T$_{pc}$', fontsize=12, va='center', ha='center', backgroundcolor='white')

# Title and Legend with updated location
ax1.set_title('Comparison of Pseudo-Critical Property Correlations')
ax1.legend(loc='center right') # <-- THE CHANGE IS HERE
ax1.grid(True, which='both', linestyle=':', linewidth=0.5, color='gray')

plt.tight_layout()
fig.savefig('tpcppc.png', dpi=300, bbox_inches='tight')
print('Wrote tpcppc.png')
