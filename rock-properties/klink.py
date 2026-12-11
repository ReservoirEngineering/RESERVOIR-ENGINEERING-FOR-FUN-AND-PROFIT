import numpy as np
import matplotlib.pyplot as plt

# Load data
data = np.loadtxt('data/klink.dat', skiprows=1)
X = data[:,0]
A = data[:,1]
B = data[:,2]
C = data[:,3]

xfit = np.linspace(0, X.max(), 100) # For regression lines

def fit_and_plot(x, y, marker, label, line_style):
    coeffs = np.polyfit(x, y, 1)  # [slope, intercept]
    yfit = coeffs[0]*xfit + coeffs[1]
    # Plot regression line first
    plt.plot(xfit, yfit, line_style, color='black', linewidth=2)
    # Plot symbols on data
    plt.plot(x, y, marker, markersize=8, color='black', linestyle='none', label=label)
    print(f"{label}: y-intercept (Klinkenberg permeability) = {coeffs[1]:.4e} m^2")

plt.figure(figsize=(8,6))

fit_and_plot(X, A, 'o', 'A', '-')
fit_and_plot(X, B, 's', 'B', '--')
fit_and_plot(X, C, '^', 'C', ':')

plt.xlabel(r"$2/(P_{in} + P_L)$ [Pa$^{-1}$]", fontsize=14)
plt.ylabel(r"Effective gas permeability $k$ [m$^2$]", fontsize=14)
plt.title("Klinkenberg Plot: Gas Permeability vs Reciprocal Mean Pressure", fontsize=15)
plt.legend(fontsize=12)
plt.xlim(0, 9e-6)
plt.tight_layout()
plt.grid(True, linestyle=':', color='grey', alpha=0.5)

plt.savefig("klinkenberg_plot_bw.png", dpi=300)
plt.show()