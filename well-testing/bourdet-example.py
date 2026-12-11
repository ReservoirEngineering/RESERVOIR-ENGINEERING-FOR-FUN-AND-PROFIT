import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Read data from TP1.txt (assume two columns: t p)
data = np.loadtxt('TP1.txt')
t = data[:, 0]
p = data[:, 1]

# Assume pi = 4500, delta_p = pi - p (drawdown)
pi = 4500.0
delta_p = pi - p

# Remove t <= 0 if present
mask = t > 0
t = t[mask]
p = p[mask]
delta_p = delta_p[mask]

# Compute ln_t
ln_t = np.log(t)

# Improved/smoothed Bourdet algorithm with window L
def bourdet_derivative(t, delta_p, L=0.2):
    der = np.zeros_like(delta_p)
    n = len(t)
    for i in range(1, n-1):
        # Left side
        j = i - 1
        dln_left = np.log(t[i] / t[j])
        while j > 0 and dln_left < L:
            j -= 1
            dln_left = np.log(t[i] / t[j])
        dp_left = (delta_p[i] - delta_p[j]) / dln_left

        # Right side
        k = i + 1
        dln_right = np.log(t[k] / t[i])
        while k < n-1 and dln_right < L:
            k += 1
            dln_right = np.log(t[k] / t[i])
        dp_right = (delta_p[k] - delta_p[i]) / dln_right

        # Weighted average
        der[i] = (dp_left * dln_right + dp_right * dln_left) / (dln_left + dln_right)
    # Set first and last as NaN: they can't be reliably computed
    der[0] = np.nan
    der[-1] = der[-2]
    return der

# Use smoothed version
der = bourdet_derivative(t, delta_p)

# Write results to CSV
df = pd.DataFrame({'T': t, 'P': p, 'Derivative': der})
df.to_csv('TP1.CSV', index=False)

# Plot log-log with square decades, black lines, dashed for derivative, skip first derivative point
fig, ax = plt.subplots(figsize=(6,6))
ax.loglog(t, delta_p, color='black', label=r'$\Delta p$')
ax.loglog(t[1:], der[1:], 'k--', label='Bourdet Derivative')
ax.set_xlabel('Time $t$ (hours)')
ax.set_ylabel(r'$\Delta p$ and Derivative (psi)')
ax.legend()
ax.set_aspect('equal', adjustable='box')
plt.savefig('bourdet_plot.png')
plt.show()