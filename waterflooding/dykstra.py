import numpy as np
import matplotlib.pyplot as plt

# Read permeability data from file
perms = []
with open("PERMS.txt") as f:
    for line in f:
        val = line.strip().replace('|', '').replace('-', '')
        if val and not ('---' in val):
            try:
                perms.append(float(val))
            except ValueError:
                continue

perms = np.array(perms)
N = len(perms)

# Sort permeability descending
sorted_perms = np.sort(perms)[::-1]

# Compute percent greater permeability for each sample (from largest to smallest)
percent_greater = np.arange(1, N+1) / N * 100  # 1/N, 2/N, ... N/N * 100

# Find the index closest to target percent
def nearest(arr, value):
    return (np.abs(arr - value)).argmin()

idx_50  = nearest(percent_greater, 50)
idx_841 = nearest(percent_greater, 84.1)

k_50 = sorted_perms[idx_50]
k_841 = sorted_perms[idx_841]
V = (k_50 - k_841) / k_50

# ---- Plotting ----
fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Dykstra-Parsons plot
axs[0].plot(percent_greater, np.log10(sorted_perms), '.', label="Data", alpha=0.7)
axs[0].set_xlabel('Percent Greater Permeability (%)')
axs[0].set_ylabel('Log$_{10}$(Permeability)')
axs[0].set_title("Dykstra-Parsons Permeability Distribution")
axs[0].set_ylim([-0.5, axs[0].get_ylim()[1]])

# Best-fit line between p_50 and p_84.1
x_fit = [percent_greater[idx_50], percent_greater[idx_841]]
y_fit = [np.log10(sorted_perms[idx_50]), np.log10(sorted_perms[idx_841])]
axs[0].plot(x_fit, y_fit, 'r-', lw=2, label='Best Fit (p$_{50}$ to p$_{84.1}$)')

# Highlight p50 and p84.1
axs[0].plot(percent_greater[idx_50], np.log10(sorted_perms[idx_50]), 'ko', label='$p_{50}$')
axs[0].plot(percent_greater[idx_841], np.log10(sorted_perms[idx_841]), 'go', label='$p_{84.1}$')

axs[0].legend()
axs[0].grid(True)

# Histogram
axs[1].hist(perms, bins=25, color="#4c72b0", edgecolor="black")
axs[1].set_xlabel('Permeability')
axs[1].set_ylabel('Count')
axs[1].set_title('Permeability Histogram')
axs[1].grid(axis='y')

plt.tight_layout()
plt.show()

print(f'k_50 (median permeability): {k_50:.2f}')
print(f'k_84.1 (84.1 percentile permeability): {k_841:.2f}')
print(f'Dykstra-Parsons coefficient V: {V:.3f}')
