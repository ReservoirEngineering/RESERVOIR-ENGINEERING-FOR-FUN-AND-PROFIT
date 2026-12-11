import numpy as np
import matplotlib.pyplot as plt

# Parameters
p_i = 3192.0          # initial pressure, psia
phi = 0.192           # porosity, fraction
r_R = 3600.0          # reservoir radius, ft
r_e = 18000.0         # aquifer outer radius, ft
h_aq = 35.0           # aquifer thickness, ft
theta = 360.0         # encroachment angle, degrees
c_f = 4.30e-6         # rock compressibility, psi^-1
c_w = 3.10e-6         # water compressibility, psi^-1

c_t = c_f + c_w
f = theta / 360.0

# Aquifer pore volume, RB
PV_a = f * np.pi * (r_e**2 - r_R**2) * h_aq * phi / 5.615

print(f"Aquifer pore volume PV_a: {PV_a:.3e} RB = {PV_a/1e6:.3f} MMRB\n")

# Time array
t_days = np.linspace(0, 200, 1001)

# Linear pressure decline
p = p_i - 2.0 * t_days
delta_p = p_i - p

# Pot aquifer cumulative influx
W_e = c_t * PV_a * delta_p

print("Time (days) | Pressure (psia) | Delta p (psi) | W_e Pot (MMRB)")
print("----------------------------------------------------------------")
for kt in [0, 50, 100, 150, 200]:
    idx = np.argmin(np.abs(t_days - kt))
    print(
        f"{t_days[idx]:10.1f} | "
        f"{p[idx]:14.1f} | "
        f"{delta_p[idx]:13.1f} | "
        f"{W_e[idx]/1e6:12.4f}"
    )

print(f"\nFinal water influx at 200 days: {W_e[-1]/1e6:.4f} MMRB")

# Plot
fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.set_xlabel("Time (days)")
ax1.set_ylabel("Reservoir Pressure (psia)", color="blue")
ax1.plot(t_days, p, "b-", linewidth=2, label="Pressure")
ax1.tick_params(axis="y", labelcolor="blue")
ax1.grid(True)

ax2 = ax1.twinx()
ax2.set_ylabel("Cumulative Water Influx (MMRB)", color="red")
ax2.plot(t_days, W_e / 1e6, "r-", linewidth=2, label="Pot aquifer model")
ax2.tick_params(axis="y", labelcolor="red")

plt.title("Pot Aquifer Model -- Linear Pressure Decline over 200 Days")
fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
plt.tight_layout()
plt.show()