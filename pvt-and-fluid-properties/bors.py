import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# --- Inputs ---
api = 32
gamma_g = 0.898
t_f = 237
rsi = 355
co = 2.20e-5
P = np.linspace(100, 4000, 100)

# --- Calculations ---
gamma_o = 141.5 / (131.5 + api)
x = 0.0125 * api - 0.00091 * t_f

# Standing Rs function
def rs_standing(P, gamma_g, x):
    return gamma_g * ((P / 18.2 + 1.4) * 10 ** x) ** 1.2048

# Numerically solve for Pbp so that Rs(Pbp) == rsi
def objective(P):
    return rs_standing(P, gamma_g, x) - rsi

Pbp = brentq(objective, 100, 4000)
print(f'Bubblepoint Pressure (Pbp): {Pbp:.2f} psia')

# Bo bubblepoint formula (corrected as per your specs)
def bo_standing(Rsi, gamma_g, gamma_o, t_f):
    return 0.9759 + 0.00012 * (Rsi * (gamma_g / gamma_o) ** 0.5 + 1.25 * t_f) ** 1.2

Bo_bp = bo_standing(rsi, gamma_g, gamma_o, t_f)
print(f'Oil FVF at bubblepoint (Bo_bp): {Bo_bp:.4f} RB/STB')

# For all P, calculate Rs and Bo
Rs = np.where(P <= Pbp, rs_standing(P, gamma_g, x), rsi)
Bo = np.where(P <= Pbp,
              bo_standing(Rs, gamma_g, gamma_o, t_f),
              Bo_bp * np.exp(co * (Pbp - P)))

# --- Results Table ---
df = pd.DataFrame({
    'Pressure_psia': P,
    'Rs_scf_STB': Rs,
    'Bo_RB_STB': Bo
})
df.loc[np.abs(P - Pbp).argmin(), ['Rs_scf_STB', 'Bo_RB_STB']] = [rsi, Bo_bp]
df.to_csv('Standing_rs_bo_vs_pressure.csv', index=False)
print(df.head(12))

# --- Plots ---
plt.figure(figsize=(8,5))
plt.plot(P, Rs, 'b-', label='Rs (Standing)')
plt.axvline(Pbp, color='gray', linestyle='--', label='Bubblepoint')
plt.xlabel('Pressure (psia)')
plt.ylabel('Solution GOR, Rs (scf/STB)')
plt.title('Standing Solution GOR vs Pressure')
plt.grid(True, linestyle=':')
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(P, Bo, 'r-', label='Bo (Standing)')
plt.axvline(Pbp, color='gray', linestyle='--', label='Bubblepoint')
plt.xlabel('Pressure (psia)')
plt.ylabel('Oil FVF, Bo (RB/STB)')
plt.title('Standing Oil FVF vs Pressure')
plt.grid(True, linestyle=':')
plt.legend()
plt.tight_layout()
plt.show()