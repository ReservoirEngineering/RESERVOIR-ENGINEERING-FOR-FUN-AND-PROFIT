"""Buckley-Leverett waterflood of a linear system: Corey fractional flow, Welge
tangent, breakthrough, and oil recovery, water-oil ratio and rates after it.

Usage (from this folder):  python waterflood.py [waterflood.in]
waterflood.in has one 'name = value' per line (see the file for the names).
Writes waterflood.out and eight plots (01_fw_curve.png ... 07_saturations.png).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve, brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    'Swi': Param('initial water saturation, fraction', min=0, max=1),
    'Sor': Param('residual oil saturation, fraction', min=0, max=1),
    'no': Param('Corey exponent for oil', min=0),
    'nw': Param('Corey exponent for water', min=0),
    'L': Param('length, ft', min=0),
    'phi': Param('porosity, fraction', min=0, max=1),
    'A': Param('cross-sectional area, ft2', min=0),
    'h': Param('thickness, ft (summary only)', 0.0),
    'API': Param('oil gravity, degAPI (summary only)', 0.0),
    'T': Param('temperature, degF (summary only)', 0.0),
    'Bo': Param('oil formation volume factor, RB/STB', min=0),
    'Bw': Param('water formation volume factor, RB/STB', min=0),
    'mu_o': Param('oil viscosity, cp', min=0),
    'mu_w': Param('water viscosity, cp', min=0),
    'qt': Param('water injection rate, STB/day', min=0),
}
try:
    _in = read_parameters(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('waterflood.in'), SPEC)
    if _in['Swi'] + _in['Sor'] >= 1:
        raise InputError("waterflood.in: Swi + Sor must be less than 1")
except InputError as e:
    sys.exit(f"Input error: {e}")
Swi, Sor, no, nw = _in['Swi'], _in['Sor'], _in['no'], _in['nw']
L, phi, A, h = _in['L'], _in['phi'], _in['A'], _in['h']
API, T, Bo, Bw = _in['API'], _in['T'], _in['Bo'], _in['Bw']
mu_o, mu_w, qt = _in['mu_o'], _in['mu_w'], _in['qt']

print("=" * 100)
print("BUCKLEY-LEVERETT WATERFLOOD ANALYSIS")
print("=" * 100)
print()

# ============================================================================
# ECHO INPUT VARIABLES
# ============================================================================
input_summary = f"""
INPUT PARAMETERS
{'='*100}
Saturation Parameters:
  Initial water saturation, Swi                    = {Swi:.4f}
  Residual oil saturation, Sor                     = {Sor:.4f}
Corey Relative Permeability Exponents:
  Oil exponent, no                                 = {no:.2f}
  Water exponent, nw                               = {nw:.2f}
Reservoir Geometry:
  Length, L                                        = {L:.1f} ft
  Cross-sectional area, A                          = {A:.1f} ft2
  Porosity, phi                                    = {phi:.4f}
  Thickness, h                                     = {h:.1f} ft
Fluid Properties:
  Oil API gravity                                  = {API:.1f}
  Reservoir temperature, T                         = {T:.1f} degF
  Oil volume factor, Bo                            = {Bo:.4f} RB/SB
  Water volume factor, Bw                          = {Bw:.4f} RB/SB
  Oil viscosity, mu_o                              = {mu_o:.3f} cP
  Water viscosity, mu_w                            = {mu_w:.3f} cP
Operation Parameters:
  Water injection rate, qt                         = {qt:.1f} bbl/day
"""
print(input_summary)

# ============================================================================
# CALCULATE DERIVED QUANTITIES
# ============================================================================
PV_ft3 = L * A * phi
PV_rb = PV_ft3 / 5.615                             # pore volume, reservoir bbl
ooip_stb = (1.0 - Swi) * PV_rb / Bo                # original oil in place, STB
movable_oil_stb = (1.0 - Swi - Sor) * PV_rb / Bo   # movable oil, STB
q_inj_rb_day = qt * Bw                             # qt is the water injection rate, STB/day
print(f"CALCULATED RESERVOIR PROPERTIES")
print(f"{'='*100}")
print(f"Pore volume, PV:                             = {PV_ft3:.1f} ft3 = {PV_rb:.1f} RB")
print(f"Original oil in place, OOIP:                 = {ooip_stb:.1f} STB")
print(f"Movable oil:                                 = {movable_oil_stb:.1f} STB")
print(f"Injection rate (in RB):                      = {q_inj_rb_day:.4f} RB/day")
print()

# ============================================================================
# FRACTIONAL FLOW CURVE AND DERIVATIVES
# ============================================================================
def corey_relperm(Sw, Swi, Sor, nw, no):
    """Corey relative permeability model."""
    Se = (Sw - Swi) / (1 - Swi - Sor)
    Se = np.clip(Se, 0, 1)
    krw = Se**nw
    kro = (1 - Se)**no
    return krw, kro

Sw_curve = np.linspace(Swi, 1.0 - Sor, 1000)
krw_curve, kro_curve = corey_relperm(Sw_curve, Swi, Sor, nw, no)
with np.errstate(divide='ignore', invalid='ignore'):
    fw_curve = 1.0 / (1.0 + (kro_curve * mu_w) / (krw_curve * mu_o + 1e-12))
    fw_curve = np.nan_to_num(fw_curve, nan=0.0, posinf=1.0, neginf=0.0)
dfw_dSw_curve = np.gradient(fw_curve, Sw_curve)
dfw_dSw_curve = np.where(np.abs(dfw_dSw_curve) < 1e-10, 1e-10, dfw_dSw_curve)
fw_at_Swi = fw_curve[0]
dfw_dSw_at_Swi = dfw_dSw_curve[0]
kro_krw_ratio = kro_curve / (krw_curve + 1e-12)
# Clip ratio to [0.01, 100]
kro_krw_ratio = np.clip(kro_krw_ratio, 0.01, 100)
print(f"FRACTIONAL FLOW PROPERTIES")
print(f"{'='*100}")
print(f"Fractional flow at Swi:                      = {fw_at_Swi:.6f}")
print(f"Derivative df_w/dS_w at Swi:                 = {dfw_dSw_at_Swi:.6f}")
print()

# ============================================================================
# WELGE TANGENT METHOD
# ============================================================================
def tangent_residual(Sw_f):
    if Sw_f <= Swi or Sw_f >= 1.0 - Sor:
        return 1e10
    fw_f = np.interp(Sw_f, Sw_curve, fw_curve)
    dfw_dSw_f = np.interp(Sw_f, Sw_curve, dfw_dSw_curve)
    slope_line = (fw_f - fw_at_Swi) / (Sw_f - Swi + 1e-12)
    residual = slope_line - dfw_dSw_f
    return residual

try:
    Sw_f = brentq(tangent_residual, Swi + 0.001, 1.0 - Sor - 0.001)
except:
    Sw_f = fsolve(tangent_residual, 0.5)[0]
Sw_f = np.clip(Sw_f, Swi + 0.001, 1.0 - Sor - 0.001)
fw_f = np.interp(Sw_f, Sw_curve, fw_curve)
dfw_dSw_f = np.interp(Sw_f, Sw_curve, dfw_dSw_curve)
krw_f = np.interp(Sw_f, Sw_curve, krw_curve)
kro_f = np.interp(Sw_f, Sw_curve, kro_curve)
m_tangent = (fw_f - fw_at_Swi) / (Sw_f - Swi)
Sw_fw_1 = Swi + (1.0 - fw_at_Swi) / m_tangent if m_tangent > 0 else 1.0
lambda_w_f = krw_f / mu_w
lambda_o_f = kro_f / mu_o
M_shock = lambda_w_f / lambda_o_f
print(f"WELGE TANGENT CONSTRUCTION")
print(f"{'='*100}")
print(f"Saturation at tangent point, S_w,f:         = {Sw_f:.4f}")
print(f"Fractional flow at tangent, f_w,f:          = {fw_f:.4f}")
print(f"Relative permeabilities at shock:")
print(f"  krw                                        = {krw_f:.4f}")
print(f"  kro                                        = {kro_f:.4f}")
print(f"Viscosities:")
print(f"  mu_o                                       = {mu_o:.3f} cP")
print(f"  mu_w                                       = {mu_w:.3f} cP")
print(f"Mobilities at shock:")
print(f"  lambda_w = krw/mu_w                        = {lambda_w_f:.6f}")
print(f"  lambda_o = kro/mu_o                        = {lambda_o_f:.6f}")
print(f"Mobility ratio at shock, M:                  = {M_shock:.4f}")
print(f"Tangent slope (shock velocity):              = {m_tangent:.6f}")
print(f"df_w/dS_w at shock:                          = {dfw_dSw_f:.6f}")
print(f"Average saturation behind front:             = {Sw_fw_1:.4f}")
print()

# ============================================================================
# BREAKTHROUGH CALCULATIONS
# ============================================================================
Wi_d_bt = 1.0 / m_tangent
Wi_bt_stb = Wi_d_bt * PV_rb / Bw
t_bt_days = Wi_d_bt * PV_rb / q_inj_rb_day
# Welge: average water saturation behind the front at breakthrough
oil_recovered_bt_stb = (Sw_fw_1 - Swi) * PV_rb / Bo
WOR_bt = (fw_f / Bw) / ((1.0 - fw_f) / Bo) if fw_f < 1.0 else 1e6   # surface WOR
print(f"BREAKTHROUGH ANALYSIS")
print(f"{'='*100}")
print(f"Dimensionless PV injected at BT:             = {Wi_d_bt:.4f}")
print(f"Cumulative water injected at BT:             = {Wi_bt_stb:.1f} STB")
print(f"Time to breakthrough:                        = {t_bt_days:.2f} days")
print(f"Oil recovered at BT:                         = {oil_recovered_bt_stb:.1f} STB ({100*oil_recovered_bt_stb/ooip_stb:.2f}% of OOIP)")
print(f"WOR at breakthrough:                         = {WOR_bt:.4f}")
print()

# ============================================================================
# PRE-BREAKTHROUGH DATA
# ============================================================================
n_pre_bt = 20
t_pre_bt = np.linspace(0.1, t_bt_days * 0.999, n_pre_bt)
Swe_pre_list = [Swi] * len(t_pre_bt)
fw_e_pre_list = [fw_at_Swi] * len(t_pre_bt)
Sw_avg_e_pre_list = [Swi] * len(t_pre_bt)
Np_pre_list = [q_inj_rb_day / Bo * t for t in t_pre_bt]     # piston-like: oil out = water in (reservoir volumes)
Wi_pre_list = [qt * t for t in t_pre_bt]
WOR_pre_list = [0] * len(t_pre_bt)
qo_pre_list = [q_inj_rb_day / Bo] * len(t_pre_bt)
qw_pre_list = [0] * len(t_pre_bt)
print(f"PRE-BREAKTHROUGH PRODUCTION")
print(f"{'='*100}")
print(f"Number of pre-BT points: {len(t_pre_bt)}")
print(f"Time range: {t_pre_bt[0]:.2f} to {t_pre_bt[-1]:.2f} days")
print(f"Oil production rate: {q_inj_rb_day / Bo:.1f} STB/day (constant)")
print(f"Oil cumulative at end of pre-BT: {Np_pre_list[-1]:.1f} STB")
print()

# ============================================================================
# POST-BREAKTHROUGH ANALYSIS
# ============================================================================
dSwe = 0.01
Swe_post_list = []
fw_e_post_list = []
dfw_dSw_e_list = []
Sw_avg_e_post_list = []
Np_d_list = []
Wi_d_list = []
Np_post_list = []
Wi_post_list = []
time_post_list = []
WOR_post_list = []
qo_post_list = []
qw_post_list = []
Swe = Sw_f
max_Swe = min(1.0 - Sor - 0.001, 0.99)
while Swe < max_Swe:
    fw_e = np.interp(Swe, Sw_curve, fw_curve)
    dfw_dSw_e = np.interp(Swe, Sw_curve, dfw_dSw_curve)
    if abs(dfw_dSw_e) < 1e-10:
        dfw_dSw_e = 1e-10
    Sw_avg_e = Swe + (1.0 - fw_e) / dfw_dSw_e
    Sw_avg_e = np.clip(Sw_avg_e, Swi, 1.0 - Sor)
    Np_d_e = Sw_avg_e - Swi
    Wi_d_e = 1.0 / dfw_dSw_e
    Np_e = Np_d_e * PV_rb / Bo
    Wi_e = Wi_d_e * PV_rb / Bw
    time_e = Wi_d_e * PV_rb / q_inj_rb_day
    qw_e = fw_e * q_inj_rb_day / Bw             # STB/day
    qo_e = (1.0 - fw_e) * q_inj_rb_day / Bo     # STB/day
    WOR_e = qw_e / qo_e if qo_e > 0 else 1e6    # surface water-oil ratio
    Swe_post_list.append(Swe)
    fw_e_post_list.append(fw_e)
    dfw_dSw_e_list.append(dfw_dSw_e)
    Sw_avg_e_post_list.append(Sw_avg_e)
    Np_d_list.append(Np_d_e)
    Wi_d_list.append(Wi_d_e)
    Np_post_list.append(Np_e)
    Wi_post_list.append(Wi_e)
    time_post_list.append(time_e)
    WOR_post_list.append(WOR_e)
    qo_post_list.append(qo_e)
    qw_post_list.append(qw_e)
    Swe += dSwe
    if fw_e > 0.99:
        break
Swe_post_list = np.array(Swe_post_list)
fw_e_post_list = np.array(fw_e_post_list)
dfw_dSw_e_list = np.array(dfw_dSw_e_list)
Sw_avg_e_post_list = np.array(Sw_avg_e_post_list)
Np_d_list = np.array(Np_d_list)
Wi_d_list = np.array(Wi_d_list)
Np_post_list = np.array(Np_post_list)
Wi_post_list = np.array(Wi_post_list)
time_post_list = np.array(time_post_list)
WOR_post_list = np.array(WOR_post_list)
qo_post_list = np.array(qo_post_list)
qw_post_list = np.array(qw_post_list)
t_combined = np.concatenate([t_pre_bt, time_post_list])
Swe_combined = np.concatenate([Swe_pre_list, Swe_post_list])
fw_combined = np.concatenate([fw_e_pre_list, fw_e_post_list])
Sw_avg_combined = np.concatenate([Sw_avg_e_pre_list, Sw_avg_e_post_list])
Np_combined = np.concatenate([Np_pre_list, Np_post_list])
Wi_combined = np.concatenate([Wi_pre_list, Wi_post_list])
WOR_combined = np.concatenate([WOR_pre_list, WOR_post_list])
qo_combined = np.concatenate([qo_pre_list, qo_post_list])
qw_combined = np.concatenate([qw_pre_list, qw_post_list])
print(f"POST-BREAKTHROUGH PRODUCTION FORECAST")
print(f"{'='*100}")
print(f"Number of post-BT increments: {len(Swe_post_list)}")
print(f"Producer saturation range: {Swe_post_list[0]:.4f} to {Swe_post_list[-1]:.4f}")
print(f"Time range: {time_post_list[0]:.2f} to {time_post_list[-1]:.2f} days")
print(f"Oil recovery range: {Np_post_list[0]:.1f} to {Np_post_list[-1]:.1f} STB")
print(f"Fractional flow range: {fw_e_post_list[0]:.4f} to {fw_e_post_list[-1]:.4f}")
print(f"WOR range: {WOR_post_list[0]:.4f} to {WOR_post_list[-1]:.2f}")
print()

# ============================================================================
# WRITE OUTPUT FILE
# ============================================================================
with open('waterflood.out', 'w', encoding='utf-8') as f:
    f.write(input_summary)
    f.write("\n")
    f.write(f"CALCULATED RESERVOIR PROPERTIES\n")
    f.write(f"{'='*100}\n")
    f.write(f"Pore volume, PV:                             = {PV_ft3:.1f} ft3 = {PV_rb:.1f} RB\n")
    f.write(f"Original oil in place, OOIP:                 = {ooip_stb:.1f} STB\n")
    f.write(f"Movable oil:                                 = {movable_oil_stb:.1f} STB\n")
    f.write(f"Injection rate (in RB):                      = {q_inj_rb_day:.4f} RB/day\n")
    f.write("\n")
    f.write(f"FRACTIONAL FLOW PROPERTIES\n")
    f.write(f"{'='*100}\n")
    f.write(f"Fractional flow at Swi:                      = {fw_at_Swi:.6f}\n")
    f.write(f"Derivative df_w/dS_w at Swi:                 = {dfw_dSw_at_Swi:.6f}\n")
    f.write("\n")
    f.write(f"WELGE TANGENT CONSTRUCTION\n")
    f.write(f"{'='*100}\n")
    f.write(f"Saturation at tangent point, S_w,f:         = {Sw_f:.4f}\n")
    f.write(f"Fractional flow at tangent, f_w,f:          = {fw_f:.4f}\n")
    f.write(f"Relative permeabilities at shock:\n")
    f.write(f"  krw                                        = {krw_f:.4f}\n")
    f.write(f"  kro                                        = {kro_f:.4f}\n")
    f.write(f"Viscosities:\n")
    f.write(f"  mu_o                                       = {mu_o:.3f} cP\n")
    f.write(f"  mu_w                                       = {mu_w:.3f} cP\n")
    f.write(f"Mobilities at shock:\n")
    f.write(f"  lambda_w = krw/mu_w                        = {lambda_w_f:.6f}\n")
    f.write(f"  lambda_o = kro/mu_o                        = {lambda_o_f:.6f}\n")
    f.write(f"Mobility ratio at shock, M:                  = {M_shock:.4f}\n")
    f.write(f"Tangent slope (shock velocity):              = {m_tangent:.6f}\n")
    f.write(f"df_w/dS_w at shock:                          = {dfw_dSw_f:.6f}\n")
    f.write(f"Average saturation behind front:             = {Sw_fw_1:.4f}\n")
    f.write("\n")
    f.write(f"BREAKTHROUGH ANALYSIS\n")
    f.write(f"{'='*100}\n")
    f.write(f"Dimensionless PV injected at BT:             = {Wi_d_bt:.4f}\n")
    f.write(f"Cumulative water injected at BT:             = {Wi_bt_stb:.1f} STB\n")
    f.write(f"Time to breakthrough:                        = {t_bt_days:.2f} days\n")
    f.write(f"Oil recovered at BT:                         = {oil_recovered_bt_stb:.1f} STB ({100*oil_recovered_bt_stb/ooip_stb:.2f}% of OOIP)\n")
    f.write(f"WOR at breakthrough:                         = {WOR_bt:.4f}\n")
    f.write("\n")
    f.write(f"POST-BREAKTHROUGH PRODUCTION FORECAST\n")
    f.write(f"{'='*100}\n")
    f.write(f"Number of increments: {len(Swe_post_list)}\n")
    f.write(f"Producer saturation range: {Swe_post_list[0]:.4f} to {Swe_post_list[-1]:.4f}\n")
    f.write(f"Time range: {time_post_list[0]:.2f} to {time_post_list[-1]:.2f} days\n")
    f.write(f"Oil recovery range: {Np_post_list[0]:.1f} to {Np_post_list[-1]:.1f} STB\n")
    f.write(f"WOR range: {WOR_post_list[0]:.4f} to {WOR_post_list[-1]:.2f}\n")
    f.write("\n")
    f.write(f"PRODUCTION FORECAST TABLE\n")
    f.write(f"{'='*100}\n")
    f.write(f"{'Time (days)':<15} {'Period':<12} {'S_we':<10} {'S_w,avg':<10} {'f_w':<10} {'q_o':<12} {'q_w':<12} {'N_p (STB)':<15} {'WOR':<12}\n")
    f.write(f"{'-'*100}\n")
    for i in [0, len(t_pre_bt)-1]:
        if i < len(t_combined):
            period = "Pre-BT"
            f.write(f"{t_combined[i]:<15.2f} {period:<12} {Swe_combined[i]:<10.4f} {Sw_avg_combined[i]:<10.4f} {fw_combined[i]:<10.6f} "
                  f"{qo_combined[i]:<12.2f} {qw_combined[i]:<12.2f} {Np_combined[i]:<15.1f} {WOR_combined[i]:<12.4f}\n")
    bt_idx = np.argmin(np.abs(t_combined - t_bt_days))
    f.write(f"{t_combined[bt_idx]:<15.2f} {'AT BT':<12} {Swe_combined[bt_idx]:<10.4f} {Sw_avg_combined[bt_idx]:<10.4f} {fw_combined[bt_idx]:<10.6f} "
          f"{qo_combined[bt_idx]:<12.2f} {qw_combined[bt_idx]:<12.2f} {Np_combined[bt_idx]:<15.1f} {WOR_combined[bt_idx]:<12.4f}\n")
    indices = [len(t_pre_bt) + i for i in [0, len(time_post_list)//4, len(time_post_list)//2, 3*len(time_post_list)//4, -1]]
    for idx in indices:
        if 0 <= idx < len(t_combined):
            period = "Post-BT"
            f.write(f"{t_combined[idx]:<15.2f} {period:<12} {Swe_combined[idx]:<10.4f} {Sw_avg_combined[idx]:<10.4f} {fw_combined[idx]:<10.6f} "
                  f"{qo_combined[idx]:<12.2f} {qw_combined[idx]:<12.2f} {Np_combined[idx]:<15.1f} {WOR_combined[idx]:<12.4f}\n")
print("Output written to waterflood.out\n")

# ============================================================================
# PLOT 1A: FRACTIONAL FLOW CURVE (BW)
# ============================================================================
fig1a, ax1a = plt.subplots(figsize=(11, 7))
ax1a.plot(Sw_curve, fw_curve, color='k', linewidth=2.5, label='Fractional Flow $f_w(S_w)$')
ax1a.plot(Swi, fw_at_Swi, marker='o', color='dimgray', markersize=10,
          label=f'Initial: (S_wi, f_w) = ({Swi:.3f}, {fw_at_Swi:.3f})')
ax1a.set_xlabel('Water Saturation, S_w', fontsize=12, fontweight='bold')
ax1a.set_ylabel('Fractional Flow, f_w', fontsize=12, fontweight='bold')
ax1a.set_title('Fractional Flow Curve', fontsize=14, fontweight='bold')
ax1a.grid(True, alpha=0.3)
ax1a.legend(fontsize=11, loc='upper left')
ax1a.set_xlim([Swi - 0.02, 1.0])
ax1a.set_ylim([-0.05, 1.05])
plt.tight_layout()
plt.savefig('01_fw_curve.png', dpi=150)

# ============================================================================
# PLOT 1B: DERIVATIVE FRACTIONAL FLOW (BW)
# ============================================================================
fig1b, ax1b = plt.subplots(figsize=(11, 7))
ax1b.plot(Sw_curve, dfw_dSw_curve, color='k', linestyle='-', linewidth=2.5, label='df_w/dS_w')
ax1b.axhline(0, color='gray', linestyle=':', linewidth=1)
ax1b.plot(Sw_f, dfw_dSw_f, marker='s', color='black', markersize=10,
          label=f'At shock: S_w,f={Sw_f:.3f}, slope={dfw_dSw_f:.4f}')
ax1b.set_xlabel('Water Saturation, S_w', fontsize=12, fontweight='bold')
ax1b.set_ylabel('df_w/dS_w', fontsize=12, fontweight='bold')
ax1b.set_title('Derivative of Fractional Flow', fontsize=14, fontweight='bold')
ax1b.grid(True, alpha=0.3)
ax1b.legend(fontsize=11)
ax1b.set_xlim([Swi - 0.02, 1.0])
plt.tight_layout()
plt.savefig('01_dfw_dSw.png', dpi=150)

# ============================================================================
# PLOT 2: RELATIVE PERMEABILITY RATIO (BW)
# ============================================================================
fig2, ax2 = plt.subplots(figsize=(11, 7))
kro_krw_ratio_clipped = np.clip(kro_krw_ratio, 0.01, 100)
ax2.plot(Sw_curve, kro_krw_ratio_clipped, color='k', linewidth=2.5, label='kro/krw ratio')
ax2.plot(Sw_f, np.clip(kro_f/krw_f, 0.01, 100), marker='s', color='black', markersize=10,
         label=f'At shock: S_w,f={Sw_f:.3f}')
ax2.axhline(0.01, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Min bound = 0.01')
ax2.axhline(100, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Max bound = 100')
ax2.set_xlabel('Water Saturation, S_w', fontsize=12, fontweight='bold')
ax2.set_ylabel('Relative Permeability Ratio, kro/krw', fontsize=12, fontweight='bold')
ax2.set_title('Relative Permeability Ratio vs Saturation', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)
ax2.set_xlim([Swi - 0.02, 1.0])
ax2.set_yscale('log')
plt.tight_layout()
plt.savefig('02_kro_krw_ratio.png', dpi=150)

# ============================================================================
# PLOT 3: WELGE TANGENT (BW)
# ============================================================================
fig3, ax3 = plt.subplots(figsize=(11, 7))
ax3.plot(Sw_curve, fw_curve, color='k', linewidth=2.5, label='Fractional Flow $f_w(S_w)$')
Sw_line = np.array([Swi, Sw_fw_1])
fw_line = np.array([fw_at_Swi, 1.0])
ax3.plot(Sw_line, fw_line, color='gray', linestyle='--', linewidth=2.5, label='Welge Tangent')
ax3.plot(Swi, fw_at_Swi, marker='o', color='dimgray', markersize=12,
         label=f'Start: (S_wi, f_w(S_wi)) = ({Swi:.3f}, {fw_at_Swi:.4f})')
ax3.plot(Sw_f, fw_f, marker='s', color='black', markersize=12,
         label=f'Tangent: (S_w,f, f_w,f) = ({Sw_f:.3f}, {fw_f:.4f})')
ax3.plot(Sw_fw_1, 1.0, marker='^', color='gray', markersize=10,
         label=f'Extrapol.: (S_w,avg, f_w=1) = ({Sw_fw_1:.3f}, 1.0)')
ax3.text(0.5 * (Swi + Sw_f), 0.5 * (fw_at_Swi + fw_f) + 0.05,
         f'Slope = {m_tangent:.4f}', fontsize=11,
         bbox=dict(boxstyle='round', facecolor='whitesmoke', alpha=0.7), ha='center')
ax3.set_xlabel('Water Saturation, S_w', fontsize=12, fontweight='bold')
ax3.set_ylabel('Fractional Flow, f_w', fontsize=12, fontweight='bold')
ax3.set_title('Welge Tangent (Extrapolated to f_w = 1.0)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend(fontsize=10, loc='upper left')
ax3.set_xlim([Swi - 0.02, Sw_fw_1 + 0.05])
ax3.set_ylim([-0.05, 1.1])
plt.tight_layout()
plt.savefig('03_welge_tangent.png', dpi=150)

# ============================================================================
# PLOT 4: OIL RECOVERY vs TIME (BW)
# ============================================================================
fig4, ax4 = plt.subplots(figsize=(11, 7))
ax4.plot(t_combined, Np_combined, color='k', marker='o', linewidth=2.5, markersize=5, label='Cumulative Oil Produced')
ax4.axvline(t_bt_days, color='gray', linestyle='--', linewidth=2.5, alpha=0.8,
            label=f'Breakthrough @ {t_bt_days:.1f} days')
ax4.axvspan(0.1, t_bt_days, alpha=0.15, color='lightgray', label='Pre-breakthrough')
ax4.set_xlabel('Time (days)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Cumulative Oil Produced (STB)', fontsize=12, fontweight='bold')
ax4.set_title('Oil Recovery vs Time', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, which='both')
ax4.legend(fontsize=11)
ax4.set_xscale('log')
ax4.set_xlim([0.1, max(t_combined) * 1.1])
plt.tight_layout()
plt.savefig('04_oil_recovery.png', dpi=150)

# ============================================================================
# PLOT 5: WATER-OIL RATIO vs TIME (BW)
# ============================================================================
fig5, ax5 = plt.subplots(figsize=(11, 7))
idx_post = t_combined >= t_bt_days
ax5.plot(t_combined[idx_post], WOR_combined[idx_post], color='k', marker='o', linewidth=2.5, markersize=5,
         label='Water-Oil Ratio (post-BT)')
ax5.axvline(t_bt_days, color='gray', linestyle='--', linewidth=2.5, alpha=0.8,
            label=f'Breakthrough @ {t_bt_days:.1f} days')
ax5.set_xlabel('Time (days)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Water-Oil Ratio (WOR)', fontsize=12, fontweight='bold')
ax5.set_title('Water-Oil Ratio vs Time', fontsize=14, fontweight='bold')
ax5.grid(True, alpha=0.3, which='both')
ax5.legend(fontsize=11)
ax5.set_xscale('log')
ax5.set_yscale('log')
# CHANGE HERE
ax5.set_xlim([100, max(t_combined) * 1.1])
plt.tight_layout()
plt.savefig('05_WOR.png', dpi=300)

# ============================================================================
# PLOT 6: OIL AND WATER FLOW RATES vs TIME (BW)
# ============================================================================
fig6, ax6 = plt.subplots(figsize=(11, 7))
ax6.plot(t_combined, qo_combined, color='k', marker='o', linewidth=2.5, markersize=5, label='Oil flow rate q_o')
ax6.plot(t_combined, qw_combined, color='gray', marker='s', linewidth=2.5, markersize=5, label='Water flow rate q_w')
ax6.axhline(qt, color='darkgray', linestyle=':', linewidth=2, alpha=0.7, label=f'Total injection q_inj = {qt:.1f} STB/day')
ax6.axvline(t_bt_days, color='gray', linestyle='--', linewidth=2.5, alpha=0.8, label='Breakthrough')
ax6.axvspan(0.1, t_bt_days, alpha=0.12, color='lightgray', label='Pre-breakthrough (all oil)')
ax6.set_xlabel('Time (days)', fontsize=12, fontweight='bold')
ax6.set_ylabel('Flow rate (STB/day)', fontsize=12, fontweight='bold')
ax6.set_title('Oil and Water Flow Rates vs Time', fontsize=14, fontweight='bold')
ax6.grid(True, alpha=0.3, which='both')
# CHANGE: Move labels/legend box
ax6.legend(fontsize=11, bbox_to_anchor=(100, 300), loc='center', frameon=True)
ax6.set_xscale('log')
# CHANGE HERE
ax6.set_xlim([100, max(t_combined) * 1.1])
plt.tight_layout()
plt.savefig('06_flow_rates.png', dpi=300)

# ============================================================================
# PLOT 7: SATURATION EVOLUTION vs TIME (BW)
# ============================================================================
fig7, ax7 = plt.subplots(figsize=(11, 7))
ax7.plot(t_combined, Swe_combined, color='k', marker='o', linewidth=2.5, markersize=5,
         label='Producer saturation S_we')
ax7.plot(t_combined, Sw_avg_combined, color='gray', marker='s', linewidth=2.5, markersize=5,
         label='Average saturation S_w,avg')
ax7.axhline(Sw_f, color='dimgray', linestyle='--', linewidth=2, alpha=0.7,
            label=f'Shock saturation S_w,f = {Sw_f:.4f}')
ax7.axvline(t_bt_days, color='gray', linestyle='--', linewidth=2.5, alpha=0.8, label='Breakthrough')
ax7.axvspan(0.1, t_bt_days, alpha=0.15, color='lightgray', label='Pre-breakthrough')
ax7.set_xlabel('Time (days)', fontsize=12, fontweight='bold')
ax7.set_ylabel('Water Saturation', fontsize=12, fontweight='bold')
ax7.set_title('Saturation Evolution vs Time', fontsize=14, fontweight='bold')
ax7.grid(True, alpha=0.3, which='both')
ax7.legend(fontsize=11)
ax7.set_xscale('log')
# CHANGE HERE
ax7.set_xlim([100, max(t_combined) * 1.1])
plt.tight_layout()
plt.savefig('07_saturations.png', dpi=300)
print("=" * 100)
print("PLOTS SAVED:")
print("  01_fw_curve.png")
print("  01_dfw_dSw.png")
print("  02_kro_krw_ratio.png")
print("  03_welge_tangent.png")
print("  04_oil_recovery.png")
print("  05_WOR.png")
print("  06_flow_rates.png")
print("  07_saturations.png")
print("=" * 100)

