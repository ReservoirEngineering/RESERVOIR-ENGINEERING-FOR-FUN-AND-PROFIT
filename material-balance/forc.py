"""Material-balance production forecast: Np, Gp and producing GOR versus pressure.

Closed oil reservoir, solution-gas drive (no gas cap, aquifer or injection).
Above the bubble point:  Np*Bo = N*(Bo - Boi + Efw).
Below it, a Tarner-type step: the producing GOR R = Rs + (krg/kro)(mu_o/mu_g)(Bo/Bg)
comes from Corey relative permeabilities at the average gas saturation.
OOIP N is volumetric: 7758*A*h*phi*(1 - Swi)/Boi.

Usage (from this folder):  python forc.py [RESDAT.txt] [PVT.txt]
  RESDAT.txt  reservoir and fluid inputs, one 'name = value' per line
  PVT.txt     table with columns P Rs Bo mu_o Z Bg mu_g (Bg in RB/scf);
              python make_pvt.py builds it from correlations, or use lab data
Writes FORC.txt, NP_GP_vs_P.png and RP_vs_P.png.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from textwrap import indent

# ----------------------------
# Inputs (plain text; see utilities/textinput.py)
# ----------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import Param, read_parameters, read_table, InputError  # noqa: E402

RESDAT_SPEC = {
    'P_i': Param('initial reservoir pressure, psia', min=0),
    'P_b': Param('bubble point pressure, psia', min=0),
    'P_ab': Param('abandonment pressure, psia', min=0),
    'GSG': Param('gas specific gravity (air = 1), used by make_pvt.py', min=0),
    'T': Param('reservoir temperature, degF, used by make_pvt.py'),
    'API': Param('oil gravity, degAPI, used by make_pvt.py', min=0),
    'R_si': Param('initial solution GOR, scf/STB', min=0),
    'c_o': Param('undersaturated oil compressibility, 1/psi, used by make_pvt.py', 1.5e-5, min=0),
    'A': Param('drainage area, acres', min=0),
    'h': Param('net oil thickness, ft', min=0),
    'phi': Param('porosity, fraction', min=0, max=1),
    'Swi': Param('connate water saturation, fraction', min=0, max=1),
    'c_w': Param('water compressibility, 1/psi (0 = neglect)', 0.0, min=0),
    'c_f': Param('formation (pore) compressibility, 1/psi (0 = neglect)', 0.0, min=0),
    'Sgc': Param('critical gas saturation, fraction', 0.05, min=0, max=1),
    'Sorg': Param('residual oil saturation to gas, fraction', 0.0, min=0, max=1),
    'n_og': Param('Corey exponent for oil (oil-gas system)', 2.0, min=0),
    'n_g': Param('Corey exponent for gas', 2.0, min=0),
    'KROMAX': Param('oil relative permeability end point', 1.0, min=0, max=1),
    'KRGMAX': Param('gas relative permeability end point', 0.8, min=0, max=1),
    'D': Param('depth, ft (not used by forc.py)', 0.0),
    'H_g': Param('gas cap thickness, ft (not used by forc.py)', 0.0),
    'Swor': Param('residual oil saturation to water (not used by forc.py)', 0.0),
}
PVT_COLUMNS = ['P', 'Rs', 'Bo', 'mu_o', 'Z', 'Bg', 'mu_g']


def read_resdat(path):
    """Reservoir and fluid inputs: one 'name = value' per line."""
    return read_parameters(path, RESDAT_SPEC)


def read_pvt(path):
    """PVT table with columns P, Rs, Bo, mu_o, Z, Bg, mu_g (Bg in RB/scf)."""
    cols = read_table(path, PVT_COLUMNS)
    df = pd.DataFrame({c: cols[c] for c in PVT_COLUMNS})
    return df.sort_values('P').reset_index(drop=True)

def interp_fn(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    def f(xq):
        xq = np.asarray(xq, dtype=float)
        return np.interp(xq, x, y, left=y[0], right=y[-1])
    return f

# ----------------------------
# Relperm (Corey two-phase o-g)
# ----------------------------
def build_relperm_corey(Swi, Sgc, n_og, n_g, kro_end=1.0, krg_end=0.8, Sorg=0.0):
    """
    Two-phase oil-gas Corey relative permeabilities with immobile water.
    The mobile interval is 1 - Swi - Sorg - Sgc:
      Sg_eff = (Sg - Sgc) / (1 - Swi - Sorg - Sgc)
      So_eff = (1 - Swi - Sg - Sorg) / (1 - Swi - Sorg - Sgc)
      kro = kro_end * So_eff^n_og,   krg = krg_end * Sg_eff^n_g   (both clipped to [0, 1])
    """
    denom = max(1.0 - Swi - Sorg - Sgc, 1e-12)

    def kro(Sg):
        So_eff = np.clip((1.0 - Swi - Sg - Sorg) / denom, 0.0, 1.0)
        return kro_end * So_eff ** n_og

    def krg(Sg):
        Sg_eff = np.clip((Sg - Sgc) / denom, 0.0, 1.0)
        return krg_end * Sg_eff ** n_g

    return kro, krg

# ----------------------------
# Forecast engine
# ----------------------------
def build_pressure_grid(PVT_P, Pi, Pb, Pab):
    """
    Build a descending pressure grid that includes:
    Pi, Pb (exactly), Pab, and all PVT pressures between [Pab, Pi].
    """
    P = np.array(PVT_P, dtype=float)
    # Select PVT pressures within [min(Pi,Pab), max(Pi,Pab)]
    Pmin, Pmax = (Pab, Pi) if Pi >= Pab else (Pi, Pab)
    Pmask = (P >= min(Pmin, Pmax)) & (P <= max(Pmin, Pmax))
    Pgrid = list(P[Pmask])
    # Ensure inclusion of Pi, Pb, Pab
    Pgrid += [Pi, Pb, Pab]
    Pgrid = np.unique(np.array(Pgrid))
    # Keep within [Pab, Pi]
    Pgrid = Pgrid[(Pgrid <= max(Pi, Pab)) & (Pgrid >= min(Pi, Pab))]
    # Sort descending from Pi to Pab
    Pgrid = np.sort(Pgrid)[::-1] if Pi >= Pab else np.sort(Pgrid)
    return Pgrid

def forecast(resdat, pvt_df, alpha=0.6, tol=1e-7, itmax=200):
    Pi, Pb, Pab = resdat['P_i'], resdat['P_b'], resdat['P_ab']
    A, h, phi, Swi = resdat['A'], resdat['h'], resdat['phi'], resdat['Swi']
    Rsi_from_res = resdat['R_si']
    Sgc, Sorg = resdat['Sgc'], resdat['Sorg']
    n_og, n_g = resdat['n_og'], resdat['n_g']
    kro_end, krg_end = resdat['KROMAX'], resdat['KRGMAX']
    # rock and connate-water expansion: Efw = Boi*(cw*Swi + cf)/(1 - Swi)*(Pi - p)
    ce = (resdat['c_w'] * Swi + resdat['c_f']) / (1.0 - Swi)

    # Interpolators for PVT
    fBo = interp_fn(pvt_df['P'], pvt_df['Bo'])
    fRs = interp_fn(pvt_df['P'], pvt_df['Rs'])
    fBg = interp_fn(pvt_df['P'], pvt_df['Bg'])
    fMuo = interp_fn(pvt_df['P'], pvt_df['mu_o'])
    fMug = interp_fn(pvt_df['P'], pvt_df['mu_g'])
    
    # Initial properties at Pi
    Boi = float(fBo(Pi))
    Rsi = float(fRs(Pi))
    
    # Consistency note if Rsi provided
    rsi_note = None
    if abs(Rsi_from_res - Rsi) > 1e-6:
        rsi_note = f"Note: R_si from RESDAT={Rsi_from_res:.6g} differs from PVT Rs(Pi)={Rsi:.6g}. Using PVT value."
    
    # OIP (STB)
    N = 7758.0 * A * h * phi * (1.0 - Swi) / max(Boi, 1e-12)
    
    # Initial hydrocarbon pore volume. It shrinks by N*Efw as pressure falls
    # when c_w or c_f is given (both default to zero).
    Hp = N * Boi  # RB
    max_resid = 0.0
    
    # Relperms
    kro_fn, krg_fn = build_relperm_corey(Swi=Swi, Sgc=Sgc, n_og=n_og, n_g=n_g, kro_end=kro_end, krg_end=krg_end, Sorg=Sorg)
    
    # Pressure grid
    Pgrid = build_pressure_grid(pvt_df['P'], Pi, Pb, Pab)
    
    rows = []
    Np_prev = 0.0
    Gp_prev = 0.0
    Rp_prev = Rsi
    R_prev = Rsi      # instantaneous producing GOR at the previous pressure
    first = True
    
    for k, p in enumerate(Pgrid):
        Bo = float(fBo(p))
        Rs = float(fRs(p))
        Bg = float(fBg(p))
        muo = float(fMuo(p))
        mug = float(fMug(p))
        Efw = Boi * ce * (Pi - p)

        # Above bubblepoint (or at/above within small tol)
        if Pi >= Pb and p >= Pb - 1e-9:
            # Constant GOR (Rp = Rsi), Sg = 0
            Rp = Rsi
            # Material balance above the bubble point (no free gas):
            # Np*Bo = N*(Bo - Boi + Efw)
            Np = (N * (Bo - Boi + Efw)) / max(Bo, 1e-12)
            Gp = Rp * Np
            Sg_avg = 0.0
        else:
            # Below the bubble point: Tarner-type step from the previous pressure.
            # Gas produced in the step is the average instantaneous GOR times the oil
            # produced in the step:  Gp = Gp_prev + 0.5*(R_prev + R)*(Np - Np_prev).
            # MBE (no gas cap, no influx):  Np*(Bo - Rs*Bg) + Gp*Bg = N*(Eo + Efw),
            #   Eo = (Bo - Boi) + (Rsi - Rs)*Bg.
            # The instantaneous GOR R = Rs + (krg/kro)(muo/mug)(Bo/Bg) depends on Sg,
            # and Sg on Np, so R is found by relaxed iteration.
            Eo = (Bo - Boi) + (Rsi - Rs) * Bg + Efw

            def step(R_end):
                R_avg = 0.5 * (R_prev + R_end)
                dNp = (N * Eo - Np_prev * (Bo - Rs * Bg) - Gp_prev * Bg) / ((Bo - Rs * Bg) + R_avg * Bg)
                Np_s = Np_prev + max(dNp, 0.0)
                Gp_s = Gp_prev + R_avg * (Np_s - Np_prev)
                So = (1.0 - Swi) * (1.0 - Np_s / N) * Bo / Boi
                Sg_s = float(np.clip(1.0 - Swi - So, 0.0, 1.0 - Swi))
                kro = float(kro_fn(Sg_s))
                krg = float(krg_fn(Sg_s))
                R_inst = Rs + (krg / max(kro, 1e-12)) * (muo / max(mug, 1e-12)) * (Bo / max(Bg, 1e-12))
                return Np_s, Gp_s, Sg_s, R_inst

            R_it = max(Rs, R_prev)
            for it in range(itmax):
                Np, Gp, Sg_avg, R_new = step(R_it)
                R_new = alpha * R_new + (1.0 - alpha) * R_it
                if abs(R_new - R_it) <= tol * max(1.0, R_new):
                    R_it = R_new
                    break
                R_it = R_new
            Np, Gp, Sg_avg, _ = step(R_it)
            Rp = R_it          # instantaneous producing GOR at this pressure

        # Guards for monotonicity
        Np = max(Np, Np_prev)
        Gp = max(Gp, Gp_prev)
        
        # Conservation check: remaining oil plus free gas must fill the
        # hydrocarbon pore volume, N*Boi - N*Efw.
        free_gas = N * Rsi - Gp - (N - Np) * Rs
        resid = (N - Np) * Bo + free_gas * Bg - (Hp - N * Efw)
        max_resid = max(max_resid, abs(resid))
        if abs(resid) > 1e-6 * Hp or free_gas < -1e-6 * N * Rsi:
            raise RuntimeError(f"Material balance not conserved at {p:.1f} psia "
                               f"(volume error {resid:.3g} RB, free gas {free_gas:.3g} scf)")

        # Increments
        dNp = Np - Np_prev
        dGp = Gp - Gp_prev
        RF = Np / max(N, 1e-12)
        
        rows.append({
            'P_psia': p,
            'Bo_RB_per_STB': Bo,
            'Rs_scf_per_STB': Rs,
            'Bg_RB_per_scf': Bg,
            'muo_cp': muo,
            'mug_cp': mug,
            'dNp_STB': dNp,
            'Np_STB': Np,
            'dGp_scf': dGp,
            'Gp_scf': Gp,
            'Rp_scf_per_STB': (Gp / Np) if Np > 0 else np.nan,
            'Sg_avg': Sg_avg,
            'RF_fraction': RF
        })
        
        # Update prevs
        Np_prev, Gp_prev, Rp_prev = Np, Gp, Rp
        R_prev = Rp
        first = False
    
    result_df = pd.DataFrame(rows)
    # Ensure descending by pressure from Pi to Pab for plots
    result_df = result_df.sort_values('P_psia', ascending=False).reset_index(drop=True)
    
    info = {
        'N_STB': N,
        'Boi_RB_per_STB': Boi,
        'Rsi_scf_per_STB': Rsi,
        'Hp_RB': Hp,
        'rsi_note': rsi_note,
        'Pi_psia': Pi,
        'Pb_psia': Pb,
        'Pab_psia': Pab,
        'kro_end': kro_end,
        'krg_end': krg_end,
        'n_og': n_og,
        'n_g': n_g,
        'Sgc': Sgc,
        'max_resid_RB': max_resid
    }
    
    return result_df, info

# ----------------------------
# Writer and plots
# ----------------------------
def write_forc(resdat, pvt_df, result_df, info, path='FORC.txt'):
    with open(path, 'w') as f:
        f.write("FORECAST INPUTS AND RESULTS\n")
        f.write("========================================\n\n")
        f.write("RESDAT (parsed key=value):\n")
        for k, v in resdat.items():
            f.write(f"  {k} = {v}\n")
        f.write("\n")
        f.write("PVT (first 10 rows shown):\n")
        f.write(indent(pvt_df.head(10).to_string(index=False), '  ') + "\n")
        f.write(f"\nComputed OIP and initial state:\n")
        f.write(f"  OIP N (STB)           : {info['N_STB']:.6e}\n")
        f.write(f"  Boi (RB/STB)          : {info['Boi_RB_per_STB']:.6f}\n")
        f.write(f"  Rsi (scf/STB)         : {info['Rsi_scf_per_STB']:.6f}\n")
        f.write(f"  Hydrocarbon PV Hp (RB): {info['Hp_RB']:.6e}\n")
        f.write(f"  Largest volume error  : {info['max_resid_RB']:.3e} RB (conservation check)\n")
        if info.get('rsi_note'):
            f.write(f"  {info['rsi_note']}\n")
        f.write(f"\nRelperm parameters used:\n")
        f.write(f"  kro_end               : {info['kro_end']}\n")
        f.write(f"  krg_end               : {info['krg_end']}\n")
        f.write(f"  n_og                  : {info['n_og']}\n")
        f.write(f"  n_g                   : {info['n_g']}\n")
        f.write(f"  Sgc                   : {info['Sgc']}\n")
        f.write("\nPressure schedule:\n")
        f.write(f"  Pi   (psia): {info['Pi_psia']}\n")
        f.write(f"  Pb   (psia): {info['Pb_psia']}\n")
        f.write(f"  P_ab (psia): {info['Pab_psia']}\n")
        f.write("\nForecast table (all rows):\n")
        f.write(indent(result_df.to_string(index=False,
                                           formatters={
                                               'P_psia': '{:.2f}'.format,
                                               'Bo_RB_per_STB': '{:.6f}'.format,
                                               'Rs_scf_per_STB': '{:.3f}'.format,
                                               'Bg_RB_per_scf': '{:.6e}'.format,
                                               'muo_cp': '{:.4f}'.format,
                                               'mug_cp': '{:.4f}'.format,
                                               'dNp_STB': '{:.6e}'.format,
                                               'Np_STB': '{:.6e}'.format,
                                               'dGp_scf': '{:.6e}'.format,
                                               'Gp_scf': '{:.6e}'.format,
                                               'Rp_scf_per_STB': '{:.3f}'.format,
                                               'Sg_avg': '{:.5f}'.format,
                                               'RF_fraction': '{:.6f}'.format
                                           }), '  '))
        f.write("\n")
    print(f"Wrote FORC.txt with inputs and full forecast table.")

def make_plots(result_df):
    # Np and Gp vs P
    plt.figure(figsize=(7, 5))
    plt.plot(result_df['P_psia'], result_df['Np_STB'] / 1e6, '-o', label='Np (MMSTB)')
    plt.plot(result_df['P_psia'], result_df['Gp_scf'] / 1e9, '-s', label='Gp (Bscf)')
    plt.gca().invert_xaxis()  # higher P on left
    plt.xlabel('Pressure, psia')
    plt.ylabel('Cumulative')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('NP_GP_vs_P.png', dpi=150)
    plt.close()
    print("Saved NP_GP_vs_P.png")
    
    # Rp vs P
    plt.figure(figsize=(7, 5))
    plt.plot(result_df['P_psia'], result_df['Rp_scf_per_STB'], '-o', label='Rp (scf/STB)')
    plt.gca().invert_xaxis()
    plt.xlabel('Pressure, psia')
    plt.ylabel('Rp, scf/STB')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('RP_vs_P.png', dpi=150)
    plt.close()
    print("Saved RP_vs_P.png")

# ----------------------------
# Main
# ----------------------------
def main():
    """Usage: python forc.py [RESDAT.txt] [PVT.txt]"""
    resdat_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('RESDAT.txt')
    pvt_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('PVT.txt')
    try:
        print(f"Reading {resdat_path} and {pvt_path}...")
        resdat = read_resdat(resdat_path)
        pvt_df = read_pvt(pvt_path)
    except InputError as e:
        sys.exit(f"Input error: {e}")

    print("Running forecast...")
    result_df, info = forecast(resdat, pvt_df)
    write_forc(resdat, pvt_df, result_df, info, path='FORC.txt')
    make_plots(result_df)
    print(f"OOIP N = {info['N_STB'] / 1e6:.3f} MMSTB; Np at {info['Pab_psia']:g} psia = "
          f"{result_df['Np_STB'].iloc[-1] / 1e6:.3f} MMSTB")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    main()
