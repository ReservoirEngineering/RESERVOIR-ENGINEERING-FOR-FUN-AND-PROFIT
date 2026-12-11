import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from textwrap import indent

# ----------------------------
# Parsing helpers
# ----------------------------
def read_resdat_markdown_table(path):
    """
    Read RESDAT.txt as a simple key value file.
    Supports formats:
    - key value (space-separated)
    - key|value (pipe-separated)
    - key = value (equals-separated)
    Returns dict with float conversion where possible.
    """
    cfg = {}
    with open(path, 'r') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            
            # Try pipe separator first
            if '|' in s:
                parts = [p.strip() for p in s.split('|')]
                if len(parts) >= 2:
                    key, val = parts[0], parts[1]
                else:
                    continue
            # Try equals separator
            elif '=' in s:
                parts = [p.strip() for p in s.split('=')]
                if len(parts) >= 2:
                    key, val = parts[0], parts[1]
                else:
                    continue
            # Try space separator (your current format)
            else:
                parts = s.split()
                if len(parts) >= 2:
                    key, val = parts[0], parts[1]
                else:
                    continue
            
            # convert to float if possible
            try:
                v = float(val)
            except ValueError:
                v = val
            cfg[key] = v
            print(f"  Parsed: {key} = {v}")
    
    return cfg

def read_pvt(path):
    """
    PVT.txt must contain columns (header names case-sensitive):
    P, Rs, Bo, mu_o, Z, Bg, mu_g
    """
    df = pd.read_csv(path, sep=None, engine='python', comment='#')
    required = ['P', 'Rs', 'Bo', 'mu_o', 'Z', 'Bg', 'mu_g']
    for c in required:
        if c not in df.columns:
            print(f"Available columns: {list(df.columns)}")
            raise ValueError(f"PVT.txt missing column: {c}")
    df = df.sort_values('P').reset_index(drop=True)
    return df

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
    # Extract key inputs with better error messages
    try:
        Pi = float(resdat.get('P_i'))
        Pb = float(resdat.get('P_b'))
        Pab = float(resdat.get('P_ab'))
        A = float(resdat.get('A'))
        h = float(resdat.get('h'))
        phi = float(resdat.get('phi'))
        Swi = float(resdat.get('Swi'))
    except TypeError as e:
        print("\nMissing required parameters in RESDAT.txt:")
        print(f"  P_i: {resdat.get('P_i')}")
        print(f"  P_b: {resdat.get('P_b')}")
        print(f"  P_ab: {resdat.get('P_ab')}")
        print(f"  A: {resdat.get('A')}")
        print(f"  h: {resdat.get('h')}")
        print(f"  phi: {resdat.get('phi')}")
        print(f"  Swi: {resdat.get('Swi')}")
        raise
    
    Rsi_from_res = float(resdat.get('R_si')) if 'R_si' in resdat else None
    
    # Relperm params
    Sgc = float(resdat.get('Sgc', 0.05))
    Sorg = float(resdat.get('Sorg', 0.0))
    n_og = float(resdat.get('n_og', 2.0))
    n_g = float(resdat.get('n_g', 2.0))
    # Endpoints: oil endpoint (kro_end) default 1.0 if not provided
    kro_end = float(resdat.get('KROMAX', 1.0))
    # Gas endpoint: prefer KRGMAX, else kRGMAX, default 0.8
    krg_end = float(resdat.get('KRGMAX', resdat.get('kRGMAX', 0.8)))
    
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
    if Rsi_from_res is not None and abs(Rsi_from_res - Rsi) > 1e-6:
        rsi_note = f"Note: R_si from RESDAT={Rsi_from_res:.6g} differs from PVT Rs(Pi)={Rsi:.6g}. Using PVT value."
    
    # OIP (STB)
    N = 7758.0 * A * h * phi * (1.0 - Swi) / max(Boi, 1e-12)
    
    # Hydrocarbon pore volume (constant; no compressibility)
    Hp = N * Boi  # RB
    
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
        
        # Above bubblepoint (or at/above within small tol)
        if Pi >= Pb and p >= Pb - 1e-9:
            # Constant GOR (Rp = Rsi), Sg = 0
            Rp = Rsi
            # Material balance above bubblepoint (no free gas, rock and water
            # expansion neglected): Np*Bo = N*(Bo - Boi)
            Np = (N * (Bo - Boi)) / max(Bo, 1e-12)
            Gp = Rp * Np
            Sg_avg = 0.0
        else:
            # Below the bubble point: Tarner-type step from the previous pressure.
            # Gas produced in the step is the average instantaneous GOR times the oil
            # produced in the step:  Gp = Gp_prev + 0.5*(R_prev + R)*(Np - Np_prev).
            # MBE (no gas cap, no influx):  Np*(Bo - Rs*Bg) + Gp*Bg = N*Eo,
            #   Eo = (Bo - Boi) + (Rsi - Rs)*Bg.
            # The instantaneous GOR R = Rs + (krg/kro)(muo/mug)(Bo/Bg) depends on Sg,
            # and Sg on Np, so R is found by relaxed iteration.
            Eo = (Bo - Boi) + (Rsi - Rs) * Bg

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
        'Sgc': Sgc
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
    resdat_path = Path('RESDAT.txt')
    pvt_path = Path('PVT.txt')
    
    if not resdat_path.exists():
        raise FileNotFoundError("RESDAT.txt not found.")
    if not pvt_path.exists():
        raise FileNotFoundError("PVT.txt not found.")
    
    print("Reading RESDAT.txt...")
    resdat = read_resdat_markdown_table(resdat_path)
    
    print("\nReading PVT.txt...")
    pvt_df = read_pvt(pvt_path)
    
    print("\nRunning forecast...")
    result_df, info = forecast(resdat, pvt_df)
    
    print("\nWriting results...")
    write_forc(resdat, pvt_df, result_df, info, path='FORC.txt')
    
    print("\nGenerating plots...")
    make_plots(result_df)
    
    print("\n✓ All complete!")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)