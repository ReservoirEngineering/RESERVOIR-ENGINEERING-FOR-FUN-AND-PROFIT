"""Pot-aquifer water influx: We = (c_w + c_f) * W * (p_i - p).

W is the aquifer pore volume, f * pi * (r_e^2 - r_R^2) * h * phi / 5.615 RB,
with f = theta/360 the fraction of a full circle that the aquifer covers.
A pot aquifer responds instantly to the boundary pressure, so it suits small
aquifers; larger ones need van Everdingen-Hurst, Fetkovich or Carter-Tracy.

Usage (from this folder):  python pot.py [pot_input.txt]
The boundary pressure is a linear decline (dp_dt, t_end) or a measured table
named by pressure_file (columns t_days p_psia).
Writes pot_output.txt and pot_aquifer.png.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table, write_table  # noqa: E402

SPEC = {
    'p_i': Param('initial boundary pressure, psia', min=0),
    'phi': Param('aquifer porosity, fraction', min=0, max=1),
    'r_R': Param('reservoir radius, ft', min=0),
    'r_e': Param('aquifer outer radius, ft', min=0),
    'h_aq': Param('aquifer thickness, ft', min=0),
    'theta': Param('encroachment angle, degrees', 360.0, min=0, max=360),
    'c_f': Param('aquifer rock compressibility, 1/psi', min=0),
    'c_w': Param('water compressibility, 1/psi', min=0),
    'dp_dt': Param('linear pressure decline rate, psi/day', 0.0, min=0),
    't_end': Param('length of the linear decline, days', 0.0, min=0),
    'pressure_file': Param('table of t_days and p_psia (replaces dp_dt, t_end)', '', kind=str),
}


def aquifer_pore_volume(d):
    """Aquifer pore volume, RB."""
    return d['theta'] / 360.0 * np.pi * (d['r_e'] ** 2 - d['r_R'] ** 2) * d['h_aq'] * d['phi'] / 5.615


def pot_influx(d, p):
    """Cumulative influx We (RB) for boundary pressures p."""
    return (d['c_w'] + d['c_f']) * aquifer_pore_volume(d) * (d['p_i'] - np.asarray(p))


def pressure_history(d, folder):
    if d['pressure_file']:
        tab = read_table(Path(folder) / d['pressure_file'], ['t_days', 'p_psia'])
        return tab['t_days'], tab['p_psia']
    if d['t_end'] <= 0:
        raise InputError("pot_input.txt: give t_end > 0 (with dp_dt) or a pressure_file")
    t = np.linspace(0.0, d['t_end'], 201)
    return t, d['p_i'] - d['dp_dt'] * t


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('pot_input.txt')
    try:
        d = read_parameters(path, SPEC)
        if d['r_e'] <= d['r_R']:
            raise InputError(f"{path.name}: r_e must be larger than r_R")
        t, p = pressure_history(d, path.parent)
    except InputError as e:
        sys.exit(f"Input error: {e}")

    W = aquifer_pore_volume(d)
    We = pot_influx(d, p)
    print(f"Aquifer pore volume W = {W:.4e} RB ({W / 1e6:.3f} MMRB)")
    print(f"Total compressibility c_w + c_f = {d['c_w'] + d['c_f']:.3e} 1/psi")
    print(f"Influx at {t[-1]:g} days: We = {We[-1] / 1e6:.4f} MMRB "
          f"(pressure drop {d['p_i'] - p[-1]:.1f} psi)")

    write_table('pot_output.txt', {'t_days': t, 'p_psia': p, 'dp_psi': d['p_i'] - p, 'We_RB': We},
                {'t_days': '{:.2f}', 'p_psia': '{:.2f}', 'dp_psi': '{:.2f}', 'We_RB': '{:.6e}'},
                comment=f"Pot aquifer influx from pot.py; W = {W:.6e} RB")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(t, p, 'b-', lw=2, label='Boundary pressure')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Pressure (psia)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(t, We / 1e6, 'r-', lw=2, label='Cumulative influx')
    ax2.set_ylabel('Cumulative water influx (MMRB)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax1.set_title('Pot aquifer water influx')
    fig.tight_layout()
    fig.savefig('pot_aquifer.png', dpi=150)
    print("Wrote pot_output.txt and pot_aquifer.png")


if __name__ == '__main__':
    main()
