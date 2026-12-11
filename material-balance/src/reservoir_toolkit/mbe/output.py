"""CSV and optionally figure export; no physics implemented here."""
from pathlib import Path
import csv, json
from typing import Any


def export(result:dict[str,Any],out_dir:str|Path,with_plots:bool=True)->dict[str,Path]:
    p=Path(out_dir);p.mkdir(parents=True,exist_ok=True)
    summary=p/'summary.json';csvfile=p/'calculations.csv'
    summary.write_text(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2)+'\n',encoding='utf8')
    rows=result['rows']
    with csvfile.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)
    paths={'summary':summary,'csv':csvfile}
    if with_plots:
        try:import matplotlib
        except ImportError as exc:raise RuntimeError("To export graphs install matplotlib: pip install -e '.[plots]'; or pass --no-plots") from exc
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,6))
        if result['mode']=='gas_volumetric':
            x=[r['gp_mmscf'] for r in rows];y=[r['p_over_z_psia'] for r in rows]
            ax.scatter(x,y,label='Measured p/z')
            ax.plot(x,[r['fitted_p_over_z_psia'] for r in rows],label='Fitted linear MBE')
            ax.set(xlabel='Cumulative gas, Gp (MMscf)',ylabel='Pressure divided by z (psia)',title='Volumetric dry-gas material balance')
        else:
            if result['mode']=='oil_forward':
                x=[r['pressure_psia'] for r in rows]
                ax.plot(x,[r['np_stb']/1e6 for r in rows],label='Np (MMSTB)')
                ax.invert_xaxis()
                ax.set(xlabel='Pressure (psia)',ylabel='Cumulative oil (MMSTB)',title='Validated forward oil depletion')
            else:
                x=[r['eo_rb_per_stb'] for r in rows];y=[r['f_rb'] for r in rows]
                ax.scatter(x,y,label='Observed F and Eo')
                ax.plot(sorted(x),[result['summary']['ooip_stb']*a for a in sorted(x)],label='MBE fit through origin')
                ax.set(xlabel='Oil expansion, Eo (RB/STB)',ylabel='Underground withdrawal, F (RB)',title='Oil material balance (no cap or influx)')
        ax.legend();ax.grid(True,alpha=.3);fig.tight_layout()
        img=p/'diagnostic.png';fig.savefig(img,dpi=150);plt.close(fig)
        paths['plot']=img
    return paths
