"""Small, dependency-free MBE history analyzers.

These are physically limited inverse models, not the legacy oil-depletion forecast.
All units are explicit in JSON key names; see docs/ENGINEERING_SCOPE.md.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import math


class CaseError(ValueError):
    """Invalid case data or unsupported model assumptions."""


def finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise CaseError(f"{field} must be a finite number")
    return float(value)


def positive(value: Any, field: str, strict: bool = True) -> float:
    x = finite_number(value, field)
    if (strict and x <= 0) or (not strict and x < 0):
        raise CaseError(f"{field} must be {'> 0' if strict else '>= 0'}")
    return x


def linear_fit(x: list[float], y: list[float], through_origin: bool = False):
    if len(x) != len(y) or len(x) < 2:
        raise CaseError("Need at least 2 valid observations")
    if through_origin:
        xx = sum(a*a for a in x)
        if xx <= 0: raise CaseError("Cannot fit zero-variation inputs")
        slope = sum(a*b for a, b in zip(x,y)) / xx
        intercept = 0.0
    else:
        xm, ym = sum(x)/len(x),sum(y)/len(y)
        xx = sum((a-xm)**2 for a in x)
        if xx <= 0: raise CaseError("Need at least 2 distinct x values")
        slope = sum((a-xm)*(b-ym) for a,b in zip(x,y))/xx
        intercept = ym - slope*xm
    residuals = [b - (intercept+slope*a) for a,b in zip(x,y)]
    sse = sum(r*r for r in residuals)
    ym=sum(y)/len(y)
    sst=sum((b-ym)**2 for b in y)
    r2 = 1 - sse/sst if sst else (1.0 if sse < 1e-15 else float('nan'))
    return slope, intercept, r2, residuals


def analyze_gas(case: dict[str,Any]) -> dict[str,Any]:
    """Fit dry-gas volumetric MBE p/z = a + b*Gp (Gp in MMscf)."""
    obs=case.get('observations')
    if not isinstance(obs,list) or len(obs)<2:
        raise CaseError('Gas history requires >=2 observations')
    rows=[]
    for i,r in enumerate(obs):
        if not isinstance(r,dict): raise CaseError(f'observations[{i}] must be an object')
        p=positive(r.get('pressure_psia'), f'row {i} pressure_psia')
        z=positive(r.get('z_factor'), f'row {i} z_factor')
        gp=positive(r.get('gp_mmscf'),f'row {i} gp_mmscf',strict=False)
        rows.append({'pressure_psia':p,'z_factor':z,'gp_mmscf':gp,'p_over_z_psia':p/z})
    if any(rows[i+1]['gp_mmscf']<=rows[i]['gp_mmscf'] for i in range(len(rows)-1)):
        raise CaseError('Cumulative gas production must strictly increase across gas observations')
    xs=[r['gp_mmscf'] for r in rows]; ys=[r['p_over_z_psia'] for r in rows]
    slope, intercept,r2,residuals=linear_fit(xs,ys)
    if slope>=0 or intercept<=0: raise CaseError('Nonphysical p/z trend: expected negative slope and positive intercept')
    g_mm = -intercept/slope
    if g_mm < max(xs): raise CaseError('Estimated OGIP lower than measured cumulative production')
    for r,err in zip(rows,residuals):
        r['fitted_p_over_z_psia']=intercept+slope*r['gp_mmscf']
        r['residual_psia']=err
        r['recovery_fraction']=r['gp_mmscf']/g_mm
    return {'mode':'gas_volumetric','case_name':str(case.get('case_name','Gas Case')),
            'summary':{'ogip_mmscf':g_mm,'ogip_bscf':g_mm/1000,'slope_psi_per_mmscf':slope,'intercept_psia':intercept,'r_squared':r2,'last_recovery_factor':rows[-1]['recovery_fraction']},
            'rows':rows,'notes':['Dry-gas closed volumetric p/z fit; z supplied by user.','Ordinary least squares with fitted intercept; check reservoir assumptions and residuals.']}


def analyze_oil(case:dict[str,Any]) ->dict[str,Any]:
    """Estimate oil N from no-cap/no-influx F=N*Eo history."""
    init=case.get('initial')
    if not isinstance(init,dict): raise CaseError('Oil history requires initial object')
    boi=positive(init.get('boi_rb_per_stb'),'boi_rb_per_stb')
    rsi=positive(init.get('rsi_scf_per_stb'),'rsi_scf_per_stb',strict=False)
    obs=case.get('observations')
    if not isinstance(obs,list) or len(obs)<2:raise CaseError('Oil history requires >=2 observations')
    rows=[]
    for i,r in enumerate(obs):
        if not isinstance(r,dict):raise CaseError(f'observations[{i}] must be an object')
        p=positive(r.get('pressure_psia'),f'row {i} pressure_psia')
        np_=positive(r.get('np_stb'),f'row {i} np_stb',strict=False)
        gp=positive(r.get('gp_scf'),f'row {i} gp_scf',strict=False)
        wp=positive(r.get('wp_stb',0),f'row {i} wp_stb',strict=False)
        bo=positive(r.get('bo_rb_per_stb'),f'row {i} bo_rb_per_stb')
        rs=positive(r.get('rs_scf_per_stb'),f'row {i} rs_scf_per_stb',strict=False)
        bg=positive(r.get('bg_rb_per_scf'),f'row {i} bg_rb_per_scf')
        bw=positive(r.get('bw_rb_per_stb',1),f'row {i} bw_rb_per_stb')
        if np_==0 and gp>0:raise CaseError(f'row {i}: cumulative gas without cumulative oil; unsupported no-free-gas starting condition')
        rp=gp/np_ if np_ else 0
        f=np_*(bo+(rp-rs)*bg)+wp*bw
        eo=(bo-boi)+(rsi-rs)*bg
        if f< -1e-8:raise CaseError(f'row {i}: negative underground withdrawal F')
        if eo< -1e-8:raise CaseError(f'row {i}: negative expansion Eo; verify PVT data and model assumptions')
        if eo<=1e-12 and f>1e-7:raise CaseError(f'row {i}: F > 0 with zero Eo; unsupported assumptions')
        rows.append({'pressure_psia':p,'np_stb':np_,'gp_scf':gp,'wp_stb':wp,'rp_scf_per_stb':rp,'bo_rb_per_stb':bo,'rs_scf_per_stb':rs,'bg_rb_per_scf':bg,'bw_rb_per_stb':bw,'f_rb':f,'eo_rb_per_stb':eo,'n_stb_single_point':f/eo if eo>1e-12 else None})
    if any(rows[i+1]['np_stb']<rows[i]['np_stb'] or rows[i+1]['gp_scf']<rows[i]['gp_scf'] for i in range(len(rows)-1)):
        raise CaseError('Cumulative produced oil and gas cannot decrease')
    active=[r for r in rows if r['eo_rb_per_stb']>1e-12]
    if len(active)<2: raise CaseError('Need >=2 observations with nonzero positive Eo')
    xs=[r['eo_rb_per_stb'] for r in active];ys=[r['f_rb'] for r in active]
    n,_,r2,resid=linear_fit(xs,ys,through_origin=True)
    if n<=0:raise CaseError('Invalid nonpositive OOIP estimate')
    for r in rows:
        r['f_fitted_rb']=n*r['eo_rb_per_stb']
        r['f_residual_rb']=r['f_rb']-r['f_fitted_rb']
        r['recovery_fraction']=r['np_stb']/n
    return {'mode':'oil_simple','case_name':str(case.get('case_name','Oil Case')),
            'summary':{'ooip_stb':n,'ooip_mmstb':n/1e6,'r_squared':r2,'max_abs_balance_residual_rb':max(abs(r['f_residual_rb']) for r in rows),'last_oil_recovery_factor':rows[-1]['recovery_fraction']},
            'rows':rows,'notes':['Oil history: no initial gas cap, no aquifer or injection, negligible formation/connate-water expansion.','Uses supplied PVT state; NOT the professor’s forward depletion forecast.','Regression is F vs Eo constrained through origin.']}


def analyze(case:dict[str,Any])->dict[str,Any]:
    if case.get('schema_version')!=1:
        raise CaseError('schema_version must equal 1')
    mode=case.get('mode')
    if mode=='gas_volumetric':return analyze_gas(case)
    if mode=='oil_simple':return analyze_oil(case)
    if mode=='oil_forward':
        from .forward import forecast_oil
        return forecast_oil(case)
    raise CaseError(f'Unsupported MBE mode: {mode!r}; choose gas_volumetric, oil_simple, or oil_forward')
