"""Generalized, diagnostic forward oil-depletion material-balance model."""
from __future__ import annotations

import math
from typing import Any

from .analysis import CaseError, positive
from .pvt import pvt_at_pressure, standing_bo_saturated, standing_pb_from_rsi


def _relperm(sw: float, sg: float, *, sgc: float, sorg: float, nog: float,
             ng: float, kromax: float, krgmax: float) -> tuple[float, float]:
    denom = 1.0 - sw - sorg - sgc
    sg_eff = min(1.0, max(0.0, (sg - sgc) / denom))
    so_eff = min(1.0, max(0.0, (1.0 - sw - sg - sorg) / denom))
    return kromax * so_eff**nog, krgmax * sg_eff**ng


def _schedule(pi: float, pb: float, pmin: float, dp: float) -> list[float]:
    points = [pi]
    while points[-1] - dp > pb:
        points.append(points[-1] - dp)
    if points[-1] != pb:
        points.append(pb)
    while points[-1] - dp > pmin:
        points.append(points[-1] - dp)
    if points[-1] != pmin:
        points.append(pmin)
    return points


def _solve_np_at_step(n: float, np1: float, gp1: float, rp: float, pvt: dict[str, float],
                      c_hc: float) -> tuple[float, float]:
    """Solve the endpoint hydrocarbon-volume equation for Np and Gp."""
    bo, bg, rs = pvt["bo_rb_per_stb"], pvt["bg_rb_per_scf"], pvt["rs_scf_per_stb"]
    constant_gas = n * (pvt["rsi_scf_per_stb"] if "rsi_scf_per_stb" in pvt else 0.0) - gp1 + rp * np1 - n * rs
    denominator = -bo + bg * (rs - rp)
    if abs(denominator) < 1.0e-14:
        raise CaseError("Forward MBE endpoint equation is singular")
    np2 = (c_hc - n * bo - bg * constant_gas) / denominator
    gp2 = gp1 + rp * (np2 - np1)
    return np2, gp2


def forecast_oil(case: dict[str, Any]) -> dict[str, Any]:
    """Forecast cumulative oil/gas as pressure declines in a closed tank.

    Supported drive is solution-gas drive only: no gas cap, aquifer, injection,
    rock expansion, or time forecast.  The producing GOR below Pb is an
    approximate fractional-flow/relative-permeability estimate.
    """
    if case.get("schema_version") != 1 or case.get("mode") != "oil_forward":
        raise CaseError("oil_forward requires schema_version 1 and mode oil_forward")
    initial = case.get("initial")
    forecast = case.get("forecast")
    if not isinstance(initial, dict) or not isinstance(forecast, dict):
        raise CaseError("oil_forward requires initial and forecast objects")
    pi = positive(initial.get("initial_pressure_psia"), "initial.initial_pressure_psia")
    pmin = positive(forecast.get("minimum_pressure_psia"), "forecast.minimum_pressure_psia")
    dp = positive(forecast.get("pressure_step_psi"), "forecast.pressure_step_psi")
    api = positive(initial.get("api"), "initial.api")
    gamma_g = positive(initial.get("gas_specific_gravity"), "initial.gas_specific_gravity")
    tf = positive(initial.get("temperature_f"), "initial.temperature_f")
    rsi = positive(initial.get("rsi_scf_per_stb"), "initial.rsi_scf_per_stb", strict=False)
    c_oa = positive(initial.get("oil_compressibility_per_psi"), "initial.oil_compressibility_per_psi", strict=False)
    swi = positive(initial.get("water_saturation"), "initial.water_saturation", strict=False)
    if not 0.0 <= swi < 1.0:
        raise CaseError("initial.water_saturation must be in [0, 1)")
    if not pi > pmin:
        raise CaseError("initial pressure must exceed minimum pressure")
    gamma_o = 141.5 / (api + 131.5)
    pb_calc = standing_pb_from_rsi(api, gamma_g, tf, rsi)
    if not pmin < pb_calc < pi:
        raise CaseError("computed bubble point must lie between initial and minimum pressure")
    if "bubble_point_psia" in initial:
        pb_in = positive(initial["bubble_point_psia"], "initial.bubble_point_psia")
        if abs(pb_in - pb_calc) / pb_calc > 0.02:
            raise CaseError("input bubble point disagrees with Standing correlation by >2%")
    bo_b = standing_bo_saturated(rsi, tf, gamma_g, gamma_o)
    pvi = initial.get("pore_volume_rb")
    if pvi is None:
        area = positive(initial.get("area_acres"), "initial.area_acres")
        height = positive(initial.get("height_ft"), "initial.height_ft")
        phi = positive(initial.get("porosity"), "initial.porosity", strict=False)
        pvi = area * height * 7758.0 * phi
    pvi = positive(pvi, "initial.pore_volume_rb")
    c_hc = pvi * (1.0 - swi)
    bo_i = bo_b * math.exp(-c_oa * (pi - pb_calc))
    n = c_hc / bo_i
    if n <= 0.0:
        raise CaseError("computed OOIP is not positive")
    rel = {"sgc": positive(initial.get("s_gc", 0.05), "s_gc", strict=False),
           "sorg": positive(initial.get("s_org", 0.05), "s_org", strict=False),
           "nog": positive(initial.get("n_og", 2.5), "n_og"),
           "ng": positive(initial.get("n_g", 2.5), "n_g"),
           "kromax": positive(initial.get("kro_max", 0.8), "kro_max", strict=False),
           "krgmax": positive(initial.get("krg_max", 0.6), "krg_max", strict=False)}
    if swi + rel["sgc"] + rel["sorg"] >= 1.0:
        raise CaseError("water, connate gas, and residual oil saturations leave no mobile interval")

    pressures = _schedule(pi, pb_calc, pmin, dp)
    rows: list[dict[str, float]] = []
    np1 = gp1 = 0.0
    previous_pvt = None
    for step, (p1, p2) in enumerate(zip(pressures, pressures[1:]), start=1):
        pvt = pvt_at_pressure(p2, pb_calc, rsi=rsi, bo_b=bo_b, api=api,
                              gamma_g=gamma_g, temperature_f=tf,
                              oil_compressibility_per_psi=c_oa, gamma_o=gamma_o)
        pvt["rsi_scf_per_stb"] = rsi
        if p1 >= pb_calc and p2 >= pb_calc:
            rp = rsi
        else:
            pvt1 = previous_pvt or pvt_at_pressure(p1, pb_calc, rsi=rsi, bo_b=bo_b,
                                                   api=api, gamma_g=gamma_g, temperature_f=tf,
                                                   oil_compressibility_per_psi=c_oa, gamma_o=gamma_o)
            pvt1["rsi_scf_per_stb"] = rsi
            rp = 0.5 * (pvt1["rs_scf_per_stb"] + pvt["rs_scf_per_stb"])
            for _ in range(60):
                np2, _ = _solve_np_at_step(n, np1, gp1, rp, pvt, c_hc)
                gas_inventory = n * rsi - (gp1 + rp * (np2 - np1)) - (n - np2) * pvt["rs_scf_per_stb"]
                sg = gas_inventory * pvt["bg_rb_per_scf"] / pvi
                kro, krg = _relperm(swi, sg, **rel)
                lo = kro / max(pvt["mu_o_cp"], 1.0e-12)
                lg = krg / max(pvt["mu_g_cp"], 1.0e-12)
                fg = lg / (lo + lg) if lo + lg else 0.0
                fg = min(0.98, max(0.0, fg))
                rp_new = 0.5 * (pvt1["rs_scf_per_stb"] + pvt["rs_scf_per_stb"]) + (0.5 * (pvt1["bo_rb_per_stb"] + pvt["bo_rb_per_stb"]) / (0.5 * (pvt1["bg_rb_per_scf"] + pvt["bg_rb_per_scf"]))) * fg / (1.0 - fg)
                if abs(rp_new - rp) < 1.0e-8:
                    rp = rp_new
                    break
                rp = 0.5 * rp + 0.5 * rp_new
            else:
                raise CaseError(f"producing GOR iteration did not converge at {p2:g} psia")
        np2, gp2 = _solve_np_at_step(n, np1, gp1, rp, pvt, c_hc)
        # Above Pb the model produces only dissolved gas.  Set that known
        # phase inventory explicitly instead of magnifying cancellation error
        # from subtracting two O(1e10) scf quantities.
        gas_inventory = 0.0 if p1 >= pb_calc and p2 >= pb_calc else n * rsi - gp2 - (n - np2) * pvt["rs_scf_per_stb"]
        oil_volume = (n - np2) * pvt["bo_rb_per_stb"]
        gas_volume = gas_inventory * pvt["bg_rb_per_scf"]
        residual = oil_volume + gas_volume - c_hc
        scale = max(c_hc, 1.0)
        if (np2 < np1 - 1.0e-7 or gp2 < gp1 - 1.0e-7 or
                gas_inventory < -1.0e-7 or abs(residual) / scale > 1.0e-9):
            raise CaseError(f"material-conservation diagnostic failed at {p2:g} psia")
        rows.append({"step": step, "pressure_psia": p2, "np_stb": np2, "gp_scf": gp2,
                     "incremental_np_stb": np2 - np1, "incremental_gp_scf": gp2 - gp1,
                     "producing_gor_scf_per_stb": rp, **pvt,
                     "free_gas_inventory_scf": gas_inventory, "oil_volume_rb": oil_volume,
                     "gas_volume_rb": gas_volume, "conservation_residual_rb": residual,
                     "gas_saturation": gas_volume / pvi})
        np1, gp1, previous_pvt = np2, gp2, pvt
    return {"mode": "oil_forward", "case_name": str(case.get("case_name", "Oil Forward Case")),
            "summary": {"ooip_stb": n, "ooip_mmstb": n / 1.0e6,
                        "computed_bubble_point_psia": pb_calc, "initial_bo_rb_per_stb": bo_i,
                        "hydrocarbon_pore_volume_rb": c_hc, "max_abs_conservation_residual_rb": max(abs(r["conservation_residual_rb"]) for r in rows),
                        "last_oil_recovery_factor": rows[-1]["np_stb"] / n},
            "rows": rows,
            "notes": ["Closed-tank solution-gas drive only; no gas cap, aquifer, injection, or time forecast.",
                      "DAK z-factor and Standing Rs/Pb/Bo correlations are used in documented units.",
                      "Below Pb, producing GOR uses approximate relative permeability and the explicitly labeled placeholder oil viscosity.",
                      "Each step solves and reports oil/gas volume conservation; results are corrected validated values, not legacy output."]}
