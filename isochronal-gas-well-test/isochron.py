#!/usr/bin/env python3
"""Generalized isochronal gas-well test simulator and deliverability analyzer.

The program extends the original isochron.py workflow while preserving its
pressure-pseudopressure superposition equation and backpressure deliverability
method. See README.md in this folder for how to run it.

Python >= 3.10; dependencies: numpy, scipy, matplotlib.

Run:
    python isochron.py --legacy isochron.dat --pvt ../pvt-and-fluid-properties/muz.dat
    python isochron.py --config my_case.json

This is an educational radial-flow model, not a full well-test interpretation
package or a substitute for a validated reservoir simulator.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a desktop/display.
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.stats import linregress

LOG = logging.getLogger("isochronal")


@dataclass(frozen=True)
class Reservoir:
    """Field-unit parameters; pressure values must be absolute (psia)."""
    initial_pressure_psia: float
    permeability_md: float
    net_pay_ft: float
    porosity: float
    water_saturation: float
    temperature_f: float
    skin: float
    wellbore_radius_ft: float
    drainage_radius_ft: float | None = None  # Input metadata; unused by IARF solution.
    water_compressibility_psi_inv: float = 0.0
    formation_compressibility_psi_inv: float = 0.0

    @property
    def temperature_r(self) -> float:
        return self.temperature_f + 459.67

    @property
    def gas_saturation(self) -> float:
        return 1.0 - self.water_saturation

    def validate(self) -> None:
        for name in ("initial_pressure_psia", "permeability_md", "net_pay_ft", "wellbore_radius_ft"):
            if getattr(self, name) <= 0:
                raise ValueError(f"reservoir.{name} must be positive")
        if not 0 < self.porosity <= 1:
            raise ValueError("reservoir.porosity must be in (0, 1]")
        if not 0 <= self.water_saturation < 1:
            raise ValueError("reservoir.water_saturation must be in [0, 1)")
        if self.temperature_r <= 0:
            raise ValueError("reservoir.temperature_f is below absolute zero")
        if self.drainage_radius_ft is not None and self.drainage_radius_ft <= self.wellbore_radius_ft:
            raise ValueError("drainage_radius_ft must exceed wellbore_radius_ft")
        if self.water_compressibility_psi_inv < 0 or self.formation_compressibility_psi_inv < 0:
            raise ValueError("water and formation compressibilities cannot be negative")
        if not all(math.isfinite(v) for v in asdict(self).values() if v is not None):
            raise ValueError("reservoir values must be finite")


@dataclass(frozen=True)
class Stage:
    """One constant-rate interval; stages run continuously in listed order.

    role:
      'isochronal': end-of-stage point contributes to the slope regression
      'extended':  end-of-stage point anchors stabilized C (exactly one needed)
      'shutin':    zero-rate stage, excluded from deliverability fitting
      'other':     any other rate interval, excluded from fitting
    """
    name: str
    duration_hr: float
    rate_mscfd: float
    role: Literal["isochronal", "extended", "shutin", "other"] = "other"

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("every stage needs a name")
        if not math.isfinite(self.duration_hr) or self.duration_hr <= 0:
            raise ValueError(f"stage {self.name!r}: duration_hr must be positive")
        if not math.isfinite(self.rate_mscfd) or self.rate_mscfd < 0:
            raise ValueError(f"stage {self.name!r}: rate_mscfd must be nonnegative")
        if self.role not in ("isochronal", "extended", "shutin", "other"):
            raise ValueError(f"stage {self.name!r}: unrecognized role {self.role!r}")
        if self.role == "shutin" and self.rate_mscfd != 0:
            raise ValueError(f"stage {self.name!r}: a shut-in must have zero rate")
        if self.role in ("isochronal", "extended") and self.rate_mscfd <= 0:
            raise ValueError(f"stage {self.name!r}: a deliverability stage must have positive rate")


@dataclass(frozen=True)
class Settings:
    """Numerical and reporting controls.

    pressure_out_of_range: 'error' (recommended) or 'clip' with a warning.
    earliest_time_hr: avoids evaluating the invalid logarithmic approximation
       extremely soon after *a rate change*. This is NOT a wellbore-storage model.
       If samples fall earlier, they are flagged as outside model validity.
    """
    time_step_hr: float = 0.1
    pvt_grid_points: int = 5000
    atmospheric_pressure_psia: float = 14.7
    pressure_out_of_range: Literal["error", "clip"] = "error"
    earliest_time_hr: float = 0.01
    min_dimensionless_time: float = 25.0
    save_plots: bool = True

    def validate(self) -> None:
        if self.time_step_hr <= 0 or not math.isfinite(self.time_step_hr):
            raise ValueError("settings.time_step_hr must be positive")
        if self.pvt_grid_points < 100:
            raise ValueError("settings.pvt_grid_points must be >= 100")
        if self.atmospheric_pressure_psia < 0:
            raise ValueError("settings.atmospheric_pressure_psia must be >= 0")
        if self.earliest_time_hr < 0 or self.min_dimensionless_time < 0:
            raise ValueError("earliest_time_hr and min_dimensionless_time must be nonnegative")
        if self.pressure_out_of_range not in ("error", "clip"):
            raise ValueError("pressure_out_of_range must be 'error' or 'clip'")


@dataclass(frozen=True)
class Interval:
    stage: Stage
    start_hr: float
    end_hr: float


@dataclass
class PVT:
    pressure_psia: np.ndarray
    z_factor: np.ndarray
    viscosity_cp: np.ndarray

    @classmethod
    def constant_properties(cls, initial_pressure_psia: float, *, z_factor: float,
                            viscosity_cp: float, minimum_pressure_psia: float = 0.1,
                            maximum_pressure_psia: float | None = None) -> PVT:
        """Construct an explicitly ASSUMED constant-Z, constant-viscosity gas model.

        This is a sensitivity/scenario model, NOT reconstructed PVT data.
        For constant Z, gas compressibility is 1/p, and pseudopressure is
        (p²-p_min²)/(mu*Z). At low pressure the real-gas assumption often fails.

        The pressure domain must include initial pressure and the AOF pressure
        used for extrapolation; AOF itself is empirical and is not simulated.
        """
        if not math.isfinite(z_factor) or z_factor <= 0:
            raise ValueError("assumed z_factor must be finite and positive")
        if not math.isfinite(viscosity_cp) or viscosity_cp <= 0:
            raise ValueError("assumed viscosity_cp must be finite and positive")
        if initial_pressure_psia <= 0 or minimum_pressure_psia <= 0:
            raise ValueError("pressure must be positive")
        upper = maximum_pressure_psia or initial_pressure_psia * 1.2
        if upper < initial_pressure_psia or minimum_pressure_psia >= initial_pressure_psia:
            raise ValueError("assumed property range must encompass initial pressure")
        result = cls(np.array([minimum_pressure_psia, float(upper)]),
                     np.array([z_factor, z_factor]),
                     np.array([viscosity_cp, viscosity_cp]))
        result.validate()
        return result

    @classmethod
    def from_file(cls, filename: str | Path) -> PVT:
        """Read whitespace/CSV columns: pressure_psia, z_factor, viscosity_cp.

        Blank lines and lines beginning '#' are ignored. A single header row
        is permitted; no other metadata or pressure-unit conversion is assumed.
        """
        path = Path(filename)
        rows: list[list[float]] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            cells = line.replace(",", " ").split()
            try:
                numbers = [float(cell) for cell in cells]
            except ValueError:
                if not rows and any(c.isalpha() for c in line):
                    continue  # Optional one-line header.
                raise ValueError(f"{path}:{line_number}: expected three numeric columns") from None
            if len(numbers) != 3:
                raise ValueError(f"{path}:{line_number}: expected three columns, got {len(numbers)}")
            rows.append(numbers)
        if len(rows) < 2:
            raise ValueError("PVT file must have at least two data rows")
        arr = np.asarray(rows, dtype=float)
        pvt = cls(arr[:, 0], arr[:, 1], arr[:, 2])
        pvt.validate()
        return pvt

    def validate(self) -> None:
        p, z, mu = self.pressure_psia, self.z_factor, self.viscosity_cp
        if any(v.ndim != 1 or len(v) != len(p) for v in (p, z, mu)):
            raise ValueError("PVT columns must have the same one-dimensional length")
        if len(p) < 2 or not (np.isfinite(p).all() and np.isfinite(z).all() and np.isfinite(mu).all()):
            raise ValueError("PVT must contain >=2 rows of finite numeric data")
        if (p <= 0).any() or (z <= 0).any() or (mu <= 0).any():
            raise ValueError("PVT pressures, z-factors, and viscosities must be positive")
        if (np.diff(p) <= 0).any():
            raise ValueError("PVT pressures must be strictly increasing without duplicates")


class GasProperties:
    """Interpolated gas properties and monotonic pseudopressure transform.

    The pseudopressure zero is at the minimum supplied PVT pressure. Only
    pseudopressure DIFFERENCES have physical significance in this model.
    """

    def __init__(self, pvt: PVT, grid_points: int):
        self.pvt = pvt
        pvt.validate()
        self.z_of_p = interp1d(pvt.pressure_psia, pvt.z_factor, kind="linear", bounds_error=True)
        self.mu_of_p = interp1d(pvt.pressure_psia, pvt.viscosity_cp, kind="linear", bounds_error=True)
        self.pressure_grid = np.linspace(pvt.pressure_psia[0], pvt.pressure_psia[-1], grid_points)
        integrand = 2.0 * self.pressure_grid / (self.z_of_p(self.pressure_grid) * self.mu_of_p(self.pressure_grid))
        self.pseudopressure_grid = cumulative_trapezoid(integrand, self.pressure_grid, initial=0.0)
        self.m_of_p = interp1d(self.pressure_grid, self.pseudopressure_grid, bounds_error=True)
        self.p_of_m = interp1d(self.pseudopressure_grid, self.pressure_grid, bounds_error=True)

    def compressibility_at(self, pressure_psia: float) -> float:
        """c_g = 1/p - (1/z) dz/dp, with slope of enclosing PVT segment.

        A linearly interpolated z-factor has a piecewise-constant derivative;
        slopes at knots depend on which adjacent segment is chosen. Input
        PVT density matters: coarse PVT can distort c_g and the simulation.
        """
        p = self.pvt.pressure_psia
        z = self.pvt.z_factor
        ix = int(np.clip(np.searchsorted(p, pressure_psia, side="right") - 1, 0, len(p) - 2))
        dz_dp = (z[ix + 1] - z[ix]) / (p[ix + 1] - p[ix])
        return 1.0 / pressure_psia - dz_dp / float(self.z_of_p(pressure_psia))


def generate_isochronal_stages(rates_mscfd: list[float], flow_durations_hr: float | list[float],
                                shutin_durations_hr: float | list[float], *,
                                extended_rate_mscfd: float | None = None,
                                extended_duration_hr: float | None = None,
                                shutin_after_final: bool = False) -> list[Stage]:
    """Convenience builder for flow/shut-in cycles followed by optional extended flow.

    Flow periods may have distinct durations, and successive rate intervals
    need not be separated by shut-in. By default, each NONFINAL flow is followed
    by shut-in. The final isochronal flow transitions directly into extended
    flow, preserving the original script's particular test sequence.
    """
    n = len(rates_mscfd)
    if n < 1:
        raise ValueError("provide at least one isochronal rate")

    def expand(values: float | list[float], count: int, name: str) -> list[float]:
        if isinstance(values, (int, float)):
            return [float(values)] * count
        if len(values) != count:
            raise ValueError(f"{name} must have {count} values")
        return [float(v) for v in values]

    flow = expand(flow_durations_hr, n, "flow_durations_hr")
    shutin_count = n if shutin_after_final else n - 1
    shutin = expand(shutin_durations_hr, shutin_count, "shutin_durations_hr")
    stages: list[Stage] = []
    for i, (rate, duration) in enumerate(zip(rates_mscfd, flow)):
        stages.append(Stage(f"Flow {i+1}", duration, float(rate), "isochronal"))
        if i < shutin_count:
            stages.append(Stage(f"Shut-in {i+1}", shutin[i], 0.0, "shutin"))
    if (extended_rate_mscfd is None) != (extended_duration_hr is None):
        raise ValueError("extended_rate_mscfd and extended_duration_hr must be supplied together")
    if extended_rate_mscfd is not None:
        stages.append(Stage("Extended flow", float(extended_duration_hr), float(extended_rate_mscfd), "extended"))
    for stage in stages:
        stage.validate()
    return stages


def load_legacy(path: str | Path) -> tuple[Reservoir, list[Stage]]:
    """Import original 16-value isochron.dat format (one value per line)."""
    values = []
    for raw_line in Path(path).read_text().splitlines():
        raw_line = raw_line.split("#", 1)[0].strip()
        if raw_line:
            values.append(float(raw_line))
    if len(values) != 16:
        raise ValueError(f"legacy isochron.dat needs exactly 16 numbers, got {len(values)}")
    pi, k, h, phi, sw, temp, skin, re, rw, q1, q2, q3, q4, q5, t1, t2 = values
    reservoir = Reservoir(pi, k, h, phi, sw, temp, skin, rw, re)
    stages = generate_isochronal_stages([q1, q2, q3, q4], t1, t1,
                                        extended_rate_mscfd=q5, extended_duration_hr=t2)
    return reservoir, stages


def load_config(path: str | Path) -> tuple[Reservoir, list[Stage], Settings, dict]:
    """Load JSON with 'reservoir', 'pvt_file', optional 'settings', and a test definition.

    Choose EITHER a 'stages' array OR a 'test' object. Paths are relative to
    the config's location, not the current working directory.
    """
    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    reservoir = Reservoir(**raw["reservoir"])
    settings = Settings(**raw.get("settings", {}))
    if ("stages" in raw) == ("test" in raw):
        raise ValueError("configuration must specify exactly one of 'stages' or 'test'")
    if "stages" in raw:
        stages = [Stage(**stage) for stage in raw["stages"]]
    else:
        test = raw["test"]
        stages = generate_isochronal_stages(
            test["rates_mscfd"], test["flow_durations_hr"],
            test["shutin_durations_hr"],
            extended_rate_mscfd=test.get("extended_rate_mscfd"),
            extended_duration_hr=test.get("extended_duration_hr"),
            shutin_after_final=test.get("shutin_after_final", False),
        )
    if ("pvt_file" in raw) == ("assumed_gas_properties" in raw):
        raise ValueError("specify exactly one of 'pvt_file' or 'assumed_gas_properties'")
    if "pvt_file" in raw:
        gas_source = {"mode": "measured_pvt", "path": (config_path.parent / raw["pvt_file"]).resolve()}
    else:
        props = raw["assumed_gas_properties"]
        if set(props) - {"z_factor", "viscosity_cp", "minimum_pressure_psia", "maximum_pressure_psia"}:
            raise ValueError("unknown assumed_gas_properties fields")
        if "z_factor" not in props or "viscosity_cp" not in props:
            raise ValueError("assumed_gas_properties needs z_factor and viscosity_cp")
        gas_source = {"mode": "assumed_constant", "properties": props}
    return reservoir, stages, settings, gas_source


def compile_schedule(stages: list[Stage]) -> tuple[list[Interval], np.ndarray, np.ndarray]:
    """Convert intervals into (event time, rate increment) arrays.

    At a boundary, the pressure recorded for the preceding stage is the
    left-hand endpoint (before applying the next rate change).
    """
    if not stages:
        raise ValueError("at least one stage is required")
    events_t, events_dq = [], []
    intervals: list[Interval] = []
    start, previous_rate = 0.0, 0.0
    for stage in stages:
        stage.validate()
        if stage.rate_mscfd != previous_rate:
            events_t.append(start)
            events_dq.append(stage.rate_mscfd - previous_rate)
        end = start + stage.duration_hr
        intervals.append(Interval(stage, start, end))
        start = end
        previous_rate = stage.rate_mscfd
    return intervals, np.asarray(events_t, dtype=float), np.asarray(events_dq, dtype=float)


@dataclass
class Simulation:
    time_hr: np.ndarray
    pressure_psia: np.ndarray
    rate_mscfd: np.ndarray
    pseudopressure: np.ndarray
    validity_warning: np.ndarray
    endpoints: list[dict]
    intervals: list[Interval]
    reservoir: Reservoir
    settings: Settings
    mean_viscosity_cp: float
    gas_compressibility_psi_inv: float
    total_compressibility_psi_inv: float
    dimensionless_time_conversion: float
    warning_count: int = 0
    gas_property_source: str = "not specified"
    clipped_pressure_samples: int = 0


def run_simulation(reservoir: Reservoir, stages: list[Stage], pvt: PVT,
                   settings: Settings | None = None) -> Simulation:
    """Simulate pressure at a user-controlled time grid plus every stage endpoint.

    Uses linear superposition of rate changes in pressure pseudopressure:
      Δm(t) = [1422*T_R/(k*h)] Σ Δq_j [0.5 (ln(t_D,j) + 0.80907) + skin]
      t_D,j = [0.0002637*k/(phi*mu_i*c_t_i*r_w²)] (t-t_j)
    q: Mscf/day; time: hours; k: md; h,r_w: ft; mu: cp; T: Rankine.

    The logarithmic radial-flow asymptote is NOT valid at sufficiently early
    times, near an abrupt step change, or after boundary effects arise. It is
    retained from the original script, and warnings are reported; no invented
    wellbore storage / boundary correction is applied.
    """
    settings = settings or Settings()
    reservoir.validate()
    settings.validate()
    pvt.validate()
    intervals, events_t, events_dq = compile_schedule(stages)
    gas = GasProperties(pvt, settings.pvt_grid_points)
    pi = reservoir.initial_pressure_psia
    if not pvt.pressure_psia[0] <= pi <= pvt.pressure_psia[-1]:
        raise ValueError("initial pressure is outside the supplied PVT pressure range")
    mu = float(gas.mu_of_p(pi))
    cg = float(gas.compressibility_at(pi))
    ct = (reservoir.gas_saturation * cg
          + reservoir.water_saturation * reservoir.water_compressibility_psi_inv
          + reservoir.formation_compressibility_psi_inv)
    if cg <= 0 or ct <= 0:
        raise ValueError(f"calculated nonpositive gas/total compressibility: c_g={cg:g}, c_t={ct:g}; check PVT")
    conversion = 0.0002637 * reservoir.permeability_md / (
        reservoir.porosity * mu * ct * reservoir.wellbore_radius_ft ** 2)
    coefficient = 1422.0 * reservoir.temperature_r / (reservoir.permeability_md * reservoir.net_pay_ft)
    t_end = intervals[-1].end_hr
    # Avoid np.arange extending beyond end due to floating-point rounding.
    grid = np.arange(0.0, t_end, settings.time_step_hr)
    boundaries = np.asarray([0.0] + [s.end_hr for s in intervals], dtype=float)
    times = np.unique(np.concatenate((grid, boundaries)))
    m_i = float(gas.m_of_p(pi))
    p_result = np.empty(len(times), dtype=float)
    q_result = np.empty(len(times), dtype=float)
    m_result = np.empty(len(times), dtype=float)
    validity_warning = np.zeros(len(times), dtype=bool)
    clipped_count = 0

    # Each time sample at an interval boundary is the PREVIOUS stage's end.
    ends = np.array([s.end_hr for s in intervals])
    for index, t in enumerate(times):
        if t == 0:
            rate = intervals[0].stage.rate_mscfd
            dm = 0.0
        else:
            segment_index = min(int(np.searchsorted(ends, t, side="left")), len(intervals) - 1)
            rate = intervals[segment_index].stage.rate_mscfd
            # Strict < avoids adding the NEW event at its exact starting time.
            elapsed = t - events_t
            active = elapsed > max(1e-12, 1e-12 * max(1, t))
            if active.any():
                active_elapsed = elapsed[active]
                t_d = conversion * active_elapsed
                kernel = 0.5 * (np.log(t_d) + 0.80907) + reservoir.skin
                dm = coefficient * float(np.dot(events_dq[active], kernel))
                # Flag only meaningful rate changes still within early-time regime.
                validity_warning[index] = bool(np.any(
                    (active_elapsed < settings.earliest_time_hr) |
                    (t_d < settings.min_dimensionless_time)))
            else:
                dm = 0.0
        m = m_i - dm
        lower, upper = gas.pseudopressure_grid[0], gas.pseudopressure_grid[-1]
        if m < lower or m > upper:
            if settings.pressure_out_of_range == "error":
                raise ValueError(
                    f"Predicted pseudopressure outside supplied PVT range at t={t:.6g} hr "
                    f"(m={m:.6g}, allowed=[{lower:.6g}, {upper:.6g}]). "
                    "Extend the PVT table, reconsider rates/model validity, "
                    "or explicitly choose pressure_out_of_range='clip' for diagnostics."
                )
            m = float(np.clip(m, lower, upper))
            clipped_count += 1
        p_result[index] = float(gas.p_of_m(m))
        m_result[index] = m
        q_result[index] = rate

    endpoints = []
    for interval in intervals:
        ix = int(np.searchsorted(times, interval.end_hr))
        endpoints.append({
            "stage": interval.stage.name, "role": interval.stage.role,
            "start_hr": interval.start_hr, "end_hr": interval.end_hr,
            "rate_mscfd": interval.stage.rate_mscfd,
            "pressure_psia": float(p_result[ix]),
            "p_i_squared_minus_p_wf_squared_psi2": float(pi * pi - p_result[ix] ** 2),
            "early_time_warning": bool(validity_warning[ix]),
        })
    if clipped_count:
        LOG.warning("Clipped %d pressure samples to PVT limits; results may be unusable", clipped_count)
    n_warn = int(validity_warning.sum())
    if n_warn:
        LOG.warning("%d time samples are inside the user-defined early-time warning region; "
                    "consider refining the physical model", n_warn)
    if clipped_count:
        validity_warning[:] = True  # Clipped samples cannot be treated as reliable predictions.
    if reservoir.drainage_radius_ft is not None:
        LOG.info("Drainage radius supplied but not used: model assumes infinite-acting radial flow")
    return Simulation(times, p_result, q_result, m_result, validity_warning,
                      endpoints, intervals, reservoir, settings, mu, cg, ct,
                      conversion, n_warn, clipped_pressure_samples=clipped_count)


def analyze_deliverability(sim: Simulation) -> dict:
    """Fit backpressure equation q=C*(p_i²-p_wf²)^n.

    n is fitted from all stages tagged 'isochronal'. Exactly one stage tagged
    'extended' establishes C_stabilized at the same n, then AOF is evaluated
    at the selected atmospheric pressure. At least two distinct positive
    isochronal points are required for the regression.

    These empirical fits use pressure squared, retaining the original method;
    replacing it with pseudopressure deliverability requires a separate model.
    """
    iso = [ep for ep in sim.endpoints if ep["role"] == "isochronal"]
    ext = [ep for ep in sim.endpoints if ep["role"] == "extended"]
    if len(iso) < 2 or len(ext) != 1:
        raise ValueError("deliverability needs at least 2 isochronal stages and exactly 1 extended stage")
    pi = sim.reservoir.initial_pressure_psia
    q = np.asarray([ep["rate_mscfd"] for ep in iso], dtype=float)
    dp2 = np.asarray([ep["p_i_squared_minus_p_wf_squared_psi2"] for ep in iso], dtype=float)
    if np.any(q <= 0) or np.any(dp2 <= 0):
        raise ValueError("deliverability requires positive rate and positive pi²-pwf² for all isochronal points")
    if np.unique(dp2).size < 2:
        raise ValueError("isochronal pressure drawdowns are not distinct; cannot fit n")
    regression = linregress(np.log10(dp2), np.log10(q))
    n = float(regression.slope)
    if not math.isfinite(n) or n <= 0:
        raise ValueError(f"nonphysical deliverability exponent n={n}; check input/model")
    c_iso = float(10.0 ** regression.intercept)
    ext_point = ext[0]
    dpe = ext_point["p_i_squared_minus_p_wf_squared_psi2"]
    if dpe <= 0:
        raise ValueError("extended stage must have positive pi²-pwf²")
    c_stab = float(ext_point["rate_mscfd"] / dpe ** n)
    patm = sim.settings.atmospheric_pressure_psia
    if patm >= pi:
        raise ValueError("atmospheric pressure must be less than initial pressure")
    dp2_aof = pi ** 2 - patm ** 2
    aof = float(c_stab * dp2_aof ** n)
    return {
        "n": n, "c_isochronal": c_iso, "c_stabilized": c_stab,
        "r_squared": float(regression.rvalue ** 2), "aof_mscfd": aof,
        "aof_pressure_psia": patm, "aof_dp2_psi2": dp2_aof,
        "iso_q_mscfd": q.tolist(), "iso_dp2_psi2": dp2.tolist(),
        "extended_rate_mscfd": ext_point["rate_mscfd"],
        "extended_dp2_psi2": dpe,
        "warnings": [ep["stage"] for ep in iso + ext if ep["early_time_warning"]],
    }


def write_outputs(sim: Simulation, analysis: dict | None, output_dir: Path) -> None:
    """Export time history, stage endpoints and machine-readable summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "time_history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_hr", "rate_mscfd", "pwf_psia", "pseudopressure_psi2_per_cp", "early_time_warning"])
        for row in zip(sim.time_hr, sim.rate_mscfd, sim.pressure_psia,
                       sim.pseudopressure, sim.validity_warning):
            writer.writerow([float(row[0]), float(row[1]), float(row[2]), float(row[3]), bool(row[4])])
    with (output_dir / "stage_endpoints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sim.endpoints[0]))
        writer.writeheader()
        writer.writerows(sim.endpoints)
    summary = {
        "reservoir": asdict(sim.reservoir), "settings": asdict(sim.settings),
        "pvt_properties_at_initial_pressure": {
            "mu_cp": sim.mean_viscosity_cp,
            "gas_compressibility_psi_inv": sim.gas_compressibility_psi_inv,
            "total_compressibility_psi_inv": sim.total_compressibility_psi_inv,
        },
        "total_duration_hr": float(sim.time_hr[-1]),
        "early_time_warning_samples": sim.warning_count,
        "gas_property_source": sim.gas_property_source,
        "clipped_pressure_samples": sim.clipped_pressure_samples,
        "schedule": [{"name": a.stage.name, "role": a.stage.role,
                      "rate_mscfd": a.stage.rate_mscfd, "start_hr": a.start_hr,
                      "end_hr": a.end_hr} for a in sim.intervals],
        "deliverability": analysis,
        "caveats": [
            "Infinite-acting radial-flow asymptote; no wellbore storage or boundary effects",
            "Average viscosity/compressibility evaluated at initial pressure",
            "Some outputs may be invalid immediately after rate changes",
            "AOF is an empirical extrapolation, not a guaranteed achievable rate",
            "Assumed constant properties are hypothetical inputs, not field PVT measurements",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sim.settings.save_plots:
        plot_outputs(sim, analysis, output_dir)


def plot_outputs(sim: Simulation, analysis: dict | None, output_dir: Path) -> None:
    """Save time-series and optional log-log deliverability figures."""
    fig, (axp, axq) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axp.plot(sim.time_hr, sim.pressure_psia, color="tab:blue", linewidth=1.5)
    axp.axhline(sim.reservoir.initial_pressure_psia, linestyle="--", color="gray", label="Initial pressure")
    for pt in sim.endpoints:
        if pt["role"] in ("isochronal", "extended"):
            axp.plot(pt["end_hr"], pt["pressure_psia"], "o", color="tab:red")
    axp.set(ylabel="Bottomhole pressure (psia)",
            title="Gas-well pressure response" +
            (" — ASSUMED GAS PROPERTIES" if sim.gas_property_source.startswith("ASSUMED") else ""))
    axp.legend()
    axp.grid(alpha=0.25)
    # Build exact step plot using the stage boundaries rather than sampled q.
    boundary_times = [interval.start_hr for interval in sim.intervals] + [sim.intervals[-1].end_hr]
    stage_rates = [interval.stage.rate_mscfd for interval in sim.intervals]
    axq.step(boundary_times, stage_rates + [stage_rates[-1]], where="post", color="tab:green")
    axq.set(xlabel="Time (hours)", ylabel="Rate (Mscf/day)", title="Rate schedule")
    axq.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "pressure_and_rate.png", dpi=160)
    plt.close(fig)

    if analysis is None:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    iso_q = np.asarray(analysis["iso_q_mscfd"])
    iso_dp = np.asarray(analysis["iso_dp2_psi2"])
    ax.loglog(iso_q, iso_dp, "o", label="Isochronal endpoints")
    ax.loglog(analysis["extended_rate_mscfd"], analysis["extended_dp2_psi2"], "s", label="Extended point")
    ax.loglog(analysis["aof_mscfd"], analysis["aof_dp2_psi2"], "^", label="AOF extrapolation")
    qs = np.logspace(np.log10(min(iso_q.min(), analysis["extended_rate_mscfd"])) - 0.25,
                     np.log10(max(iso_q.max(), analysis["aof_mscfd"])) + 0.15, 150)
    n = analysis["n"]
    ax.loglog(qs, (qs / analysis["c_isochronal"]) ** (1 / n), "-", label=f"Isochronal fit: n={n:.3f}")
    ax.loglog(qs, (qs / analysis["c_stabilized"]) ** (1 / n), "--", label="Stabilized extrapolation")
    ax.set(xlabel="Gas rate (Mscf/day)", ylabel="pᵢ² − p_wf² (psi²)", title="Deliverability analysis")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "deliverability.png", dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate an arbitrary schedule of gas-well flow/shut-in stages and optional deliverability analysis.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--config", type=Path, help="Modern JSON configuration")
    input_group.add_argument("--legacy", type=Path, help="Original 16-number isochron.dat file")
    parser.add_argument("--pvt", type=Path, help="PVT pressure,z,viscosity file (legacy mode)")
    parser.add_argument("--assumed-z", type=float, help="Hypothetical constant Z when PVT is missing (legacy mode)")
    parser.add_argument("--assumed-mu", type=float, help="Hypothetical constant gas viscosity, cp (legacy mode)")
    parser.add_argument("--schedule-only", action="store_true", help="Export rate schedule without PVT or running pressure model")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory (default results)")
    parser.add_argument("--dt", type=float, help="Override JSON/legacy time step (hours)")
    parser.add_argument("--clip", action="store_true", help="Clip out-of-range PVT results with warnings (diagnostic only)")
    parser.add_argument("--skip-deliverability", action="store_true", help="Skip C, n, AOF fitting")
    parser.add_argument("--no-plots", action="store_true", help="Do not save PNG figures")
    parser.add_argument("--verbose", action="store_true", help="Show detailed logging")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        if args.config:
            reservoir, stages, settings, gas_source = load_config(args.config)
            if args.pvt is not None or args.assumed_z is not None or args.assumed_mu is not None:
                parser.error("with --config, choose gas properties inside the JSON")
        else:
            reservoir, stages = load_legacy(args.legacy)
            settings = Settings()
            if args.pvt is not None and (args.assumed_z is not None or args.assumed_mu is not None):
                parser.error("use either --pvt OR --assumed-z and --assumed-mu")
            if args.pvt is not None:
                gas_source = {"mode": "measured_pvt", "path": args.pvt}
            elif args.assumed_z is not None and args.assumed_mu is not None:
                gas_source = {"mode": "assumed_constant", "properties": {
                    "z_factor": args.assumed_z, "viscosity_cp": args.assumed_mu}}
            elif args.schedule_only:
                gas_source = None
            else:
                parser.error("with --legacy provide --pvt or BOTH --assumed-z and --assumed-mu; "
                             "or use --schedule-only")
        overrides = asdict(settings)
        if args.dt is not None:
            overrides["time_step_hr"] = args.dt
        if args.clip:
            overrides["pressure_out_of_range"] = "clip"
        if args.no_plots:
            overrides["save_plots"] = False
        settings = Settings(**overrides)
        if args.schedule_only:
            intervals, _, _ = compile_schedule(stages)
            args.output.mkdir(parents=True, exist_ok=True)
            schedule = [{"stage": a.stage.name, "role": a.stage.role,
                         "start_hr": a.start_hr, "end_hr": a.end_hr,
                         "rate_mscfd": a.stage.rate_mscfd} for a in intervals]
            with (args.output / "schedule.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(schedule[0]))
                writer.writeheader()
                writer.writerows(schedule)
            print(f"Saved schedule ({len(schedule)} stages) to {args.output / 'schedule.csv'}")
            return 0
        if gas_source["mode"] == "measured_pvt":
            pvt = PVT.from_file(gas_source["path"])
            source_label = f"TABULATED PVT: {gas_source['path']}"
        else:
            pvt = PVT.constant_properties(reservoir.initial_pressure_psia,
                                          **gas_source["properties"])
            source_label = ("ASSUMED constant gas properties; NOT measured PVT: "
                            f"Z={gas_source['properties']['z_factor']}, "
                            f"mu={gas_source['properties']['viscosity_cp']} cp")
            LOG.warning(source_label)
        sim = run_simulation(reservoir, stages, pvt, settings)
        sim.gas_property_source = source_label
        analysis = None if args.skip_deliverability else analyze_deliverability(sim)
        write_outputs(sim, analysis, args.output)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")

    print(f"Simulation complete: {len(sim.time_hr)} time points over {sim.time_hr[-1]:g} hr")
    print("Gas properties:", sim.gas_property_source)
    print(f"Properties at initial pressure: μ={sim.mean_viscosity_cp:.5g} cp, "
          f"cg={sim.gas_compressibility_psi_inv:.5g} psi^-1, "
          f"ct={sim.total_compressibility_psi_inv:.5g} psi^-1")
    print("\nStage endpoints (before the next rate change):")
    for ep in sim.endpoints:
        print(f"  {ep['stage']:<20} t={ep['end_hr']:>8.2f} hr "
              f"q={ep['rate_mscfd']:>9.1f} Mscf/d  pwf={ep['pressure_psia']:>9.2f} psia")
    if analysis:
        print(f"\nDeliverability: n={analysis['n']:.5f}, "
              f"C_iso={analysis['c_isochronal']:.6g}, "
              f"C_stab={analysis['c_stabilized']:.6g}, "
              f"R²={analysis['r_squared']:.5f}, AOF={analysis['aof_mscfd']:.2f} Mscf/day")
    print(f"\nOutputs: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
