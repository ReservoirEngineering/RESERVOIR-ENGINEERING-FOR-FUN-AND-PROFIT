"""Reusable volumetric oil-in-place uncertainty model.

Run: python OIPCALC.py                      (reads OIPCALC_input.txt if it is present)
     python OIPCALC.py --input my_field.txt  (another settings file)
Help: python OIPCALC.py --help
Requires Python 3.10+, NumPy, SciPy 1.15+, and Matplotlib.

Inputs are plain text: OIPCALC_input.txt holds the settings (name = value) and names
the distribution table, OIPCALC_distributions.txt, with one row per input:
    name  kind        parameters
    A     uniform     800 1200
    h     triangular  10 15 25
An optional correlation table (var1 var2 rho) adds rank correlations. The settings
below are the defaults used when a name is left out. A JSON configuration (--config)
is still accepted for compatibility.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import html
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import special, stats
from scipy.stats import qmc


# ============ DEFAULT SETTINGS (normally set in OIPCALC_input.txt) ============
PROJECT_NAME = "Example reservoir"
N_SIM = 16384              # Sobol requires a power of two: 1024, 4096, 16384, ...
SEED = 42                  # None gives a new seed; the resolved seed is saved.
SAMPLING = "sobol"         # "sobol", "lhs", or ordinary "random"
UNIT_SYSTEM = "field"      # field: acres/ft; metric: m2/m. Bo is a volume ratio.
THICKNESS_BASIS = "net"    # "gross" requires a separate NTG input.

# Any input supports constant, uniform, triangular, normal, lognormal, beta,
# PERT, or empirical distributions. See README.md for formats and examples.
# Normal/lognormal distributions are truncated to their physical limits.
# Their parameters describe the parent distributions, not truncated moments.
INPUTS = {
    "A": ("uniform", 800, 1200),           # acres in field mode; m2 in metric
    "h": ("triangular", 10, 15, 25),       # ft in field mode; m in metric
    "phi": ("normal", 0.21, 0.025),        # fraction, not percent
    "So": ("normal", 0.75, 0.05),          # or use Sw; So = 1 - Sw
    "Bo": ("triangular", 1.1, 1.2, 1.3),   # rb/STB or reservoir m3/stock m3
    # "NTG": ("beta", 5, 2, 0, 1),       # only with THICKNESS_BASIS = "gross"
    # "RF": ("triangular", .15, .25, .40), # optional assumed recovery fraction
}

# Optional target SPEARMAN rank correlations, e.g. {"phi,Sw": -0.5}.
# Use relationships supported by your data. An empty dict means independence.
CORRELATIONS = {}
TARGET_OIP_MMSTB = None     # e.g. 20.0 to estimate P(OIP >= 20 MMSTB)
PRECISION_REPLICATES = 8    # 0 disables; otherwise at least 2 independent runs
SENSITIVITY_N = 4096        # points per sensitivity design; power of two
SENSITIVITY_REPLICATES = 4  # 0 disables variance-based sensitivity
# ===========================================================================

VERSION = "2.0.0"
FT_TO_M = 0.3048
ACRE_TO_M2 = 43560 * FT_TO_M**2
M3_PER_STB = 42 * 231 * (0.0254**3)  # 42 US gallons, 231 cubic inches/gallon
ACRE_FT_TO_STB = ACRE_TO_M2 * FT_TO_M / M3_PER_STB
FRACTIONS = {"phi", "So", "Sw", "NTG", "RF"}
ORDER = ("A", "h", "phi", "So", "Sw", "Bo", "NTG", "RF")
REFERENCES = {
    "Sampling and independent replicate error estimates":
        "https://docs.scipy.org/doc/scipy/reference/stats.qmc.html",
    "Sobol sample sizes and scrambling":
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html",
    "Jansen variance-based sensitivity (1999)":
        "https://doi.org/10.1016/S0010-4655(98)00154-4",
    "Gaussian copula rank correlation (2009)":
        "https://www.sciencedirect.com/science/article/abs/pii/S0378375809001608",
    "NIST international-foot area and volume conversions":
        "https://www.nist.gov/pml/us-surveyfoot/revised-unit-conversion-factors",
}


def default_config() -> dict:
    """Return a fresh configuration; no mutable default arguments are used."""
    return copy.deepcopy({
        "project_name": PROJECT_NAME, "n_sim": N_SIM, "seed": SEED,
        "sampling": SAMPLING, "unit_system": UNIT_SYSTEM,
        "thickness_basis": THICKNESS_BASIS, "inputs": INPUTS,
        "correlations": CORRELATIONS, "target_oip_mmstb": TARGET_OIP_MMSTB,
        "precision_replicates": PRECISION_REPLICATES,
        "sensitivity_n": SENSITIVITY_N,
        "sensitivity_replicates": SENSITIVITY_REPLICATES,
    })


# ----------------------------- plain-text input -----------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table, read_table_all  # noqa: E402

TEXT_SPEC = {
    "project_name": Param("project name shown in the report", PROJECT_NAME, kind=str),
    "n_sim": Param("samples per run (a power of two for Sobol)", N_SIM, kind=int, min=1),
    "seed": Param("random seed (blank = new seed, saved in the outputs)", SEED, kind=int, min=0),
    "sampling": Param("sobol, lhs or random", SAMPLING, kind=str),
    "unit_system": Param("field (acres, ft) or metric (m2, m)", UNIT_SYSTEM, kind=str),
    "thickness_basis": Param("net, or gross with an NTG row", THICKNESS_BASIS, kind=str),
    "distributions": Param("distribution table: name kind parameters", "OIPCALC_distributions.txt", kind=str),
    "correlations": Param("optional rank-correlation table: var1 var2 rho (blank = independent)", None, kind=str),
    "target_oip_mmstb": Param("target OIP, MMSTB, for P(OIP >= target) (blank = none)", TARGET_OIP_MMSTB, min=0),
    "precision_replicates": Param("independent runs for the precision check (0 = off)", PRECISION_REPLICATES, kind=int, min=0),
    "sensitivity_n": Param("points per sensitivity design (power of two)", SENSITIVITY_N, kind=int, min=2),
    "sensitivity_replicates": Param("sensitivity replicates (0 = off)", SENSITIVITY_REPLICATES, kind=int, min=0),
}


def read_distribution_table(path) -> dict:
    """Read rows of 'name kind parameters'. 'empirical file' reads the file's first column."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path}: file not found")
    inputs, header = {}, None
    for n, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if header is None:
            header = parts
            if [h.lower() for h in parts[:2]] != ["name", "kind"]:
                raise InputError(f"{path.name}, line {n}: the header row must start 'name kind', found '{line}'")
            continue
        if len(parts) < 2:
            raise InputError(f"{path.name}, line {n}: expected 'name kind parameters', found '{line}'")
        name, kind = parts[0], parts[1].lower()
        if name not in ORDER:
            raise InputError(f"{path.name}, line {n}: unknown input '{name}'. Use {', '.join(ORDER)}")
        if name in inputs:
            raise InputError(f"{path.name}, line {n}: '{name}' is given twice")
        if kind == "empirical":
            if len(parts) != 3:
                raise InputError(f"{path.name}, line {n}: write 'empirical <file>' (a one-column table)")
            data_file = path.parent / parts[2]
            columns, data = read_table_all(data_file)
            inputs[name] = ("empirical", data[columns[0]].tolist())
            continue
        try:
            inputs[name] = (kind, *[float(x) for x in parts[2:]])
        except ValueError:
            raise InputError(f"{path.name}, line {n}: parameters must be numbers, found '{line}'") from None
    if not inputs:
        raise InputError(f"{path.name}: no distributions found")
    return inputs


def load_text_config(path) -> dict:
    """Build a configuration dict from a plain-text settings file and its tables."""
    path = Path(path)
    p = read_parameters(path, TEXT_SPEC)
    c = default_config()
    for key in ("project_name", "n_sim", "seed", "sampling", "unit_system", "thickness_basis",
                "target_oip_mmstb", "precision_replicates", "sensitivity_n", "sensitivity_replicates"):
        c[key] = p[key]
    c["inputs"] = read_distribution_table(path.parent / p["distributions"])
    c["correlations"] = {}
    if p["correlations"]:
        t = read_table(path.parent / p["correlations"], ["var1", "var2", "rho"], text=["var1", "var2"])
        for a, b, rho in zip(t["var1"], t["var2"], t["rho"]):
            c["correlations"][f"{a},{b}"] = float(rho)
    return c


def _integer(value, label, minimum=0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer.")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return int(value)


def _number(value, label) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _derived_seed(seed: int, domain: int, replicate: int = 0) -> int:
    """Separate diagnostic streams without consuming the primary RNG."""
    return int(np.random.SeedSequence([seed, domain, replicate]).generate_state(1)[0])


class Marginal:
    """A validated input distribution evaluated by inverse CDF."""

    def __init__(self, name: str, specification):
        if name not in ORDER:
            raise ValueError(f"Unknown input {name!r}.")
        if isinstance(specification, (int, float, np.number)):
            specification = ("constant", specification)
        if not isinstance(specification, (tuple, list)) or not specification:
            raise ValueError(f"{name}: provide a distribution tuple or a fixed number.")
        self.name = name
        self.specification = copy.deepcopy(specification)
        self.kind = specification[0]
        self.constant = None
        self.rv = None
        self.data = None
        self.log_space = False
        self.truncated_mass = 0.0
        counts = {"constant": (2,), "uniform": (3,), "triangular": (4,),
                  "normal": (3, 5), "lognormal": (3, 5), "beta": (5,),
                  "pert": (4, 5), "empirical": (2,)}
        if not isinstance(self.kind, str) or self.kind not in counts:
            raise ValueError(f"{name}: choose {', '.join(counts)}.")
        if len(specification) not in counts[self.kind]:
            raise ValueError(f"{name}: wrong number of parameters for {self.kind}.")
        self.lower, self.upper = 0.0, 1.0 if name in FRACTIONS else np.inf

        if self.kind == "empirical":
            try:
                self.data = np.asarray(specification[1], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: empirical data must be numeric.") from exc
            if self.data.ndim != 1 or self.data.size == 0:
                raise ValueError(f"{name}: empirical data must be a nonempty 1D list.")
            self._check_values(self.data)
            self.data = np.sort(self.data)
            if self.data[0] == self.data[-1]:
                self.constant = float(self.data[0])
            return

        p = [_number(x, f"{name} parameter") for x in specification[1:]]
        if self.kind == "constant":
            self._check_values(np.asarray(p))
            self.constant = p[0]
        elif self.kind in ("uniform", "triangular", "pert", "beta"):
            if self.kind == "uniform":
                low, high = p
            elif self.kind in ("triangular", "pert"):
                low, mode, high = p[:3]
                if not low <= mode <= high:
                    raise ValueError(f"{name}: require minimum <= mode <= maximum.")
            else:
                alpha, beta, low, high = p
                if alpha <= 0 or beta <= 0:
                    raise ValueError(f"{name}: beta shape parameters must be positive.")
            self._check_values(np.asarray([low, high]))
            if low >= high:
                raise ValueError(f"{name}: minimum must be below maximum; use constant otherwise.")
            if self.kind == "uniform":
                self.rv = stats.uniform(loc=low, scale=high - low)
            elif self.kind == "triangular":
                self.rv = stats.triang((mode - low) / (high - low), loc=low, scale=high - low)
            else:
                if self.kind == "pert":
                    weight = p[3] if len(p) == 4 else 4.0
                    if weight <= 0:
                        raise ValueError(f"{name}: PERT weight must be positive.")
                    alpha = 1 + weight * (mode - low) / (high - low)
                    beta = 1 + weight * (high - mode) / (high - low)
                self.rv = stats.beta(alpha, beta, loc=low, scale=high - low)
        else:
            location, scale = p[:2]
            if scale <= 0:
                raise ValueError(f"{name}: standard deviation must be positive; use constant otherwise.")
            if self.kind == "normal":
                self._check_values(np.asarray([location]))
            low, high = p[2:] if len(p) == 4 else (self.lower, self.upper)
            if low < self.lower or high > self.upper or low >= high:
                raise ValueError(f"{name}: truncation bounds must lie within physical limits.")
            if self.kind == "normal" and name == "Bo" and low <= 0:
                raise ValueError("Bo: a normal distribution needs an explicit positive lower bound, e.g. ('normal', 1.2, .05, .8, 1.6). A density extending to zero makes inverse-Bo volume moments unbounded.")
            if self.kind == "lognormal":
                if location <= 0:
                    raise ValueError(f"{name}: lognormal median must be positive.")
                self._check_values(np.asarray([location]))
                self.log_space = True
                location = math.log(location)
                low = math.log(low) if low > 0 else -np.inf
                high = math.log(high) if math.isfinite(high) else np.inf
            a, b = (low - location) / scale, (high - location) / scale
            self.rv = stats.truncnorm(a, b, loc=location, scale=scale)
            self.truncated_mass = float(special.ndtr(a) + special.ndtr(-b))

    def _check_values(self, values):
        bad = ~np.isfinite(values) | (values < self.lower) | (values > self.upper)
        if self.name == "Bo":
            bad |= values <= 0
        if np.any(bad):
            limit = "strictly positive" if self.name == "Bo" else (
                "between 0 and 1 (use fractions, not percentages)"
                if self.name in FRACTIONS else "nonnegative"
            )
            raise ValueError(f"{self.name}: values must be finite and {limit}.")

    def quantile(self, probabilities) -> np.ndarray:
        u = np.asarray(probabilities, dtype=float)
        if not np.all(np.isfinite(u)) or np.any((u < 0) | (u > 1)):
            raise ValueError("Quantile probabilities must be between 0 and 1.")
        if self.constant is not None:
            return np.full(u.shape, self.constant)
        # Prevent inverse-normal infinities from exact numerical endpoints.
        u = np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps)
        if self.data is not None:
            values = self.data[np.minimum((u * self.data.size).astype(int), self.data.size - 1)]
        else:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                try:
                    values = self.rv.ppf(u)
                    if self.log_space:
                        values = np.exp(values)
                except FloatingPointError as exc:
                    raise ValueError(f"{self.name}: distribution exceeds numerical limits.") from exc
        self._check_values(values)
        return np.asarray(values, dtype=float)


def _unit_cube(n, d, method, seed):
    if d == 0:
        return np.empty((n, 0))
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.random((n, d))
    if method == "lhs":
        return qmc.LatinHypercube(d=d, scramble=True, rng=rng).random(n)
    if method == "sobol":
        if not _power_of_two(n):
            raise ValueError("Sobol n_sim must be a power of two, such as 4096 or 16384.")
        return qmc.Sobol(d=d, scramble=True, rng=rng).random_base2(n.bit_length() - 1)
    raise ValueError("sampling must be sobol, lhs, or random.")


class ReservoirModel:
    """Validated marginals, unit handling, and optional Gaussian copula."""

    def __init__(self, config=None):
        base = default_config()
        config = {} if config is None else copy.deepcopy(config)
        if not isinstance(config, dict):
            raise ValueError("Configuration must be a JSON object/dictionary.")
        unknown = set(config) - set(base)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}.")
        base.update(config)
        self.config = base
        c = self.config
        if not isinstance(c["project_name"], str) or not c["project_name"].strip():
            raise ValueError("project_name must be a nonempty string.")
        c["n_sim"] = _integer(c["n_sim"], "n_sim", 1)
        if c["seed"] is None:
            c["seed"] = int(np.random.SeedSequence().generate_state(1)[0])
        c["seed"] = _integer(c["seed"], "seed")
        if c["sampling"] not in ("random", "lhs", "sobol"):
            raise ValueError("sampling must be sobol, lhs, or random.")
        if c["sampling"] == "sobol" and not _power_of_two(c["n_sim"]):
            raise ValueError("Sobol n_sim must be a power of two; use lhs or random for other sizes.")
        if c["unit_system"] not in ("field", "metric"):
            raise ValueError("unit_system must be field (acres/ft) or metric (m2/m).")
        if c["thickness_basis"] not in ("net", "gross"):
            raise ValueError("thickness_basis must be net or gross.")
        for key in ("precision_replicates", "sensitivity_replicates"):
            c[key] = _integer(c[key], key)
            if c[key] == 1:
                raise ValueError(f"{key} must be 0 (disabled) or at least 2.")
        c["sensitivity_n"] = _integer(c["sensitivity_n"], "sensitivity_n", 2)
        if c["sensitivity_replicates"] and not _power_of_two(c["sensitivity_n"]):
            raise ValueError("sensitivity_n must be a power of two.")
        if c["target_oip_mmstb"] is not None:
            c["target_oip_mmstb"] = _number(c["target_oip_mmstb"], "target_oip_mmstb")
            if c["target_oip_mmstb"] < 0:
                raise ValueError("target_oip_mmstb must be nonnegative.")
        inputs = c["inputs"]
        if not isinstance(inputs, dict) or set(inputs) - set(ORDER):
            raise ValueError(f"inputs must use these names only: {', '.join(ORDER)}.")
        if not {"A", "h", "phi", "Bo"}.issubset(inputs):
            raise ValueError("inputs must include A, h, phi, and Bo.")
        if ("So" in inputs) == ("Sw" in inputs):
            raise ValueError("Provide exactly one of So or Sw. The other is derived.")
        if c["thickness_basis"] == "gross" and "NTG" not in inputs:
            raise ValueError("Gross thickness requires an NTG input.")
        if c["thickness_basis"] == "net" and "NTG" in inputs:
            raise ValueError("NTG with net thickness would apply net-to-gross twice; choose gross.")
        self.marginals = {name: Marginal(name, inputs[name]) for name in ORDER if name in inputs}
        self.active = [name for name, m in self.marginals.items() if m.constant is None]
        self.notes = []
        for name, m in self.marginals.items():
            if m.truncated_mass > 0.01:
                self.notes.append(f"{name}: physical/selected bounds remove {m.truncated_mass:.1%} of its parent distribution; actual mean and SD differ from parent parameters.")
        self._compile_correlations(c["correlations"])
        if not self.active:
            self.notes.append("All inputs are fixed: this is a deterministic volume, not an uncertainty distribution.")
        if c["n_sim"] < 256 and self.active:
            self.notes.append("Fewer than 256 samples: tail percentiles and sensitivity may have low numerical resolution.")
        if "RF" in inputs:
            self.notes.append("Recoverable oil is OIP multiplied by the assumed RF. It is not a reserves classification or an economic forecast.")

    def _compile_correlations(self, specifications):
        if not isinstance(specifications, dict):
            raise ValueError("correlations must be a mapping such as {\"phi,Sw\": -0.5}.")
        d = len(self.active)
        self.target_rank = np.eye(d)
        seen = set()
        for pair, rho in specifications.items():
            names = pair.split(",") if isinstance(pair, str) else []
            names = [x.strip() for x in names]
            if len(names) != 2 or names[0] == names[1] or any(n not in self.active for n in names):
                raise ValueError(f"Correlation {pair!r} must name two different uncertain inputs.")
            key = frozenset(names)
            if key in seen:
                raise ValueError(f"Duplicate correlation pair {pair!r}.")
            seen.add(key)
            rho = _number(rho, f"Correlation {pair}")
            if not -1 <= rho <= 1:
                raise ValueError("Correlation coefficients must lie between -1 and 1.")
            i, j = [self.active.index(name) for name in names]
            self.target_rank[i, j] = self.target_rank[j, i] = rho
        latent = 2 * np.sin(np.pi * self.target_rank / 6)
        np.fill_diagonal(latent, 1.0)
        for matrix in (self.target_rank, latent):
            if d and np.linalg.eigvalsh(matrix).min() < -1e-10:
                raise ValueError("The requested correlations do not form a valid Gaussian-copula correlation matrix; revise the coefficients.")
        self.correlated = bool(d and np.any(np.abs(latent - np.eye(d)) > 1e-14))
        self.factor = np.eye(d)
        if self.correlated:
            eigenvalues, vectors = np.linalg.eigh(latent)
            self.factor = vectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
            self.notes.append("Gaussian-copula correlations are population Spearman targets, not Pearson coefficients. Realized sample correlations are exported.")
            if any(self.marginals[name].data is not None for name in self.active):
                self.notes.append("Empirical inputs contain ties; the continuous-copula Spearman formula is approximate for these margins. Check realized correlations.")

    def transform(self, uniform):
        u = np.asarray(uniform, dtype=float)
        if u.ndim != 2 or u.shape[1] != len(self.active):
            raise ValueError("Uniform sample dimensions do not match uncertain inputs.")
        if self.correlated:
            u = np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps)
            u = special.ndtr(special.ndtri(u) @ self.factor.T)
        position = {name: i for i, name in enumerate(self.active)}
        return {name: marginal.quantile(u[:, position[name]] if name in position else np.zeros(u.shape[0]))
                for name, marginal in self.marginals.items()}

    def draw(self, n=None, seed=None, method=None):
        n = self.config["n_sim"] if n is None else _integer(n, "sample count", 1)
        seed = self.config["seed"] if seed is None else seed
        return self.transform(_unit_cube(n, len(self.active), method or self.config["sampling"], seed))

    def evaluate(self, samples):
        so = 1 - samples["Sw"] if "Sw" in samples else samples["So"]
        net_h = samples["h"] * samples.get("NTG", 1.0)
        factor = ACRE_FT_TO_STB if self.config["unit_system"] == "field" else 1 / M3_PER_STB
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            try:
                oip = factor * samples["A"] * net_h * samples["phi"] * so / samples["Bo"]
                volumes = {"OIP": oip}
                if "RF" in samples:
                    volumes["Recoverable oil"] = oip * samples["RF"]
            except FloatingPointError as exc:
                raise ValueError("Input magnitudes exceed numerical volume limits.") from exc
        if any(not np.all(np.isfinite(v)) or np.any(v < 0) for v in volumes.values()):
            raise ValueError("Calculated volumes must be finite and nonnegative.")
        return volumes


def simulate_oip(inputs, n_sim=10000, seed=None, *, method="random",
                 unit_system="field", correlations=None, thickness_basis="net"):
    """Compatibility API: return OIP samples in STB for the supplied inputs."""
    model = ReservoirModel({"inputs": inputs, "n_sim": n_sim, "seed": seed,
                            "sampling": method, "unit_system": unit_system,
                            "correlations": {} if correlations is None else correlations,
                            "thickness_basis": thickness_basis})
    return model.evaluate(model.draw())["OIP"]


def sample_input(name, specification, size, rng):
    """Compatibility API: draw one validated input with an existing RNG."""
    size = _integer(size, "size", 1)
    return Marginal(name, specification).quantile(rng.random(size))


def summarize(values):
    """Petroleum P90/P50/P10 are the 10th/50th/90th nonexceedance percentiles."""
    values = _volume_array(values)
    p90, p50, p10 = np.quantile(values, [.1, .5, .9])
    scale = float(values.max())
    mean = float(np.mean(values / scale)) * scale if scale else 0.0
    sd = float(np.std(values / scale)) * scale if scale else 0.0
    return {"Mean": mean, "P90": float(p90), "P50": float(p50), "P10": float(p10),
            "Standard deviation": sd, "Sample minimum": float(values.min()),
            "Sample maximum": float(values.max()),
            "Coefficient of variation": sd / mean if mean else None}


def _volume_array(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Volumes must be a nonempty, finite, nonnegative 1D array.")
    return values


@dataclass
class SimulationResult:
    config: dict
    samples: dict[str, np.ndarray]
    volumes: dict[str, np.ndarray]
    summaries: dict[str, dict]
    notes: list[str] = field(default_factory=list)
    rank_sensitivity: list[dict] = field(default_factory=list)
    sobol_sensitivity: list[dict] = field(default_factory=list)
    convergence: list[dict] = field(default_factory=list)
    precision: list[dict] = field(default_factory=list)
    correlation_names: list[str] = field(default_factory=list)
    observed_correlations: Any = None
    target_correlations: Any = None
    threshold_probability: float | None = None


def _rank_matrix(columns):
    """Spearman coefficients without significance tests or constant warnings."""
    ranks = np.column_stack([stats.rankdata(x) for x in columns])
    ranks -= ranks.mean(axis=0)
    norms = np.sqrt(np.sum(ranks**2, axis=0))
    denominator = np.outer(norms, norms)
    return np.divide(ranks.T @ ranks, denominator,
                     out=np.full(denominator.shape, np.nan), where=denominator > 0)


def rank_sensitivity(model, samples, volumes):
    rows = []
    for target, output in volumes.items():
        for name in model.marginals:
            x = samples[name]
            if np.ptp(x) == 0 or np.ptp(output) == 0:
                rho = None  # Undefined is different from zero association.
            else:
                rho = float(_rank_matrix([x, output])[0, 1])
            rows.append({"output": target, "input": name, "spearman_rho": rho})
    return rows


def variance_sensitivity(model):
    """Replicated Jansen first/total Sobol indices for independent inputs."""
    c = model.config
    if not c["sensitivity_replicates"] or not model.active:
        return []
    if model.correlated:
        model.notes.append("Variance-based Sobol indices were skipped because they require independent inputs. Rank associations remain available and include shared dependence effects.")
        return []
    n, d = c["sensitivity_n"], len(model.active)
    estimates = {}
    for replicate in range(c["sensitivity_replicates"]):
        # A and B are halves of one 2d design, not duplicate 1d sequences.
        u = _unit_cube(n, 2 * d, "sobol", _derived_seed(c["seed"], 210, replicate))
        a, b = model.transform(u[:, :d]), model.transform(u[:, d:])
        ya, yb = model.evaluate(a), model.evaluate(b)
        for name in model.active:
            ab = dict(a)
            ab[name] = b[name]
            yab = model.evaluate(ab)
            for output in ya:
                # Scale first to prevent squaring large physical volumes.
                scale = max(float(np.max(ya[output])), float(np.max(yb[output])))
                if scale == 0:
                    first = total = None
                else:
                    fa, fb, fab = ya[output] / scale, yb[output] / scale, yab[output] / scale
                    variance = float(np.var(np.r_[fa, fb]))
                    if variance == 0:
                        first = total = None
                    else:
                        first = 1 - float(np.mean((fb - fab)**2)) / (2 * variance)
                        total = float(np.mean((fa - fab)**2)) / (2 * variance)
                estimates.setdefault((output, name), []).append((first, total))
    rows = []
    for (output, name), pairs in estimates.items():
        valid = [(a, b) for a, b in pairs if a is not None]
        if not valid:
            first = total = first_sd = total_sd = None
        else:
            values = np.asarray(valid)
            first, total = map(float, values.mean(axis=0))
            first_sd, total_sd = map(float, values.std(axis=0, ddof=1)) if len(valid) > 1 else (None, None)
        rows.append({"output": output, "input": name, "first_order": first,
                     "total_order": total, "first_order_run_sd": first_sd,
                     "total_order_run_sd": total_sd, "n_per_design": n,
                     "replicates": c["sensitivity_replicates"]})
    model.notes.append("Sobol sensitivity values are estimates and are not clipped to [0, 1]. Small negative first-order estimates can reflect numerical error; error bars show between-run SD.")
    return rows


def _diagnostic_metrics(volumes, target_mmstb):
    values = {}
    for output, volume in volumes.items():
        summary = summarize(volume)
        for key in ("Mean", "P90", "P50", "P10"):
            values[(output, key)] = summary[key] / 1e6
    if target_mmstb is not None:
        values[("OIP", "Probability meeting target")] = float(np.mean(volumes["OIP"] >= target_mmstb * 1e6))
    return values


def sampling_diagnostics(model, primary_volumes):
    """Independent randomizations, never an IID bootstrap of QMC points."""
    c = model.config
    r, n = c["precision_replicates"], c["n_sim"]
    if not r:
        return [], []
    # Each size is a valid fresh design, including complete LHS strata.
    sizes = [2**p for p in range(8, n.bit_length()) if 2**p < n] + [n]
    rows, precision = [], []
    primary = _diagnostic_metrics(primary_volumes, c["target_oip_mmstb"])
    critical = float(stats.t.ppf(.975, r - 1))
    for size in sizes:
        estimates = {}
        for replicate in range(r):
            samples = model.draw(size, _derived_seed(c["seed"], 110, replicate))
            for key, value in _diagnostic_metrics(model.evaluate(samples), c["target_oip_mmstb"]).items():
                estimates.setdefault(key, []).append(value)
        for (output, metric), values in estimates.items():
            values = np.asarray(values)
            average = float(values.mean())
            sd = float(values.std(ddof=1))
            se = sd / math.sqrt(r)
            unit = "probability" if metric.startswith("Probability") else "MMSTB"
            row = {"output": output, "metric": metric, "unit": unit, "n_per_run": size,
                   "replicates": r, "replicate_average": average, "single_run_sd": sd,
                   "replicate_min": float(values.min()), "replicate_max": float(values.max()),
                   "replicate_average_se": se,
                   "replicate_average_ci95_low": average - critical * se,
                   "replicate_average_ci95_high": average + critical * se,
                   "relative_single_run_sd_percent": 100 * sd / abs(average) if average else None}
            rows.append(row)
            if size == n:
                precision.append(dict(row, primary_estimate=primary[(output, metric)]))
    model.notes.append("Sampling diagnostics describe numerical variation across independent runs. The approximate t intervals apply to the replicated average estimator, not to reservoir uncertainty; finite-sample quantile bias is not included.")
    return rows, precision


def run_simulation(config=None, *, diagnostics=True):
    """Run the reservoir model and return data without writing or displaying."""
    model = ReservoirModel(config)
    samples = model.draw()
    volumes = model.evaluate(samples)
    rank_rows = rank_sensitivity(model, samples, volumes)
    if model.active:
        observed = _rank_matrix([samples[name] for name in model.active])
    else:
        observed = np.empty((0, 0))
    sobol_rows = variance_sensitivity(model) if diagnostics else []
    convergence, precision = sampling_diagnostics(model, volumes) if diagnostics else ([], [])
    so = samples.get("So", 1 - samples["Sw"] if "Sw" in samples else None)
    samples = dict(samples, So=so, Sw=1 - so,
                   net_h=samples["h"] * samples.get("NTG", 1.0))
    threshold = model.config["target_oip_mmstb"]
    probability = float(np.mean(volumes["OIP"] >= threshold * 1e6)) if threshold is not None else None
    return SimulationResult(
        config=model.config, samples=samples, volumes=volumes,
        summaries={name: summarize(value) for name, value in volumes.items()},
        notes=model.notes, rank_sensitivity=rank_rows,
        sobol_sensitivity=sobol_rows, convergence=convergence, precision=precision,
        correlation_names=model.active, observed_correlations=observed,
        target_correlations=model.target_rank, threshold_probability=probability,
    )


def _pyplot():
    # Import lazily: calculation-only imports work on headless computers.
    import matplotlib.pyplot as plt
    return plt


def _style_axis(axis):
    axis.grid(True, alpha=.2)
    axis.spines[["top", "right"]].set_visible(False)


def _histogram_bins(values):
    """Bound the Freedman-Diaconis bin count for extreme or discrete inputs."""
    q25, q75 = np.quantile(values, [.25, .75])
    width = (2.0 / len(values)**(1 / 3)) * float(q75 - q25)
    ratio = float(np.ptp(values)) / width if width > 0 else math.sqrt(len(values))
    return max(5, min(100, math.ceil(ratio))) if math.isfinite(ratio) else 100


def plot_oip(oip, *, title="Oil in place", target_mmstb=None):
    """Return density, empirical CDF and exceedance plots in MMSTB."""
    plt = _pyplot()
    values = _volume_array(oip) / 1e6
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), layout="constrained")
    fixed = values.min() == values.max()
    if fixed:
        axes[0].axvline(values[0], color="black", label="Fixed volume")
        axes[0].set_ylabel("Fixed volume (point mass)")
    else:
        axes[0].hist(values, bins=_histogram_bins(values), density=True, facecolor=".87", edgecolor=".35", linewidth=.6)
        axes[0].set_ylabel("Probability density per MMSTB")
        # A log-space KDE stays on positive support; omit for mixed/discrete data.
        positive = values[values > 0]
        if positive.size == values.size and np.unique(values).size >= max(20, .9 * values.size):
            # A randomized subset avoids regular thinning of a Sobol sequence.
            chosen = np.random.default_rng(0).choice(positive, min(8000, positive.size), replace=False)
            try:
                kde = stats.gaussian_kde(np.log(chosen))
                x = np.geomspace(positive.min(), positive.max(), 350)
                axes[0].plot(x, kde(np.log(x)) / x, color="black", lw=1.4, label="Log-space KDE")
            except (np.linalg.LinAlgError, ValueError):
                pass
        if np.any(values == 0):
            axes[0].text(.98, .96, f"P(volume = 0): {np.mean(values == 0):.1%}",
                         transform=axes[0].transAxes, ha="right", va="top")
    unique, counts = np.unique(values, return_counts=True)
    cumulative = np.cumsum(counts) / values.size
    x = np.r_[unique[0], unique]
    axes[1].step(x, np.r_[0, cumulative], where="post", color="black", lw=1.5)
    # Left-continuous survival: P(volume >= x), retaining probability at ties.
    exceedance = 1 - (np.cumsum(counts) - counts) / values.size
    axes[2].step(np.r_[unique, unique[-1]], np.r_[exceedance, 0], where="pre", color="black", lw=1.5)
    axes[1].set_ylabel("P(volume <= x)")
    axes[2].set_ylabel("P(volume >= x)")
    quantiles = np.quantile(values, [.1, .5, .9])
    for axis in axes:
        for label, q, linestyle in zip(("P90", "P50", "P10"), quantiles, (":", "--", "-.")):
            axis.axvline(q, color=".4", linestyle=linestyle, lw=1,
                         label=f"{label}: {q:.2f}")
        if target_mmstb is not None:
            axis.axvline(target_mmstb, color="black", linestyle="-", lw=1, label="Target")
        axis.set_xlabel("Volume (MMSTB)")
        _style_axis(axis)
    axes[0].legend(fontsize=8, frameon=False)
    for axis in axes[1:]:
        axis.set_ylim(0, 1.02)
    for axis, subtitle in zip(axes, ("Distribution", "Cumulative probability", "Exceedance probability")):
        axis.set_title(subtitle, fontsize=11)
    fig.suptitle(title, fontsize=13)
    return fig


def plot_inputs(result):
    plt = _pyplot()
    names = [name for name in ORDER if name in result.config["inputs"]]
    nrows = (len(names) + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(12, 3 * nrows), squeeze=False, layout="constrained")
    field_units = result.config["unit_system"] == "field"
    for axis, name in zip(axes.flat, names):
        values = result.samples[name]
        if np.ptp(values) == 0:
            axis.axvline(values[0], color="black")
        else:
            axis.hist(values, bins=_histogram_bins(values), color=".82", edgecolor=".3", linewidth=.5)
        unit = ("acres" if field_units else "m2") if name == "A" else (
            ("ft" if field_units else "m") if name == "h" else ("volume ratio" if name == "Bo" else "fraction")
        )
        axis.set_xlabel(f"{name} ({unit})")
        axis.set_ylabel("Sample count")
        _style_axis(axis)
    for axis in list(axes.flat)[len(names):]:
        axis.set_visible(False)
    fig.suptitle("Configured input distributions", fontsize=13)
    return fig


def plot_sensitivity(result):
    plt = _pyplot()
    outputs = list(result.volumes)
    fig, axes = plt.subplots(len(outputs), 2, figsize=(12, 4 * len(outputs)), squeeze=False, layout="constrained")
    for row, output in enumerate(outputs):
        rank = [x for x in result.rank_sensitivity if x["output"] == output and x["spearman_rho"] is not None]
        rank.sort(key=lambda x: abs(x["spearman_rho"]))
        axis = axes[row, 0]
        axis.barh([x["input"] for x in rank], [x["spearman_rho"] for x in rank], color=".5")
        axis.axvline(0, color="black", lw=.8)
        axis.set_xlim(-1, 1)
        axis.set_title(f"{output}: rank associations")
        axis.set_xlabel("Spearman rho (association, not variance share)")
        sobol = [x for x in result.sobol_sensitivity if x["output"] == output and x["total_order"] is not None]
        axis = axes[row, 1]
        if sobol:
            sobol.sort(key=lambda x: x["total_order"])
            y = np.arange(len(sobol))
            axis.barh(y - .18, [x["first_order"] for x in sobol], height=.34,
                      xerr=[x["first_order_run_sd"] or 0 for x in sobol],
                      color=".8", edgecolor=".3", label="First order")
            axis.barh(y + .18, [x["total_order"] for x in sobol], height=.34,
                      xerr=[x["total_order_run_sd"] or 0 for x in sobol],
                      color=".35", label="Total order")
            axis.set_yticks(y, [x["input"] for x in sobol])
            axis.set_xlabel("Variance index; error bars = between-run SD")
            axis.legend(frameon=False)
        else:
            axis.text(.5, .5, "Variance indices unavailable\n(correlated/fixed inputs or diagnostics disabled)",
                      transform=axis.transAxes, ha="center", va="center", wrap=True)
        axis.set_title(f"{output}: independent-input variance effects")
        for axis in axes[row]:
            _style_axis(axis)
    return fig


def plot_convergence(result):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for metric, style in (("Mean", "-"), ("P90", ":"), ("P50", "--"), ("P10", "-.")):
        rows = [x for x in result.convergence if x["output"] == "OIP" and x["metric"] == metric]
        if not rows:
            continue
        n = np.asarray([x["n_per_run"] for x in rows])
        axes[0].plot(n, [x["replicate_average"] for x in rows], style, color="black", label=metric)
        axes[0].fill_between(n, [x["replicate_min"] for x in rows], [x["replicate_max"] for x in rows], color=".5", alpha=.1)
        axes[1].plot(n, [x["relative_single_run_sd_percent"] or 0 for x in rows], style, color="black", label=metric)
    axes[0].set_ylabel("OIP estimate (MMSTB)")
    axes[0].set_title("Independent-run averages and observed ranges")
    axes[1].set_ylabel("Between-run SD / estimate (%)")
    axes[1].set_title("Numerical variation, separate from reservoir uncertainty")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xlabel("Samples per run")
        axis.legend(frameon=False)
        _style_axis(axis)
    axes[0].legend(loc="upper center", ncols=4, frameon=False)
    return fig


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path.write_text(json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_rows(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _units(config):
    field_mode = config["unit_system"] == "field"
    return {"A": "acres" if field_mode else "m2", "h": "ft" if field_mode else "m",
            "net_h": "ft" if field_mode else "m", "Bo": "rb_per_STB" if field_mode else "rm3_per_sm3",
            **{name: "fraction" for name in FRACTIONS}}


def _new_output_directory(destination):
    """Preserve earlier outputs and any unrelated files in an existing folder."""
    destination = Path(destination).expanduser().resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Output destination is a file: {destination}")
    chosen = destination
    suffix = 2
    while chosen.exists() and any(chosen.iterdir()):
        chosen = destination.with_name(f"{destination.name}_{suffix}")
        suffix += 1
    chosen.mkdir(parents=True, exist_ok=True)
    return chosen


def _html_table(headers, rows):
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _format(value, digits=3):
    return "undefined" if value is None else f"{value:,.{digits}f}"


def _write_report(result, directory, figures):
    c = result.config
    tables = []
    for output, summary in result.summaries.items():
        rows = [[key, _format(summary[key] / 1e6)] for key in ("Mean", "P90", "P50", "P10", "Standard deviation")]
        tables.append(f"<h2>{html.escape(output)}</h2>" + _html_table(["Statistic", "MMSTB"], rows))
    precision_rows = []
    for row in result.precision:
        if row["output"] == "OIP":
            precision_rows.append([row["metric"], row["unit"], _format(row["primary_estimate"], 5),
                                   _format(row["replicate_average"], 5), _format(row["single_run_sd"], 5)])
    numerical = "<p>Numerical diagnostics were disabled.</p>"
    if precision_rows:
        numerical = _html_table(["Metric", "Unit", "Primary run", "Independent-run average", "Between-run SD"], precision_rows)
    target = ""
    if result.threshold_probability is not None:
        target = f"<p>P(OIP &ge; {c['target_oip_mmstb']:g} MMSTB) = <strong>{result.threshold_probability:.2%}</strong>.</p>"
    inputs = []
    units = _units(c)
    for name, specification in c["inputs"].items():
        inputs.append([name, units[name], str(specification)])
    images = []
    for title, path in figures:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        images.append(f"<h2>{html.escape(title)}</h2><img alt='{html.escape(title)}' src='data:image/png;base64,{encoded}'>")
    notes = "".join(f"<li>{html.escape(note)}</li>" for note in result.notes)
    references = "".join(f"<li><a href='{html.escape(url)}'>{html.escape(label)}</a></li>" for label, url in REFERENCES.items())
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(c['project_name'])} | Oil in place</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#111;max-width:1150px;margin:36px auto;padding:0 24px}}
h1{{font-size:27px}}h2{{font-size:20px;margin-top:32px}}p{{max-width:95ch}}img{{width:100%;height:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #bbb;padding:9px;text-align:left}}
th{{background:#eee}}.table-wrap{{overflow:auto}}.meta{{color:#444}}code{{background:#eee;padding:2px 5px}}
@media print{{body{{margin:0;font-size:11pt}}img,table{{break-inside:avoid}}}}</style></head>
<body><h1>{html.escape(c['project_name'])}: oil-in-place uncertainty</h1>
<p class="meta">Primary run: {c['n_sim']:,} samples | {html.escape(c['sampling'])} | seed {c['seed']} | version {VERSION}</p>
<p>Results use the supplied reservoir assumptions. The included defaults are example inputs.
MMSTB means million stock tank barrels. P90, P50, and P10 mean 90%, 50%, and 10% exceedance, respectively;
they are the 10th, 50th, and 90th nonexceedance quantiles. Interpolated sample percentiles need not have exactly those empirical exceedance fractions when inputs are discrete.</p>
{''.join(tables)}{target}
<h2>Numerical precision</h2>{numerical}
<p>Between-run SD measures changes caused by sampling at the stated sample size.
It is separate from the spread of possible reservoir volumes. The interval columns in sampling_precision.csv
describe the replicated average estimator. They are approximate, exclude finite-sample quantile bias,
and are not confidence intervals for the actual reservoir volume.</p>
{''.join(images)}
<h2>Reservoir inputs</h2>{_html_table(['Input', 'Unit', 'Distribution'], inputs)}
<p>Thickness basis: <strong>{html.escape(c['thickness_basis'])}</strong>.
{'Net thickness = h × NTG.' if c['thickness_basis'] == 'gross' else 'h is already net oil-bearing thickness.'}
Only one saturation is sampled; the other is derived from So + Sw = 1.</p>
<h2>Model interpretation</h2><ul>
<li>Volumetric OIP = bulk rock volume × porosity × oil saturation / Bo, converted to STB.</li>
<li>The field conversion is {ACRE_FT_TO_STB:.9f} STB per acre-ft, rather than the rounded 7758.</li>
<li>Original oil in place requires original-condition saturation and Bo. Mixed-condition inputs do not estimate original OIP consistently.</li>
<li>Recovery factor is optional and does not change OIP.</li>
<li>Rank correlations show association. Independent-input Sobol indices measure variance contributions, including interactions in total effects.</li>
<li>Sample minimum and maximum are observed simulation extremes, not guaranteed physical bounds.</li>
<li>More samples reduce numerical error; they do not correct uncertain distributions, missing geology, or incorrect dependence assumptions.</li>
{notes}</ul>
<h2>Files</h2><p>simulations.csv contains sampled and derived inputs and volumes.
summary.csv, input_summary.csv, sensitivity tables, correlations.csv, convergence.csv, and sampling_precision.csv
provide calculations in readable tables when the corresponding analysis is enabled.
configuration.json and metadata.json record how the run was generated.</p>
<h2>Methods</h2><ul>{references}</ul></body></html>"""
    (directory / "report.html").write_text(report, encoding="utf-8")


def save_outputs(result, destination, *, make_plots=True, show=False):
    """Save reproducible results, plain figures and a self-contained HTML report."""
    directory = _new_output_directory(destination)
    c = result.config
    _write_json(directory / "configuration.json", c)
    units = _units(c)
    names = [name for name in ORDER if name in result.samples] + ["net_h"]
    columns = [result.samples[name] for name in names]
    headers = [f"{name}_{units[name]}" for name in names]
    for label, values in result.volumes.items():
        prefix = "OIP" if label == "OIP" else "Recoverable_oil"
        columns.extend([values, values / 1e6, values * M3_PER_STB])
        headers.extend([f"{prefix}_STB", f"{prefix}_MMSTB", f"{prefix}_stock_m3"])
    np.savetxt(directory / "simulations.csv", np.column_stack(columns), delimiter=",",
               header=",".join(headers), comments="", fmt="%.17g")
    summary_rows = []
    for output, summary in result.summaries.items():
        for metric, value in summary.items():
            if metric == "Coefficient of variation":
                summary_rows.append({"output": output, "metric": metric, "unit": "fraction", "value": value})
            else:
                for unit, factor in (("STB", 1), ("MMSTB", 1e-6), ("stock m3", M3_PER_STB)):
                    summary_rows.append({"output": output, "metric": metric, "unit": unit, "value": value * factor})
    if result.threshold_probability is not None:
        summary_rows.append({"output": "OIP", "metric": f"P(OIP >= {c['target_oip_mmstb']:g} MMSTB)",
                             "unit": "probability", "value": result.threshold_probability})
    _write_rows(directory / "summary.csv", summary_rows)
    input_rows = []
    for name in names:
        description = summarize(result.samples[name])
        input_rows.append({"input": name, "unit": units[name], "sample_mean": description["Mean"],
                           "sample_sd": description["Standard deviation"],
                           "sample_min": description["Sample minimum"], "sample_max": description["Sample maximum"]})
    _write_rows(directory / "input_summary.csv", input_rows)
    for filename, rows in (("rank_sensitivity.csv", result.rank_sensitivity),
                           ("sobol_sensitivity.csv", result.sobol_sensitivity),
                           ("convergence.csv", result.convergence),
                           ("sampling_precision.csv", result.precision)):
        _write_rows(directory / filename, rows)
    correlation_rows = []
    for i, left in enumerate(result.correlation_names):
        for j, right in enumerate(result.correlation_names):
            value = result.observed_correlations[i, j]
            correlation_rows.append({"input_1": left, "input_2": right,
                                     "target_spearman": float(result.target_correlations[i, j]),
                                     "observed_spearman": float(value) if np.isfinite(value) else None})
    _write_rows(directory / "correlations.csv", correlation_rows)

    figures = []
    if make_plots:
        plt = _pyplot()
        specs = [("Oil-in-place distribution", "oip_distribution.png",
                  plot_oip(result.volumes["OIP"], title=c["project_name"] + ": oil in place",
                           target_mmstb=c["target_oip_mmstb"])),
                 ("Input distributions", "input_distributions.png", plot_inputs(result)),
                 ("Sensitivity", "sensitivity.png", plot_sensitivity(result))]
        if result.convergence:
            specs.append(("Convergence and sampling variation", "convergence.png", plot_convergence(result)))
        if "Recoverable oil" in result.volumes:
            specs.append(("Recoverable oil under assumed RF", "recoverable_distribution.png",
                          plot_oip(result.volumes["Recoverable oil"], title="Recoverable oil under assumed RF")))
        for title, filename, figure in specs:
            path = directory / filename
            figure.savefig(path, dpi=180, facecolor="white")
            figures.append((title, path))
            if not show:
                plt.close(figure)
    _write_report(result, directory, figures)
    _write_json(directory / "metadata.json", {
        "model_version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "configuration": c, "formula": "OIP_STB = conversion * A * h_net * phi * So / Bo",
        "acre_ft_to_stb": ACRE_FT_TO_STB, "m3_per_stb": M3_PER_STB,
        "summaries_in_stb": result.summaries, "notes": result.notes, "references": REFERENCES,
        "files": sorted(p.name for p in directory.iterdir()) + ["metadata.json"],
    })
    if show and make_plots:
        _pyplot().show()
    return directory


def print_summary(result):
    c = result.config
    print(f"\n{c['project_name']} | {c['n_sim']:,} {c['sampling']} samples | seed {c['seed']}")
    print("Units: MMSTB (million stock tank barrels); P90/P50/P10 use exceedance probability.")
    for output, summary in result.summaries.items():
        print(f"\n{output}")
        for key in ("Mean", "P90", "P50", "P10", "Standard deviation"):
            print(f"  {key:20s} {summary[key] / 1e6:12,.4f}")
    if result.threshold_probability is not None:
        print(f"\nP(OIP >= {c['target_oip_mmstb']:g} MMSTB): {result.threshold_probability:.2%}")
    for row in result.precision:
        if row["output"] == "OIP" and row["metric"] == "Mean":
            print(f"\nNumerical SD of one {c['n_sim']:,}-sample mean estimate: {row['single_run_sd']:.6f} MMSTB")
    for note in result.notes:
        print(f"  Note: {note}")


def interactive_config(config):
    """Simple optional prompts. Correlations and empirical data stay in the input files."""
    c = default_config()
    c.update(copy.deepcopy(config))
    print("Enter to keep each current setting. All porosity/saturation values are fractions.")
    print("Distribution examples: constant 1000 | uniform 800 1200 | triangular 10 15 25 | normal .21 .025")
    print("Other formats: lognormal median log_sigma | beta alpha beta low high | pert low mode high")
    print("Use OIPCALC_input.txt and its tables for empirical data, correlations, or units.")
    c["project_name"] = input(f"Project name [{c['project_name']}]: ").strip() or c["project_name"]
    units = _units(c)
    for name in list(c["inputs"]):
        while True:
            text = input(f"{name} ({units[name]}) [{c['inputs'][name]}]: ").strip()
            if not text:
                break
            parts = text.split()
            try:
                specification = [parts[0]] + [float(x) for x in parts[1:]]
                Marginal(name, specification)
            except (ValueError, IndexError) as exc:
                print(f"Please try again: {exc}")
            else:
                c["inputs"][name] = specification
                break
    while True:
        text = input(f"Samples per run [{c['n_sim']}]: ").strip()
        try:
            if text:
                c["n_sim"] = int(text)
            c["n_sim"] = _integer(c["n_sim"], "n_sim", 1)
            if c["sampling"] == "sobol" and not _power_of_two(c["n_sim"]):
                raise ValueError("Sobol sample count must be a power of two, e.g. 4096 or 16384.")
        except ValueError as exc:
            print(f"Please try again: {exc}")
        else:
            return c


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="plain-text settings file (default OIPCALC_input.txt if present)")
    parser.add_argument("--config", type=Path, help="JSON configuration file (older format)")
    parser.add_argument("--interactive", action="store_true", help="Prompt for reservoir inputs")
    parser.add_argument("--n-sim", type=int, help="Override samples per run")
    parser.add_argument("--seed", type=int, help="Override reproducible seed")
    parser.add_argument("--method", choices=("sobol", "lhs", "random"), help="Override sampling method")
    parser.add_argument("--target", type=float, help="Target OIP in MMSTB")
    parser.add_argument("--output-dir", type=Path, help="Output folder; nonempty folders are preserved")
    parser.add_argument("--no-diagnostics", action="store_true", help="Skip extra precision and variance-sensitivity runs")
    parser.add_argument("--no-plots", action="store_true", help="Save tables/report without figures")
    parser.add_argument("--show", action="store_true", help="Also display figures in a desktop window")
    parser.add_argument("--write-example-config", type=Path, help="Write editable default JSON and exit")
    args = parser.parse_args(argv)
    try:
        c = default_config()
        default_text = Path(__file__).resolve().parent / "OIPCALC_input.txt"
        if args.input and args.config:
            raise ValueError("Use --input or --config, not both.")
        if args.input:
            c = load_text_config(args.input)
        elif not args.config and default_text.exists():
            c = load_text_config(default_text)
            print(f"Settings: {default_text.name}")
        if args.config:
            loaded = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Configuration file must contain a JSON object.")
            c.update(loaded)
        for argument, key in ((args.n_sim, "n_sim"), (args.seed, "seed"),
                              (args.method, "sampling"), (args.target, "target_oip_mmstb")):
            if argument is not None:
                c[key] = argument
        if args.write_example_config:
            if args.write_example_config.exists():
                raise ValueError("Example configuration destination already exists; choose a new filename.")
            _write_json(args.write_example_config, c)
            print(f"Wrote {args.write_example_config.resolve()}")
            return 0
        if args.interactive:
            c = interactive_config(c)
        result = run_simulation(c, diagnostics=not args.no_diagnostics)
        print_summary(result)
        destination = args.output_dir or Path(__file__).resolve().parent / "oip_results" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        if not args.show:
            import matplotlib
            matplotlib.use("Agg")
        directory = save_outputs(result, destination, make_plots=not args.no_plots, show=args.show)
        print(f"\nSaved outputs: {directory}\nOpen report.html to review the run.")
        return 0
    except (OSError, ValueError, TypeError, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

