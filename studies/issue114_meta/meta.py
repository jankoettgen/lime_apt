"""Prototype of the comparison of several measurements (issue #114, step 1). Not part of the app.

One result per measurement, extracted once and kept without the dataset (Jan's decision 1:
datasets are loaded one after the other, only the results stay):

- **Means** (`extract`, `Extracted.means`): PME over all ions with its error over events
  (`multiplicity_statistics`, the multiplicity view's value), PMI, mean fragment size and the
  atomic composition over ranged ions (the composition view's functions), the field of the whole
  measurement from the chosen charge state pair (the field view's one-bin `field_map`), with the
  CSR, both errors and the counts of both peaks.
- **Local values** (`LocalMaps`): on the pixels of the top view (x-y, summed along z) of the field
  view's pixel size, the *counts* from which the field, PME and PMI per pixel follow: ions and
  ions in multiple events (PME), ranged and molecular ions (PMI), the ions of both charge states,
  and the field with its error over events per pixel (`field_projection_map`). All three on the
  grid of `projection_edges`, so the PME map of the 3D PME view and the field map of the field
  view of the same pixel size have exactly these pixels. The minimum occupancy of each quantity
  (`MinCounts`) is applied when the values are used, not when they are extracted: it can be
  changed afterwards without loading a dataset again.

The pair is chosen once for every measurement (`PairChoice`: element, lower charge, isotopes) and
found again in each measurement's own range file (`resolve_pair`), as the field view would propose
it (the isotopes with the fewest overlaps unless chosen).

Fits (`poly_fit`): polynomials of degree 1 to 3 in the plain form p0 + p1*x + p2*x**2 + p3*x**3,
by linear least squares (the colleague's `curve_fit` converges to the same solution for a model
linear in its parameters; the quadratic a*(b*x + c*x**2) + d there is the same curve with p1 = a*b,
p2 = a*c, p0 = d, but a, b, c are not determined one by one). Unweighted by default, with the
covariance scaled by the residual variance (`curve_fit`'s default); weighted with the given errors
of y taken as absolute (`absolute_sigma=True`). Errors of x are not used by either.

Session file (`save_session`, `load_session`): a ZIP archive with `session.json` (format, version,
settings, measurements with their metadata, files and means) and `maps/<id>.npz` (the local counts
of each measurement). No dataset is stored in it.

Observed multiplicity is the binomially thinned true one: PME and PMI of measurements with
different detection efficiency are not comparable without correction. The efficiency is part of
each measurement's metadata (Jan's decision 4); this prototype does not correct for it.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import threading
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

from lime_apt.analysis.charge_states import (  # since #114 step 2 in the core, not in app/
    TOLERANCE,
    ChargeStatePair,
    charge_state_pairs,
    range_charge_states,
    restrict_pair,
    suggested_isotopes,
)
from lime_apt.analysis.composition import (
    atomic_composition,
    mean_fragment_size,
    molecular_ion_fraction,
)
from lime_apt.analysis.field import (
    MIN_COUNTS,
    compute_field_maps,
    field_map_plan,
    field_projection_map_plan,
)
from lime_apt.analysis.multiplicity import (
    molecular_ion_map_counts,
    multiplicity_map_counts,
    multiplicity_statistics,
    projection_edges,
)
from lime_apt.core.events import EVENT_BLOCK
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.rrng import RrngData, assign_species

FORMAT = "lime-compare-session"
VERSION = 1

# The field view's pixel size of a projection map (`_field_compute.DEFAULT_PIXEL_SIZE`).
DEFAULT_PIXEL_SIZE = 5.0
# One detector bin of this size holds every ion at coordinate 0: the field view's whole measurement.
_ONE_BIN = 1000.0

PENDING = "pending"
DONE = "done"
FAILED = "failed"

# The metadata of a measurement, all entered by hand (Jan's decision 4; the date is proposed from
# the file): key, name, unit.
METADATA = (
    ("label", "Label", ""),
    ("date", "Date", ""),
    ("laser_energy_pJ", "Laser pulse energy", "pJ"),
    ("pulse_rate_kHz", "Pulse rate", "kHz"),
    ("base_temperature_K", "Base temperature", "K"),
    ("detection_rate_percent", "Detection rate", "%"),
    ("instrument", "Instrument", ""),
    ("efficiency", "Detection efficiency", ""),
    ("specimen", "Specimen", ""),
    ("note", "Note", ""),
)
NUMERIC_METADATA = ("laser_energy_pJ", "pulse_rate_kHz", "base_temperature_K", "detection_rate_percent", "efficiency")

# The means of `Extracted.means` that the table shows, in order; an error is `<name>_err`.
MEAN_COLUMNS = (
    "n_ions", "n_events", "pme", "pme_err", "pmi", "pmi_err", "n_ranged", "n_unranged", "n_ambiguous",
    "mean_fragment_size", "mean_fragment_size_err", "field", "field_err", "field_err_poisson",
    "csr", "csr_err", "csr_err_poisson", "n_high", "n_low",
)  # fmt: skip


# -- settings -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairChoice:
    """The charge state pair of the field, the same for every measurement (Jan's decision 5):
    element, lower charge and isotopes (None: the field view's proposal for each range file, the
    isotopes with the fewest overlaps)."""

    element: str
    n_low: int
    isotopes: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ExtractionSettings:
    """What decides an extraction: the pair, the pixel size of the local values (nm, top view) and
    the tolerance of the charge state detection (Da)."""

    pair: PairChoice
    pixel_size: float = DEFAULT_PIXEL_SIZE
    tolerance: float = TOLERANCE

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, value: dict) -> ExtractionSettings:
        pair = dict(value["pair"])
        if pair.get("isotopes") is not None:
            pair["isotopes"] = tuple(int(i) for i in pair["isotopes"])
        return cls(PairChoice(**pair), float(value["pixel_size"]), float(value["tolerance"]))


@dataclass(frozen=True)
class MinCounts:
    """Smallest occupancy of a pixel for a local value: ions of both charge states together for the
    field (the field view's `MIN_COUNTS`), all ions for PME, ranged ions for PMI. 100 ions give a
    PME of 0.5 a binomial error of 0.05 at most (more over events); the pixels of a top view hold
    far more ions than their field pair, so the field's threshold is the one that usually decides."""

    field: int = MIN_COUNTS
    pme: int = 100
    pmi: int = 100


def resolve_pair(ranges: RrngData, choice: PairChoice, tolerance: float = TOLERANCE) -> ChargeStatePair:
    """The pair of `choice` in `ranges`, restricted to its isotopes (`restrict_pair`), or to the
    isotopes the field view proposes (`suggested_isotopes`). A `ValueError` naming the pair when
    the range file has none, or nothing of it is left on the chosen isotopes."""
    found = [p for p in charge_state_pairs(ranges, tolerance=tolerance) if (p.element, p.n_low) == (choice.element, choice.n_low)]
    name = f"{choice.element} {'+' * (choice.n_low + 1)}/{'+' * choice.n_low}"
    if not found:
        raise ValueError(f"The range file has no charge state pair {name}.")
    pair = found[0]
    states = {s.range_index: s for s in range_charge_states(ranges, tolerance=tolerance)}
    isotopes = choice.isotopes if choice.isotopes is not None else suggested_isotopes(pair, states)
    restricted = restrict_pair(pair, states, isotopes)
    if restricted is None:
        raise ValueError(f"Nothing of the pair {name} is left on the isotopes {tuple(isotopes)}.")
    return restricted


# -- extraction -----------------------------------------------------------------------------------


@dataclass
class LocalMaps:
    """The local counts of one measurement on the pixels `h_edges` x `v_edges` (nm, top view: x
    and y), each array of shape (len(h_edges) - 1, len(v_edges) - 1): ions and ions of multiple
    events, ranged and molecular ions, ions of the higher and the lower charge state of the pair,
    and the field per pixel with its error over events (NaN without an ion of the higher charge
    state or of the lower one)."""

    ARRAYS = ("h_edges", "v_edges", "n_ions", "n_multi", "n_ranged", "n_molecular", "field_high", "field_low",
              "field", "field_err")  # fmt: skip

    h_edges: np.ndarray
    v_edges: np.ndarray
    n_ions: np.ndarray
    n_multi: np.ndarray
    n_ranged: np.ndarray
    n_molecular: np.ndarray
    field_high: np.ndarray
    field_low: np.ndarray
    field: np.ndarray
    field_err: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return (self.h_edges.size - 1, self.v_edges.size - 1)

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in self.ARRAYS)


@dataclass
class Extracted:
    """The result of one measurement: `settings` (what it was extracted with: the pair as found in
    its range file, pixel size, projection, tolerance, LIME version, time), `means` (plain numbers,
    NaN where there is none), `composition` (element -> (atom fraction, error over events)) and the
    local counts `maps`."""

    settings: dict
    means: dict
    composition: dict
    maps: LocalMaps


class _Zeros:
    """Coordinate 0 for every ion, just enough of an array for `field_map_plan` (size, slices):
    the field view's whole measurement without an array of n zeros."""

    def __init__(self, size: int) -> None:
        self.size = int(size)

    def __getitem__(self, key):
        start, stop, _ = key.indices(self.size)
        return np.zeros(stop - start)


def _species_index(m_n, ranges: RrngData, cancel) -> np.ndarray:
    """`assign_species(..., on_overlap="mark")` of every ion as int16 (2 bytes per ion), in blocks:
    the int64 result of the whole dataset at once would be 8 bytes per ion."""
    n = int(m_n.size)
    out = np.empty(n, dtype=np.int16 if len(ranges.species_names) < 2**15 else np.int32)
    for start in range(0, n, EVENT_BLOCK):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        stop = min(start + EVENT_BLOCK, n)
        out[start:stop] = assign_species(np.asarray(m_n[start:stop]), ranges, on_overlap="mark")
    return out


def _lime_version() -> str:
    try:
        return importlib_metadata.version("lime-apt")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def extract(
    epos,
    ranges: RrngData,
    settings: ExtractionSettings,
    *,
    cancel: threading.Event | None = None,
    progress: Callable[[str], None] | None = None,
) -> Extracted:
    """Means and local counts of one measurement (module docstring). `epos` is an `EposData` (memory
    mapped), `ranges` the measurement's range file. `progress(step)` is told the name of each step
    before it starts; `cancel` is checked between the steps and inside the long ones (`Cancelled`).
    Peak memory beyond the dataset: 2 bytes per ion for the species, plus what the LIME functions
    need (one boolean per ion for PME and the thread blocks of the field)."""

    def step(name: str) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress is not None:
            progress(name)

    step("pair")
    pair = resolve_pair(ranges, settings.pair, settings.tolerance)
    step("species")
    species = _species_index(epos.m_n, ranges, cancel)
    step("multiplicity")
    stats = multiplicity_statistics(epos.mult, epos.event)
    step("composition")
    pmi = molecular_ion_fraction(species, ranges.n_atoms, event=epos.event)
    fragment = mean_fragment_size(species, ranges.n_atoms, event=epos.event)
    atoms = atomic_composition(species, ranges.species_composition, event=epos.event)
    step("grid")
    top = Projection()
    edges = projection_edges(epos.x, epos.y, epos.z, settings.pixel_size, top, cancel=cancel)
    step("field")
    zero = _Zeros(epos.m_n.size)
    overall = field_map_plan(epos.event, zero, zero, _ONE_BIN, 1, 0)
    local = field_projection_map_plan(epos.event, epos.x, epos.y, epos.z, top, settings.pixel_size, 0, cancel, edges=edges)
    compute_field_maps(epos.m_n, epos.event, ranges, pair, [overall, local], cancel)
    step("maps")
    counts = multiplicity_map_counts(epos.x, epos.y, epos.z, epos.mult, settings.pixel_size, top, edges=edges, cancel=cancel)
    molecular = molecular_ion_map_counts(
        epos.x, epos.y, epos.z, species, ranges.n_atoms, settings.pixel_size, top, edges=edges, cancel=cancel
    )
    step("done")

    whole = overall.layout.result
    grid = local.layout.grid
    result = local.layout.result
    maps = LocalMaps(
        h_edges=np.asarray(edges[0], dtype=np.float64),
        v_edges=np.asarray(edges[1], dtype=np.float64),
        n_ions=np.asarray(counts.count_map, dtype=np.int64),
        n_multi=np.asarray(counts.multi_map, dtype=np.int64),
        n_ranged=np.asarray(molecular.count_map, dtype=np.int64),
        n_molecular=np.asarray(molecular.multi_map, dtype=np.int64),
        field_high=grid(result.high).astype(np.int64),
        field_low=grid(result.low).astype(np.int64),
        field=grid(result.field).astype(np.float64),
        field_err=grid(result.field_err).astype(np.float64),
    )
    means = {
        "n_ions": int(stats.n_ions),
        "n_events": int(stats.n_events),
        "pme": float(stats.pme),
        "pme_err": float(stats.pme_err),
        "pmi": float(pmi.fraction),
        "pmi_err": float(pmi.fraction_err),
        "n_ranged": int(pmi.n_assigned),
        "n_unranged": int(pmi.n_unranged),
        "n_ambiguous": int(pmi.n_ambiguous),
        "mean_fragment_size": float(fragment.mean),
        "mean_fragment_size_err": float(fragment.mean_err),
        "field": float(whole.field[0]),
        "field_err": float(whole.field_err[0]),
        "field_err_poisson": float(whole.field_err_poisson[0]),
        "csr": float(whole.csr[0]),
        "csr_err": float(whole.csr_err[0]),
        "csr_err_poisson": float(whole.csr_err_poisson[0]),
        "n_high": int(whole.high[0]),
        "n_low": int(whole.low[0]),
    }
    composition = {
        name: (float(f), float(e))
        for name, f, e in zip(atoms.element_names, atoms.atom_fraction, atoms.atom_fraction_err, strict=True)
    }
    used = {
        "pair": {
            "element": pair.element, "n_low": pair.n_low, "csr_label": pair.csr_label, "isotopes": list(pair.isotopes),
            "low_ranges": list(pair.low_ranges), "high_ranges": list(pair.high_ranges),
            "low_intervals": [[float(ranges.range_lower[i]), float(ranges.range_upper[i])] for i in pair.low_ranges],
            "high_intervals": [[float(ranges.range_lower[i]), float(ranges.range_upper[i])] for i in pair.high_ranges],
            "flagged": bool(pair.flagged),
        },
        "pixel_size": float(settings.pixel_size),
        "projection": top.describe(),
        "tolerance": float(settings.tolerance),
        "lime_version": _lime_version(),
        "extracted": datetime.now().astimezone().isoformat(timespec="seconds"),
    }  # fmt: skip
    return Extracted(used, means, composition, maps)


# -- values for plots and fits --------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    key: str
    name: str
    unit: str
    local: bool


QUANTITIES = {
    "field": Quantity("field", "Field", "V/nm", True),
    "pme": Quantity("pme", "PME", "", True),
    "pmi": Quantity("pmi", "PMI", "", True),
    "mean_fragment_size": Quantity("mean_fragment_size", "Mean fragment size", "atoms/ion", False),
    "laser_energy_pJ": Quantity("laser_energy_pJ", "Laser pulse energy", "pJ", False),
    "pulse_rate_kHz": Quantity("pulse_rate_kHz", "Pulse rate", "kHz", False),
    "base_temperature_K": Quantity("base_temperature_K", "Base temperature", "K", False),
    "detection_rate_percent": Quantity("detection_rate_percent", "Detection rate", "%", False),
}


def quantity(key: str) -> Quantity:
    """A plot quantity: one of `QUANTITIES` or `composition:<element>` (atom fraction)."""
    if key.startswith("composition:"):
        return Quantity(key, f"{key.split(':', 1)[1]} (atom fraction)", "", False)
    return QUANTITIES[key]


def mean_value(measurement: Measurement, key: str) -> tuple[float, float]:
    """(value, error) of a measurement for a plot quantity; NaN where there is none (a pending
    measurement, metadata not entered). Metadata have no error (NaN)."""
    nan = float("nan")
    if key in NUMERIC_METADATA:
        value = measurement.metadata.get(key)
        return (nan if value is None else float(value)), nan
    result = measurement.result
    if result is None:
        return nan, nan
    if key.startswith("composition:"):
        return tuple(float(v) for v in result.composition.get(key.split(":", 1)[1], (nan, nan)))
    return float(result.means[key]), float(result.means.get(f"{key}_err", nan))


def local_values(result: Extracted, key: str, min_counts: MinCounts) -> np.ndarray | None:
    """The local values of `key` per pixel (NaN where a pixel has fewer than its minimum
    occupancy, or no value), None for a quantity without local values."""
    maps = result.maps
    with np.errstate(divide="ignore", invalid="ignore"):
        if key == "pme":
            ok = (maps.n_ions >= max(min_counts.pme, 1))
            return np.where(ok, maps.n_multi / np.where(ok, maps.n_ions, 1), np.nan)
        if key == "pmi":
            ok = (maps.n_ranged >= max(min_counts.pmi, 1))
            return np.where(ok, maps.n_molecular / np.where(ok, maps.n_ranged, 1), np.nan)
        if key == "field":
            ok = (maps.field_high + maps.field_low >= min_counts.field) & (maps.field_low > 0) & (maps.field_high >= 1)
            return np.where(ok & np.isfinite(maps.field), maps.field, np.nan)
    return None


def local_points(result: Extracted, x_key: str, y_key: str, min_counts: MinCounts) -> tuple[np.ndarray, np.ndarray]:
    """The point cloud of one measurement: (x, y) of every pixel where both have a value, in the
    order of the pixels (C order). Empty when either quantity has no local values."""
    x, y = local_values(result, x_key, min_counts), local_values(result, y_key, min_counts)
    if x is None or y is None:
        return np.empty(0), np.empty(0)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


# -- fits -----------------------------------------------------------------------------------------


@dataclass
class PolyFit:
    """p0 + p1*x + ... + pk*x**k (`coefficients`, ascending), its `covariance`, R², the number of
    points used (`n`) and left out as not finite (`n_dropped`), `chi2` (the weighted sum of squared
    residuals; unweighted: their plain sum) and `dof` = n - (k + 1).

    R² = 1 - sum w (y - f)² / sum w (y - ȳ_w)², with w = 1/sigma² weighted (ȳ_w the weighted
    mean) and w = 1 unweighted. NaN when y does not vary."""

    degree: int
    coefficients: np.ndarray
    covariance: np.ndarray
    r2: float
    n: int
    n_dropped: int
    weighted: bool
    chi2: float
    dof: int

    @property
    def errors(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))

    def __call__(self, x):
        return np.polynomial.polynomial.polyval(np.asarray(x, dtype=np.float64), self.coefficients)

    def to_json(self) -> dict:
        return {
            "degree": self.degree, "coefficients": self.coefficients.tolist(), "errors": self.errors.tolist(),
            "covariance": self.covariance.tolist(), "r2": self.r2, "n": self.n, "n_dropped": self.n_dropped,
            "weighted": self.weighted, "chi2": self.chi2, "dof": self.dof,
        }  # fmt: skip


def poly_fit(x, y, degree: int, sigma=None) -> PolyFit:
    """Least-squares polynomial of `degree` through (x, y), weighted with the errors `sigma` of y if
    given (taken as absolute), else unweighted (covariance scaled by the residual variance, as
    `curve_fit` does by default). Points with a non-finite x, y or sigma, or sigma <= 0, are left
    out. With as many parameters as points the curve goes through them and has no errors (NaN);
    with fewer points a `ValueError`. Solved by QR on columns scaled to unit length (x up to a few
    hundred, x**3 to 1e7)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    weighted = sigma is not None
    if weighted:
        sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64).ravel(), x.shape)
        ok &= np.isfinite(sigma) & (sigma > 0)
    n_params = degree + 1
    n = int(np.count_nonzero(ok))
    if n < n_params:
        raise ValueError(f"A fit of degree {degree} needs at least {n_params} points, {n} given.")
    xs, ys = x[ok], y[ok]
    w = 1.0 / sigma[ok] if weighted else np.ones(n)
    design = np.vander(xs, n_params, increasing=True) * w[:, None]
    scale = np.linalg.norm(design, axis=0)
    scale[scale == 0] = 1.0
    q, r = np.linalg.qr(design / scale)
    coefficients = np.linalg.solve(r, q.T @ (ys * w)) / scale
    r_inv = np.linalg.inv(r)
    covariance = (r_inv @ r_inv.T) / np.outer(scale, scale)
    residuals = ys - np.polynomial.polynomial.polyval(xs, coefficients)
    chi2 = float(np.sum((w * residuals) ** 2))
    dof = n - n_params
    if not weighted:
        covariance = covariance * (chi2 / dof) if dof > 0 else np.full_like(covariance, np.nan)
    w2 = w**2
    mean = np.sum(w2 * ys) / np.sum(w2)
    total = float(np.sum(w2 * (ys - mean) ** 2))
    r2 = 1.0 - chi2 / total if total > 0 else float("nan")
    return PolyFit(degree, coefficients, covariance, r2, n, int(x.size - n), weighted, chi2, dof)


Q_SIGNS = ("p1", "p2", "trend")


def q_value(linear: PolyFit, quadratic: PolyFit, sign: str = "p2") -> float:
    """q = (R²_quad / R²_lin - 1) * s, the colleague's measure of how much the quadratic improves on
    the straight line, with the sign s of: "p1", the linear coefficient of the quadratic (the slope
    at x = 0; the script's sign(b) when its a > 0, see the report); "p2", its curvature; "trend",
    the slope of the straight line. NaN where R²_lin <= 0 (no linear trend to improve on)."""
    if sign not in Q_SIGNS:
        raise ValueError(f"sign must be one of {Q_SIGNS}, got {sign!r}")
    if not (linear.r2 > 0):
        return float("nan")
    s = {"p1": quadratic.coefficients[1], "p2": quadratic.coefficients[2], "trend": linear.coefficients[1]}[sign]
    return float((quadratic.r2 / linear.r2 - 1.0) * np.sign(s))


# -- session --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FileRef:
    """A file of a measurement as it was when it was extracted: path, size (bytes), modification
    time (ISO 8601) and, for a range file, its SHA-256."""

    path: str
    size: int | None = None
    modified: str | None = None
    sha256: str | None = None

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class Measurement:
    """One row of the comparison: its files, the metadata entered by hand, and the result once it
    is extracted (`status` DONE), or why it failed (`failure`, `status` FAILED)."""

    id: str
    epos: FileRef
    rrng: FileRef | None = None
    metadata: dict = field(default_factory=dict)
    result: Extracted | None = None
    failure: str | None = None

    @classmethod
    def new(cls, epos: FileRef, rrng: FileRef | None = None, metadata: dict | None = None) -> Measurement:
        return cls(uuid.uuid4().hex[:12], epos, rrng, dict(metadata or {}))

    @property
    def status(self) -> str:
        if self.result is not None:
            return DONE
        return FAILED if self.failure else PENDING


@dataclass
class Session:
    """The comparison: settings common to all measurements, the minimum occupancies, the
    measurements in table order, and the plot's choices (`view`: x and y, fits, colors; free
    form)."""

    settings: ExtractionSettings
    min_counts: MinCounts = field(default_factory=MinCounts)
    measurements: list[Measurement] = field(default_factory=list)
    view: dict = field(default_factory=dict)


def _plain(value):
    """`value` for strict JSON: NaN and infinities as None, tuples as lists, NumPy scalars as numbers."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _number(value):
    return float("nan") if value is None else value


def save_session(session: Session, path: str | Path) -> None:
    """Writes `session` to `path` (module docstring), through a temporary file beside it, so a
    failed write leaves the previous file as it was."""
    path = Path(path)
    measurements = []
    arrays = {}
    for m in session.measurements:
        entry = {
            "id": m.id, "epos": asdict(m.epos), "rrng": None if m.rrng is None else asdict(m.rrng),
            "metadata": m.metadata, "failure": m.failure, "result": None,
        }  # fmt: skip
        if m.result is not None:
            member = f"maps/{m.id}.npz"
            entry["result"] = {
                "settings": m.result.settings, "means": m.result.means, "composition": m.result.composition,
                "maps": member,
            }  # fmt: skip
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **{name: getattr(m.result.maps, name) for name in LocalMaps.ARRAYS})
            arrays[member] = buffer.getvalue()
        measurements.append(entry)
    header = {
        "format": FORMAT,
        "version": VERSION,
        "lime_version": _lime_version(),
        "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": session.settings.to_json(),
        "min_counts": asdict(session.min_counts),
        "view": session.view,
        "measurements": measurements,
    }
    text = json.dumps(_plain(header), indent=1, allow_nan=False, ensure_ascii=False)
    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("session.json", text)
        for member, content in arrays.items():
            archive.writestr(member, content)
    os.replace(temporary, path)


def load_session(path: str | Path) -> Session:
    """The session in `path`. A `ValueError` for a file that is not a session of this format, or one
    written by a newer version."""
    with zipfile.ZipFile(path) as archive:
        try:
            header = json.loads(archive.read("session.json"))
        except KeyError:
            raise ValueError(f"{Path(path).name} is not a LIME comparison session (no session.json).") from None
        if header.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a LIME comparison session.")
        if int(header.get("version", 0)) > VERSION:
            raise ValueError(
                f"{Path(path).name} was written by a newer LIME (session version {header['version']}, this one reads "
                f"up to {VERSION})."
            )
        measurements = []
        for entry in header["measurements"]:
            result = None
            if entry["result"] is not None:
                stored = entry["result"]
                with np.load(io.BytesIO(archive.read(stored["maps"]))) as z:
                    maps = LocalMaps(**{name: z[name] for name in LocalMaps.ARRAYS})
                means = {k: _number(v) for k, v in stored["means"].items()}
                composition = {k: tuple(_number(v) for v in pair) for k, pair in stored["composition"].items()}
                result = Extracted(stored["settings"], means, composition, maps)
            measurements.append(
                Measurement(
                    id=entry["id"],
                    epos=FileRef(**entry["epos"]),
                    rrng=None if entry["rrng"] is None else FileRef(**entry["rrng"]),
                    metadata=entry["metadata"],
                    result=result,
                    failure=entry.get("failure"),
                )
            )
    return Session(
        settings=ExtractionSettings.from_json(header["settings"]),
        min_counts=MinCounts(**header["min_counts"]),
        measurements=measurements,
        view=header.get("view", {}),
    )


# -- table ----------------------------------------------------------------------------------------


def measurement_table(session: Session) -> dict[str, list]:
    """One row per measurement: the metadata (every field of `METADATA`, then any other key), files
    and status, the means (`MEAN_COLUMNS`), the pair, and the atom fraction of every element with
    its error. None where a measurement has no value."""
    rows = session.measurements
    extra = sorted({k for m in rows for k in m.metadata} - {k for k, _, _ in METADATA})
    columns: dict[str, list] = {}
    for key in [k for k, _, _ in METADATA] + extra:
        columns[key] = [m.metadata.get(key) for m in rows]
    columns["epos"] = [m.epos.name for m in rows]
    columns["rrng"] = [None if m.rrng is None else m.rrng.name for m in rows]
    columns["status"] = [m.status for m in rows]

    def mean(m, key):
        if m.result is None:
            return None
        value = m.result.means.get(key)
        return None if value is None or (isinstance(value, float) and math.isnan(value)) else value

    for key in MEAN_COLUMNS:
        columns[key] = [mean(m, key) for m in rows]
    columns["pair"] = [None if m.result is None else
                       f"{m.result.settings['pair']['element']} {m.result.settings['pair']['csr_label']} "
                       f"({', '.join(str(i) for i in m.result.settings['pair']['isotopes'])})" for m in rows]  # fmt: skip
    columns["pixel_size_nm"] = [None if m.result is None else m.result.settings["pixel_size"] for m in rows]
    elements = sorted({e for m in rows if m.result is not None for e in m.result.composition})
    for element in elements:
        values = [None if m.result is None else m.result.composition.get(element) for m in rows]
        columns[f"composition_{element}"] = [None if v is None else v[0] for v in values]
        columns[f"composition_{element}_err"] = [None if v is None else v[1] for v in values]
    return columns


def write_table_csv(columns: dict[str, list], path: str | Path) -> None:
    """The table as plain CSV (comma, decimal point, numbers in full precision, empty where None)."""
    names = list(columns)
    n = len(next(iter(columns.values()))) if columns else 0

    def cell(value):
        if value is None:
            return ""
        if isinstance(value, float):
            return "" if math.isnan(value) else repr(value)
        return str(value)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for k in range(n):
            writer.writerow([cell(columns[name][k]) for name in names])
