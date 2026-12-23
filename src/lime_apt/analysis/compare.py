"""Meta analysis: one result per measurement, and fits across measurements (issue #114).

Several measurements of a series (e.g. different laser pulse energies) are compared in one place.
Each is loaded, reduced to its result (`extract`) and dropped again; only the results are kept
(`lime_apt.io.compare_session` stores them). A result holds:

- **Means**, each exactly the value the dataset's own view shows: PME over all ions with its error
  over events (`multiplicity_statistics`, the multiplicity view), PMI, mean fragment size and the
  atomic ("decomposed") composition over ranged ions (the composition view's functions). The
  observed multiplicity distribution is kept too, for the efficiency-corrected PME (`corrected_pme`).
- **Local counts** (`LocalMaps`) on the pixels of a projection (`ExtractionSettings.projection`:
  the top view, x-y summed along z, by default; or a side view at an angle about z, issue #126) of
  a pixel size common to all measurements: ions and ions of multiple events (local PME), ranged and
  molecular ions (local PMI), and the atoms of every element of the decomposed composition (local
  atom fraction, `atom_map_counts`, by the rule of `atomic_composition`). All on the grid of
  `projection_edges`, the grid of the 3D volume view's 2D map and of the field view's top or side
  view of the same projection and pixel size, so each local value is the one those maps export. The
  minimum occupancy (`MinCounts`) is applied when a value is used (`local_values`), not when it is
  extracted.
- **The field of every charge state pair** of the range file (`fields`, key "Sb:1" -> `PairField`,
  issue #125): of the whole measurement (the field view's one-bin `field_map`), with the charge
  state ratio, both errors and the counts of both peaks, and per pixel of the same grid
  (`field_projection_map`). All pairs in one pass over the ions
  (`lime_apt.analysis.field.compute_field_maps_for_pairs`), each bit for bit what the field view
  computes for it alone.

Each pair takes the isotopes the field view proposes for the measurement's range file
(`suggested_isotopes`), or those chosen by hand for it (`ExtractionSettings.isotopes`), the same for
every measurement; another choice computes that pair alone again (`extract_fields`). The range file
is used as read: a species deselected in the dataset list does not apply here.

Fits (`poly_fit`) are polynomials p0 + p1 x + ... + pk x**k by linear least squares, solved in the
centred and scaled variable and carried back to x (numerically stable for x close together far
from 0), unweighted by default; weighted with 1/sigma**2 of the y errors, the covariance is scaled by chi²/dof (as
`scipy.optimize.curve_fit` does without `absolute_sigma`), because the measurements of a series
scatter far more than their counting errors (a weighted fit then follows the largest dataset).
x errors are not used. `q_value` is the measure of a colleague's evaluation script,
(R²_quad / R²_lin - 1), with the sign of the curvature, sign(p2) (issue #128; the script and the
development versions of LIME before 0.22 took sign(p1), the slope at x = 0, which depends on where
x = 0 lies).
`derivatives_at_center` gives the slope and curvature of a fit at the mean of its x, with errors.

Observed multiplicity is the binomially thinned true one: PME and PMI of measurements with
different detection efficiency are not comparable without correction. `corrected_pme` corrects the
PME with the efficiency entered for the measurement (`correct_multiplicity_for_efficiency`); PMI and
the local values are not corrected. Field values rest on Kingham's model (`lime_apt.analysis.field`):
differences between measurements of the same element are the more reliable statement.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime
from importlib import metadata as importlib_metadata
from math import comb

import numpy as np

from lime_apt.analysis.charge_states import (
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
    compute_field_maps_for_pairs,
    field_map_plan,
    field_projection_map_plan,
)
from lime_apt.analysis.multiplicity import (
    MultiplicityStatistics,
    atom_map_counts,
    correct_multiplicity_for_efficiency,
    molecular_ion_map_counts,
    multiplicity_map_counts,
    multiplicity_statistics,
    projection_edges,
)
from lime_apt.core.events import EVENT_BLOCK
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import SIDE, TOP, Projection
from lime_apt.io.rrng import RrngData, assign_species

# The field view's pixel size of a projection map (nm).
DEFAULT_PIXEL_SIZE = 5.0
# Smallest occupancy of a pixel for a local PME or PMI (ions; ranged ions for PMI).
DEFAULT_MIN_COUNTS_MULTIPLICITY = 100
# One detector bin of this size holds every ion at coordinate 0: the field view's whole measurement.
_ONE_BIN = 1000.0

# The means of `Extracted.means`, in table order; an error is `<name>_err`.
MEAN_KEYS = (
    "n_ions", "n_events", "pme", "pme_err", "pmi", "pmi_err", "n_ranged", "n_unranged", "n_ambiguous",
    "mean_fragment_size", "mean_fragment_size_err",
)  # fmt: skip
# The means of each pair's field (`PairField.means`), in table order.
FIELD_KEYS = ("field", "field_err", "field_err_poisson", "csr", "csr_err", "csr_err_poisson", "n_high", "n_low")


# -- settings -------------------------------------------------------------------------------------


def pair_key(element: str, n_low: int) -> str:
    """The key of a charge state pair in a result and a session: "Sb:1" for Sb ++/+."""
    return f"{element}:{int(n_low)}"


def split_key(key: str) -> tuple[str, int]:
    element, n_low = key.rsplit(":", 1)
    return element, int(n_low)


@dataclass(frozen=True)
class PairChoice:
    """A charge state pair: element, lower charge and isotopes (None: the field view's proposal for
    each range file, the isotopes with the fewest overlapping ions)."""

    element: str
    n_low: int
    isotopes: tuple[int, ...] | None = None

    @property
    def key(self) -> str:
        return pair_key(self.element, self.n_low)

    @property
    def label(self) -> str:
        return pair_label(self.key)


def pair_label(key: str) -> str:
    """"Sb ++/+" for the key "Sb:1"."""
    element, n_low = split_key(key)
    return f"{element} {'+' * (n_low + 1)}/{'+' * n_low}"


def projection_json(projection: Projection) -> dict:
    """{"view": "top" or "side", "theta": degrees} of a projection, for a session file."""
    return {"view": projection.view, "theta": float(projection.theta)}


def projection_from_json(value) -> Projection:
    """The projection of `projection_json`; the top view for None (a file of before issue #126)."""
    if not value:
        return Projection()
    view = value.get("view", TOP)
    return Projection(view, float(value.get("theta", 0.0)) if view == SIDE else 0.0)


@dataclass(frozen=True)
class ExtractionSettings:
    """What decides an extraction: the pixel size of the local values (nm), the tolerance of the
    charge state detection (Da), the pairs whose isotopes are chosen by hand (`isotopes`, (key,
    isotopes) pairs; every other pair takes the isotopes the field view proposes for each range
    file), and the projection of the local values (`projection`, issue #126: the top view, or the
    side view at an angle the Field and 3D volume tabs offer). The field of every pair of a range
    file is extracted (issue #125)."""

    pixel_size: float = DEFAULT_PIXEL_SIZE
    tolerance: float = TOLERANCE
    isotopes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    projection: Projection = dataclass_field(default_factory=Projection)

    def isotopes_for(self, key: str) -> tuple[int, ...] | None:
        """The isotopes chosen for the pair `key`, None for the proposed ones."""
        return dict(self.isotopes).get(key)

    def with_isotopes(self, key: str, isotopes: tuple[int, ...] | None) -> ExtractionSettings:
        chosen = {k: v for k, v in self.isotopes if k != key}
        if isotopes is not None:
            chosen[key] = tuple(int(i) for i in isotopes)
        return ExtractionSettings(self.pixel_size, self.tolerance, tuple(sorted(chosen.items())), self.projection)

    def to_json(self) -> dict:
        return {"pixel_size": float(self.pixel_size), "tolerance": float(self.tolerance),
                "isotopes": {k: list(v) for k, v in self.isotopes}, "projection": projection_json(self.projection)}  # fmt: skip

    @classmethod
    def from_json(cls, value: dict) -> ExtractionSettings:
        """Also the settings of a session of version 1 (#114), which had one pair: its isotopes, if
        chosen, become the choice for that pair; and of versions 1 and 2, without a projection: the
        top view."""
        chosen = {k: tuple(int(i) for i in v) for k, v in (value.get("isotopes") or {}).items()}
        old = value.get("pair")
        if old and old.get("element") and old.get("isotopes") is not None:
            chosen[pair_key(old["element"], old["n_low"])] = tuple(int(i) for i in old["isotopes"])
        return cls(float(value["pixel_size"]), float(value["tolerance"]), tuple(sorted(chosen.items())),
                   projection_from_json(value.get("projection")))  # fmt: skip


@dataclass(frozen=True)
class MinCounts:
    """Smallest occupancy of a pixel for a local value: ions of both charge states together for the
    field (the field view's `MIN_COUNTS`), all ions for PME, ranged ions for PMI and for the atom
    fractions (issue #126). 100 ions give a PME of 0.5 a binomial error of 0.05 at most (more over
    events)."""

    field: int = MIN_COUNTS
    pme: int = DEFAULT_MIN_COUNTS_MULTIPLICITY
    pmi: int = DEFAULT_MIN_COUNTS_MULTIPLICITY
    composition: int = DEFAULT_MIN_COUNTS_MULTIPLICITY


def resolve_pair(ranges: RrngData, choice: PairChoice, tolerance: float = TOLERANCE) -> ChargeStatePair:
    """The pair of `choice` in `ranges`, restricted to its isotopes (`restrict_pair`), or to the
    isotopes the field view proposes (`suggested_isotopes`). A `ValueError` naming the pair when
    the range file has none, or nothing of it is left on the chosen isotopes."""
    found = [p for p in charge_state_pairs(ranges, tolerance=tolerance) if (p.element, p.n_low) == (choice.element, choice.n_low)]
    if not found:
        raise ValueError(f"The range file has no charge state pair {choice.label}.")
    pair = found[0]
    states = {s.range_index: s for s in range_charge_states(ranges, tolerance=tolerance)}
    isotopes = choice.isotopes if choice.isotopes is not None else suggested_isotopes(pair, states)
    restricted = restrict_pair(pair, states, isotopes)
    if restricted is None:
        raise ValueError(f"Nothing of the pair {choice.label} is left on the isotopes {tuple(isotopes)}.")
    return restricted


# -- extraction -----------------------------------------------------------------------------------


@dataclass
class LocalMaps:
    """The local counts of one measurement on the pixels `h_edges` x `v_edges` (nm, the horizontal
    and vertical axes of the projection: x and y of the top view, u and z of a side view), each
    array of shape (len(h_edges) - 1, len(v_edges) - 1): ions and ions of multiple events, ranged and
    molecular ions; and the atoms of each element of `elements` in the ranged ions (`atoms`, shape
    (len(elements), ...), issue #126). `elements` and `atoms` are None for a result extracted before
    LIME had them (a session of version 1 or 2). The field of each pair on these pixels: `PairField`."""

    ARRAYS = ("h_edges", "v_edges", "n_ions", "n_multi", "n_ranged", "n_molecular")

    h_edges: np.ndarray
    v_edges: np.ndarray
    n_ions: np.ndarray
    n_multi: np.ndarray
    n_ranged: np.ndarray
    n_molecular: np.ndarray
    elements: tuple[str, ...] | None = None
    atoms: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.h_edges.size - 1, self.v_edges.size - 1)

    @property
    def nbytes(self) -> int:
        arrays = sum(int(getattr(self, name).nbytes) for name in self.ARRAYS)
        return arrays + (0 if self.atoms is None else int(self.atoms.nbytes))


@dataclass
class PairField:
    """The field of one charge state pair of a measurement (issue #125): the pair as found in its
    range file (`pair`: element, lower charge, isotopes, ranges and their intervals, the overlap
    flag), the isotopes asked for (`requested`, None: the proposed ones), the means of the whole
    measurement (`FIELD_KEYS`: field and CSR with both errors, the counts of both peaks), and per
    pixel of `LocalMaps` the ions of the higher and the lower charge state and the field with its
    error over events (NaN without an ion of either). `error` says why there is none (e.g. nothing
    left on the chosen isotopes); the values are then NaN and the arrays empty."""

    ARRAYS = ("high", "low", "field", "field_err")

    pair: dict
    requested: tuple[int, ...] | None
    means: dict
    high: np.ndarray
    low: np.ndarray
    field: np.ndarray
    field_err: np.ndarray
    error: str | None = None

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in self.ARRAYS)


@dataclass
class Extracted:
    """The result of one measurement: `settings` (what it was extracted with: the settings asked
    for (`requested`), pixel size, projection (described, and as `projection_view` and `projection_theta`; a result of
    before issue #126 has only the description, of the top view), tolerance, LIME version, time), `means` (`MEAN_KEYS`,
    plain numbers, NaN where there is none), `composition` (element -> (atom fraction, error over
    events)), the observed multiplicity distribution (`multiplicities`, `ion_counts`,
    `ion_counts_err`, `event_counts`; for `corrected_pme`), the local counts `maps` and the field of
    every charge state pair of the range file (`fields`, key -> `PairField`)."""

    DISTRIBUTION = ("multiplicities", "ion_counts", "ion_counts_err", "event_counts")

    settings: dict
    means: dict
    composition: dict
    maps: LocalMaps
    multiplicities: np.ndarray
    ion_counts: np.ndarray
    ion_counts_err: np.ndarray
    event_counts: np.ndarray
    fields: dict = dataclass_field(default_factory=dict)

    def statistics(self) -> MultiplicityStatistics:
        """The multiplicity view's statistics of the measurement, rebuilt from what is kept."""
        n_ions, n_events = int(self.means["n_ions"]), int(self.means["n_events"])
        return MultiplicityStatistics(
            multiplicities=self.multiplicities, n_ions=n_ions, n_events=n_events,
            ion_counts=self.ion_counts, ion_counts_err=self.ion_counts_err, ion_fraction=self.ion_counts / n_ions,
            event_counts=self.event_counts, event_counts_err=np.sqrt(self.event_counts),
            event_fraction=self.event_counts / n_events, pme=float(self.means["pme"]), pme_err=float(self.means["pme_err"]),
        )  # fmt: skip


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


def lime_version() -> str:
    try:
        return importlib_metadata.version("lime-apt")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


# The steps of `extract`, in order, as `progress` names them.
STEPS = ("pairs", "species", "multiplicity", "composition", "grid", "field", "maps", "atoms")
# The steps of `extract_fields`.
FIELD_STEPS = ("pairs", "field")


def _resolved_pairs(ranges: RrngData, settings: ExtractionSettings, keys=None) -> list:
    """(key, pair restricted to its isotopes, error) of every charge state pair of `ranges` (or of
    `keys` among them), in the order `charge_state_pairs` finds them: the isotopes chosen in
    `settings`, else those the field view proposes. A pair with nothing left on the chosen isotopes
    comes with None and its error."""
    states = {s.range_index: s for s in range_charge_states(ranges, tolerance=settings.tolerance)}
    found = []
    for pair in charge_state_pairs(ranges, tolerance=settings.tolerance):
        key = pair_key(pair.element, pair.n_low)
        if keys is not None and key not in keys:
            continue
        chosen = settings.isotopes_for(key)
        isotopes = chosen if chosen is not None else suggested_isotopes(pair, states)
        restricted = restrict_pair(pair, states, isotopes)
        if restricted is None:
            error = f"Nothing of the pair {pair_label(key)} is left on the isotopes {', '.join(str(i) for i in isotopes)}."
            found.append((key, None, error))
        else:
            found.append((key, restricted, None))
    return found


def _pair_description(pair: ChargeStatePair, ranges: RrngData) -> dict:
    return {
        "element": pair.element, "n_low": pair.n_low, "csr_label": pair.csr_label, "isotopes": list(pair.isotopes),
        "low_ranges": list(pair.low_ranges), "high_ranges": list(pair.high_ranges),
        "low_intervals": [[float(ranges.range_lower[i]), float(ranges.range_upper[i])] for i in pair.low_ranges],
        "high_intervals": [[float(ranges.range_lower[i]), float(ranges.range_upper[i])] for i in pair.high_ranges],
        "flagged": bool(pair.flagged),
    }  # fmt: skip


def _pair_fields(epos, ranges, settings, resolved, edges, cancel) -> dict:
    """The `PairField` of every resolved pair, in one pass over the ions for all of them
    (`compute_field_maps_for_pairs`): the field view's whole measurement (one detector bin) and its
    map of the projection `settings.projection` (top or side view) on the grid `edges`."""
    projection = settings.projection
    shape = (len(edges[0]) - 1, len(edges[1]) - 1)
    computable = [(key, pair) for key, pair, _error in resolved if pair is not None]
    results = {}
    if computable:
        zero = _Zeros(epos.m_n.size)
        overall = field_map_plan(epos.event, zero, zero, _ONE_BIN, 1, 0)
        local = field_projection_map_plan(
            epos.event, epos.x, epos.y, epos.z, projection, settings.pixel_size, 0, cancel, edges=edges
        )
        computed = compute_field_maps_for_pairs(epos.m_n, epos.event, ranges, [p for _, p in computable], [overall, local], cancel)
        grid = local.layout.grid
        for (key, pair), (whole, result) in zip(computable, computed, strict=True):
            means = {
                "field": float(whole.field[0]),
                "field_err": float(whole.field_err[0]),
                "field_err_poisson": float(whole.field_err_poisson[0]),
                "csr": float(whole.csr[0]),
                "csr_err": float(whole.csr_err[0]),
                "csr_err_poisson": float(whole.csr_err_poisson[0]),
                "n_high": int(whole.high[0]),
                "n_low": int(whole.low[0]),
            }
            results[key] = PairField(
                pair=_pair_description(pair, ranges), requested=settings.isotopes_for(key), means=means,
                high=grid(result.high).astype(np.int64), low=grid(result.low).astype(np.int64),
                field=grid(result.field).astype(np.float64), field_err=grid(result.field_err).astype(np.float64),
            )  # fmt: skip
    nan = float("nan")
    for key, pair, error in resolved:
        if pair is None:
            element, n_low = split_key(key)
            results[key] = PairField(
                pair={"element": element, "n_low": n_low, "isotopes": list(settings.isotopes_for(key) or ())},
                requested=settings.isotopes_for(key), means={name: nan for name in FIELD_KEYS},
                high=np.zeros(shape, np.int64), low=np.zeros(shape, np.int64),
                field=np.full(shape, np.nan), field_err=np.full(shape, np.nan), error=error,
            )  # fmt: skip
    return {key: results[key] for key, _, _ in resolved}


def extract(
    epos,
    ranges: RrngData,
    settings: ExtractionSettings,
    *,
    cancel: threading.Event | None = None,
    progress: Callable[[str], None] | None = None,
) -> Extracted:
    """Means, local counts and the field of every charge state pair of one measurement (module
    docstring). `epos` is an `EposData` (memory mapped), `ranges` the measurement's range file.
    `progress(step)` is told the name of each step of `STEPS` before it starts; `cancel` is checked
    between the steps and inside the long ones (`Cancelled`). Peak memory beyond the dataset: 2
    bytes per ion for the species, plus what the LIME functions need (one boolean per ion for PME
    and the thread blocks of the field). A range file without any pair gives a result without a
    field; a pair with nothing left on its chosen isotopes one with that pair's `error`."""

    def step(name: str) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress is not None:
            progress(name)

    step("pairs")
    resolved = _resolved_pairs(ranges, settings)
    step("species")
    species = _species_index(epos.m_n, ranges, cancel)
    step("multiplicity")
    stats = multiplicity_statistics(epos.mult, epos.event)
    step("composition")
    pmi = molecular_ion_fraction(species, ranges.n_atoms, event=epos.event)
    fragment = mean_fragment_size(species, ranges.n_atoms, event=epos.event)
    atoms = atomic_composition(species, ranges.species_composition, event=epos.event)
    step("grid")
    projection = settings.projection
    edges = projection_edges(epos.x, epos.y, epos.z, settings.pixel_size, projection, cancel=cancel)
    step("field")
    fields = _pair_fields(epos, ranges, settings, resolved, edges, cancel)
    step("maps")
    counts = multiplicity_map_counts(
        epos.x, epos.y, epos.z, epos.mult, settings.pixel_size, projection, edges=edges, cancel=cancel
    )
    molecular = molecular_ion_map_counts(
        epos.x, epos.y, epos.z, species, ranges.n_atoms, settings.pixel_size, projection, edges=edges, cancel=cancel
    )
    step("atoms")
    local_atoms = atom_map_counts(
        epos.x, epos.y, epos.z, species, ranges.species_composition, settings.pixel_size, projection, edges=edges,
        cancel=cancel,
    )  # fmt: skip
    if cancel is not None and cancel.is_set():
        raise Cancelled()

    maps = LocalMaps(
        h_edges=np.asarray(edges[0], dtype=np.float64),
        v_edges=np.asarray(edges[1], dtype=np.float64),
        n_ions=np.asarray(counts.count_map, dtype=np.int64),
        n_multi=np.asarray(counts.multi_map, dtype=np.int64),
        n_ranged=np.asarray(molecular.count_map, dtype=np.int64),
        n_molecular=np.asarray(molecular.multi_map, dtype=np.int64),
        elements=tuple(local_atoms.element_names),
        atoms=np.asarray(local_atoms.atoms, dtype=np.int64),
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
    }
    composition = {
        name: (float(f), float(e))
        for name, f, e in zip(atoms.element_names, atoms.atom_fraction, atoms.atom_fraction_err, strict=True)
    }
    used = {
        "pixel_size": float(settings.pixel_size),
        "requested": settings.to_json(),  # the settings asked for (isotopes: those chosen by hand)
        "projection": projection.describe(),
        "projection_view": projection.view,  # what decides the pixels (issue #126)
        "projection_theta": float(projection.theta),
        "tolerance": float(settings.tolerance),
        "lime_version": lime_version(),
        "extracted": datetime.now().astimezone().isoformat(timespec="seconds"),
    }  # fmt: skip
    return Extracted(
        used, means, composition, maps,
        multiplicities=np.asarray(stats.multiplicities, dtype=np.int64),
        ion_counts=np.asarray(stats.ion_counts, dtype=np.int64),
        ion_counts_err=np.asarray(stats.ion_counts_err, dtype=np.float64),
        event_counts=np.asarray(stats.event_counts, dtype=np.int64),
        fields=fields,
    )  # fmt: skip


def extract_fields(
    epos,
    ranges: RrngData,
    settings: ExtractionSettings,
    keys,
    edges: tuple[np.ndarray, np.ndarray],
    *,
    cancel: threading.Event | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """The field of the pairs `keys` alone (e.g. after another isotope choice), on the grid `edges`
    of the measurement's result (`LocalMaps.h_edges`, `v_edges`): each the same, bit for bit, as
    `extract` gives for it with `settings`. Keys the range file does not have are left out.
    `progress` is told the steps of `FIELD_STEPS`."""

    def step(name: str) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress is not None:
            progress(name)

    step("pairs")
    resolved = _resolved_pairs(ranges, settings, set(keys))
    step("field")
    return _pair_fields(epos, ranges, settings, resolved, (np.asarray(edges[0]), np.asarray(edges[1])), cancel)


def corrected_pme(result: Extracted, efficiency: float, efficiency_err: float = 0.0) -> tuple[float, float]:
    """(PME, error) corrected for the detection efficiency `efficiency` (with its uncertainty), from
    the observed multiplicity distribution (`correct_multiplicity_for_efficiency`, n_max the
    largest observed multiplicity). Treat it as a lower bound of the effect of finite efficiency:
    dead time loses ions of one event jointly, which the binomial model does not cover."""
    corrected = correct_multiplicity_for_efficiency(result.statistics(), float(efficiency), float(efficiency_err))
    return float(corrected.pme), float(corrected.pme_err)


# -- values for plots and fits --------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    """A quantity a plot axis can show: `key`, display `name`, `unit`, whether it has local values
    per pixel (`local`), whether it is entered by hand (`metadata`), whether it belongs to a
    charge state pair (`per_pair`: field and CSR; `mean_value` and `local_values` then need the
    pair's key) and whether it needs an element (`per_element`: the atom fraction, issue #126; its
    values are those of `element_key(key, element)`, "composition:<element>"). `mean_value` and
    `local_values` give it in its own terms (PME, PMI and atom fractions as fractions); shown in
    `unit`, a value is multiplied by `factor` (100 for the fractions shown in % or at.%)."""

    key: str
    name: str
    unit: str
    local: bool = False
    metadata: bool = False
    factor: float = 1.0
    per_pair: bool = False
    per_element: bool = False

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name


# The atom fraction of an element after splitting every molecular ion into its atoms: the
# Composition tab's atomic composition (`atomic_composition`), not the fraction of ions.
ATOM_FRACTION_NAME = "Atom fraction (decomposed)"

QUANTITIES = {
    q.key: q
    for q in (
        Quantity("field", "Field", "V/nm", local=True, per_pair=True),
        Quantity("pme", "PME", "%", local=True, factor=100.0),
        Quantity("pme_corrected", "PME, efficiency corrected", "%", factor=100.0),
        Quantity("pmi", "PMI", "%", local=True, factor=100.0),
        Quantity("mean_fragment_size", "Mean fragment size", "atoms/ion"),
        Quantity("atom_fraction", ATOM_FRACTION_NAME, "at.%", local=True, factor=100.0, per_element=True),
        Quantity("csr", "Charge state ratio", "", per_pair=True),
        Quantity("laser_energy_pJ", "Laser pulse energy", "pJ", metadata=True),
        Quantity("base_temperature_K", "Base temperature", "K", metadata=True),
        Quantity("pulse_rate_kHz", "Pulse rate", "kHz", metadata=True),
        Quantity("detection_rate_percent", "Detection rate", "%", metadata=True),
        Quantity("efficiency", "Detection efficiency", "", metadata=True),
    )
}


def quantity(key: str) -> Quantity:
    """A plot quantity: one of `QUANTITIES` or `composition:<element>`, the atom fraction of the
    decomposed composition of that element (mean and local, in at.%)."""
    if key.startswith("composition:"):
        element = key.split(":", 1)[1]
        return Quantity(key, f"{element} {ATOM_FRACTION_NAME[:1].lower()}{ATOM_FRACTION_NAME[1:]}", "at.%", local=True, factor=100.0)
    return QUANTITIES[key]


def element_key(key: str, element: str | None) -> str:
    """The key whose values a quantity has for `element`: "composition:Sb" for the atom fraction
    (`per_element`) and "Sb", any other key as it is (and the atom fraction without an element)."""
    if element and key in QUANTITIES and QUANTITIES[key].per_element:
        return f"composition:{element}"
    return key


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def mean_value(result: Extracted | None, metadata: dict, key: str, pair: str | None = None) -> tuple[float, float]:
    """(value, error) of one measurement for a plot quantity; NaN where there is none (no result
    yet, metadata not entered, no efficiency for the corrected PME, a field without the key of a
    pair the result has, or of a pair that failed). Metadata have no error (NaN)."""
    nan = float("nan")
    q = quantity(key)
    if q.metadata:
        return _number(metadata.get(key)), nan
    if result is None or q.per_element:  # no result yet; an atom fraction without its element
        return nan, nan
    if q.per_pair:
        kept = result.fields.get(pair) if pair is not None else None
        if kept is None:
            return nan, nan
        return float(kept.means[key]), float(kept.means.get(f"{key}_err", nan))
    if key.startswith("composition:"):
        fraction, error = result.composition.get(key.split(":", 1)[1], (nan, nan))
        return float(fraction), float(error)
    if key == "pme_corrected":
        efficiency = _number(metadata.get("efficiency"))
        if not 0.0 < efficiency <= 1.0:
            return nan, nan
        efficiency_err = _number(metadata.get("efficiency_err"))
        return corrected_pme(result, efficiency, efficiency_err if efficiency_err >= 0 else 0.0)
    return float(result.means[key]), float(result.means.get(f"{key}_err", nan))


def local_values(result: Extracted, key: str, min_counts: MinCounts, pair: str | None = None) -> np.ndarray | None:
    """The local values of `key` per pixel (NaN where a pixel has fewer than its minimum
    occupancy, or no value; for the field of the pair `pair`, all NaN without it; for the atom
    fraction "composition:<element>" the element's atoms over all atoms of the pixel's ranged ions,
    all NaN for an element the range file does not have or a result without local atoms), None for
    a quantity without local values."""
    maps = result.maps
    with np.errstate(divide="ignore", invalid="ignore"):
        if key == "pme":
            ok = maps.n_ions >= max(min_counts.pme, 1)
            return np.where(ok, maps.n_multi / np.where(ok, maps.n_ions, 1), np.nan)
        if key == "pmi":
            ok = maps.n_ranged >= max(min_counts.pmi, 1)
            return np.where(ok, maps.n_molecular / np.where(ok, maps.n_ranged, 1), np.nan)
        if key == "field":
            kept = result.fields.get(pair) if pair is not None else None
            if kept is None or kept.error is not None:
                return np.full(maps.shape, np.nan)
            ok = (kept.high + kept.low >= min_counts.field) & (kept.low > 0) & (kept.high >= 1)
            return np.where(ok & np.isfinite(kept.field), kept.field, np.nan)
        if key.startswith("composition:"):
            element = key.split(":", 1)[1]
            if maps.atoms is None or maps.elements is None or element not in maps.elements:
                return np.full(maps.shape, np.nan)
            total = maps.atoms.sum(axis=0)
            ok = (maps.n_ranged >= max(min_counts.composition, 1)) & (total > 0)
            return np.where(ok, maps.atoms[maps.elements.index(element)] / np.where(ok, total, 1), np.nan)
    return None


def local_points(
    result: Extracted, x_key: str, y_key: str, min_counts: MinCounts, pair: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The point cloud of one measurement: (x, y) of every pixel where both have a value, in the
    order of the pixels (C order); a field that of the pair `pair`. Empty when either quantity has
    no local values."""
    x, y = local_values(result, x_key, min_counts, pair), local_values(result, y_key, min_counts, pair)
    if x is None or y is None:
        return np.empty(0), np.empty(0)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


# -- fits -----------------------------------------------------------------------------------------


FIT_NAMES = {1: "linear", 2: "quadratic", 3: "cubic"}


@dataclass
class PolyFit:
    """p0 + p1*x + ... + pk*x**k (`coefficients`, ascending), its `covariance`, R², the number of
    points used (`n`) and left out as not finite (`n_dropped`), `chi2` (the weighted sum of squared
    residuals; unweighted: their plain sum) and `dof` = n - (k + 1).

    R² = 1 - sum w (y - f)² / sum w (y - ȳ_w)², with w = 1/sigma² weighted (ȳ_w the weighted
    mean) and w = 1 unweighted; NaN when y does not vary. `r2_adjusted` = 1 - (1 - R²)(n - 1)/dof.
    With dof = 0 the curve goes through the points: R², the adjusted R² and the errors mean nothing
    then (`through_points`).

    The fit is solved in t = (x - `center`) / `scale` (`poly_fit`); `centred` are its coefficients
    in t, from which the curve is evaluated (in x itself the sum of large terms of opposite sign
    loses the digits that matter when x varies little far from 0)."""

    degree: int
    coefficients: np.ndarray
    covariance: np.ndarray
    r2: float
    n: int
    n_dropped: int
    weighted: bool
    chi2: float
    dof: int
    center: float = 0.0
    scale: float = 1.0
    centred: np.ndarray | None = None
    centred_covariance: np.ndarray | None = None  # of `centred`, scaled as `covariance`

    @property
    def errors(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))

    @property
    def through_points(self) -> bool:
        return self.dof == 0

    @property
    def r2_adjusted(self) -> float:
        if self.dof <= 0 or not np.isfinite(self.r2):
            return float("nan")
        return float(1.0 - (1.0 - self.r2) * (self.n - 1) / self.dof)

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else float("nan")

    @property
    def name(self) -> str:
        return FIT_NAMES.get(self.degree, f"degree {self.degree}")

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.centred is None:
            return np.polynomial.polynomial.polyval(x, self.coefficients)
        return np.polynomial.polynomial.polyval((x - self.center) / self.scale, self.centred)

    def to_json(self) -> dict:
        return {
            "degree": self.degree, "coefficients": self.coefficients.tolist(), "errors": self.errors.tolist(),
            "covariance": self.covariance.tolist(), "r2": self.r2, "r2_adjusted": self.r2_adjusted, "n": self.n,
            "n_dropped": self.n_dropped, "weighted": self.weighted, "chi2": self.chi2, "dof": self.dof,
            "center": self.center, "scale": self.scale,
        }  # fmt: skip


def poly_fit(x, y, degree: int, sigma=None) -> PolyFit:
    """Least-squares polynomial of `degree` through (x, y), unweighted, or weighted with the errors
    `sigma` of y (module docstring: the covariance is scaled by chi²/dof either way, as
    `curve_fit` does by default). Points with a non-finite x, y or sigma, or sigma <= 0, are left
    out. With as many parameters as points the curve goes through them and has no errors (NaN).

    Solved in t = (x - c) / s, c the mean of the x used and s their largest distance from it, so
    that the columns 1, t, t², ... lie between -1 and 1 (by a singular value decomposition), and
    carried back to x: p_j = sum_k q_k C(k, j) (-c)^(k-j) / s^k for the coefficients q_k in t, the
    covariance with the same linear map. In x itself the columns 1, x, x², ... of values close
    together far from 0 (a field of 23.667 ± 1e-7 V/nm) are nearly parallel, and the solution lost
    its minimum: R² of the quadratic below that of the straight line. The coefficients in x can
    still be large where x varies little: they are those of the least-squares curve.

    A `ValueError` names why there is no fit: fewer points than parameters, x at fewer different
    values than parameters (a straight line through points of one x is not determined), or x so
    close together that double precision does not determine the polynomial."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    weighted = sigma is not None
    if weighted:
        sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64).ravel(), x.shape)
        ok &= np.isfinite(sigma) & (sigma > 0)
    n_params = degree + 1
    n = int(np.count_nonzero(ok))
    name = FIT_NAMES.get(degree, f"degree {degree}")
    if n < n_params:
        raise ValueError(f"A {name} fit needs at least {n_params} points, {n} given.")
    xs, ys = x[ok], y[ok]
    distinct = int(np.unique(xs).size)
    if distinct < n_params:
        raise ValueError(f"A {name} fit needs x at {n_params} different values at least; the {n} points "
                         f"have {distinct}: the polynomial is not determined.")  # fmt: skip
    center = float(np.mean(xs))
    scale = float(np.max(np.abs(xs - center)))
    w = 1.0 / sigma[ok] if weighted else np.ones(n)
    design = np.vander((xs - center) / scale, n_params, increasing=True) * w[:, None]
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    if not singular[-1] > singular[0] * max(design.shape) * np.finfo(np.float64).eps:
        raise ValueError(f"The x of the {n} points lie too close together for a {name} fit: "
                         "the polynomial is not determined in double precision.")  # fmt: skip
    centred = vt.T @ ((u.T @ (ys * w)) / singular)
    centred_covariance = (vt.T / singular**2) @ vt
    # p(x) = sum_k q_k ((x - c)/s)^k = sum_j x^j sum_k q_k C(k, j) (-c)^(k-j) / s^k
    to_x = np.zeros((n_params, n_params))
    for k in range(n_params):
        for j in range(k + 1):
            to_x[j, k] = comb(k, j) * (-center) ** (k - j) / scale**k
    coefficients = to_x @ centred
    covariance = to_x @ centred_covariance @ to_x.T
    residuals = ys - np.polynomial.polynomial.polyval((xs - center) / scale, centred)
    chi2 = float(np.sum((w * residuals) ** 2))
    dof = n - n_params
    covariance = covariance * (chi2 / dof) if dof > 0 else np.full_like(covariance, np.nan)
    centred_covariance = centred_covariance * (chi2 / dof) if dof > 0 else np.full_like(centred_covariance, np.nan)
    w2 = w**2
    mean = np.sum(w2 * ys) / np.sum(w2)
    total = float(np.sum(w2 * (ys - mean) ** 2))
    r2 = 1.0 - chi2 / total if total > 0 else float("nan")
    return PolyFit(degree, coefficients, covariance, r2, n, int(x.size - n), weighted, chi2, dof, center, scale, centred,
                   centred_covariance)  # fmt: skip


def q_value(linear: PolyFit, quadratic: PolyFit) -> float:
    """q = (R²_quad / R²_lin - 1) * sign(p2), the measure of the colleague's script: how much the
    quadratic improves on the straight line, with the sign of its curvature (+ convex, - concave).

    The script, and the development versions of LIME before 0.22, took the sign of p1, the slope of the parabola at x = 0 (the
    script's sign(b) in a*(b*x + c*x**2) + d): a point mostly far outside the data, so the sign
    depended on where x = 0 lies (issue #128). The magnitude is the same. NaN where R²_lin <= 0 or
    either fit goes through its points (no degree of freedom)."""
    if linear.through_points or quadratic.through_points or not (linear.r2 > 0):
        return float("nan")
    return float((quadratic.r2 / linear.r2 - 1.0) * curvature_sign(quadratic))


@dataclass(frozen=True)
class CenterDerivatives:
    """Slope p'(x̄) and curvature p''(x̄) of a fit at `center`, the mean x̄ of the points it used,
    with their errors (NaN for a fit through its points)."""

    center: float
    slope: float
    slope_error: float
    curvature: float
    curvature_error: float


def derivatives_at_center(fit: PolyFit) -> CenterDerivatives:
    """The slope and curvature of `fit` at the mean of its x, with errors from its covariance.

    The fit is solved in t = (x - x̄) / s (`poly_fit`), so at x̄ (t = 0) p'(x̄) = q1 / s and
    p''(x̄) = 2 q2 / s², their variances those of q1 and q2 divided by s² and s⁴: no evaluation of
    the large coefficients in x, which cancel where x varies little far from 0. A straight line has
    curvature 0 exactly."""
    q = fit.centred if fit.centred is not None else fit.coefficients
    cov = fit.centred_covariance if fit.centred_covariance is not None else fit.covariance
    s = fit.scale
    slope, slope_error = float(q[1] / s), float(np.sqrt(cov[1, 1]) / s)
    if fit.degree < 2:
        return CenterDerivatives(fit.center, slope, slope_error, 0.0, 0.0)
    return CenterDerivatives(fit.center, slope, slope_error, float(2.0 * q[2] / s**2), float(2.0 * np.sqrt(cov[2, 2]) / s**2))


def curvature_sign(quadratic: PolyFit) -> float:
    """sign(p2) of a quadratic: +1 convex (bends up), -1 concave; NaN through its points."""
    return float("nan") if quadratic.through_points else float(np.sign(quadratic.coefficients[2]))
