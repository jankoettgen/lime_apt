"""Reader for .rrng range files.

Text format with `[Ions]` and `[Ranges]` sections. A Range line has the form

    RangeN=lower upper Vol:<volume> Element1:Count1 [Element2:Count2 ...] Color:RRGGBB

Ranges sharing the same element/count composition (e.g. different charge
states of the same species) are grouped into one species.
EPOSA's `modifyepos.m` (legacy MATLAB application) assigns species by
looping over every ion and every range (O(n*m)); this reader
instead returns sorted range boundaries so lookup can use
`np.searchsorted` (see `assign_species`).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from lime_apt.core.threads import ordered_map, thread_count

_SECTION_RE = re.compile(r"^\[(?P<name>[A-Za-z]+)\]$")
_KV_RE = re.compile(r"^(?P<key>[^=]+)=(?P<value>.*)$")

# Ions per block of `assign_species` (issue #51): its transients are a few arrays of 8 bytes per
# ion, about 100 MB per block, instead of gigabytes over a whole large dataset.
_ASSIGN_BLOCK = 1 << 22
# Memory of one thread assigning one block: the range indices, their clipped copy (int64 each),
# the masks and the converted masses.
_ASSIGN_BYTES_PER_ION = 32


@dataclass
class RrngData:
    """Ion species and mass ranges parsed from a .rrng file.

    `range_lower`, `range_upper` and `range_species` are aligned, sorted
    ascending by `range_lower`. `range_species` indexes into
    `species_names`/`species_colors`/`n_atoms`; several ranges may share one
    species index (e.g. different charge states of the same composition).

    `overlaps` lists every index pair `(i, j)`, `i < j`, into the sorted
    range arrays with a genuine interval overlap (`range_lower[j] <
    range_upper[i]`); ranges that merely touch at a shared boundary
    (`range_lower[j] == range_upper[i]`) are not included. Overlapping
    ranges are not an error at read time; see `assign_species` for how they
    are handled at lookup time. A range is half-open, `[lower, upper)`: a
    point exactly on a boundary two touching ranges share belongs to the
    upper one.

    `species_composition` is aligned with `species_names`: each entry is an
    `(element, count)` tuple per element of that species, in the order the
    range file lists them (e.g. `FeO` from `Fe:1 O:1` is
    `(("Fe", 1), ("O", 1))`; `Fe2` from `Fe:2` is `(("Fe", 2),)`). `n_atoms`
    is `sum(count for _, count in composition)`.
    """

    species_names: list[str]
    species_colors: list[str | None]
    species_composition: list[tuple[tuple[str, int], ...]]
    n_atoms: np.ndarray
    range_lower: np.ndarray
    range_upper: np.ndarray
    range_species: np.ndarray
    overlaps: list[tuple[int, int]]


def _parse_range_value(value: str) -> tuple[float, float, list[tuple[str, int]], str | None]:
    tokens = value.split()
    lower = float(tokens[0])
    upper = float(tokens[1])
    color = None
    composition: list[tuple[str, int]] = []
    for token in tokens[2:]:
        key, _, val = token.partition(":")
        if key.lower() == "vol":
            continue
        if key.lower() == "color":
            color = val
            continue
        composition.append((key, int(val)))
    return lower, upper, composition, color


def _species_name(composition: list[tuple[str, int]]) -> str:
    return "".join(
        element if count == 1 else f"{element}{count}" for element, count in composition
    )


def _check_ions_section(
    ion_number_declared: int | None,
    ion_names_declared: list[str],
    ranges_raw: list[tuple[float, float, list[tuple[str, int]], str | None]],
) -> None:
    if ion_number_declared is not None and ion_number_declared != len(ion_names_declared):
        warnings.warn(
            f"[Ions] declares Number={ion_number_declared} but "
            f"{len(ion_names_declared)} Ion entries were found",
            stacklevel=3,
        )

    elements_used = {element for _, _, composition, _ in ranges_raw for element, _ in composition}
    declared = set(ion_names_declared)
    missing_from_ions = elements_used - declared
    unused_ions = declared - elements_used
    if missing_from_ions or unused_ions:
        warnings.warn(
            "[Ions] section does not match elements used in [Ranges]: "
            f"missing from [Ions]={sorted(missing_from_ions)}, "
            f"declared but unused={sorted(unused_ions)}",
            stacklevel=3,
        )


def _find_overlaps(range_lower: np.ndarray, range_upper: np.ndarray) -> list[tuple[int, int]]:
    """All index pairs `(i, j)`, `i < j`, with a genuine overlap (`range_lower[j] < range_upper[i]`).

    Ranges that only touch at a shared boundary (`range_lower[j] ==
    range_upper[i]`) do not count as overlapping.

    `range_lower`/`range_upper` must already be sorted ascending by
    `range_lower`. Checking every pair directly would be O(n^2); instead,
    ranges are first split into maximal runs ("clusters") that are mutually
    reachable through a chain of overlaps — a new cluster starts wherever a
    range's lower bound is at or beyond the highest upper bound seen so far,
    at which point nothing before it can still be open. Only within a
    cluster is every pair checked, so the common case of few or no
    overlapping ranges stays close to linear; a run of many mutually
    overlapping ranges costs quadratic time in that run's own size, not in
    the total number of ranges.
    """
    n = range_lower.size
    if n < 2:
        return []

    running_max_upper = np.maximum.accumulate(range_upper)
    starts_new_cluster = np.empty(n, dtype=bool)
    starts_new_cluster[0] = True
    starts_new_cluster[1:] = range_lower[1:] >= running_max_upper[:-1]

    cluster_starts = np.flatnonzero(starts_new_cluster).tolist()
    cluster_ends = [*cluster_starts[1:], n]

    overlaps: list[tuple[int, int]] = []
    for start, end in zip(cluster_starts, cluster_ends):
        for i, j in combinations(range(start, end), 2):
            if range_lower[j] < range_upper[i]:
                overlaps.append((i, j))
    return overlaps


def read_rrng(path: str | Path) -> RrngData:
    """Read a .rrng file into an `RrngData` of species names/colors and sorted mass ranges."""
    section = None
    ranges_raw: list[tuple[float, float, list[tuple[str, int]], str | None]] = []
    ion_number_declared: int | None = None
    ion_names_declared: list[str] = []

    # utf-8-sig strips a leading BOM if present; plain utf-8 would leave it
    # attached to the first line and break the first section header match.
    with open(Path(path), encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith((";", "#")):
                continue

            section_match = _SECTION_RE.match(line)
            if section_match:
                section = section_match.group("name").lower()
                continue

            kv_match = _KV_RE.match(line)
            if not kv_match:
                continue
            key = kv_match.group("key").strip()
            value = kv_match.group("value").strip()

            if section == "ions":
                if key.lower() == "number":
                    ion_number_declared = int(value)
                elif key.lower().startswith("ion"):
                    ion_names_declared.append(value)
                continue

            if section != "ranges":
                continue
            if not key.lower().startswith("range"):
                continue

            lower, upper, composition, color = _parse_range_value(value)
            if not composition:
                continue
            ranges_raw.append((lower, upper, composition, color))

    if not ranges_raw:
        raise ValueError(f"no ranges found in {path}")

    _check_ions_section(ion_number_declared, ion_names_declared, ranges_raw)

    species_index: dict[str, int] = {}
    species_names: list[str] = []
    species_colors: list[str | None] = []
    species_composition: list[tuple[tuple[str, int], ...]] = []
    species_n_atoms: list[int] = []
    lower_list: list[float] = []
    upper_list: list[float] = []
    species_list: list[int] = []

    for lower, upper, composition, color in ranges_raw:
        name = _species_name(composition)
        if name not in species_index:
            species_index[name] = len(species_names)
            species_names.append(name)
            species_colors.append(color)
            species_composition.append(tuple(composition))
            species_n_atoms.append(sum(count for _, count in composition))
        lower_list.append(lower)
        upper_list.append(upper)
        species_list.append(species_index[name])

    n_atoms = np.asarray(species_n_atoms, dtype=np.int64)
    range_lower = np.asarray(lower_list, dtype=np.float64)
    range_upper = np.asarray(upper_list, dtype=np.float64)
    range_species = np.asarray(species_list, dtype=np.int64)

    order = np.argsort(range_lower, kind="stable")
    range_lower = range_lower[order]
    range_upper = range_upper[order]
    range_species = range_species[order]

    overlaps = _find_overlaps(range_lower, range_upper)

    return RrngData(
        species_names=species_names,
        species_colors=species_colors,
        species_composition=species_composition,
        n_atoms=n_atoms,
        range_lower=range_lower,
        range_upper=range_upper,
        range_species=range_species,
        overlaps=overlaps,
    )


def filter_species(ranges: RrngData, excluded: set[str]) -> RrngData:
    """`ranges` with every range belonging to a species name in `excluded` dropped.

    Lets a GUI deselect individual species for display (see
    `app.load_worker.Dataset.effective_ranges`) without touching the range
    file on disk: an excluded species' ranges are removed from
    `range_lower`/`range_upper`/`range_species`, so `assign_species` (and
    anything built on it) treats its ions exactly as if that species had no
    ranges in the file at all — they fall through to species index -1,
    "unranged". `species_names`/`species_colors`/`species_composition`/
    `n_atoms` are left untouched, so every other species keeps its index
    and an excluded species can be re-included at any time without
    perturbing anyone else's. `overlaps` is recomputed, since dropping
    ranges can only remove overlaps, never introduce one.

    Returns `ranges` itself (no copy) if `excluded` is empty or matches no
    species name — the common case where nothing is deselected — since
    every consumer already accepts the original object.
    """
    if not excluded:
        return ranges
    excluded_indices = {i for i, name in enumerate(ranges.species_names) if name in excluded}
    if not excluded_indices:
        return ranges

    keep = ~np.isin(ranges.range_species, list(excluded_indices))
    range_lower = ranges.range_lower[keep]
    range_upper = ranges.range_upper[keep]
    range_species = ranges.range_species[keep]
    overlaps = _find_overlaps(range_lower, range_upper)
    return replace(
        ranges,
        range_lower=range_lower,
        range_upper=range_upper,
        range_species=range_species,
        overlaps=overlaps,
    )


def _overlap_message(ranges: RrngData) -> str:
    parts = []
    for i, j in ranges.overlaps:
        name_i = ranges.species_names[ranges.range_species[i]]
        name_j = ranges.species_names[ranges.range_species[j]]
        parts.append(
            f"[{ranges.range_lower[i]}, {ranges.range_upper[i]}] ({name_i}) overlaps "
            f"[{ranges.range_lower[j]}, {ranges.range_upper[j]}] ({name_j})"
        )
    return "Overlapping ranges: " + "; ".join(parts)


def _prefix_sum_at(counts: np.ndarray, cumsum: np.ndarray) -> np.ndarray:
    """`cumsum[counts - 1]`, treating `counts == 0` as sum 0 (`cumsum` has no index -1)."""
    idx = counts - 1
    valid = idx >= 0
    result = np.zeros(counts.shape, dtype=cumsum.dtype)
    result[valid] = cumsum[idx[valid]]
    return result


def _assign_species_with_overlaps(m_n: np.ndarray, ranges: RrngData) -> np.ndarray:
    """Count, for each ion, how many ranges cover it; resolve species if they all agree.

    Correct for arbitrarily many overlapping/nested ranges (not just pairs),
    via a sweep over sorted range starts and ends rather than a fixed number
    of neighboring candidates. Coverage counts are obtained the standard
    way: the number of ranges active at `x` is the number started by `x`
    (lower <= x) minus the number already ended at `x` (upper <= x, a range
    being half-open), both accumulated via `np.searchsorted` over the sorted
    endpoints.

    To recover the species of the active ranges without a loop over ranges,
    the same started-minus-ended running sum is computed not over a
    constant weight of 1 per range, but over `species_index + 1` per range
    (a second, identical sweep tracks the sum of *squared* weights). Two or
    more active ranges that all belong to the same species are then not
    ambiguous: their weights are equal, so the active set has zero variance
    (`sum_sq * count == sum**2`), and that shared species is assigned rather
    than -2. Only an active set spanning more than one distinct species
    gets -2.
    """
    lower = ranges.range_lower  # sorted ascending
    upper = ranges.range_upper  # aligned with `lower`'s order, not itself sorted
    species = ranges.range_species  # aligned with `lower`'s order

    weights = species.astype(np.int64) + 1  # +1 so a species index of 0 is still a distinguishable weight
    sq_weights = weights * weights
    cumsum_started = np.cumsum(weights)
    cumsum_sq_started = np.cumsum(sq_weights)

    upper_order = np.argsort(upper, kind="stable")
    sorted_upper = upper[upper_order]
    cumsum_ended = np.cumsum(weights[upper_order])
    cumsum_sq_ended = np.cumsum(sq_weights[upper_order])

    m_n = np.asarray(m_n)
    count_started = np.searchsorted(lower, m_n, side="right")
    count_ended = np.searchsorted(sorted_upper, m_n, side="right")
    count_active = count_started - count_ended

    sum_active = _prefix_sum_at(count_started, cumsum_started) - _prefix_sum_at(
        count_ended, cumsum_ended
    )
    sum_sq_active = _prefix_sum_at(count_started, cumsum_sq_started) - _prefix_sum_at(
        count_ended, cumsum_sq_ended
    )

    covered = count_active >= 1
    homogeneous = covered & (sum_sq_active * count_active == sum_active**2)

    result = np.full(m_n.shape, -1, dtype=species.dtype)
    result[homogeneous] = sum_active[homogeneous] // count_active[homogeneous] - 1
    result[covered & ~homogeneous] = -2
    return result


def assign_species(
    m_n: np.ndarray,
    ranges: RrngData,
    on_overlap: str = "raise",
    *,
    n_threads: int | None = None,
    cancel=None,
) -> np.ndarray:
    """Assign each ion a species index from `ranges.range_species`.

    A range is half-open: an ion is in it when `lower <= m_n < upper`. A
    mass exactly on a boundary two touching ranges share therefore belongs
    to the upper range, whether or not the file has an overlap elsewhere,
    and a mass exactly on the upper end of a range with no range adjoining
    is in no range.

    Returns -1 for ions that fall in no range. If `ranges.overlaps` is
    non-empty, `on_overlap` controls the behavior:

    - "raise" (default): raise `ValueError` naming the overlapping ranges.
    - "mark": ions falling into ranges of more than one distinct species get
      -2; ions whose covering range(s) all share one species still get that
      species index, even if more than one range covers them.

    Without overlaps, both modes take the same fast `np.searchsorted` path
    on the sorted range lower bounds (no loop over ranges): the rightmost
    range whose lower bound is `<=` the point is the only candidate.

    The ions go in blocks of `_ASSIGN_BLOCK` on `n_threads` threads (None: from the free memory,
    `lime_apt.core.threads.thread_count`; follow-up of issue #68). Each block writes its own slice
    of the result, which every ion gets from its own mass alone, so the result is the same as
    one block after the other, bit for bit. `cancel` is checked before every block
    (`lime_apt.core.pairs.Cancelled`).
    """
    if on_overlap not in ("raise", "mark"):
        raise ValueError(f"on_overlap must be 'raise' or 'mark', got {on_overlap!r}")

    m_n = np.asarray(m_n)
    if ranges.overlaps and on_overlap == "raise":
        raise ValueError(_overlap_message(ranges))

    lower = ranges.range_lower
    upper = ranges.range_upper
    species = ranges.range_species

    # Ion by ion, so in blocks (issue #51): over all ions at once the int64 range indices, their
    # clipped copy and the masks took 4.5 GiB for 122 million ions, beside the result.
    result = np.full(m_n.shape, -1, dtype=species.dtype)
    flat_m_n = m_n.reshape(-1)
    flat_result = result.reshape(-1)

    def assign(start: int) -> None:
        block = flat_m_n[start : start + _ASSIGN_BLOCK]
        if ranges.overlaps:
            flat_result[start : start + _ASSIGN_BLOCK] = _assign_species_with_overlaps(block, ranges)
            return
        idx = np.searchsorted(lower, block, side="right") - 1
        valid = idx >= 0
        idx_clipped = np.clip(idx, 0, lower.size - 1)
        in_range = valid & (block < upper[idx_clipped])
        flat_result[start : start + _ASSIGN_BLOCK][in_range] = species[idx_clipped[in_range]]

    starts = range(0, flat_m_n.size, _ASSIGN_BLOCK)
    if n_threads is None:
        n_threads = 1  # one block (e.g. a caller that goes in blocks itself): nothing to choose or log
        if len(starts) > 1:
            per_thread = _ASSIGN_BYTES_PER_ION * _ASSIGN_BLOCK
            n_threads = thread_count(per_thread, n_blocks=len(starts), purpose="species assignment")
    for _ in ordered_map(assign, starts, n_threads, cancel):
        pass
    return result
