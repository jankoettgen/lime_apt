"""Ion-species composition metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lime_apt.analysis.event_ratio import _groups, ratios_in_blocks
from lime_apt.core.events import EVENT_BLOCK, event_blocks, events_in_order

# The functions below go over the ions in blocks of whole events (issue #51): selecting the
# ranged ions of a whole dataset made int64/float64 copies of them -- species, event, atoms per
# ion, one numerator per element -- 4.4 GiB on 122 million ions. Counts are summed as integers over
# the blocks, the errors over events come from `ratio_over_event_blocks`; both are bit-identical
# to the computation over all ions at once. An event array not in order goes as one block.
# Issue #91: the blocks run on threads (`_ratios`, `event_ratio.ratios_in_blocks`), the sums
# combined in block order, and the atom fractions of all elements share one pass; bit-identical.

# Memory of one thread per ion of a block (`_ratios`): the ranged ions' events, species and
# weights, and the transients of `_groups` (about 40 bytes per ion and ratio).
COMPOSITION_BYTES_PER_ION = 64
COMPOSITION_BYTES_PER_ION_AND_RATIO = 48


def _ratios(blocks, block_values, n_ratios: int, purpose: str):
    """`ratios_in_blocks` of 1-bin ratios over `blocks` on threads: `block_values(a, b)` gives
    `(event, [(numerator, denominator), ...], extra)` of the ions a:b, one pair per ratio; returns
    the ratios and the blocks' extras in block order."""

    def block_groups(a, b, first):
        event, weights, extra = block_values(a, b)
        event = np.asarray(event)
        return [_groups(event, z, n, None, 1) for z, n in weights], extra

    bytes_per_ion = COMPOSITION_BYTES_PER_ION + COMPOSITION_BYTES_PER_ION_AND_RATIO * n_ratios
    return ratios_in_blocks(blocks, block_groups, [1] * n_ratios, bytes_per_ion=bytes_per_ion, purpose=purpose)


def _blocks(species_index: np.ndarray, event: np.ndarray | None) -> list[tuple[int, int]]:
    """`(start, stop)` ion ranges: whole events in order (`event_blocks`), or everything at once
    when `event` is not in order; without `event` (counting only) plain blocks of ions."""
    n = species_index.size
    if event is None:
        return [(k, min(k + EVENT_BLOCK, n)) for k in range(0, n, EVENT_BLOCK)]
    if not events_in_order(event):
        return [(0, n)]
    return list(event_blocks(event, EVENT_BLOCK))


def _count(blocks, species_index: np.ndarray, value: int) -> int:
    return sum(int(np.count_nonzero(species_index[a:b] == value)) for a, b in blocks)


def _count_assigned(blocks, species_index: np.ndarray) -> int:
    return sum(int(np.count_nonzero(species_index[a:b] >= 0)) for a, b in blocks)


def _assigned_ion_counts(blocks, species_index: np.ndarray, n_species: int) -> np.ndarray:
    """`np.bincount(species_index[assigned], minlength=n_species).astype(np.int64)`, by blocks."""
    counts = np.zeros(n_species, dtype=np.int64)
    for a, b in blocks:
        block = species_index[a:b]
        found = np.bincount(block[block >= 0], minlength=n_species).astype(np.int64)
        if found.size > counts.size:
            counts = np.concatenate([counts, np.zeros(found.size - counts.size, np.int64)])
        counts[: found.size] += found
    return counts


def ranged_and_molecular(species_block: np.ndarray, n_atoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The definition of PMI's two sets for the ions of one block: which ions are ranged
    (`species_index >= 0`; unranged -1 and ambiguous -2 are in neither set), and, of those ranged
    ions only, which are molecular (their species has more than one atom). `molecular_ion_fraction`
    sums the second over the first; `lime_apt.analysis.multiplicity.molecular_ion_counts` counts
    the same two sets per voxel, so the voxels add up to the whole tip's numerator and denominator."""
    assigned = species_block >= 0
    return assigned, n_atoms[species_block[assigned]] > 1


@dataclass
class MolecularIonFraction:
    """PMI: fraction of ranged ions belonging to a molecular (multi-atom) species.

    Only ranged ions (`species_index >= 0`) enter numerator and
    denominator; unranged ions (-1) and ions ambiguously covered by ranges
    of more than one species (-2) are excluded from both, but reported
    separately as `n_unranged`/`n_ambiguous`.

    Errors are taken over events, not ions, since the ions of one event are
    correlated (docs/user_guide.md#multiplicity-errors and docs/user_guide.md#statistics-local): `fraction_err`
    is the error of the ratio estimator over events
    (`lime_apt.analysis.event_ratio.ratio_over_events`, each event
    contributing its ranged ions), NaN for fewer than two events with an
    ranged ion; `n_molecular_err` is the error of a count summed over
    events, `sqrt(sum_e (molecular ions of event e)^2)`.
    """

    fraction: float
    fraction_err: float
    n_molecular: int
    n_molecular_err: float
    n_assigned: int
    n_unranged: int
    n_ambiguous: int


def molecular_ion_fraction(
    species_index: np.ndarray, n_atoms: np.ndarray, *, event: np.ndarray
) -> MolecularIonFraction:
    """Compute PMI from per-ion species indices and per-species atom counts.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for ions
    ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index into `n_atoms` otherwise.
    `n_atoms` is per-species, as in `lime_apt.io.rrng.RrngData.n_atoms`.

    PMI is the fraction of ranged ions whose species is molecular (more
    than one atom) rather than monatomic. If there are no ranged ions,
    `fraction` and `fraction_err` are NaN. `event` is the per-ion event
    index; see `MolecularIonFraction` for how the errors use it.
    """
    species_index = np.asarray(species_index)
    n_atoms = np.asarray(n_atoms)
    event = np.asarray(event)
    blocks = _blocks(species_index, event)

    n_unranged = _count(blocks, species_index, -1)
    n_ambiguous = _count(blocks, species_index, -2)
    n_assigned = _count_assigned(blocks, species_index)

    def molecular_values(a, b):
        """The ranged ions' events and whether their species is molecular, and how many are."""
        assigned, molecular = ranged_and_molecular(species_index[a:b], n_atoms)
        return event[a:b][assigned], [(molecular, None)], int(np.count_nonzero(molecular))

    (over_events,), counts = _ratios(blocks, molecular_values, 1, "molecular ion fraction")
    n_molecular = sum(counts)
    n_molecular_err = float(over_events.numerator_err[0])

    if n_assigned > 0:
        fraction = n_molecular / n_assigned
        fraction_err = float(over_events.ratio_err[0])
    else:
        fraction = float("nan")
        fraction_err = float("nan")

    return MolecularIonFraction(
        fraction=fraction,
        fraction_err=fraction_err,
        n_molecular=n_molecular,
        n_molecular_err=n_molecular_err,
        n_assigned=n_assigned,
        n_unranged=n_unranged,
        n_ambiguous=n_ambiguous,
    )


@dataclass
class MeanFragmentSize:
    """Mean number of atoms per detected ion, over ranged ions only.

    Like `MolecularIonFraction`, the denominator is exclusively ranged
    ions (`species_index >= 0`); unranged ions (-1) and ions ambiguously
    covered by ranges of more than one species (-2) enter neither the sum
    nor the count and are reported separately as `n_unranged`/`n_ambiguous`.

    `mean` is the summed atom count over ranged ions divided by
    `n_assigned`, a ratio of two sums over ions. `mean_err` is its error
    over events, as for `MolecularIonFraction.fraction_err`: the ratio
    estimator with the atoms of each event's ranged ions as numerator and
    their number as denominator.

    `distribution` maps each atom count to the number of ranged ions
    with that count (`{atoms: n_ions}`, ascending keys); it sums to
    `n_assigned`. If there are no ranged ions, `mean` and `mean_err` are
    NaN and `distribution` is empty; with fewer than two events with an
    ranged ion `mean_err` is NaN (no spread to estimate).
    """

    mean: float
    mean_err: float
    n_assigned: int
    distribution: dict[int, int] = field(default_factory=dict)
    n_unranged: int = 0
    n_ambiguous: int = 0


def mean_fragment_size(
    species_index: np.ndarray, n_atoms: np.ndarray, *, event: np.ndarray
) -> MeanFragmentSize:
    """Compute the mean atoms-per-ion from per-ion species indices and per-species atom counts.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for
    ions ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index into `n_atoms` otherwise.
    `n_atoms` is per-species, as in `lime_apt.io.rrng.RrngData.n_atoms`.

    The result is the mean over ranged ions of the number of atoms in
    each ion's species: `sum(n_atoms[species]) / n_assigned`. See
    `MeanFragmentSize` for the fields, the denominator convention shared
    with `molecular_ion_fraction`, and how `mean_err` is taken over events
    (`event`, the per-ion event index).
    """
    species_index = np.asarray(species_index)
    n_atoms = np.asarray(n_atoms)
    event = np.asarray(event)
    blocks = _blocks(species_index, event)

    n_unranged = _count(blocks, species_index, -1)
    n_ambiguous = _count(blocks, species_index, -2)
    n_assigned = _count_assigned(blocks, species_index)

    def atom_values(a, b):
        """The ranged ions' events and the atoms of their species; their tally and sum."""
        block = species_index[a:b]
        assigned = block >= 0
        atoms = n_atoms[block[assigned]]
        return event[a:b][assigned], [(atoms, None)], (*np.unique(atoms, return_counts=True), np.sum(atoms))

    (over_events,), extras = _ratios(blocks, atom_values, 1, "mean fragment size")
    tally: dict[int, int] = {}
    total = None
    for values, counts, block_total in extras:  # in block order
        for v, c in zip(values, counts, strict=True):
            tally[int(v)] = tally.get(int(v), 0) + int(c)
        total = block_total if total is None else total + block_total
    distribution = {v: tally[v] for v in sorted(tally)}

    if n_assigned > 0:
        mean = float(total / n_assigned)
    else:
        mean = float("nan")

    mean_err = float(over_events.ratio_err[0])

    return MeanFragmentSize(
        mean=mean,
        mean_err=mean_err,
        n_assigned=n_assigned,
        distribution=distribution,
        n_unranged=n_unranged,
        n_ambiguous=n_ambiguous,
    )


@dataclass
class SpeciesDistribution:
    """Per-species ion counts over one dataset, plus unranged/ambiguous ion counts.

    `ion_counts[s]`/`ion_fraction[s]` are for species `s`, indexing into
    `n_atoms`/`RrngData.species_names` the same way `species_index` does.
    Like `MolecularIonFraction`/`MeanFragmentSize`, only ranged ions
    (`species_index >= 0`) enter `ion_counts`, and `ion_fraction` divides by
    `n_assigned` — the composition among *identified* ions, not all
    detected ions. `n_unranged`/`n_ambiguous` are reported separately, with
    `n_unranged_fraction`/`n_ambiguous_fraction` of the *total* ion count
    instead: unranged and ambiguous ions are by definition outside the
    ranged pool, so expressing their share of it would be circular.
    """

    ion_counts: np.ndarray
    ion_fraction: np.ndarray
    n_assigned: int
    n_unranged: int
    n_unranged_fraction: float
    n_ambiguous: int
    n_ambiguous_fraction: float
    n_total: int


@dataclass
class AtomicComposition:
    """Sample composition in atom percent per element, over ranged ions only.

    Every ranged ion (`species_index >= 0`) contributes the atoms of its
    species; a monatomic ion contributes one atom of one element, a
    polyatomic ion contributes every atom of its formula (e.g. an FeO ion
    contributes one Fe atom and one O atom). Unranged ions (-1) and ions
    ambiguously covered by ranges of more than one species (-2) contribute
    nothing, consistent with `MolecularIonFraction`/`MeanFragmentSize`/
    `SpeciesDistribution`. `n_atoms_total` is the denominator: the total
    number of atoms counted this way, not the number of ions.

    `element_names`/`atom_counts`/`atom_fraction`/`atom_fraction_err` are
    aligned, one entry per element that appears in any species of the range
    file (so an element with zero observed atoms still gets a zero entry),
    sorted alphabetically by element symbol.

    `atom_fraction_err` is the error of each element's atom fraction over
    events (`lime_apt.analysis.event_ratio.ratio_over_events`): numerator
    the element's atoms in an event's ranged ions, denominator all atoms
    of them. Taking events as the unit covers both correlations a binomial
    error over atoms would miss — between the ions of one event, and
    between the atoms of one polyatomic ion, which arrive together (both
    atoms of an FeO ion are Fe-and-O together, not two independent draws).

    If `n_atoms_total` is 0, `atom_fraction` is all zero (not NaN, so it
    can still be shown in an all-zero table) and `atom_fraction_err` is all
    NaN, as it is with fewer than two events with a ranged ion.
    """

    element_names: list[str]
    atom_counts: np.ndarray
    atom_fraction: np.ndarray
    atom_fraction_err: np.ndarray
    n_assigned: int
    n_atoms_total: int


def element_atoms(species_composition: list[tuple[tuple[str, int], ...]]) -> tuple[list[str], np.ndarray]:
    """The decomposition of the species into their elements (issue #126): the elements of every
    species, sorted by symbol, and per species the number of atoms of each (int64, shape (n_species,
    n_elements)). An ion of species s contributes row s; `atomic_composition` sums that over the
    ranged ions of the whole dataset, `lime_apt.analysis.multiplicity.atom_map_counts` per pixel."""
    names = sorted({element for composition in species_composition for element, _ in composition})
    position = {element: i for i, element in enumerate(names)}
    atoms = np.zeros((len(species_composition), len(names)), dtype=np.int64)
    for species, composition in enumerate(species_composition):
        for element, count in composition:
            atoms[species, position[element]] += int(count)
    return names, atoms


def atomic_composition(
    species_index: np.ndarray,
    species_composition: list[tuple[tuple[str, int], ...]],
    *,
    event: np.ndarray,
) -> AtomicComposition:
    """Compute the sample's atom-percent composition per element.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for ions
    ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index otherwise. `species_composition`
    is per-species, as in `lime_apt.io.rrng.RrngData.species_composition`:
    for species `s`, a tuple of `(element, count)` pairs giving that
    species' formula.

    Each ranged ion contributes the atoms of its species to that
    element's tally; the denominator (`n_atoms_total`) is the total number
    of atoms tallied this way, not the number of ions — a dataset with many
    polyatomic ions counts more atoms than ions. See `AtomicComposition`
    for the fields and how `atom_fraction_err` is taken over events
    (`event`, the per-ion event index).
    """
    species_index = np.asarray(species_index)
    event = np.asarray(event)
    n_species = len(species_composition)
    blocks = _blocks(species_index, event)

    element_names, atoms_of = element_atoms(species_composition)

    n_assigned = _count_assigned(blocks, species_index)

    ion_counts = _assigned_ion_counts(blocks, species_index, n_species)
    ion_counts = ion_counts[:n_species]

    atom_counts = ion_counts @ atoms_of  # every ranged ion with the atoms of its species, as integers

    n_atoms_total = int(np.sum(atom_counts))

    if n_atoms_total > 0:
        atom_fraction = atom_counts / n_atoms_total
        # Per species: atoms of each element, and all atoms; per ranged ion by lookup.
        element_atoms_f = atoms_of.astype(np.float64)
        atoms_per_species = element_atoms_f.sum(axis=1)

        def element_values(a, b):
            """The ranged ions' events and, per element, their atoms of it and all their atoms."""
            block = species_index[a:b]
            assigned_species = block[block >= 0]
            total = atoms_per_species[assigned_species]
            weights = [(element_atoms_f[assigned_species, k], total) for k in range(len(element_names))]
            return event[a:b][block >= 0], weights, None

        # every element's error from one pass over the ions (issue #91)
        ratios, _ = _ratios(blocks, element_values, len(element_names), "atomic composition")
        atom_fraction_err = np.array([r.ratio_err[0] for r in ratios])
    else:
        atom_fraction = np.zeros(len(element_names))
        atom_fraction_err = np.full(len(element_names), float("nan"))

    return AtomicComposition(
        element_names=element_names,
        atom_counts=atom_counts,
        atom_fraction=atom_fraction,
        atom_fraction_err=atom_fraction_err,
        n_assigned=n_assigned,
        n_atoms_total=n_atoms_total,
    )


def species_distribution(species_index: np.ndarray, n_species: int) -> SpeciesDistribution:
    """Per-species ion counts from per-ion species indices.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for ions
    ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index otherwise. `n_species` is the
    number of species a range file defines (`len(RrngData.species_names)`),
    not merely the highest index actually observed — a species with zero
    hits still gets a zero entry in `ion_counts`/`ion_fraction`, so the
    result always has one entry per species in the range file.

    If there are no ranged ions, `ion_fraction` is all zero (not NaN, so
    it can still be shown in an all-zero table rather than a table of NaNs);
    `n_unranged_fraction`/`n_ambiguous_fraction` are NaN only if
    `species_index` is empty.
    """
    species_index = np.asarray(species_index)
    n_total = species_index.size
    blocks = _blocks(species_index, None)

    n_unranged = _count(blocks, species_index, -1)
    n_ambiguous = _count(blocks, species_index, -2)
    n_assigned = _count_assigned(blocks, species_index)

    ion_counts = _assigned_ion_counts(blocks, species_index, n_species)
    ion_counts = ion_counts[:n_species]
    ion_fraction = ion_counts / n_assigned if n_assigned > 0 else np.zeros(n_species)

    if n_total > 0:
        n_unranged_fraction = n_unranged / n_total
        n_ambiguous_fraction = n_ambiguous / n_total
    else:
        n_unranged_fraction = float("nan")
        n_ambiguous_fraction = float("nan")

    return SpeciesDistribution(
        ion_counts=ion_counts,
        ion_fraction=ion_fraction,
        n_assigned=n_assigned,
        n_unranged=n_unranged,
        n_unranged_fraction=n_unranged_fraction,
        n_ambiguous=n_ambiguous,
        n_ambiguous_fraction=n_ambiguous_fraction,
        n_total=n_total,
    )
