"""Two-body decay channels of the molecular ions in a range file and their tracks (issue #26).

A molecular ion of mass M and charge n that splits in flight into two charged fragments
(m_a, q_a) and (m_b, q_b) does not show up at the fragments' own mass-to-charge ratios but on a
curve, its decay track, in the Saxey histogram (docs/user_guide.md#saxey-dissociation). This module finds the
channels a range file allows and computes their tracks; `lime_apt.analysis.dissociation` counts
the pairs on them.

Channels (docs/user_guide.md#saxey-channels):

1. The ions of the range file: (composition, charge) of every range, the charge from the
   isotopologue test of `lime_apt.analysis.charge_states` -- charge n where some isotopic
   composition of the range's species has its M/n in the range, or, for a range that holds none,
   within `TOLERANCE` around it. A range can give more than one ion; a range that gives none is
   reported (`DecayChannels.unresolved_ranges`), not guessed. Compositions are compared with their
   elements in alphabetical order, whatever order the range file lists them in (`Te3Ge3` is
   `Ge3Te3`).
2. Parents: every ion with charge >= 2 and at least two atoms.
3. Every split of the parent's atoms into two non-empty parts (mass conservation) and of its
   charge into two charges >= 1 (charge conservation) whose two fragments, with exactly these
   charges, are ions of the range file. Neutral fragments are left out: such a pair has only one
   detected ion. Only two-body decays.
4. Per channel one track per combination of the fragments' isotopologues (each fragment's
   isotopologues >= 1 % of its most abundant one, merged when closer than 0.05 Da; combinations
   >= 2 % of the most abundant one), the values of the study.
5. A channel whose fragment lies at the parent's own m/n (e.g. Sb2Te2 2+ -> SbTe+ + SbTe+) has a
   track of no length: it is listed as degenerate and has no track to draw or count.

The track formula, with alpha the fraction of the tip potential still ahead of the parent when
it decays (alpha = 1 on the tip, alpha = 0 after the full acceleration), and no kinetic energy
released in the decay: fragment i appears at

    (m/n)_i = m_i / ((m_i / M) n (1 - alpha) + q_i alpha),

its own m_i/q_i at alpha = 1 (the node) and the parent's M/n at alpha = 0 (the parent end on the
diagonal). In reciprocal coordinates, 1/(m/n)_i = (n/M)(1 - alpha) + (q_i/m_i) alpha, every track
is a straight segment from the node to the point (n/M, n/M).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from lime_apt.analysis.charge_states import MAX_CHARGE, TOLERANCE, _isotopologues
from lime_apt.core.ion_names import ion_name as ion_display_name
from lime_apt.io.isotopes import natural_isotopes
from lime_apt.io.rrng import RrngData

# Isotopologues of one fragment kept for its tracks: at least this fraction of its most abundant
# one; isotopologues closer than ISOTOPOLOGUE_MERGE (Da) are one (abundance-weighted mass).
MIN_ISOTOPOLOGUE_ABUNDANCE = 0.01
ISOTOPOLOGUE_MERGE = 0.05
# Combinations of the two fragments' isotopologues kept as tracks: at least this fraction of the
# most abundant combination.
MIN_TRACK_ABUNDANCE = 0.02
# A fragment whose m/q is within this relative distance of the parent's M/n makes its channel
# degenerate (a track of no length).
DEGENERATE_DISTANCE = 2e-3


def _charge_suffix(n: int) -> str:
    return "+" if n == 1 else f" {n}+"


def canonical_composition(composition) -> tuple[tuple[str, int], ...]:
    """`composition` with its elements in alphabetical order and each element once."""
    counts: dict[str, int] = {}
    for element, count in composition:
        counts[element] = counts.get(element, 0) + int(count)
    return tuple(sorted((e, c) for e, c in counts.items() if c > 0))


def _formula(composition) -> str:
    return "".join(f"{e}{c if c > 1 else ''}" for e, c in composition)


def mean_mass(composition) -> float:
    """Abundance-weighted mean mass (Da) of a composition from the natural isotopes."""
    table = natural_isotopes()
    total = 0.0
    for element, count in composition:
        isotopes = table[element]
        total += count * sum(i.mass * i.abundance for i in isotopes) / sum(i.abundance for i in isotopes)
    return total


@dataclass(frozen=True)
class DecayIon:
    """An ion of the range file: composition (alphabetical) and charge. `name` is the formula as
    the range file writes the species (not part of the comparison)."""

    composition: tuple[tuple[str, int], ...]
    charge: int
    name: str = field(default="", compare=False)

    @property
    def mass(self) -> float:
        """Mean mass (Da) from the natural isotopes."""
        return mean_mass(self.composition)

    @property
    def mass_to_charge(self) -> float:
        return self.mass / self.charge

    @property
    def n_atoms(self) -> int:
        return sum(c for _, c in self.composition)

    @property
    def label(self) -> str:
        """E.g. "Sb2Te3 2+", "SbTe+"."""
        return (self.name or _formula(self.composition)) + _charge_suffix(self.charge)

    @property
    def display_label(self) -> str:
        """The label for the screen: `Sb₂Te₃²⁺`, `SbTe⁺` (`core/ion_names.py`). `label` stays the
        ASCII spelling that exports, caches and logs use."""
        return ion_display_name(self.name, self.charge) if self.name else ion_display_name(self.composition, self.charge)

    @property
    def _sort_label(self) -> str:
        # The label of the dissociation study (issue #26, not published), which fixes the channel numbering.
        return f"{_formula(self.composition)}({self.charge}+)"


@dataclass(frozen=True)
class DecayChannel:
    """parent -> fragment_a + fragment_b, fragment_a the one of lower m/q.

    `track_mass_a`, `track_mass_b` are the fragment masses (Da) of the isotopologue tracks and
    `track_weight` their relative abundance (summing to 1). `number` counts the channels of one
    range file from 1, by the parent's m/n."""

    number: int
    parent: DecayIon
    fragment_a: DecayIon
    fragment_b: DecayIon
    track_mass_a: np.ndarray = field(repr=False, compare=False)
    track_mass_b: np.ndarray = field(repr=False, compare=False)
    track_weight: np.ndarray = field(repr=False, compare=False)
    degenerate: bool = False

    @property
    def label(self) -> str:
        """E.g. "Sb2Te3 2+ -> SbTe+ + SbTe2+"."""
        return f"{self.parent.label} -> {self.fragment_a.label} + {self.fragment_b.label}"

    @property
    def equation(self) -> str:
        """The decay equation with an arrow, for display only (subscript atom counts, superscript
        charges); `label` is the ASCII form for exports."""
        return f"{self.parent.display_label} → {self.fragment_a.display_label} + {self.fragment_b.display_label}"

    def mean_track(self, alpha) -> tuple[np.ndarray, np.ndarray]:
        """The track of the fragments' mean masses: apparent m/n of fragment a and b at `alpha`."""
        return apparent_mass_to_charge(
            self.fragment_a.mass, self.fragment_a.charge, self.fragment_b.mass, self.fragment_b.charge, alpha
        )


@dataclass(frozen=True)
class DecayChannels:
    """The channels of a range file and the ions they come from.

    `ions` maps every ion of the range file to the indices of its ranges; `unresolved_ranges` are
    ranges for which no charge 1 ... `MAX_CHARGE` puts an isotopologue of their species in the
    range, not even within the tolerance."""

    channels: tuple[DecayChannel, ...]
    ions: dict = field(repr=False)
    unresolved_ranges: tuple[int, ...] = ()

    @property
    def parents(self) -> tuple[DecayIon, ...]:
        seen: dict[DecayIon, None] = {}
        for channel in self.channels:
            seen.setdefault(channel.parent, None)
        return tuple(seen)


def apparent_mass_to_charge(m_a, q_a, m_b, q_b, alpha):
    """Apparent m/n of both fragments of a parent (m_a + m_b, q_a + q_b) decaying at `alpha`
    (module docstring): returns (x, y), fragment a's and fragment b's."""
    parent, n = m_a + m_b, q_a + q_b
    alpha = np.asarray(alpha, dtype=np.float64)
    x = m_a / ((m_a / parent) * n * (1 - alpha) + q_a * alpha)
    y = m_b / ((m_b / parent) * n * (1 - alpha) + q_b * alpha)
    return x, y


def isotopologue_masses(
    composition, min_relative: float = MIN_ISOTOPOLOGUE_ABUNDANCE, merge: float = ISOTOPOLOGUE_MERGE
) -> list[tuple[float, float]]:
    """(mass, abundance) of the isotopologues of `composition`, abundance >= `min_relative` of
    the largest, isotopologues closer than `merge` Da merged (abundance-weighted mass), sorted by
    mass. Built atom by atom as in the study:
    masses are binned to `merge` after each atom, and compositions below 1e-4 of the largest
    are dropped on the way."""
    table = natural_isotopes()
    dist = [(0.0, 1.0)]
    for element, count in composition:
        isotopes = [(i.mass, i.abundance) for i in table[element]]
        for _ in range(count):
            new: dict[int, tuple[float, float]] = {}
            for m0, a0 in dist:
                for m1, a1 in isotopes:
                    key = round((m0 + m1) / merge)
                    mm, aa = new.get(key, (0.0, 0.0))
                    new[key] = (mm + (m0 + m1) * a0 * a1, aa + a0 * a1)
            dist = [(mm / aa, aa) for mm, aa in new.values()]
            top = max(a for _, a in dist)
            dist = [(m, a) for m, a in dist if a >= 1e-4 * top]
    top = max(a for _, a in dist)
    return sorted((m, a) for m, a in dist if a >= min_relative * top)


def _charges_in(masses: list[float], lower: float, upper: float, max_charge: int) -> list[int]:
    """Charges 1 ... `max_charge` at which one of `masses` has its m/n in [lower, upper]."""
    return [n for n in range(1, max_charge + 1) if any(lower <= m / n <= upper for m in masses)]


def range_file_decay_ions(
    ranges: RrngData, tolerance: float = TOLERANCE, max_charge: int = MAX_CHARGE
) -> tuple[dict[DecayIon, tuple[int, ...]], tuple[int, ...]]:
    """The ions of `ranges` with the indices of their ranges, and the ranges that gave no ion
    (step 1 of the module docstring)."""
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    found: dict[DecayIon, list[int]] = {}
    unresolved = []
    isotopologue_cache: dict[tuple, list[float]] = {}
    for index, (lower, upper, species) in enumerate(
        zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True)
    ):
        composition = canonical_composition(ranges.species_composition[species])
        if composition not in isotopologue_cache:
            isotopologue_cache[composition] = sorted({iso.mass for iso in _isotopologues(composition)})
        masses = isotopologue_cache[composition]
        if not masses:
            unresolved.append(index)
            continue
        found_charges = _charges_in(masses, float(lower), float(upper), max_charge)
        if not found_charges and tolerance > 0:
            found_charges = _charges_in(masses, float(lower) - tolerance, float(upper) + tolerance, max_charge)
        if not found_charges:
            unresolved.append(index)
            continue
        name = ranges.species_names[species]
        for n in found_charges:
            ion = DecayIon(composition, n, name)
            found.setdefault(ion, []).append(index)
    return {ion: tuple(idx) for ion, idx in found.items()}, tuple(unresolved)


def _splits(composition):
    """Every split of a composition's atoms into two non-empty parts (each split twice, as (A, B)
    and (B, A))."""
    elements = [e for e, _ in composition]
    counts = [c for _, c in composition]
    for take in itertools.product(*[range(c + 1) for c in counts]):
        rest = [c - t for c, t in zip(counts, take, strict=True)]
        if sum(take) == 0 or sum(rest) == 0:
            continue
        yield (
            tuple((e, t) for e, t in zip(elements, take, strict=True) if t),
            tuple((e, r) for e, r in zip(elements, rest, strict=True) if r),
        )


def _tracks(a: DecayIon, b: DecayIon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iso_a = isotopologue_masses(a.composition)
    iso_b = isotopologue_masses(b.composition)
    m_a, m_b, w = [], [], []
    for ma, wa in iso_a:
        for mb, wb in iso_b:
            m_a.append(ma)
            m_b.append(mb)
            w.append(wa * wb)
    weight = np.asarray(w)
    keep = weight >= MIN_TRACK_ABUNDANCE * weight.max()
    return np.asarray(m_a)[keep], np.asarray(m_b)[keep], weight[keep] / weight[keep].sum()


def _is_degenerate(m_a, q_a, m_b, q_b) -> bool:
    parent = m_a + m_b
    n = q_a + q_b
    return bool(
        np.any(np.abs(q_a / m_a - n / parent) * m_a / q_a < DEGENERATE_DISTANCE)
        or np.any(np.abs(q_b / m_b - n / parent) * m_b / q_b < DEGENERATE_DISTANCE)
    )


def make_channel(number: int, parent: DecayIon, fragment_a: DecayIon, fragment_b: DecayIon) -> DecayChannel:
    """The channel parent -> fragment_a + fragment_b with its isotopologue tracks (step 4 of the
    module docstring), whether or not the ions are in a range file -- e.g. a hypothetical
    channel to test. The fragments are put in order of
    m/q; their atoms and charges must add up to the parent's."""
    if canonical_composition(fragment_a.composition + fragment_b.composition) != parent.composition:
        raise ValueError(f"{fragment_a.label} + {fragment_b.label} is not {parent.label}")
    if fragment_a.charge + fragment_b.charge != parent.charge or min(fragment_a.charge, fragment_b.charge) < 1:
        raise ValueError(f"the charges of {fragment_a.label} + {fragment_b.label} do not add up to {parent.label}")
    a, b = sorted((fragment_a, fragment_b), key=lambda i: (i.mass_to_charge, i._sort_label))
    m_a, m_b, w = _tracks(a, b)
    return DecayChannel(number, parent, a, b, m_a, m_b, w, degenerate=_is_degenerate(m_a, a.charge, m_b, b.charge))


def ion(formula: str, charge: int) -> DecayIon:
    """A `DecayIon` from a formula such as "Sb2Te3" (elements with counts, any order)."""
    import re

    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(e + n for e, n in parts) != formula:
        raise ValueError(f"not a formula: {formula!r}")
    return DecayIon(canonical_composition((e, int(n) if n else 1) for e, n in parts), int(charge), formula)


def decay_channels(ranges: RrngData, tolerance: float = TOLERANCE, max_charge: int = MAX_CHARGE) -> DecayChannels:
    """The two-body decay channels `ranges` allows (module docstring), numbered from 1 by the
    parent's m/n (ties by label, as in the study)."""
    ions, unresolved = range_file_decay_ions(ranges, tolerance, max_charge)
    found: dict[tuple[DecayIon, DecayIon, DecayIon], None] = {}
    names = {ion: ion for ion in ions}  # the stored instance carries the range file's name
    for parent in ions:
        if parent.charge < 2 or parent.n_atoms < 2:
            continue
        for a_comp, b_comp in _splits(parent.composition):
            for q_a in range(1, parent.charge):
                a = DecayIon(a_comp, q_a)
                b = DecayIon(b_comp, parent.charge - q_a)
                if a in ions and b in ions:
                    first, second = sorted((names[a], names[b]), key=lambda i: (i.mass_to_charge, i._sort_label))
                    found.setdefault((parent, first, second), None)

    def sort_key(item):
        parent, a, b = item
        return (parent.mass_to_charge, f"{parent._sort_label} -> {a._sort_label} + {b._sort_label}")

    channels = tuple(make_channel(number, *key) for number, key in enumerate(sorted(found, key=sort_key), start=1))
    return DecayChannels(channels, ions, unresolved)
