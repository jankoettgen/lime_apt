"""Charge states of the atomic ions in a range file, and the pairs a field can come from (issue #47).

For the field from charge state ratios (`lime_apt.analysis.field`) an element needs ranges of two
neighboring charge states, n and n+1, that hold the same isotopes. This module reads that from the
range file and the natural isotopes (`lime_apt.io.isotopes`):

1. Each range of an atomic ion (a species of one atom, e.g. `Al:1`) gets its element from the
   range file; for every naturally occurring isotope of mass M and every charge n = 1 ... 4 the
   range is checked for M/n. The result (`RangeChargeState`) is the isotopes and the charge found,
   or "ambiguous" when the range holds the same element at more than one charge, or nothing.
   A range that holds no M/n at all is checked again with its bounds widened by a tolerance
   (default 0.1 Da), for a mass calibration that is off by a little; matches found only that way
   are marked (`RangeChargeState.by_tolerance`, `ChargeStatePair.tolerance_ranges`). A range with
   a match of its own never gets matches by tolerance, so the tolerance cannot make it ambiguous
   or add isotopes to it.
2. For each element, ranges of n and n+1 are combined into a pair (`ChargeStatePair`) on the
   isotopes both have: the numerator and the denominator use the same isotopes, so the ratio
   compares like with like (a range holding an isotope the other charge state lacks is left out
   with that isotope).
3. Every range of a pair is checked for other ions on the same mass-to-charge (`Overlap`):
   (a) another ion of the range file -- any of its species, atomic or molecular, at charge
   1 ... 4, every isotopic composition; (b) a doubly charged dimer of two elements of the range
   file (e.g. 121Sb2 2+ on 121Sb+, both at 120.9 Da); (c) an isobar, the isotope of the same mass
   number of another element of the range file at the same charge (123Te+ on 123Sb+). Each overlap
   carries the natural abundance of the overlapping isotopic composition, to judge its weight.

The pairs are a proposal, not a decision: the counting functions (`lime_apt.analysis.field`)
take any `ChargeStatePair`, so a caller -- later a dialog -- can choose other pairs, drop ranges or
accept an overlap. An overlap is information, not a verdict: the homonuclear dimer of an isotope at
2+ always lies exactly on that isotope's 1+ (27Al2 2+ on 27Al+), so every ++/+ pair is flagged.
Whether an overlapping ion is actually there takes the mass spectrum, e.g. the mixed dimer
121Sb 123Sb 2+ at 121.9 Da, where no Sb+ lies, or a dimer of odd mass sum on a half mass.

Molecular ions are not used for the field (the coefficients cover atomic ions only); they enter
here only as possible overlaps.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

from lime_apt.io.isotopes import Isotope, natural_isotopes
from lime_apt.io.rrng import RrngData

MAX_CHARGE = 4

# Widening (Da) of a range's bounds for a range that holds no M/n of its element (module docstring).
TOLERANCE = 0.1


@dataclass(frozen=True)
class RangeChargeState:
    """What an atomic-ion range holds: `matches` are (mass number, charge) of the element's natural
    isotopes whose M/n lies in the range -- or, if none does, within the tolerance around it, and
    then `by_tolerance` is True."""

    range_index: int
    lower: float
    upper: float
    element: str
    matches: tuple[tuple[int, int], ...]
    by_tolerance: bool = False

    @property
    def charges(self) -> tuple[int, ...]:
        return tuple(sorted({n for _, n in self.matches}))

    @property
    def ambiguous(self) -> bool:
        """The range holds the element at more than one charge."""
        return len(self.charges) > 1

    @property
    def charge(self) -> int | None:
        """The one charge found, or None (nothing found, or ambiguous)."""
        return self.charges[0] if len(self.charges) == 1 else None

    @property
    def isotopes(self) -> tuple[int, ...]:
        """Mass numbers of the element's isotopes in the range at its charge (empty unless the
        charge is unambiguous)."""
        if self.charge is None:
            return ()
        return tuple(sorted(m for m, n in self.matches if n == self.charge))


@dataclass(frozen=True)
class Overlap:
    """Another ion on the mass-to-charge of a range.

    `kind`: "other_ion" (an ion of a species of the range file), "dimer" (a doubly charged dimer of
    elements of the range file) or "isobar" (another element's isotope of the same mass number at
    the same charge). `ion` names it with its isotopes and charge, e.g. "121Sb2 2+",
    "121Sb 125Te 2+", "123Te+"; `abundance` is the natural abundance of that isotopic composition
    within its species (1 for a single-isotope element)."""

    kind: str
    range_index: int
    ion: str
    mass_to_charge: float
    abundance: float


@dataclass(frozen=True)
class ChargeStatePair:
    """The ranges of one element at charge `n_low` and `n_low + 1` whose counts make its charge
    state ratio, on the common `isotopes` (mass numbers), with the overlaps found on them.

    `flagged` is True when an overlap was found. `tolerance_ranges` are the ranges of the pair
    whose charge state was found only within the tolerance around the range (module docstring).
    Any pair can be built by hand (or with `dataclasses.replace`) to override the proposal."""

    element: str
    n_low: int
    isotopes: tuple[int, ...]
    low_ranges: tuple[int, ...]
    high_ranges: tuple[int, ...]
    overlaps: tuple[Overlap, ...] = field(default=())
    tolerance_ranges: tuple[int, ...] = field(default=())

    @property
    def csr_label(self) -> str:
        """The ratio as written in Tegg et al.'s table, e.g. "++/+"."""
        return "+" * (self.n_low + 1) + "/" + "+" * self.n_low

    @property
    def flagged(self) -> bool:
        return bool(self.overlaps)


def _charge_suffix(n: int) -> str:
    return "+" if n == 1 else f" {n}+"


def _atomic_element(composition) -> str | None:
    """The element of an atomic-ion species (one atom), else None."""
    if len(composition) == 1 and composition[0][1] == 1:
        return composition[0][0]
    return None


def _matches(isotopes, lower: float, upper: float, max_charge: int) -> tuple[tuple[int, int], ...]:
    """(mass number, charge) of every isotope whose M/n lies in [lower, upper]."""
    return tuple(
        (isotope.mass_number, n)
        for isotope in isotopes
        for n in range(1, max_charge + 1)
        if lower <= isotope.mass / n <= upper
    )


def range_charge_states(
    ranges: RrngData, max_charge: int = MAX_CHARGE, tolerance: float = TOLERANCE
) -> list[RangeChargeState]:
    """The charge state of every atomic-ion range of `ranges` (step 1 of the module docstring);
    ranges of molecular species are left out. An element without natural isotopes in the table
    gives a range with no matches. `tolerance` (Da, >= 0) widens the bounds of a range without a
    match of its own; 0 checks the bounds as they are."""
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    table = natural_isotopes()
    states = []
    for index, (lower, upper, species) in enumerate(zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True)):
        element = _atomic_element(ranges.species_composition[species])
        if element is None:
            continue
        isotopes = table.get(element, ())
        matches = _matches(isotopes, lower, upper, max_charge)
        by_tolerance = False
        if not matches and tolerance > 0:
            matches = _matches(isotopes, lower - tolerance, upper + tolerance, max_charge)
            by_tolerance = bool(matches)
        states.append(RangeChargeState(index, float(lower), float(upper), element, matches, by_tolerance))
    return states


@dataclass(frozen=True)
class _Isotopologue:
    """One isotopic composition of a species: its atoms as (element, mass number, count), its mass
    and its natural abundance within the species."""

    atoms: tuple[tuple[str, int, int], ...]
    mass: float
    abundance: float

    @property
    def label(self) -> str:
        return " ".join(f"{m}{e}" + (str(c) if c > 1 else "") for e, m, c in self.atoms)


def _isotopologues(composition) -> list[_Isotopologue]:
    """Every isotopic composition of a species given as ((element, count), ...), e.g. for Sb1 Te1
    "121Sb 120Te" (241.81 Da, abundance 0.0005), ...; empty if an element has no natural isotope."""
    table = natural_isotopes()
    per_element = []
    for element, count in composition:
        isotopes: tuple[Isotope, ...] = table.get(element, ())
        options = []
        for combo in itertools.combinations_with_replacement(isotopes, count):
            counts: dict[int, int] = {}
            for i in combo:
                counts[i.mass_number] = counts.get(i.mass_number, 0) + 1
            # multinomial probability of this combination of `count` atoms
            probability = math.factorial(count) * math.prod(i.abundance for i in combo)
            probability /= math.prod(math.factorial(c) for c in counts.values())
            atoms = tuple((element, m, c) for m, c in sorted(counts.items()))
            options.append((atoms, sum(i.mass for i in combo), probability))
        per_element.append(options)
    return [
        _Isotopologue(
            atoms=tuple(itertools.chain.from_iterable(p[0] for p in parts)),
            mass=sum(p[1] for p in parts),
            abundance=math.prod(p[2] for p in parts),
        )
        for parts in itertools.product(*per_element)
    ]


def range_file_ions(ranges: RrngData, max_charge: int = MAX_CHARGE) -> set[tuple[tuple[tuple[str, int], ...], int]]:
    """The ions of a range file: (species composition, charge) for every charge 1 ... `max_charge`
    at which some isotopic composition of a range's species lies in that range."""
    ions = set()
    for lower, upper, species in zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True):
        composition = ranges.species_composition[species]
        for n in range(1, max_charge + 1):
            if any(lower <= iso.mass / n <= upper for iso in _isotopologues(composition)):
                ions.add((composition, n))
    return ions


def range_overlaps(ranges: RrngData, state: RangeChargeState, max_charge: int = MAX_CHARGE) -> tuple[Overlap, ...]:
    """Ions other than `state`'s own (its element's isotopes at its charge) on the
    mass-to-charge of its range (step 3 of the module docstring), most abundant first within each
    kind. An ion found by more than one rule is listed once, under the first of dimer, isobar,
    other ion. The overlaps are looked for within the range's bounds as they are, also for a range
    whose charge state was found only by tolerance."""
    lower, upper = state.lower, state.upper
    own = {(state.element, mass_number, n) for mass_number, n in state.matches}
    elements = sorted({e for composition in ranges.species_composition for e, _ in composition})
    found: dict[str, Overlap] = {}

    def candidates(kind, composition, n, mass_number=None):
        result = []
        for iso in _isotopologues(composition):
            if not lower <= iso.mass / n <= upper:
                continue
            single = iso.atoms[0] if len(iso.atoms) == 1 and iso.atoms[0][2] == 1 else None
            if single is not None and (single[0], single[1], n) in own:
                continue  # the range's own ion
            if mass_number is not None and (single is None or single[1] != mass_number):
                continue
            result.append(Overlap(kind, state.range_index, iso.label + _charge_suffix(n), iso.mass / n, iso.abundance))
        return result

    # (b) doubly charged dimers of elements of the range file
    dimers = []
    for first, second in itertools.combinations_with_replacement(elements, 2):
        composition = ((first, 2),) if first == second else ((first, 1), (second, 1))
        dimers += candidates("dimer", composition, 2)
    # (c) isobars: another element's isotope of the same mass number at the same charge
    isobars = []
    for element in elements:
        if element != state.element:
            for mass_number, n in state.matches:
                isobars += candidates("isobar", ((element, 1),), n, mass_number)
    # (a) the other ions of the range file
    others = []
    for composition, n in sorted(range_file_ions(ranges, max_charge)):
        others += candidates("other_ion", composition, n)
    for group in (dimers, isobars, others):
        for overlap in sorted(group, key=lambda o: -o.abundance):
            found.setdefault(overlap.ion, overlap)
    return tuple(found.values())


def charge_state_pairs(
    ranges: RrngData, max_charge: int = MAX_CHARGE, tolerance: float = TOLERANCE
) -> list[ChargeStatePair]:
    """The proposed charge state pairs of every element of `ranges` (steps 2 and 3 of the module
    docstring), by element and lower charge. Ambiguous ranges are not used. `tolerance` as for
    `range_charge_states`."""
    states = [s for s in range_charge_states(ranges, max_charge, tolerance) if s.charge is not None]
    pairs = []
    for element in sorted({s.element for s in states}):
        own = [s for s in states if s.element == element]
        for n_low in range(1, max_charge):
            low = [s for s in own if s.charge == n_low]
            high = [s for s in own if s.charge == n_low + 1]
            if not low or not high:
                continue
            common = set(itertools.chain.from_iterable(s.isotopes for s in low)) & set(
                itertools.chain.from_iterable(s.isotopes for s in high)
            )
            # A range with an isotope outside the common set cannot be split: leave it out, and
            # its isotopes with it, until both sides cover the same isotopes.
            while True:
                low_used = [s for s in low if set(s.isotopes) <= common]
                high_used = [s for s in high if set(s.isotopes) <= common]
                covered = set(itertools.chain.from_iterable(s.isotopes for s in low_used)) & set(
                    itertools.chain.from_iterable(s.isotopes for s in high_used)
                )
                if covered == common:
                    break
                common = covered
            if not common:
                continue
            overlaps = tuple(o for s in low_used + high_used for o in range_overlaps(ranges, s, max_charge))
            pairs.append(
                ChargeStatePair(
                    element=element,
                    n_low=n_low,
                    isotopes=tuple(sorted(common)),
                    low_ranges=tuple(s.range_index for s in low_used),
                    high_ranges=tuple(s.range_index for s in high_used),
                    overlaps=overlaps,
                    tolerance_ranges=tuple(s.range_index for s in low_used + high_used if s.by_tolerance),
                )
            )
    return pairs


# --- choice of isotopes (moved here from the field view's `_field_selection`, issue #114) ---------


def ranges_of_isotope(pair: ChargeStatePair, states: dict[int, RangeChargeState], isotope: int) -> tuple[int, ...]:
    """The pair's ranges (either charge state) that hold `isotope`."""
    return tuple(i for i in pair.low_ranges + pair.high_ranges if isotope in states[i].isotopes)


def _overlap_ions(pair: ChargeStatePair, ranges: tuple[int, ...]) -> set[str]:
    wanted = set(ranges)
    return {o.ion for o in pair.overlaps if o.range_index in wanted}


def suggested_isotopes(pair: ChargeStatePair, states: dict[int, RangeChargeState]) -> tuple[int, ...]:
    """The isotopes of `pair` with the fewest overlapping ions on their ranges (module docstring)."""
    counts = {iso: len(_overlap_ions(pair, ranges_of_isotope(pair, states, iso))) for iso in pair.isotopes}
    if not counts:
        return ()
    fewest = min(counts.values())
    return tuple(iso for iso in pair.isotopes if counts[iso] == fewest)


def restrict_pair(
    pair: ChargeStatePair, states: dict[int, RangeChargeState], isotopes
) -> ChargeStatePair | None:
    """`pair` on the chosen `isotopes` only, or None if nothing is left of it: a range with an
    isotope outside the choice is left out, and so is a chosen isotope that either charge state
    then lacks, until both charge states cover the same isotopes. Overlaps and tolerance marks
    are those of the ranges kept."""
    common = set(isotopes) & set(pair.isotopes)
    low_used: list[int] = []
    high_used: list[int] = []
    while common:
        low_used = [i for i in pair.low_ranges if set(states[i].isotopes) <= common]
        high_used = [i for i in pair.high_ranges if set(states[i].isotopes) <= common]
        covered = {iso for i in low_used for iso in states[i].isotopes} & {
            iso for i in high_used for iso in states[i].isotopes
        }
        if covered == common:
            break
        common = covered
    if not common or not low_used or not high_used:
        return None
    kept = set(low_used) | set(high_used)
    return replace(
        pair,
        isotopes=tuple(sorted(common)),
        low_ranges=tuple(low_used),
        high_ranges=tuple(high_used),
        overlaps=tuple(o for o in pair.overlaps if o.range_index in kept),
        tolerance_ranges=tuple(i for i in pair.tolerance_ranges if i in kept),
    )
