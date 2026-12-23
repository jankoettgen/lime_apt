"""Choice of charge state pairs and isotopes for the field view (issue #47). No Qt, no analysis.

`lime_apt.analysis.charge_states` proposes pairs on all the isotopes both charge states have; the
view lets the user take a subset of them. What this module does is bookkeeping around that choice,
nothing that computes a field: the texts of the notes the table shows for a pair (`overlap_lines`,
`tolerance_line`) and when a pair is ticked at the start. Which ranges belong to a chosen set of
isotopes (`restrict_pair`, the same rule as the proposal itself: a range holding an isotope outside
the set is left out, and a chosen isotope that one of the two charge states then lacks goes with it)
and which isotopes to propose when every one of them has overlaps (`suggested_isotopes`) live in
`lime_apt.analysis.charge_states` since the meta analysis (issue #114) needs them without the GUI;
they are imported here for the field view.

Warning or hint: what the range file offers as an overlap is not all of the same weight. A doubly
charged dimer (kind (b), e.g. 121Sb2 2+ on 121Sb+) is a possibility drawn from the elements of the
range file, and every element has its homonuclear dimer on the lower charge state: it is a hint, and
does not keep a pair from being ticked at the start -- unless its composition is a species of the
range file (SbTe 2+ when the file has SbTe, Te2 2+ when it has Te2): then the file says such ions
occur, and it is a warning -- unless the isotopic composition of that dimer is negligible, below
`NEGLIGIBLE_ABUNDANCE` of its species (120Te 122Te 2+: 4.6e-5 of Te2), which is a hint again. Another ion of the range file (a) and an isobar (c) are warnings: a
species the file lists, or another element's isotope, is on the peak. A pair is ticked at the start
when the isotopes proposed for it (below) have no warning and at least `MIN_IONS_TO_TICK` ions in the
smaller of its two peaks. The tooltip lists everything either way.

The proposal of isotopes: those with the *fewest* overlapping ions on their ranges, so an isotope
without any overlap wins if there is one; if every isotope has some (every ++/+ pair has its own
homonuclear dimer), the cleanest ones: for Sb and Te, for example, 121Sb and 130Te. It is a
proposal from the range file alone: what actually sits on a peak shows only in the spectrum.
"""

from __future__ import annotations

import inspect
import re

from lime_apt.analysis.charge_states import (  # the choice of isotopes lives in the core (issue #114)
    ChargeStatePair,
    Overlap,
    RangeChargeState,
    restrict_pair,
    suggested_isotopes,
)
from lime_apt.analysis.field import sideband_conflicts
from lime_apt.core.ion_names import SUBSCRIPT, SUPERSCRIPT, charge_suffix
from lime_apt.core.ion_names import ion_name as ion_display_name

# The kinds of overlap `charge_states` flags, as the view words them: (letter, name).
KIND_NAMES = {
    "other_ion": ("a", "other ion of the range file"),
    "dimer": ("b", "doubly charged dimer"),
    "isobar": ("c", "isobar"),
}
MAX_LISTED_OVERLAPS = 12
# The kinds of overlap that are only a hint (module docstring); every other kind is a warning.
HINT_KINDS = ("dimer",)
# A dimer whose abundance within its species is below this is only a hint, even if its composition
# is a species of the range file: the isotopic composition is too rare to be there (120Te 122Te 2+ is
# 4.6e-5 of Te2). The value `sideband_conflicts` takes as its default for what is negligible, read
# from its signature, so the two cannot differ; the core has no named constant for it.
NEGLIGIBLE_ABUNDANCE = inspect.signature(sideband_conflicts).parameters["min_abundance"].default
# A pair is ticked at the start only with at least this many ions in the smaller of its two peaks
# (on the isotopes proposed for it). Fewer ions determine no field worth computing unasked: a minor
# element of a measured dataset can have only a few to a few dozen. The same number as the minimum of a map bin
# (`lime_apt.analysis.field.MIN_COUNTS`) but not the same thing; it is not a setting, and the user
# may tick any pair.
MIN_IONS_TO_TICK = 100
# How many overlaps the short text of the notes column names before it says "+N more".
MAX_NOTE_ITEMS = 2

_SUPERSCRIPT = SUPERSCRIPT
_SUBSCRIPT = SUBSCRIPT
_ION = re.compile(r"^(?P<body>.*?)(?: (?P<n>\d)\+|(?P<one>\+))$")
_ATOM = re.compile(r"^(?P<mass>\d+)(?P<element>[A-Z][a-z]?)(?P<count>\d*)$")


def isotope_label(mass_number: int, element: str) -> str:
    """e.g. `¹²¹Sb`."""
    return f"{mass_number}".translate(_SUPERSCRIPT) + element


def ion_composition(label: str) -> frozenset | None:
    """The composition of an overlap's ion from its label (`Overlap.ion`) as `{(element, count)}`,
    isotopes and charge dropped: `121Sb 125Te 2+` -> `{("Sb", 1), ("Te", 1)}`, `121Sb2 2+` ->
    `{("Sb", 2)}`. None for a label that cannot be read."""
    found = _ION.match(label)
    if found is None:
        return None
    atoms = [_ATOM.match(token) for token in found.group("body").split()]
    if not atoms or any(a is None for a in atoms):
        return None
    counts: dict[str, int] = {}
    for atom in atoms:
        counts[atom["element"]] = counts.get(atom["element"], 0) + int(atom["count"] or 1)
    return frozenset(counts.items())


def species_compositions(ranges) -> frozenset:
    """The compositions of the species the ranges of `ranges` belong to, as `ion_composition`
    gives them: `{("Sb", 1), ("Te", 1)}` for SbTe. A species without a range is not one the file
    says occurs."""
    found = set()
    for index in {int(i) for i in ranges.range_species}:
        counts: dict[str, int] = {}
        for element, count in ranges.species_composition[index]:
            counts[element] = counts.get(element, 0) + int(count)
        found.add(frozenset(counts.items()))
    return frozenset(found)


def charge_label(charge: int) -> str:
    """e.g. `⁺`, `²⁺`."""
    return charge_suffix(charge)


def ion_name(label: str, kind: str) -> str:
    """A short name of an overlap's ion from its label (`Overlap.ion`: `121Sb2 2+`, `123Te+`,
    `71Ga 50Ti 2+`): the composition with subscripts and the charge, e.g. `Sb₂²⁺`, `GaTi²⁺`. An
    isobar keeps its mass number, which is what makes it one: `¹²³Te⁺`. A label that cannot be
    read is returned as it is."""
    found = _ION.match(label)
    if found is None:
        return label
    charge = int(found.group("n") or 1)
    atoms = [_ATOM.match(token) for token in found.group("body").split()]
    if not atoms or any(a is None for a in atoms):
        return label
    if kind == "isobar":
        named = "".join(isotope_label(int(a["mass"]), a["element"]) + a["count"].translate(_SUBSCRIPT) for a in atoms)
        return named + charge_label(charge)
    counts: dict[str, int] = {}
    for atom in atoms:
        counts[atom["element"]] = counts.get(atom["element"], 0) + int(atom["count"] or 1)
    return ion_display_name(counts.items(), charge)


def isotopic_ion_name(label: str) -> str:
    """An overlap's ion with every isotope kept, e.g. `121Sb2 2+` -> `¹²¹Sb₂²⁺`, `71Ga 50Ti 2+` ->
    `⁷¹Ga⁵⁰Ti²⁺`. A label that cannot be read is returned as it is."""
    found = _ION.match(label)
    atoms = [_ATOM.match(token) for token in found.group("body").split()] if found else []
    if not atoms or any(a is None for a in atoms):
        return label
    named = "".join(isotope_label(int(a["mass"]), a["element"]) + a["count"].translate(_SUBSCRIPT) for a in atoms)
    return named + charge_label(int(found.group("n") or 1))


def pair_label(pair: ChargeStatePair) -> str:
    """e.g. `Sb ++/+`."""
    return f"{pair.element} {pair.csr_label}"


def pair_spec(pair: ChargeStatePair) -> tuple:
    """What identifies a pair in a cache key: element, lower charge, isotopes, ranges (not the
    overlaps, which are information about it, not part of it)."""
    return (pair.element, pair.n_low, tuple(pair.isotopes), tuple(pair.low_ranges), tuple(pair.high_ranges))


def is_hint(overlap: Overlap, known: frozenset = frozenset()) -> bool:
    """Whether an overlap is only a hint (module docstring). `known` are the compositions of the
    species of the range file (`species_compositions`): a dimer made of one of them is a warning,
    unless its abundance within the species is below `NEGLIGIBLE_ABUNDANCE`. A dimer whose label
    cannot be read is a warning too."""
    if overlap.kind not in HINT_KINDS:
        return False
    if overlap.abundance < NEGLIGIBLE_ABUNDANCE:
        return True
    composition = ion_composition(overlap.ion)
    return composition is not None and composition not in known


def has_warning(pair: ChargeStatePair, known: frozenset = frozenset()) -> bool:
    """Whether any overlap of `pair` is a warning, not a hint."""
    return any(not is_hint(o, known) for o in pair.overlaps)


def has_hint(pair: ChargeStatePair, known: frozenset = frozenset()) -> bool:
    return any(is_hint(o, known) for o in pair.overlaps)


def target_name(state: RangeChargeState | None, element: str) -> str:
    """The ion a range holds, e.g. `¹²¹Sb⁺`; `the peak` if the state is unknown."""
    if state is None or state.charge is None or not state.isotopes:
        return "the peak"
    return isotope_label(state.isotopes[0], element) + charge_label(state.charge)


def note_items(
    pair: ChargeStatePair, states: dict[int, RangeChargeState], known: frozenset = frozenset()
) -> list[tuple[bool, str]]:
    """The overlaps of `pair` as short texts `(is_warning, "Sb₂²⁺ on ¹²¹Sb⁺")`: warnings first,
    then hints, the most abundant first, one entry for what is the same ion name on the same peak."""
    best: dict[tuple[bool, str], float] = {}
    for overlap in pair.overlaps:
        target = target_name(states.get(overlap.range_index), pair.element)
        key = (not is_hint(overlap, known), f"{ion_name(overlap.ion, overlap.kind)} on {target}")
        best[key] = max(best.get(key, 0.0), overlap.abundance)
    return [key for key, _ in sorted(best.items(), key=lambda kv: (not kv[0][0], -kv[1], kv[0][1]))]


def notes_text(pair: ChargeStatePair, states: dict[int, RangeChargeState], known: frozenset = frozenset()) -> str:
    """The short text beside the symbols of a pair: at most `MAX_NOTE_ITEMS` overlaps (warnings
    first), `+N more`, and `by tolerance` if a range was found that way."""
    items = [text for _warning, text in note_items(pair, states, known)]
    shown = items[:MAX_NOTE_ITEMS]
    if len(items) > MAX_NOTE_ITEMS:
        shown.append(f"+{len(items) - MAX_NOTE_ITEMS} more")
    if pair.tolerance_ranges:
        shown.append("by tolerance")
    return "; ".join(shown)


def overlap_lines(
    pair: ChargeStatePair, states: dict[int, RangeChargeState], known: frozenset = frozenset()
) -> list[str]:
    """One line per overlap of `pair` (warnings first, then the most abundant first), as the
    table's tooltip lists them; at most `MAX_LISTED_OVERLAPS`, then a line saying how many more."""
    order = {kind: n for n, kind in enumerate(KIND_NAMES)}
    ranked = sorted(pair.overlaps, key=lambda o: (is_hint(o, known), order.get(o.kind, 9), -o.abundance, o.ion))
    lines = []
    for overlap in ranked[:MAX_LISTED_OVERLAPS]:
        letter, name = KIND_NAMES.get(overlap.kind, ("?", overlap.kind))
        state = states.get(overlap.range_index)
        where = f"{state.lower:.3f}–{state.upper:.3f} Da" if state is not None else f"range {overlap.range_index}"
        weight = "Hint" if is_hint(overlap, known) else "Warning"
        line = (
            f"{weight} ({letter}) {name}: {isotopic_ion_name(overlap.ion)} on the peak at {where}"
            f" (abundance {overlap.abundance:.3g} of its species)"
        )
        if overlap.kind in HINT_KINDS and weight == "Warning":
            line += "; its composition is a species of the range file"
        lines.append(line)
    if len(ranked) > MAX_LISTED_OVERLAPS:
        lines.append(f"… and {len(ranked) - MAX_LISTED_OVERLAPS} more")
    return lines


def tolerance_line(pair: ChargeStatePair, states: dict[int, RangeChargeState], tolerance: float) -> str | None:
    """The sentence for the "by tolerance" mark, or None if no range of the pair is one."""
    if not pair.tolerance_ranges:
        return None
    spans = ", ".join(f"{states[i].lower:.3f}–{states[i].upper:.3f} Da" for i in pair.tolerance_ranges)
    return (
        f"By tolerance: the range {spans} holds no isotope of {pair.element} at any charge; its "
        f"charge state was found within ±{tolerance:g} Da of the range. A shifted mass calibration "
        "is the usual reason; check the peak against the range in the spectrum."
    )


def ticked_at_start(
    pair: ChargeStatePair,
    states: dict[int, RangeChargeState],
    range_counts,
    known: frozenset = frozenset(),
    isotopes=None,
) -> bool:
    """Whether `pair` is ticked when the view opens: the isotopes proposed for it (or `isotopes`)
    leave a pair with no warning, only hints, and with at least `MIN_IONS_TO_TICK` ions in the
    smaller of its two peaks (module docstring). `range_counts` are the ions per range."""
    chosen = suggested_isotopes(pair, states) if isotopes is None else isotopes
    restricted = restrict_pair(pair, states, chosen)
    if restricted is None or has_warning(restricted, known):
        return False
    return min(total_counts(restricted, range_counts)) >= MIN_IONS_TO_TICK


def total_counts(pair: ChargeStatePair, range_counts) -> tuple[int, int]:
    """(ions in the ranges of the higher charge state, ions in those of the lower one)."""
    high = sum(int(range_counts[i]) for i in pair.high_ranges)
    low = sum(int(range_counts[i]) for i in pair.low_ranges)
    return high, low


def overlaps_on(pair: ChargeStatePair, index: int) -> list[Overlap]:
    return [o for o in pair.overlaps if o.range_index == index]
