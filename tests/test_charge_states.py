"""Charge states of atomic-ion ranges and the proposed charge state pairs (issue #47)."""

import numpy as np
import pytest

from lime_apt.analysis.charge_states import (
    charge_state_pairs,
    range_charge_states,
    range_file_ions,
    range_overlaps,
)
from lime_apt.io.rrng import RrngData


def _ranges(*entries):
    """RrngData from (lower, upper, composition) entries, already sorted by lower bound."""
    compositions = []
    species = []
    for _, _, composition in entries:
        if composition not in compositions:
            compositions.append(composition)
        species.append(compositions.index(composition))
    names = ["".join(f"{e}{c if c > 1 else ''}" for e, c in comp) for comp in compositions]
    return RrngData(
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=compositions,
        n_atoms=np.array([sum(c for _, c in comp) for comp in compositions], dtype=np.int64),
        range_lower=np.array([lo for lo, _, _ in entries]),
        range_upper=np.array([hi for _, hi, _ in entries]),
        range_species=np.array(species, dtype=np.int64),
        overlaps=[],
    )


AL = (("Al", 1),)
SB = (("Sb", 1),)
TE = (("Te", 1),)


def test_al_ranges_get_their_charge_and_make_one_pair():
    ranges = _ranges((13.4, 13.6, AL), (26.9, 27.1, AL))
    states = range_charge_states(ranges)
    assert [(s.charge, s.isotopes, s.ambiguous) for s in states] == [(2, (27,), False), (1, (27,), False)]
    (pair,) = charge_state_pairs(ranges)
    assert (pair.element, pair.n_low, pair.csr_label, pair.isotopes) == ("Al", 1, "++/+", (27,))
    assert (pair.low_ranges, pair.high_ranges) == ((1,), (0,))
    # 27Al2 2+ lies exactly on 27Al+: every ++/+ pair carries its own homonuclear dimer
    assert pair.flagged
    assert [(o.kind, o.ion, o.range_index, o.abundance) for o in pair.overlaps] == [("dimer", "27Al2 2+", 1, 1.0)]


def test_a_pair_of_higher_charges_without_an_overlapping_ion_is_not_flagged():
    ranges = _ranges((8.9, 9.1, AL), (13.4, 13.6, AL))
    (pair,) = charge_state_pairs(ranges)
    assert (pair.csr_label, pair.flagged, pair.overlaps) == ("+++/++", False, ())


def test_without_tolerance_a_range_without_any_isotope_of_its_element_has_no_charge():
    """E.g. a range labelled Al that does not hold 27/3 = 8.994 Da."""
    (state,) = range_charge_states(_ranges((9.05, 9.14, AL)), tolerance=0)
    assert state.matches == () and state.charge is None and not state.ambiguous and not state.by_tolerance
    assert charge_state_pairs(_ranges((9.05, 9.14, AL), (13.4, 13.6, AL)), tolerance=0) == []


def test_al3_and_ga2_below_their_ranges_are_found_by_tolerance_and_marked():
    """The ranges as they stand in the range files of two measured datasets (with Al, with Ga), whose low
    masses are calibrated a little high: 27Al/3 = 8.994 Da lies 0.06 Da below 9.054-9.138,
    69Ga/2 = 34.463 Da 0.03 Da below 34.496-34.543."""
    ga = (("Ga", 1),)
    with_al = _ranges((9.054, 9.138, AL), (13.456, 13.572, AL))
    al3, al2 = range_charge_states(with_al)
    assert (al3.charge, al3.isotopes, al3.by_tolerance) == (3, (27,), True)
    assert (al2.charge, al2.by_tolerance) == (2, False)
    (pair,) = charge_state_pairs(with_al)
    assert (pair.csr_label, pair.low_ranges, pair.high_ranges, pair.tolerance_ranges) == ("+++/++", (1,), (0,), (0,))

    with_ga = _ranges((34.496, 34.543, ga), (68.781, 69.373, ga))
    ga2, ga1 = range_charge_states(with_ga)
    assert (ga2.charge, ga2.isotopes, ga2.by_tolerance) == (2, (69,), True)
    assert (ga1.charge, ga1.isotopes, ga1.by_tolerance) == (1, (69,), False)
    (pair,) = charge_state_pairs(with_ga)
    assert (pair.element, pair.isotopes, pair.tolerance_ranges) == ("Ga", (69,), (0,))

    for ranges in (with_al, with_ga):
        assert [s.by_tolerance for s in range_charge_states(ranges, tolerance=0)] == [False, False]
        assert charge_state_pairs(ranges, tolerance=0) == []


def test_a_range_with_a_match_of_its_own_gets_nothing_by_tolerance():
    """2H 2+ (1.00705 Da) lies in the range, 1H+ (1.00783 Da) only within the tolerance: the range
    stays unambiguous."""
    (state,) = range_charge_states(_ranges((1.0, 1.0075, (("H", 1),))))
    assert (state.matches, state.by_tolerance, state.ambiguous) == (((2, 2),), False, False)


def test_a_negative_tolerance_is_refused():
    with pytest.raises(ValueError, match="tolerance"):
        range_charge_states(_ranges((13.4, 13.6, AL)), tolerance=-0.1)


def test_a_range_holding_one_element_at_two_charges_is_ambiguous_and_not_used():
    """1H+ (1.0078 Da) and 2H 2+ (1.0070 Da) in one range."""
    ranges = _ranges((0.5, 0.51, (("H", 1),)), (1.0, 1.02, (("H", 1),)))
    states = range_charge_states(ranges)
    assert states[1].ambiguous and states[1].charge is None and states[1].isotopes == ()
    assert set(states[1].matches) == {(1, 1), (2, 2)}
    assert charge_state_pairs(ranges) == []


def test_numerator_and_denominator_use_the_same_isotopes():
    """Sb 2+ ranged only at 121: the 123Sb+ range is left out of the pair."""
    ranges = _ranges((60.3, 60.6, SB), (120.7, 121.1, SB), (122.7, 123.1, SB))
    (pair,) = charge_state_pairs(ranges)
    assert pair.isotopes == (121,)
    assert (pair.low_ranges, pair.high_ranges) == ((1,), (0,))


def test_a_range_with_two_isotopes_is_left_out_if_the_other_charge_lacks_one():
    """A Ni+ range wide enough for 60Ni and 61Ni cannot be split; with only 60Ni 2+ ranged,
    nothing of Ni+ matches it, so there is no pair."""
    ni = (("Ni", 1),)
    ranges = _ranges((29.9, 30.1, ni), (59.8, 61.1, ni))
    assert range_charge_states(ranges)[1].isotopes == (60, 61)
    assert charge_state_pairs(ranges) == []


def test_dimer_isobar_and_other_ion_overlaps_are_flagged():
    mg = (("Mg", 1),)
    ti = (("Ti", 1),)
    ranges = _ranges(
        (23.9, 24.1, ti),  # 48Ti 2+, with 24Mg+ on it
        (24.9, 25.1, mg),  # 25Mg+: Mg+ is an ion of this range file
        (60.3, 60.6, SB),
        (61.3, 61.6, SB),
        (120.7, 121.1, SB),  # 121Sb+, with 121Sb2 2+ on it
        (122.7, 123.1, SB),  # 123Sb+, with the isobar 123Te+ on it
        (127.7, 128.1, TE),
    )
    states = {s.range_index: s for s in range_charge_states(ranges)}
    on_121 = {o.ion: o for o in range_overlaps(ranges, states[4])}
    assert on_121["121Sb2 2+"].kind == "dimer"
    assert abs(on_121["121Sb2 2+"].abundance - 0.5721**2) < 1e-12
    on_123 = {o.ion: o for o in range_overlaps(ranges, states[5])}
    assert on_123["123Te+"].kind == "isobar" and on_123["123Te+"].abundance == 0.0089
    assert on_123["121Sb 125Te 2+"].kind == "dimer"
    on_ti = {o.ion: o for o in range_overlaps(ranges, states[0])}
    assert on_ti["24Mg+"].kind == "other_ion"
    assert "48Ti 2+" not in on_ti, "a range's own ion is not an overlap"
    (sb,) = [p for p in charge_state_pairs(ranges) if p.element == "Sb"]
    assert sb.flagged and {o.range_index for o in sb.overlaps} >= {4, 5}


def test_ions_of_the_range_file_are_species_at_the_charges_their_ranges_hold():
    sbte = (("Sb", 1), ("Te", 1))
    ranges = _ranges((120.7, 121.1, SB), (124.0, 124.5, sbte))
    assert range_file_ions(ranges) == {(SB, 1), (sbte, 2)}
