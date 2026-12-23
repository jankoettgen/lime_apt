"""Tests for lime_apt.io.rrng, against small hand-written .rrng fixtures."""

import numpy as np
import pytest

from lime_apt.io.rrng import assign_species, filter_species, read_rrng

# Ranges are deliberately out of both key order (Range2 before Range1) and
# ascending mass order (54.0 before 15.4), section headers use mixed case
# ([Ions] vs [RANGES]), and both comment styles (";" and "#") appear on
# their own lines, inside and outside the [Ranges] section.
SAMPLE_RRNG = """\
; example range file
# generated for tests, not real instrument data
[Ions]
Number=2
Ion1=Fe
Ion2=O

[RANGES]
Number=4
; comment line inside the Ranges section
Range2=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF
Range1=15.4000 15.6000 Vol:0.01000 O:1 Color:FF0000
# another comment
Range4=71.5000 72.5000 Vol:0.02000 Fe:1 O:1 Color:00FF00
Range3=27.0000 27.5000 Vol:0.00835 Fe:2 Color:00FFFF
"""


@pytest.fixture
def ranges(tmp_path):
    path = tmp_path / "sample.rrng"
    path.write_text(SAMPLE_RRNG)
    return read_rrng(path)


def test_species_names_and_colors(ranges):
    # First-seen order while reading the file top to bottom: Range2 (Fe),
    # Range1 (O), Range4 (FeO), Range3 (Fe2).
    assert ranges.species_names == ["Fe", "O", "FeO", "Fe2"]
    assert ranges.species_colors == ["00FFFF", "FF0000", "00FF00", "00FFFF"]


def test_ranges_sorted_ascending_by_lower_bound(ranges):
    assert list(ranges.range_lower) == [15.4, 27.0, 54.0, 71.5]
    assert list(ranges.range_upper) == [15.6, 27.5, 55.0, 72.5]
    # species indices per the sorted order: O, Fe2, Fe, FeO
    assert list(ranges.range_species) == [1, 3, 0, 2]


def test_assign_species_within_ranges(ranges):
    m_n = np.array([15.5, 27.2, 54.5, 72.0])
    expected = np.array([1, 3, 0, 2])  # O, Fe2, Fe, FeO
    assert np.array_equal(assign_species(m_n, ranges), expected)


def test_assign_species_lower_bound_is_in_the_range_upper_bound_is_not(ranges):
    m_n = np.array([15.4, 15.6])  # exact lower and upper bound of the O range, [15.4, 15.6)
    assert np.array_equal(assign_species(m_n, ranges), np.array([1, -1]))


def test_assign_species_unranged_returns_minus_one(ranges):
    m_n = np.array([1.0, 16.0, 100.0])  # below all, in the 15.6-27.0 gap, above all
    assert np.array_equal(assign_species(m_n, ranges), np.array([-1, -1, -1]))


# Same content as SAMPLE_RRNG, but with blank lines between sections, inside
# the Ranges block and at the end of the file, plus leading/trailing
# whitespace on individual lines (including a whitespace-only line, which is
# blank only after stripping). EPOSA's rangeReaderIons.m (legacy MATLAB
# application) reads .rrng files strictly positionally: a blank
# line surviving a CRLF/whitespace quirk shifts every following line's
# position, and if that lands right before [Ranges], EPOSA silently returns
# empty ranges instead of raising. Tolerating blank lines and stray
# whitespace here is therefore deliberately guaranteed behaviour of
# read_rrng, not an incidental side effect.
WHITESPACE_VARIANT_RRNG = """\
; example range file
# generated for tests, not real instrument data

[Ions]
Number=2
  Ion1=Fe
Ion2=O



[RANGES]
Number=4
; comment line inside the Ranges section

Range2=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF
   Range1=15.4000 15.6000 Vol:0.01000 O:1 Color:FF0000

# another comment
Range4=71.5000 72.5000 Vol:0.02000 Fe:1 O:1 Color:00FF00
Range3=27.0000 27.5000 Vol:0.00835 Fe:2 Color:00FFFF


"""


def test_blank_lines_and_whitespace_are_tolerated(ranges, tmp_path, recwarn):
    path = tmp_path / "whitespace_variant.rrng"
    path.write_text(WHITESPACE_VARIANT_RRNG)
    result = read_rrng(path)

    assert len(recwarn) == 0
    assert result.species_names == ranges.species_names
    assert result.species_colors == ranges.species_colors
    assert result.species_composition == ranges.species_composition
    assert np.array_equal(result.n_atoms, ranges.n_atoms)
    assert np.array_equal(result.range_lower, ranges.range_lower)
    assert np.array_equal(result.range_upper, ranges.range_upper)
    assert np.array_equal(result.range_species, ranges.range_species)
    assert result.overlaps == ranges.overlaps


def test_no_overlaps_in_well_formed_file(ranges):
    assert ranges.overlaps == []


def test_n_atoms_per_species(ranges):
    # Fe:1 -> "Fe" (1 atom), O:1 -> "O" (1), Fe:1 O:1 -> "FeO" (2),
    # Fe:2 -> "Fe2" (2), in species order ["Fe", "O", "FeO", "Fe2"].
    assert list(ranges.n_atoms) == [1, 1, 2, 2]


def test_species_composition_monatomic_and_polyatomic(ranges):
    # species order ["Fe", "O", "FeO", "Fe2"]: two monatomic species (Fe,
    # O) and two polyatomic ones (FeO from Fe:1 O:1, Fe2 from Fe:2).
    assert ranges.species_composition == [
        (("Fe", 1),),
        (("O", 1),),
        (("Fe", 1), ("O", 1)),
        (("Fe", 2),),
    ]


def test_no_warning_when_ions_section_matches_ranges(recwarn, tmp_path):
    path = tmp_path / "sample.rrng"
    path.write_text(SAMPLE_RRNG)
    read_rrng(path)
    assert len(recwarn) == 0


# --- overlapping ranges: n_atoms examples from Sb/Te, overlap detection,
# both on_overlap modes, and the [Ions] consistency check --------------------

OVERLAP_RRNG = """\
[Ions]
Number=2
Ion1=Sb
Ion2=Te

[Ranges]
Number=3
Range1=10.0 20.0 Vol:0.01 Sb:1 Color:FF0000
Range2=15.0 25.0 Vol:0.01 Sb:2 Color:00FF00
Range3=40.0 50.0 Vol:0.01 Sb:1 Te:1 Color:0000FF
"""


@pytest.fixture
def overlapping_ranges(tmp_path):
    path = tmp_path / "overlap.rrng"
    path.write_text(OVERLAP_RRNG)
    return read_rrng(path)


def test_overlap_detection(overlapping_ranges):
    # sorted order: Sb [10,20], Sb2 [15,25], SbTe [40,50]
    assert list(overlapping_ranges.species_names) == ["Sb", "Sb2", "SbTe"]
    assert overlapping_ranges.overlaps == [(0, 1)]


def test_n_atoms_sb_te_examples(overlapping_ranges):
    # Sb:1 -> 1, Sb:2 -> 2, Sb:1 Te:1 -> 2
    assert list(overlapping_ranges.n_atoms) == [1, 2, 2]


def test_species_composition_sb_te_examples(overlapping_ranges):
    # species order ["Sb", "Sb2", "SbTe"]: monatomic Sb, polyatomic Sb2 (a
    # single element with count 2) and polyatomic SbTe (two elements).
    assert overlapping_ranges.species_composition == [
        (("Sb", 1),),
        (("Sb", 2),),
        (("Sb", 1), ("Te", 1)),
    ]


def test_assign_species_raise_on_overlap(overlapping_ranges):
    with pytest.raises(ValueError, match=r"Sb.*Sb2|Sb2.*Sb"):
        assign_species(np.array([12.0]), overlapping_ranges)


def test_assign_species_mark_on_overlap(overlapping_ranges):
    # 12.0: only in Sb [10,20]
    # 17.0: in both Sb [10,20] and Sb2 [15,25] -> -2
    # 22.0: only in Sb2 [15,25]
    # 5.0:  below everything -> -1
    # 30.0: in the gap between Sb2 and SbTe -> -1
    m_n = np.array([12.0, 17.0, 22.0, 5.0, 30.0])
    expected = np.array([0, -2, 1, -1, -1])  # Sb=0, Sb2=1
    result = assign_species(m_n, overlapping_ranges, on_overlap="mark")
    assert np.array_equal(result, expected)


def test_assign_species_invalid_on_overlap_value(overlapping_ranges):
    with pytest.raises(ValueError, match="on_overlap"):
        assign_species(np.array([12.0]), overlapping_ranges, on_overlap="bogus")


# Three nested/overlapping ranges: A contains B contains C. Pairwise
# adjacent-only overlap logic would miss that 28 lies solely in A (A's
# upper bound is 30, but the naive "check idx and idx-1" approach picks C
# or B as the nearest-by-lower candidate and finds neither covers 28).
NESTED_RRNG = """\
[Ions]
Number=3
Ion1=A
Ion2=B
Ion3=C

[Ranges]
Number=3
Range1=10.0 30.0 Vol:0.01 A:1 Color:FF0000
Range2=15.0 25.0 Vol:0.01 B:1 Color:00FF00
Range3=20.0 22.0 Vol:0.01 C:1 Color:0000FF
"""


@pytest.fixture
def nested_ranges(tmp_path):
    path = tmp_path / "nested.rrng"
    path.write_text(NESTED_RRNG)
    return read_rrng(path)


def test_nested_overlap_detection(nested_ranges):
    assert list(nested_ranges.species_names) == ["A", "B", "C"]
    # all three pairs overlap: A-B, A-C (A contains C entirely), and B-C
    assert nested_ranges.overlaps == [(0, 1), (0, 2), (1, 2)]


def test_assign_species_mark_on_nested_overlap(nested_ranges):
    # 12: only in A [10,30]
    # 21: in all three A, B, C -> -2
    # 28: only in A [10,30] (B ends at 25, C ends at 22)
    # 5, 35: outside all three ranges
    m_n = np.array([12.0, 21.0, 28.0, 5.0, 35.0])
    expected = np.array([0, -2, 0, -1, -1])  # A=0
    result = assign_species(m_n, nested_ranges, on_overlap="mark")
    assert np.array_equal(result, expected)


# Two overlapping ranges of the *same* species: naive "count > 1 -> -2"
# would wrongly reject an ion in the overlap, even though the assignment is
# unambiguous (both ranges agree on the species).
SAME_SPECIES_OVERLAP_RRNG = """\
[Ions]
Number=1
Ion1=Fe

[Ranges]
Number=2
Range1=10.0 20.0 Vol:0.01 Fe:1 Color:FF0000
Range2=15.0 25.0 Vol:0.01 Fe:1 Color:FF0000
"""


@pytest.fixture
def same_species_overlap_ranges(tmp_path):
    path = tmp_path / "same_species_overlap.rrng"
    path.write_text(SAME_SPECIES_OVERLAP_RRNG)
    return read_rrng(path)


def test_same_species_overlap_detected(same_species_overlap_ranges):
    assert same_species_overlap_ranges.species_names == ["Fe"]
    assert same_species_overlap_ranges.overlaps == [(0, 1)]


def test_assign_species_mark_resolves_same_species_overlap(same_species_overlap_ranges):
    # 12: only Range1 [10,20]
    # 17: both ranges [10,20] and [15,25], but both are "Fe" -> Fe, not -2
    # 22: only Range2 [15,25]
    # 5, 30: outside both ranges
    m_n = np.array([12.0, 17.0, 22.0, 5.0, 30.0])
    expected = np.array([0, 0, 0, -1, -1])  # Fe=0
    result = assign_species(m_n, same_species_overlap_ranges, on_overlap="mark")
    assert np.array_equal(result, expected)


# Three overlapping ranges spanning two different species: two "Fe" ranges
# plus one "O" range that overlaps both, so the point where all three meet
# must still be -2, while the point where only the two Fe ranges overlap
# must resolve to Fe.
TWO_SPECIES_TRIPLE_OVERLAP_RRNG = """\
[Ions]
Number=2
Ion1=Fe
Ion2=O

[Ranges]
Number=3
Range1=10.0 30.0 Vol:0.01 Fe:1 Color:FF0000
Range2=15.0 35.0 Vol:0.01 Fe:1 Color:FF0000
Range3=20.0 25.0 Vol:0.01 O:1 Color:00FF00
"""


@pytest.fixture
def two_species_triple_overlap_ranges(tmp_path):
    path = tmp_path / "two_species_triple_overlap.rrng"
    path.write_text(TWO_SPECIES_TRIPLE_OVERLAP_RRNG)
    return read_rrng(path)


def test_two_species_triple_overlap_detection(two_species_triple_overlap_ranges):
    assert two_species_triple_overlap_ranges.species_names == ["Fe", "O"]
    # Range1 [10,30] and Range2 [15,35] both overlap Range3 [20,25], and
    # each other, so all three pairs are reported.
    assert two_species_triple_overlap_ranges.overlaps == [(0, 1), (0, 2), (1, 2)]


def test_assign_species_mark_on_two_species_triple_overlap(two_species_triple_overlap_ranges):
    # 12: only Range1 [10,30] (Fe)
    # 17: Range1 [10,30] and Range2 [15,35], both Fe -> Fe, not -2
    # 22: all three overlap (Fe, Fe, O) -> mixed species -> -2
    # 32: only Range2 [15,35] (Fe); Range1 ended at 30, Range3 ended at 25
    # 5, 40: outside every range
    m_n = np.array([12.0, 17.0, 22.0, 32.0, 5.0, 40.0])
    expected = np.array([0, 0, -2, 0, -1, -1])  # Fe=0, O=1
    result = assign_species(m_n, two_species_triple_overlap_ranges, on_overlap="mark")
    assert np.array_equal(result, expected)


# Two ranges of different species that merely touch at a shared boundary
# (Range1 ends exactly where Range2 starts). This is a normal, non-overlapping
# rangefile layout and must not be flagged as an overlap, nor make
# on_overlap="raise" fail.
TOUCHING_RRNG = """\
[Ions]
Number=2
Ion1=Fe
Ion2=O

[Ranges]
Number=2
Range1=10.0 20.0 Vol:0.01 Fe:1 Color:FF0000
Range2=20.0 30.0 Vol:0.01 O:1 Color:00FF00
"""


@pytest.fixture
def touching_ranges(tmp_path):
    path = tmp_path / "touching.rrng"
    path.write_text(TOUCHING_RRNG)
    return read_rrng(path)


def test_touching_boundary_is_not_an_overlap(touching_ranges):
    assert touching_ranges.overlaps == []


def test_assign_species_raise_does_not_fail_on_touching_boundary(touching_ranges):
    # must not raise, since there is no genuine overlap
    result = assign_species(np.array([15.0]), touching_ranges, on_overlap="raise")
    assert list(result) == [0]  # Fe


def test_assign_species_boundary_point_goes_to_upper_range(touching_ranges):
    # 12: only Fe [10,20)
    # 20: exactly on the shared boundary -> deterministically the upper
    #     range, O [20,30), not Fe
    # 25: only O [20,30)
    m_n = np.array([12.0, 20.0, 25.0])
    expected = np.array([0, 1, 1])  # Fe=0, O=1
    result = assign_species(m_n, touching_ranges)
    assert np.array_equal(result, expected)


# The same two touching ranges, and further up two ranges of different species
# that genuinely overlap. The overlap sends `assign_species` down its other
# path; the shared boundary at 20 must be resolved the same way on both.
TOUCHING_AND_OVERLAP_RRNG = TOUCHING_RRNG.replace("Number=2\nRange1", "Number=4\nRange1") + (
    "Range3=40.0 50.0 Vol:0.01 Fe:1 Color:FF0000\n"
    "Range4=45.0 55.0 Vol:0.01 O:1 Color:00FF00\n"
)


@pytest.fixture
def touching_and_overlapping_ranges(tmp_path):
    path = tmp_path / "touching_and_overlap.rrng"
    path.write_text(TOUCHING_AND_OVERLAP_RRNG)
    return read_rrng(path)


def test_assign_species_boundary_point_goes_to_upper_range_with_an_overlap_elsewhere(
    touching_ranges, touching_and_overlapping_ranges
):
    assert touching_and_overlapping_ranges.overlaps == [(2, 3)]
    # 20: the shared boundary, 47: inside the overlap (still ambiguous)
    m_n = np.array([12.0, 20.0, 25.0, 47.0])
    result = assign_species(m_n, touching_and_overlapping_ranges, on_overlap="mark")
    assert np.array_equal(result, [0, 1, 1, -2])
    assert np.array_equal(result[:3], assign_species(m_n[:3], touching_ranges))


def test_assign_species_ranges_are_half_open(touching_ranges, touching_and_overlapping_ranges):
    # 10: a lower end, in the range. 30: the upper end of O [20,30) with no
    # range adjoining -> in no range. 50: the upper end of Fe [40,50), inside
    # O [45,55) -> O alone, not ambiguous. 55: upper end of the last range.
    assert np.array_equal(assign_species(np.array([10.0, 30.0]), touching_ranges), [0, -1])
    m_n = np.array([10.0, 30.0, 50.0, 55.0])
    result = assign_species(m_n, touching_and_overlapping_ranges, on_overlap="mark")
    assert np.array_equal(result, [0, -1, 1, -1])


IONS_MISMATCH_RRNG = """\
[Ions]
Number=3
Ion1=Fe
Ion2=O

[Ranges]
Number=2
Range1=10.0 20.0 Vol:0.01 Fe:1 Color:FF0000
Range2=30.0 40.0 Vol:0.01 Cr:1 Color:00FF00
"""


def test_ions_section_mismatch_warns(tmp_path):
    path = tmp_path / "mismatch.rrng"
    path.write_text(IONS_MISMATCH_RRNG)

    with pytest.warns(UserWarning) as record:
        read_rrng(path)

    messages = [str(w.message) for w in record]
    assert any("Number=3" in m for m in messages)
    assert any("Cr" in m and "O" in m for m in messages)


# A synthetic file exercising species_composition specifically: one
# monatomic species (Al), one two-element polyatomic species (AlO), and one
# three-element polyatomic species (AlOH) with non-trivial per-element
# counts, to check that element order and counts both survive intact.
COMPOSITION_RRNG = """\
[Ions]
Number=3
Ion1=Al
Ion2=O
Ion3=H

[Ranges]
Number=3
Range1=27.0 27.5 Vol:0.01 Al:1 Color:FF0000
Range2=43.0 44.0 Vol:0.01 Al:1 O:1 Color:00FF00
Range3=60.0 61.0 Vol:0.01 Al:2 O:3 H:1 Color:0000FF
"""


@pytest.fixture
def composition_ranges(tmp_path):
    path = tmp_path / "composition.rrng"
    path.write_text(COMPOSITION_RRNG)
    return read_rrng(path)


def test_species_composition_monatomic_and_three_element_polyatomic(composition_ranges):
    assert composition_ranges.species_names == ["Al", "AlO", "Al2O3H"]
    assert composition_ranges.species_composition == [
        (("Al", 1),),
        (("Al", 1), ("O", 1)),
        (("Al", 2), ("O", 3), ("H", 1)),
    ]
    assert list(composition_ranges.n_atoms) == [1, 2, 6]


# --- filter_species: the app's per-dataset species deselection ------------


def test_filter_species_empty_excluded_returns_same_object(ranges):
    # No species deselected is the common case; every consumer already
    # accepts the original RrngData, so no copy is needed.
    assert filter_species(ranges, set()) is ranges


def test_filter_species_unknown_name_returns_same_object(ranges):
    assert filter_species(ranges, {"Xx"}) is ranges


def test_filter_species_drops_only_the_excluded_species_ranges(ranges):
    # species order ["Fe", "O", "FeO", "Fe2"]; sorted ranges are
    # O[15.4,15.6], Fe2[27.0,27.5], Fe[54.0,55.0], FeO[71.5,72.5] (species
    # indices [1, 3, 0, 2]). Excluding "Fe" must drop only its own range.
    filtered = filter_species(ranges, {"Fe"})

    assert list(filtered.range_lower) == [15.4, 27.0, 71.5]
    assert list(filtered.range_upper) == [15.6, 27.5, 72.5]
    assert list(filtered.range_species) == [1, 3, 2]


def test_filter_species_leaves_species_metadata_untouched(ranges):
    # species_names/colors/composition/n_atoms must stay aligned with the
    # original species indices, so a re-included species (and every other
    # species) keeps the same index it always had.
    filtered = filter_species(ranges, {"Fe"})

    assert filtered.species_names == ranges.species_names
    assert filtered.species_colors == ranges.species_colors
    assert filtered.species_composition == ranges.species_composition
    assert np.array_equal(filtered.n_atoms, ranges.n_atoms)


def test_filter_species_recomputes_overlaps(overlapping_ranges):
    # Sb[10,20] and Sb2[15,25] overlap in the original file. Excluding Sb2
    # removes the only overlap, so `overlaps` must be recomputed, not just
    # carried over from the original (unfiltered) RrngData.
    assert overlapping_ranges.overlaps == [(0, 1)]

    filtered = filter_species(overlapping_ranges, {"Sb2"})

    assert list(filtered.range_species) == [0, 2]  # Sb, SbTe
    assert filtered.overlaps == []


def test_assign_species_treats_excluded_species_as_unranged(ranges):
    filtered = filter_species(ranges, {"Fe"})
    m_n = np.array([15.5, 54.5])  # O's range, then Fe's (now excluded) range
    result = assign_species(m_n, filtered)
    assert list(result) == [1, -1]  # O still assigned, Fe falls through


def test_utf8_bom_at_file_start_is_stripped(tmp_path, recwarn):
    # A leading UTF-8 BOM used to attach itself to the first line, breaking
    # the very first section header match (here "﻿[Ions]" no longer
    # matched "[Ions]"). That silently dropped the whole [Ions] section and
    # triggered a spurious "does not match" warning, even though the file
    # is well-formed. Written as raw bytes, since Path.write_text with a
    # plain utf-8 encoding would not add a BOM at all.
    path = tmp_path / "bom.rrng"
    path.write_bytes(b"\xef\xbb\xbf" + SAMPLE_RRNG.encode("utf-8"))

    result = read_rrng(path)

    assert len(recwarn) == 0
    assert result.species_names == ["Fe", "O", "FeO", "Fe2"]
    assert result.species_colors == ["00FFFF", "FF0000", "00FF00", "00FFFF"]
    assert list(result.range_lower) == [15.4, 27.0, 54.0, 71.5]
