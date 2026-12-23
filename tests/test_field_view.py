"""Tests for the field view (`lime_apt.app.field_view`, issue #47, part 2).

The data are built here so every answer is known. Species and masses (the isotope masses of the
NIST table, so the detection finds them without tolerance):

- Al: 3+ at 8.994 Da, 2+ at 13.491 Da, ranges 8.9-9.1 and 13.4-13.6; the pair +++/++ has no overlap
  in this range file and is ticked at the start.
- Sb: 2+ at 60.452 (121) and 61.452 (123), 1+ at 120.904 and 122.904, and a Te+ range at 127.9: the
  pair ++/+ has overlaps. On 121 only dimers (121Sb2 2+ on 121Sb+, a hint), on 123 also the isobar
  123Te+ on 123Sb+ (a warning), so 121 is the proposed isotope and the pair is ticked at the start; in
  RRNG_ISOBAR, where only the 123 ranges exist, the pair has a warning and is not ticked.

Events (ions): 8000 single Al2+, 40 single Al3+, 120 events (Al3+, Al2+), 2000 events (Al2+, one
ion outside every range); so Al3+ = 160, Al2+ = 10120 over all ions, 40 and 8000 in single events,
120 and 2120 in multi-hit events, and 40 and 10000 without the events that hold several Al ions.
Every Al3+ ion lies at x > 0 on the detector: the left half of the map has the lower charge state
and no higher one, so those bins are bounds, the right half has values, the rim is empty.
Sb: 600 single 121Sb2+, 400 121Sb+, 300 123Sb2+, 700 123Sb+, and 300 Te+ (128).
A flat background of 150 single ions in each of 8.2-8.8, 9.2-9.8, 13.0-13.3 and 13.7-14.0 Da: none
in a range, all in the sidebands of the Al ranges (0.2 Da wide at a gap of 0.3 Da, or 0.4 Da wide
at a gap of 0).
"""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import EPOS_DTYPE
from test_app import _close_widget, _count_calls, _wait_until_idle

pytest.importorskip("PySide6")

AL3, AL2 = 8.9938, 13.4908
SB2_121, SB2_123, SB1_121, SB1_123, TE1_128 = 60.452, 61.452, 120.904, 122.904, 127.9045
UNRANGED = 100.0

RRNG = """\
[Ions]
Number=3
Ion1=Al
Ion2=Sb
Ion3=Te

[Ranges]
Number=7
Range1=8.9000 9.1000 Vol:0.01 Al:1 Color:00FF00
Range2=13.4000 13.6000 Vol:0.01 Al:1 Color:00FF00
Range3=60.3000 60.6000 Vol:0.01 Sb:1 Color:FF0000
Range4=61.3000 61.6000 Vol:0.01 Sb:1 Color:FF0000
Range5=120.7000 121.1000 Vol:0.01 Sb:1 Color:FF0000
Range6=122.7000 123.1000 Vol:0.01 Sb:1 Color:FF0000
Range7=127.7000 128.1000 Vol:0.01 Te:1 Color:0000FF
"""
# RRNG with a species SbTe, and RRNG with a species Te2: a dimer of their composition is then an ion
# the range file lists.
RRNG_SBTE = (
    RRNG.replace("Number=7\n", "Number=8\n")
    + "Range8=242.0000 246.0000 Vol:0.01 Sb:1 Te:1 Color:AAAAAA\n"
)
RRNG_TE2 = (
    RRNG.replace("Number=7\n", "Number=8\n")
    + "Range8=253.0000 260.0000 Vol:0.01 Te:2 Color:AAAAAA\n"
)
# Sb with its 123 ranges only, and a Te+ range: the isobar 123Te+ lies on 123Sb+.
RRNG_ISOBAR = """\
[Ions]
Number=3
Ion1=Al
Ion2=Sb
Ion3=Te

[Ranges]
Number=5
Range1=8.9000 9.1000 Vol:0.01 Al:1 Color:00FF00
Range2=13.4000 13.6000 Vol:0.01 Al:1 Color:00FF00
Range3=61.3000 61.6000 Vol:0.01 Sb:1 Color:FF0000
Range4=122.7000 123.1000 Vol:0.01 Sb:1 Color:FF0000
Range5=127.7000 128.1000 Vol:0.01 Te:1 Color:0000FF
"""
# The same, with the Al 3+ range 0.06 Da above 27/3 Da (a shifted calibration, as in a measured dataset).
RRNG_SHIFTED = RRNG.replace("Range1=8.9000 9.1000", "Range1=9.0540 9.1380")


def _write_epos(path, seed=0, rare_al3=False, z_rises=False, z_random=False, deep_outliers=0):
    """`rare_al3`: no event with an Al3+ and an Al2+, so Al3+ has only its 40 single ions.
    `z_rises`: z rises with the ion sequence (a reconstruction made the other way round), from
    -50 nm; else it falls from 0 as in the reconstructions examined. `z_random`: z unrelated to the
    sequence (the direction of depth is then not clear). `deep_outliers`: that many ions in each
    half of the measurement placed 5000 nm deep, far below every other ion."""
    rng = np.random.default_rng(seed)
    events = []

    def add(masses, count):
        events.extend([masses] * count)

    add([AL2], 8000)
    add([AL3], 40)
    if not rare_al3:
        add([AL3, AL2], 120)
    add([AL2, UNRANGED], 2000)
    add([SB2_121], 600)
    add([SB1_121], 400)
    add([SB2_123], 300)
    add([SB1_123], 700)
    add([TE1_128], 300)
    # a flat background, outside every range, in the places the sidebands of the Al ranges lie
    for low, high in ((8.2, 8.8), (9.2, 9.8), (13.0, 13.3), (13.7, 14.0)):
        for mass in low + (high - low) * (np.arange(150) + 0.5) / 150:
            add([mass], 1)
    order = rng.permutation(len(events))
    masses, ipp, pslep, det_x, det_y = [], [], [], [], []
    for index in order:
        event = events[index]
        radius = 30 * np.sqrt(rng.random(len(event)))
        phi = 2 * np.pi * rng.random(len(event))
        x, y = radius * np.cos(phi), radius * np.sin(phi)
        if AL3 in event:
            x = np.abs(x)  # the higher charge state only on the right half of the detector
        masses += [m + rng.normal(0, 0.01) for m in event]
        ipp += [len(event)] + [0] * (len(event) - 1)
        pslep += [int(rng.geometric(0.05))] + [0] * (len(event) - 1)
        det_x += list(x)
        det_y += list(y)
    records = np.zeros(len(masses), dtype=EPOS_DTYPE)
    records["m_n"] = masses
    records["det_x"], records["det_y"] = det_x, det_y
    # like a reconstruction: the first ions at the top, then deeper; z falls from 0, or rises
    if z_random:
        records["z"] = np.random.default_rng(seed + 1).uniform(0.0, 50.0, len(masses))
    else:
        records["z"] = 0.01 * np.arange(len(masses)) - 50.0 if z_rises else -0.01 * np.arange(len(masses))
    if deep_outliers:
        n = len(masses)
        for half in (0, n // 2):
            records["z"][half + 100 : half + 100 + deep_outliers] = -5000.0
    records["pslep"] = pslep
    records["ipp"] = ipp
    records.tofile(path)


def _setup(tmp_path, rrng=RRNG, **epos_kwargs):
    """(app, dataset, view); the view is not shown yet."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.field_view import FieldView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    _write_epos(tmp_path / "field.epos", **epos_kwargs)
    (tmp_path / "field.rrng").write_text(rrng)
    dataset = Dataset(
        name="field.epos", epos=read_epos(tmp_path / "field.epos"), ranges=read_rrng(tmp_path / "field.rrng")
    )
    return app, dataset, FieldView()


def _start(app, dataset, view, bin_size=8.0):
    view._bin_spin.setValue(bin_size)
    view.show()
    view.set_dataset(dataset)
    _wait_until_idle(app, view)


def _count_maps(monkeypatch, gates=None):
    """Count the maps the field worker computes (issue #91: per pair one `compute_field_maps`,
    i.e. one pass over the ions, for every map it needs): `{"field_map": [...],
    "field_projection_map": [...], "passes": [...]}`, one entry per detector-type map (the whole
    measurement, the course, the detector map), per projection map and per pass. With `gates` a
    pass waits for its gate (`_count_calls`)."""
    import lime_apt.app._field_compute as module
    from lime_apt.analysis.field import ProjectionFieldMap

    passes = _count_calls(monkeypatch, module, "compute_field_maps", gates=gates)["compute_field_maps"]
    original = module.compute_field_maps
    calls = {"field_map": [], "field_projection_map": [], "passes": passes}

    def counted(m_n, event, ranges, pair, planned, *args, **kwargs):
        for p in planned:
            kind = "field_projection_map" if isinstance(p.layout, ProjectionFieldMap) else "field_map"
            calls[kind].append(p)
        return original(m_n, event, ranges, pair, planned, *args, **kwargs)

    monkeypatch.setattr(module, "compute_field_maps", counted)
    return calls


def _row(view, element):
    return next(i for i in range(len(view._rows)) if view._rows[i].pair.element == element)


def _overall(view, index=0):
    return view._result.pairs[index].overall.result


def _set_combo(combo, key):
    combo.setCurrentIndex(combo.findData(key))


# --- the selection helpers (no Qt) ---------------------------------------------------------------


def _detected(rrng=RRNG):
    pairs, states, _ranges = _detected_with_ranges(rrng)
    return pairs, states


def _detected_with_ranges(rrng=RRNG):
    import tempfile
    from pathlib import Path

    from lime_apt.analysis.charge_states import charge_state_pairs, range_charge_states
    from lime_apt.io.rrng import read_rrng

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "f.rrng"
        path.write_text(rrng)
        ranges = read_rrng(path)
    states = {s.range_index: s for s in range_charge_states(ranges)}
    return {p.element: p for p in charge_state_pairs(ranges)}, states, ranges


def test_the_proposal_takes_the_isotope_with_the_fewest_overlaps():
    from lime_apt.app._field_selection import suggested_isotopes

    pairs, states = _detected()
    assert pairs["Al"].isotopes == (27,) and not pairs["Al"].overlaps
    sb = pairs["Sb"]
    assert sb.isotopes == (121, 123)
    # 121Sb+ has its homonuclear dimer, 123Sb+ that and the isobar 123Te+ and more
    assert suggested_isotopes(sb, states) == (121,)


def test_a_dimer_is_a_hint_and_an_isobar_or_a_foreign_ion_is_a_warning():
    from dataclasses import replace

    from lime_apt.analysis.charge_states import Overlap
    from lime_apt.app._field_selection import (
        has_hint,
        has_warning,
        restrict_pair,
        ticked_at_start,
    )

    pairs, states, ranges = _detected_with_ranges()
    counts = np.full(ranges.range_lower.size, 1000)
    al, sb = pairs["Al"], pairs["Sb"]
    assert not has_hint(al) and not has_warning(al) and ticked_at_start(al, states, counts)
    only_121 = restrict_pair(sb, states, {121})
    assert has_hint(only_121) and not has_warning(only_121)  # 121Sb2 2+ and Te dimers: hints only
    assert ticked_at_start(sb, states, counts)  # the proposal is 121: ticked, though it has a dimer
    both = restrict_pair(sb, states, {121, 123})
    assert has_hint(both) and has_warning(both)  # 123Te+ is an isobar on 123Sb+
    assert not ticked_at_start(sb, states, counts, isotopes={121, 123})
    assert not ticked_at_start(sb, states, counts, isotopes={123})
    assert not ticked_at_start(sb, states, counts, isotopes=set())  # nothing left of it

    # a foreign ion of the range file (kind a) is a warning as well
    foreign = replace(only_121, overlaps=(Overlap("other_ion", only_121.low_ranges[0], "46Ti 18O+", 120.9, 0.001),))
    assert has_warning(foreign) and not has_hint(foreign)
    isobar_file, isobar_states, isobar_ranges = _detected_with_ranges(RRNG_ISOBAR)
    assert isobar_file["Sb"].isotopes == (123,)
    assert has_warning(isobar_file["Sb"])
    assert not ticked_at_start(isobar_file["Sb"], isobar_states, np.full(isobar_ranges.range_lower.size, 1000))


def test_a_dimer_is_a_warning_if_its_composition_is_a_species_of_the_range_file_and_else_a_hint():
    from lime_apt.app._field_selection import (
        NEGLIGIBLE_ABUNDANCE,
        is_hint,
        overlap_lines,
        restrict_pair,
        species_compositions,
        ticked_at_start,
    )

    def overlap_named(pair, ion):
        return next(o for o in pair.overlaps if o.ion == ion)

    # SbTe 2+ (121Sb 125Te) on 123Sb+: a hint without a species SbTe in the file, a warning with one
    plain_pairs, plain_states, plain_ranges = _detected_with_ranges()
    plain_known = species_compositions(plain_ranges)
    sbte = overlap_named(restrict_pair(plain_pairs["Sb"], plain_states, {123}), "121Sb 125Te 2+")
    assert sbte.kind == "dimer" and is_hint(sbte, plain_known)

    file_pairs, file_states, file_ranges = _detected_with_ranges(RRNG_SBTE)
    known = species_compositions(file_ranges)
    assert frozenset({("Sb", 1), ("Te", 1)}) in known and frozenset({("Te", 2)}) not in known
    sbte = overlap_named(restrict_pair(file_pairs["Sb"], file_states, {123}), "121Sb 125Te 2+")
    assert not is_hint(sbte, known)  # SbTe is in the range file: a warning
    assert is_hint(sbte, frozenset())  # and it is a hint without that knowledge
    # on 121 there is no SbTe dimer: SbTe in the file changes nothing for the proposal
    assert ticked_at_start(file_pairs["Sb"], file_states, np.full(file_ranges.range_lower.size, 1000), known)

    # 120Te 122Te 2+ on 121Sb+: a hint while Te2 is no species of the range file ...
    te2 = overlap_named(restrict_pair(plain_pairs["Sb"], plain_states, {121}), "120Te 122Te 2+")
    assert is_hint(te2, plain_known)
    assert ticked_at_start(plain_pairs["Sb"], plain_states, np.full(plain_ranges.range_lower.size, 1000), plain_known)
    # ... and still one with Te2 in the file: its isotopic composition is 4.6e-5 of Te2, negligible
    te2_pairs, te2_states, te2_ranges = _detected_with_ranges(RRNG_TE2)
    te2_known = species_compositions(te2_ranges)
    assert frozenset({("Te", 2)}) in te2_known
    on_121 = restrict_pair(te2_pairs["Sb"], te2_states, {121})
    te2 = overlap_named(on_121, "120Te 122Te 2+")
    assert te2.abundance < NEGLIGIBLE_ABUNDANCE
    assert is_hint(te2, te2_known)
    assert ticked_at_start(te2_pairs["Sb"], te2_states, np.full(te2_ranges.range_lower.size, 1000), te2_known)
    lines = overlap_lines(on_121, te2_states, te2_known)
    assert any(line.startswith("Hint (b)") and "¹²⁰Te¹²²Te²⁺" in line for line in lines)
    assert any(line.startswith("Hint (b)") and "¹²¹Sb₂²⁺" in line for line in lines)  # Sb2 is no species


def test_a_dimer_of_a_species_of_the_file_is_a_warning_only_above_the_negligible_abundance():
    """The threshold is the one `sideband_conflicts` takes as its default, read from its signature."""
    import inspect
    from dataclasses import replace

    from lime_apt.analysis.charge_states import Overlap
    from lime_apt.analysis.field import sideband_conflicts
    from lime_apt.app._field_selection import (
        NEGLIGIBLE_ABUNDANCE,
        is_hint,
        species_compositions,
    )

    assert NEGLIGIBLE_ABUNDANCE == inspect.signature(sideband_conflicts).parameters["min_abundance"].default == 1e-3
    _pairs, _states, ranges = _detected_with_ranges(RRNG_TE2)
    known = species_compositions(ranges)
    dimer = Overlap("dimer", 0, "126Te 128Te 2+", 126.9, 0.1)  # Te2 is a species of this file
    assert not is_hint(dimer, known)
    assert not is_hint(replace(dimer, abundance=NEGLIGIBLE_ABUNDANCE), known)  # the threshold itself counts
    assert is_hint(replace(dimer, abundance=NEGLIGIBLE_ABUNDANCE * 0.99), known)
    assert is_hint(replace(dimer, abundance=4.6e-5), known)
    # a composition that is no species is a hint at any abundance; an isobar never is
    assert is_hint(replace(dimer, ion="121Sb 125Te 2+"), known)
    assert not is_hint(replace(dimer, kind="isobar", abundance=1e-9), known)


def _chalcogenide_like(extra=""):
    """A range file like that of a chalcogenide dataset, with the pairs C, Ga, Sb, Si, Te and Ti, and
    a number of ions per range of the size such a measurement has (rounded)."""
    ranges = [  # lower, upper, element, ions
        (5.997, 6.038, "C", 80), (11.981, 12.047, "C", 700),
        (13.973, 14.004, "Si", 400), (14.472, 14.506, "Si", 20), (14.970, 15.004, "Si", 30),
        (15.956, 16.015, "Ti", 120), (22.935, 23.010, "Ti", 15), (23.940, 24.171, "Ti", 40),
        (27.946, 28.004, "Si", 1100), (28.946, 29.006, "Si", 170), (29.942, 30.003, "Si", 50),
        (34.496, 34.543, "Ga", 5), (60.328, 60.621, "Sb", 5000), (61.347, 61.598, "Sb", 3300),
        (62.796, 63.128, "Te", 700), (63.786, 64.339, "Te", 800), (64.761, 65.121, "Te", 750),
        (68.781, 69.373, "Ga", 1800), (120.640, 121.059, "Sb", 2900), (122.606, 123.186, "Sb", 6100),
        (125.722, 126.093, "Te", 9400), (127.535, 128.298, "Te", 12000), (129.719, 130.181, "Te", 8000),
    ]  # fmt: skip
    elements = ["C", "Si", "Ti", "Ga", "Sb", "Te"]
    text = f"[Ions]\nNumber={len(elements)}\n" + "".join(f"Ion{i + 1}={e}\n" for i, e in enumerate(elements))
    text += f"\n[Ranges]\nNumber={len(ranges) + (1 if extra else 0)}\n"
    for i, (low, high, element, _ions) in enumerate(ranges):
        text += f"Range{i + 1}={low:.4f} {high:.4f} Vol:0.01 {element}:1 Color:FF0000\n"
    if extra:
        text += f"Range{len(ranges) + 1}={extra}\n"
    return text, {round(low, 3): ions for low, _high, _element, ions in ranges}


def test_in_a_chalcogenide_like_file_sb_si_and_te_are_ticked_and_c_ga_and_ti_are_not():
    """The ions per range are those of `_chalcogenide_like`. The ticked pairs are those with no warning and
    100 ions in the smaller peak: C (80), Ga (5) and Ti (40) have too few. Without Te2 and SbTe as
    species of the file the dimers on the Sb and Te peaks are hints. With a species Te2 in the file,
    Te2 2+ is on the peak of 130Te+ (130Te2, 0.12 of Te2): Te warns, and is not ticked. On 121Sb+ it
    is 120Te 122Te, 4.6e-5 of Te2, negligible: a hint, and Sb stays ticked."""
    import tempfile
    from pathlib import Path

    from lime_apt.analysis.charge_states import charge_state_pairs, range_charge_states
    from lime_apt.app._field_selection import (
        has_warning,
        notes_text,
        restrict_pair,
        species_compositions,
        suggested_isotopes,
        ticked_at_start,
    )
    from lime_apt.io.rrng import read_rrng

    def ticked(extra="", notes=None):
        text, by_lower = _chalcogenide_like(extra)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chalcogenide.rrng"
            path.write_text(text)
            ranges = read_rrng(path)
        counts = np.array([by_lower.get(round(float(lo), 3), 0) for lo in ranges.range_lower])
        states = {s.range_index: s for s in range_charge_states(ranges)}
        known = species_compositions(ranges)
        pairs = charge_state_pairs(ranges)
        if notes is not None:
            for pair in pairs:
                restricted = restrict_pair(pair, states, suggested_isotopes(pair, states))
                notes[pair.element] = (has_warning(restricted, known), notes_text(restricted, states, known))
        return {p.element: ticked_at_start(p, states, counts, known) for p in pairs}

    assert ticked() == {"C": False, "Ga": False, "Sb": True, "Si": True, "Te": True, "Ti": False}
    notes = {}
    with_te2 = ticked("253.0000 260.0000 Vol:0.01 Te:2 Color:00FF00", notes)
    assert with_te2 == {"C": False, "Ga": False, "Sb": True, "Si": True, "Te": False, "Ti": False}
    assert notes["Te"] == (True, "Te₂²⁺ on ¹³⁰Te⁺")  # the warning
    assert not notes["Sb"][0] and notes["Sb"][1].startswith("Sb₂²⁺ on ¹²¹Sb⁺")


def test_the_minimum_of_ions_to_tick_is_a_constant_of_100():
    from lime_apt.app._field_selection import MIN_IONS_TO_TICK

    assert MIN_IONS_TO_TICK == 100


def test_a_pair_with_fewer_than_100_ions_in_its_smaller_peak_is_not_ticked_but_can_be(tmp_path):
    """Al3+ has only its 40 single ions here: Al +++/++ is not ticked at the start, Sb is. Ticking
    Al is the user's to do, and is computed (a value, from 40 ions), and unticking it again is free."""
    app, dataset, view = _setup(tmp_path, rare_al3=True)
    try:
        _start(app, dataset, view)
        al, sb = view.pair_row(_row(view, "Al")), view.pair_row(_row(view, "Sb"))
        assert (al["higher"], al["lower"]) == ("40", "10000") and not al["ticked"]
        assert not al["warning"]  # it is the count that keeps it unticked
        assert sb["ticked"]
        assert [r[0] for r in view.result_rows()] == ["Sb ++/+"]

        view.set_pair_ticked(_row(view, "Al"), True)
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
        assert (_overall(view).high[0], _overall(view).low[0]) == (40, 10000)
        view.set_pair_ticked(_row(view, "Al"), False)
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Sb ++/+"]
    finally:
        _close_widget(view)


def test_te2_in_the_range_file_does_not_keep_sb_from_being_ticked_its_dimer_on_121sb_is_negligible(tmp_path):
    """With a species Te2 in the file, 120Te 122Te 2+ on 121Sb+ is 4.6e-5 of Te2: only a hint, and
    Sb is ticked at the start. The tooltip lists it as a hint."""
    app, dataset, view = _setup(tmp_path, rrng=RRNG_TE2)
    try:
        _start(app, dataset, view)
        sb = view.pair_row(_row(view, "Sb"))
        assert sb["ticked"] and sb["hint"] and not sb["warning"]
        assert "Hint (b) doubly charged dimer: ¹²⁰Te¹²²Te²⁺" in sb["notes"]
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
    finally:
        _close_widget(view)


def test_the_short_text_names_the_overlap_and_the_peak_it_lies_on():
    from lime_apt.app._field_selection import ion_name, notes_text, restrict_pair

    assert ion_name("121Sb2 2+", "dimer") == "Sb₂²⁺"
    assert ion_name("71Ga 50Ti 2+", "dimer") == "GaTi²⁺"
    assert ion_name("123Te+", "isobar") == "¹²³Te⁺"
    assert ion_name("46Ti 18O+", "other_ion") == "TiO⁺"
    assert ion_name("something else", "dimer") == "something else"

    pairs, states = _detected()
    only_121 = restrict_pair(pairs["Sb"], states, {121})
    text = notes_text(only_121, states)
    assert text.startswith("Sb₂²⁺ on ¹²¹Sb⁺")  # the most abundant first
    assert "by tolerance" not in text
    both = restrict_pair(pairs["Sb"], states, {121, 123})
    texts = notes_text(both, states).split("; ")
    # the warnings go first: the isobar 123Te on 123Sb+ and on 123Sb 2+
    assert set(texts[:2]) == {"¹²³Te⁺ on ¹²³Sb⁺", "¹²³Te²⁺ on ¹²³Sb²⁺"}
    assert len(texts) == 3 and texts[2].startswith("+") and texts[2].endswith(" more")  # two named, the rest counted

    shifted, shifted_states = _detected(RRNG_SHIFTED)
    assert notes_text(shifted["Al"], shifted_states) == "by tolerance"


def test_restricting_a_pair_keeps_the_ranges_of_the_chosen_isotopes_and_their_overlaps_only():
    from lime_apt.app._field_selection import restrict_pair

    pairs, states = _detected()
    sb = pairs["Sb"]
    only_121 = restrict_pair(sb, states, {121})
    assert (only_121.isotopes, only_121.low_ranges, only_121.high_ranges) == ((121,), (4,), (2,))
    assert only_121.overlaps and {o.range_index for o in only_121.overlaps} <= {2, 4}
    assert all(o.ion != "123Te+" for o in only_121.overlaps)  # that one sits on 123Sb+
    both = restrict_pair(sb, states, {121, 123})
    assert both.isotopes == (121, 123) and len(both.overlaps) == len(sb.overlaps)
    assert restrict_pair(sb, states, set()) is None
    assert restrict_pair(sb, states, {99}) is None


def test_a_chosen_isotope_one_charge_state_lacks_goes_with_its_range():
    """Sb 2+ ranged on 121 only (the 123 range removed): 123 is no isotope of the pair."""
    from lime_apt.app._field_selection import restrict_pair

    pairs, states = _detected(RRNG.replace("Range4=61.3000 61.6000", "Range4=70.3000 70.6000"))
    sb = pairs["Sb"]
    assert sb.isotopes == (121,)
    assert restrict_pair(sb, states, {121, 123}).isotopes == (121,)


def test_the_notes_name_every_overlap_by_kind_and_the_tolerance_match():
    from lime_apt.app._field_selection import overlap_lines, tolerance_line

    pairs, states = _detected()
    lines = overlap_lines(pairs["Sb"], states)
    assert any(line.startswith("Hint (b) doubly charged dimer: ¹²¹Sb₂²⁺ on the peak at 120.700–121.100 Da") for line in lines)
    assert any(line.startswith("Warning (c) isobar: ¹²³Te⁺") for line in lines)
    assert [line.split()[0] for line in lines] == sorted((line.split()[0] for line in lines), reverse=True)  # warnings first
    assert tolerance_line(pairs["Sb"], states, 0.1) is None

    shifted, shifted_states = _detected(RRNG_SHIFTED)
    line = tolerance_line(shifted["Al"], shifted_states, 0.1)
    assert "9.054–9.138 Da" in line and "±0.1 Da" in line


# --- the computation behind the view ----------------------------------------------------------


def test_the_event_selection_gives_the_counts_of_the_selected_events_only(tmp_path):
    """Singles only, multiples only, and without events with several Al ions, each against the
    counts built into the data and against `charge_state_ratio` on the ions of those events alone."""
    from lime_apt.analysis.field import charge_state_ratio
    from lime_apt.app._field_compute import (
        EVENTS_ALL,
        EVENTS_MULTIPLES,
        EVENTS_SINGLES,
        FieldRequest,
        FieldWorker,
    )
    from lime_apt.app._field_selection import pair_spec
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    _write_epos(tmp_path / "f.epos")
    (tmp_path / "f.rrng").write_text(RRNG)
    epos, ranges = read_epos(tmp_path / "f.epos"), read_rrng(tmp_path / "f.rrng")
    pair = _detected()[0]["Al"]
    cases = [
        (EVENTS_ALL, False, (160, 10120)),
        (EVENTS_SINGLES, False, (40, 8000)),
        (EVENTS_MULTIPLES, False, (120, 2120)),
        (EVENTS_ALL, True, (40, 10000)),
        (EVENTS_MULTIPLES, True, (0, 2000)),
    ]
    for events, exclude, (high, low) in cases:
        request = FieldRequest((pair_spec(pair),), events, exclude, None, 8.0, 1, 5, None)
        result = FieldWorker(epos, ranges, request, [pair])._compute()
        overall = result.pairs[0].overall.result
        assert (overall.high[0], overall.low[0]) == (high, low), (events, exclude)
        # the course and the map count the same ions
        course = result.pairs[0].course.result
        assert (course.high.sum(), course.low.sum()) == (high, low)
        detector = result.pairs[0].detector.result
        assert (detector.high.sum(), detector.low.sum()) == (high, low)

    # an independent count: the ions of the single events alone, through the core function
    mult = np.asarray(epos.mult)
    singles = mult == 1
    expected = charge_state_ratio(np.asarray(epos.m_n)[singles], np.asarray(epos.event)[singles], ranges, pair)
    request = FieldRequest((pair_spec(pair),), EVENTS_SINGLES, False, None, 8.0, 1, 5, None)
    got = FieldWorker(epos, ranges, request, [pair])._compute().pairs[0].overall.result
    assert got.csr[0] == expected.csr[0] and got.csr_err[0] == expected.csr_err[0]
    assert got.field[0] == expected.field[0]


def test_a_selection_that_leaves_no_ion_gives_no_map_not_an_error(tmp_path):
    """`field_map` raises when no ion has a coordinate; the worker turns that one case into None,
    and the view says "No ion left" in the table."""
    from lime_apt.app._field_compute import (
        EVENTS_ALL,
        FieldRequest,
        FieldWorker,
        _MaskedDetector,
    )
    from lime_apt.app._field_selection import pair_spec
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    _write_epos(tmp_path / "f.epos")
    (tmp_path / "f.rrng").write_text(RRNG)
    epos, ranges = read_epos(tmp_path / "f.epos"), read_rrng(tmp_path / "f.rrng")
    pair = _detected()[0]["Al"]
    request = FieldRequest((pair_spec(pair),), EVENTS_ALL, False, None, 8.0, 1, 5, None)
    worker = FieldWorker(epos, ranges, request, [pair])
    nothing = _MaskedDetector(None, lambda start, stop: np.zeros(stop - start, dtype=bool), int(epos.m_n.size))
    assert worker._field_map_plan(nothing, nothing, 1000.0, 1, 0) is None
    everything = _MaskedDetector(None, None, int(epos.m_n.size))
    assert worker._field_map_plan(everything, everything, 1000.0, 1, 0).layout.shape == (1, 1, 1)
    # and the whole worker: a selection that leaves no ion gives no map, the others are computed
    request = FieldRequest((pair_spec(pair),), "singles", False, None, 8.0, 1, 5, None)
    no_singles = np.zeros(int(epos.m_n.size), dtype=bool)
    import lime_apt.app._field_compute as module

    original = module._EventKeep.__call__
    try:
        module._EventKeep.__call__ = lambda self, start, stop: no_singles[start:stop]
        result = FieldWorker(epos, ranges, request, [pair])._compute()
    finally:
        module._EventKeep.__call__ = original
    (only,) = result.pairs
    assert only.overall is None and only.course is None and only.detector is None


def test_each_peak_of_a_pair_gets_its_own_sideband_setting():
    """The request's four numbers become the per-range setting of the core: the ranges of the higher
    charge state the first width and gap, those of the lower one the second; width 0 is the range's own."""
    from lime_apt.app._field_compute import pair_background

    pair = _detected()[0]["Sb"]
    background = pair_background(pair, (0.4, 0.0, 0.0, 0.5))
    assert pair_background(pair, None) is None
    assert set(background.per_range) == set(pair.high_ranges) | set(pair.low_ranges)
    assert all(background.per_range[i] == (0.4, 0.0) for i in pair.high_ranges)
    assert all(background.per_range[i] == (None, 0.5) for i in pair.low_ranges)


def test_the_masked_detector_gives_nan_for_the_ions_left_out_and_zero_without_coordinates():
    from lime_apt.app._field_compute import _MaskedDetector

    values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    keep = lambda start, stop: np.array([True, False, True, False])[start:stop]
    masked = _MaskedDetector(values, keep, 4)
    assert masked.size == 4
    np.testing.assert_array_equal(masked[1:4], [np.nan, 3.0, np.nan])
    zeros = _MaskedDetector(None, keep, 4)
    np.testing.assert_array_equal(zeros[0:4], [0.0, np.nan, 0.0, np.nan])
    assert _MaskedDetector(values, None, 4)[0:2].tolist() == [1.0, 2.0]
    with pytest.raises(TypeError):
        masked[0]


def test_events_with_several_ions_of_an_element_are_found_across_blocks(tmp_path, monkeypatch):
    import threading

    import lime_apt.app._field_compute as module
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    _write_epos(tmp_path / "f.epos")
    (tmp_path / "f.rrng").write_text(RRNG)
    epos, ranges = read_epos(tmp_path / "f.epos"), read_rrng(tmp_path / "f.rrng")
    expected = np.zeros(int(epos.event[-1]) + 1, dtype=bool)
    m_n = np.asarray(epos.m_n)
    al = ((m_n >= 8.9) & (m_n <= 9.1)) | ((m_n >= 13.4) & (m_n <= 13.6))
    counts = np.bincount(np.asarray(epos.event)[al], minlength=expected.size)
    expected = counts > 1
    assert expected.sum() == 120
    for block in (1 << 22, 1000):  # one block, and many that cut events apart
        monkeypatch.setattr(module, "EVENT_BLOCK", block)
        found = module.events_with_several(epos, ranges, "Al", threading.Event())
        np.testing.assert_array_equal(found, expected)


# --- the view ---------------------------------------------------------------------------------


def test_the_table_offers_the_detected_pairs_and_ticks_the_ones_with_no_warning(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        assert [view.pair_row(i)["element"] for i in range(len(view._rows))] == ["Al", "Sb"]
        al, sb = view.pair_row(0), view.pair_row(1)
        assert (al["pair"], al["ticked"], al["isotopes"], al["higher"], al["lower"]) == ("+++/++", True, [27], "160", "10120")
        assert not al["warning"] and not al["hint"] and not al["tolerance"] and al["notes_text"] == ""
        # Sb: the proposal is 121; its dimers are hints, so the pair is ticked
        assert (sb["pair"], sb["ticked"], sb["isotopes"]) == ("++/+", True, [121])
        assert (sb["higher"], sb["lower"]) == ("600", "400")
        assert sb["hint"] and not sb["warning"]
        assert sb["notes_text"].startswith("Sb₂²⁺ on ¹²¹Sb⁺")
        assert "Hint (b) doubly charged dimer: ¹²¹Sb₂²⁺" in sb["notes"]
        assert "123Te+" not in sb["notes"]  # the isobar sits on 123Sb+, not on the chosen 121
        # both ticked pairs were computed
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
        # the pair shown first is the one with the most ions in its smaller peak
        assert view._pair_combo.currentText() == "Sb ++/+"
    finally:
        _close_widget(view)


def test_a_pair_with_an_isobar_is_not_ticked_at_the_start(tmp_path):
    app, dataset, view = _setup(tmp_path, rrng=RRNG_ISOBAR)
    try:
        _start(app, dataset, view)
        sb = view.pair_row(_row(view, "Sb"))
        assert sb["isotopes"] == [123] and not sb["ticked"]
        assert sb["warning"] and sb["hint"]
        assert "¹²³Te⁺ on ¹²³Sb⁺" in sb["notes_text"]
        assert "Warning (c) isobar: ¹²³Te⁺" in sb["notes"]
        assert [r[0] for r in view.result_rows()] == ["Al +++/++"]
        view.set_pair_ticked(_row(view, "Sb"), True)  # the user may take it all the same
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
    finally:
        _close_widget(view)


def test_choosing_an_isotope_with_an_isobar_turns_the_hint_into_a_warning(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        row = _row(view, "Sb")
        assert view.pair_row(row)["hint"] and not view.pair_row(row)["warning"]
        view.set_pair_isotopes(row, {121, 123})
        _wait_until_idle(app, view)
        info = view.pair_row(row)
        assert info["warning"] and info["ticked"]  # still ticked: the user's choice stands
        assert "¹²³Te⁺ on ¹²³Sb⁺" in info["notes_text"]
    finally:
        _close_widget(view)


def test_ticking_a_pair_and_choosing_isotopes_computes_each_pair_on_its_own(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        al, sb = view._result.pairs
        assert (al.pair.element, sb.pair.element) == ("Al", "Sb")
        assert (_overall(view, 1).high[0], _overall(view, 1).low[0]) == (600, 400)
        rows = view.result_rows()
        assert [r[0] for r in rows] == ["Al +++/++", "Sb ++/+"]
        assert rows[0][6] != rows[1][6]  # a field per element and pair, nothing averaged

        view.set_pair_isotopes(_row(view, "Sb"), {121, 123})
        _wait_until_idle(app, view)
        assert (_overall(view, 1).high[0], _overall(view, 1).low[0]) == (900, 1100)
        assert view.pair_row(1)["higher"] == "900"
        # the isotopes of a pair are what its row says; none ticked: nothing to compute for it
        view.set_pair_isotopes(_row(view, "Sb"), set())
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++"]
        assert "No range is left" in view.pair_row(1)["notes"]
        assert view.pair_row(1)["notes_text"] == "No range for these isotopes"
        view.set_pair_ticked(_row(view, "Sb"), False)
        _wait_until_idle(app, view)
        view.set_pair_isotopes(_row(view, "Sb"), {121})
        view.set_pair_ticked(_row(view, "Sb"), True)
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
    finally:
        _close_widget(view)


def test_the_event_selection_switches_change_the_result_and_say_so(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        assert (_overall(view).high[0], _overall(view).low[0]) == (160, 10120)
        assert view._result_note.text() == "All ions · without background subtraction"

        _set_combo(view._events_combo, "singles")
        _wait_until_idle(app, view)
        assert (_overall(view).high[0], _overall(view).low[0]) == (40, 8000)
        assert view._result_note.text().startswith("Singles only")

        _set_combo(view._events_combo, "multiples")
        _wait_until_idle(app, view)
        assert (_overall(view).high[0], _overall(view).low[0]) == (120, 2120)
        csr = _overall(view).csr[0]
        assert csr == pytest.approx(120 / 2120) and view.result_rows()[0][4].startswith("0.0566 ±")

        view._exclude_check.setChecked(True)
        _wait_until_idle(app, view)
        # every Al3+ of the multi-hit events came with an Al2+: nothing is left of the numerator
        assert (_overall(view).high[0], _overall(view).low[0]) == (0, 2000)
        assert "events with several ions of the pair's element excluded" in view._result_note.text()
        assert view.result_rows()[0][4].startswith("< ") and view.result_rows()[0][6].startswith("< ")
        assert "Upper bound at 95% confidence" in view._results_table.item(0, 6).toolTip()

        _set_combo(view._events_combo, "all")
        _wait_until_idle(app, view)
        assert (_overall(view).high[0], _overall(view).low[0]) == (40, 10000)
    finally:
        _close_widget(view)


def test_the_background_is_off_and_said_so_until_it_is_switched_on_and_its_check_is_shown(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.set_pair_ticked(_row(view, "Sb"), False)  # Al alone first
        _wait_until_idle(app, view)
        assert not view._background_check.isChecked() and not view._width_high_spin.isEnabled()
        assert "without background subtraction" in view._result_note.text()
        assert view.conflicts_text() == ""

        view._background_check.setChecked(True)
        _wait_until_idle(app, view)
        assert all(spin.isEnabled() for spin in view._sideband_spins)
        assert view._result_note.text() == (
            "All ions · with background subtraction (sidebands of the higher peak range width wide, "
            "gap 0.3 Da, of the lower peak range width wide, gap 0.3 Da)"
        )
        r = _overall(view)
        assert r.high_background[0] > 0 and r.low_background[0] > 0
        assert view.conflicts_text().startswith("Sideband check: no other range")  # nothing else near the Al peaks

        # the Sb pair has other ranges and ions of the range file in its sidebands
        view.set_pair_ticked(_row(view, "Sb"), True)
        _wait_until_idle(app, view)
        text = view.conflicts_text()
        assert "something other than background may lie in the sidebands" in text
        assert "Sb ++/+" in text and "Al +++/++" not in text.split("<br>", 1)[-1]

        view._background_check.setChecked(False)
        _wait_until_idle(app, view)
        assert "without background subtraction" in view._result_note.text()
        assert view.conflicts_text() == "" and not view._width_high_spin.isEnabled()
    finally:
        _close_widget(view)


def test_the_sidebands_of_the_higher_and_the_lower_peak_are_set_separately(tmp_path):
    """Al: the higher peak is Al3+ (range 8.9-9.1 Da), the lower Al2+ (13.4-13.6 Da). The flat
    background has 250 ions per Da at 8.2-8.8 and 9.2-9.8 and 500 per Da at 13.0-13.3 and 13.7-14.0.
    A sideband is [lo - gap - width, lo - gap] and (hi + gap, hi + gap + width], its ions weigh
    (hi - lo) / (2 width) = 0.5. At the defaults (the range's width, gap 0.3 Da): Al3+ has 50 ions in
    each sideband's overlap with the background, Al2+ has 50 (the sidebands reach 12.9-13.1 and
    13.9-14.1, the background 13.0-13.3 and 13.7-14.0), both a background of 50. Only the lower
    peak's gap goes to 0.1 Da: its sidebands 13.1-13.3 and 13.7-13.9 hold 100 ions each, a background
    of 100, and the higher peak's stays 50. Only the higher peak's width goes to 0.4 Da: its
    sidebands move (8.2-8.6, 9.4-9.8) and the estimate under a flat background stays."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.set_pair_ticked(_row(view, "Sb"), False)
        view._background_check.setChecked(True)
        _wait_until_idle(app, view)
        r = _overall(view)
        assert r.high_background[0] == pytest.approx(50, abs=3) and r.low_background[0] == pytest.approx(50, abs=3)

        view._gap_low_spin.setValue(0.1)
        _wait_until_idle(app, view)
        r = _overall(view)
        assert r.high_background[0] == pytest.approx(50, abs=3) and r.low_background[0] == pytest.approx(100, abs=3)
        assert view._result_note.text().endswith("of the lower peak range width wide, gap 0.1 Da)")

        view._width_high_spin.setValue(0.4)
        _wait_until_idle(app, view)
        r = _overall(view)
        assert r.high_background[0] == pytest.approx(50, abs=3) and r.low_background[0] == pytest.approx(100, abs=3)
        assert "of the higher peak 0.4 Da wide, gap 0.3 Da" in view._result_note.text()

        # the spectrum shows each peak's sidebands where its own setting puts them
        def bands(window):
            return [tuple(round(x, 3) for x in band) for band in window.sidebands]

        assert bands(view._result.pairs[0].spectrum_high) == [(8.2, 8.6), (9.4, 9.8)]
        assert bands(view._result.pairs[0].spectrum_low) == [(13.1, 13.3), (13.7, 13.9)]
    finally:
        _close_widget(view)


def test_the_caveat_is_in_the_note_above_the_display_only_not_in_the_explanation():
    from lime_apt.app import field_view

    note = field_view._DISCLAIMER
    for part in ("Tegg et al. 2024", "doi:10.1093/mam/ozae047", "±15 %", "strictly for metals", "atomic ions only"):
        assert part in note
    explanation = field_view._EXPLANATION_SUMMARY + " " + field_view._EXPLANATION_DETAILS
    for part in ("±15", "strictly for metals", "different for each element", "model value", "doi:", "Kingham's post-ionization"):
        assert part not in explanation, part


def test_display_settings_compute_nothing_and_a_computed_setting_comes_back_from_the_cache(tmp_path, monkeypatch):
    app, dataset, view = _setup(tmp_path)
    calls = _count_maps(monkeypatch)
    try:
        _start(app, dataset, view)
        first = len(calls["field_map"])
        assert first == 6  # two pairs, each: the whole measurement, the course, the map
        assert len(calls["passes"]) == 2  # in one pass over the ions per pair (issue #91)
        entries = len(dataset.results)

        _set_combo(view._show_combo, "log10_csr")
        assert view._course_plot.getAxis("left").labelText == "log₁₀ CSR"
        _set_combo(view._show_combo, "field")
        view._pair_combo.setCurrentIndex(0)
        assert len(calls["field_map"]) == first and len(dataset.results) == entries

        _set_combo(view._events_combo, "singles")
        _wait_until_idle(app, view)
        assert len(calls["field_map"]) == 2 * first
        _set_combo(view._events_combo, "all")  # back: from the cache, at once, no computation
        assert view._result.request.events == "all" and not view.stale_hint.active
        _wait_until_idle(app, view)
        assert len(calls["field_map"]) == 2 * first
    finally:
        _close_widget(view)


def test_the_key_holds_the_species_assignment_and_every_computed_setting(tmp_path):
    from lime_apt.app._field_compute import FieldRequest

    base = {
        "pairs": (("Al", 2, (27,), (1,), (0,)),), "events": "all", "exclude_several": False, "background": None,
        "bin_size": 8.0, "map_sections": 1, "course_sections": 20, "ranges_key": ("a",),
    }  # fmt: skip
    keys = {FieldRequest(**base).key}
    for change in (
        {"events": "singles"}, {"exclude_several": True}, {"background": (0.0, 0.3, 0.0, 0.3)}, {"bin_size": 4.0},
        {"map_sections": 2}, {"course_sections": 10}, {"ranges_key": ("b",)}, {"pairs": ()},
    ):  # fmt: skip
        keys.add(FieldRequest(**{**base, **change}).key)
    assert len(keys) == 9


def test_the_species_selection_detects_the_pairs_anew(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++", "Sb ++/+"]
        view.set_pair_ticked(_row(view, "Sb"), False)  # a choice that has to be remembered
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++"]

        dataset.disabled_species = {"Al"}  # what the species list does
        view.refresh_species_selection()
        _wait_until_idle(app, view)
        assert [view.pair_row(i)["element"] for i in range(len(view._rows))] == ["Sb"]
        assert not view.pair_row(0)["ticked"] and view.result_rows() == []  # the choice for Sb was kept

        dataset.disabled_species = set()
        view.refresh_species_selection()
        _wait_until_idle(app, view)
        assert [r[0] for r in view.result_rows()] == ["Al +++/++"]
    finally:
        _close_widget(view)


def test_a_shifted_calibration_is_found_by_tolerance_and_marked_and_a_tolerance_of_zero_loses_it(tmp_path):
    app, dataset, view = _setup(tmp_path, rrng=RRNG_SHIFTED)
    try:
        _start(app, dataset, view)
        al = view.pair_row(_row(view, "Al"))
        # found by tolerance, no warning; but the shifted range holds no Al3+ ion of this data (they
        # are at 27/3 Da, below it): fewer than 100 ions in the smaller peak, not ticked
        assert al["tolerance"] and not al["ticked"] and al["higher"] == "0"
        assert not al["warning"] and al["notes_text"] == "by tolerance"
        assert "By tolerance" in al["notes"] and "9.054–9.138 Da" in al["notes"]

        view._tolerance_spin.setValue(0.0)
        _wait_until_idle(app, view)
        assert [view.pair_row(i)["element"] for i in range(len(view._rows))] == ["Sb"]
        assert [r[0] for r in view.result_rows()] == ["Sb ++/+"]  # the Al pair is gone, Sb stays
    finally:
        _close_widget(view)


def test_the_detector_map_has_values_bounds_and_empty_bins_and_tells_which_in_its_text(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)  # Al: the pair with the bounds
        fm = view._result.pairs[0].detector
        r = fm.result
        assert r.valid.sum() > 0 and r.bound.sum() > 0 and (~(r.valid | r.bound)).sum() > 0
        # left half: lower charge state only (bounds), right half: values
        left = fm.x_edges[:-1] + np.diff(fm.x_edges) / 2 < 0
        assert not r.valid.reshape(fm.shape)[left].any()
        assert r.bound.reshape(fm.shape)[left].any()

        shape = fm.shape
        value_bin = np.argwhere(r.valid.reshape(shape)[:, :, 0])[0]
        bound_bin = np.argwhere(r.bound.reshape(shape)[:, :, 0])[0]
        assert "Field " in view.bin_text(*value_bin) and "errors over events" in view.bin_text(*value_bin)
        text = view.bin_text(*bound_bin)
        assert text.splitlines()[1].startswith("Upper bound (95%): field < ") and "CSR < " in text
        ions = (r.high + r.low).reshape(shape)[:, :, 0]
        no_ion = np.argwhere((ions == 0) & ~(r.valid | r.bound).reshape(shape)[:, :, 0])[0]
        few = np.argwhere((ions > 0) & ~(r.valid | r.bound).reshape(shape)[:, :, 0])[0]
        assert "Empty: no ion in this bin" in view.bin_text(*no_ion)
        assert "Too few ions: fewer than 100 in both peaks together" in view.bin_text(*few)

        centre = (fm.x_edges[value_bin[0]] + fm.x_edges[value_bin[0] + 1]) / 2, (fm.y_edges[value_bin[1]] + fm.y_edges[value_bin[1] + 1]) / 2
        assert view.bin_at(*centre) == tuple(value_bin)
        assert view.bin_at(fm.x_edges[-1] + 5, 0.0) is None
        # the bound bins are hatched: two diagonals each, four points
        assert view._hatch_item.getData()[0].size == 4 * r.bound.sum()
        # the values image holds the values, NaN elsewhere
        shown = np.asarray(view._map_image.image)
        assert np.isfinite(shown).sum() == r.valid.sum()
    finally:
        _close_widget(view)


def test_the_map_sections_get_a_slider_and_their_own_bins(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        assert not view._section_slider.isEnabled() and view._section_label.text().startswith("Whole measurement, depth 0.1–")  # the 0.1 % quantile
        view._map_sections_spin.setValue(2)
        _wait_until_idle(app, view)
        assert view._section_slider.isEnabled() and (view._section_slider.minimum(), view._section_slider.maximum()) == (0, 1)
        assert view._section_label.text().startswith("Section 1 of 2 (0–50 % of the events)")
        first = np.array(view._map_image.image, copy=True)
        view._section_slider.setValue(1)
        assert view._section_label.text().startswith("Section 2 of 2 (50–100 % of the events)")
        assert not np.array_equal(np.nan_to_num(first), np.nan_to_num(np.asarray(view._map_image.image)))
        fm = view._result.pairs[0].detector
        assert fm.sequence_bins == 2 and fm.result.high.sum() == 160
    finally:
        _close_widget(view)


def test_the_course_shows_the_ticked_pairs_each_with_error_bars(tmp_path):
    import pyqtgraph as pg

    app, dataset, view = _setup(tmp_path)
    try:
        view._course_sections_spin.setValue(4)  # 250 Sb ions a section: enough for a value
        _start(app, dataset, view)
        items = view._course_plot.getPlotItem().items
        assert sum(isinstance(i, pg.ErrorBarItem) for i in items) >= 1
        assert view.course_legend() == ["Al +++/++", "Sb ++/+"]  # both have sections with enough ions
        # the legend is a line above the plot, not in it: no point lies under it
        assert view._course_plot.getPlotItem().legend is None
        box = view._course_box
        assert view._course_legend_label.geometry().bottom() < view._course_plot.geometry().top()
        assert view._course_legend_label.parentWidget() is box and view._course_plot.parentWidget() is box
        curve = next(i for i in items if isinstance(i, pg.PlotDataItem))
        assert curve.getData()[0].size == view._course_sections_spin.value() or curve.getData()[0].size > 0
    finally:
        _close_widget(view)


def test_the_spectrum_shows_the_ranges_and_with_a_background_the_sidebands(tmp_path):
    import pyqtgraph as pg

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)

        def regions(plot):
            return [i for i in plot.getPlotItem().items if isinstance(i, pg.LinearRegionItem)]

        assert len(regions(view._spectrum_high)) == 1 and len(regions(view._spectrum_low)) == 1  # ranges only
        view._background_check.setChecked(True)
        _wait_until_idle(app, view)
        assert len(regions(view._spectrum_high)) == 3  # the range and two sidebands
        window = view._result.pairs[0].spectrum_high
        assert window.counts.sum() > 0 and len(window.sidebands) == 2
        assert window.edges[0] < window.sidebands[0][0] and window.edges[-1] > window.sidebands[1][1]
    finally:
        _close_widget(view)


def _view_range(plot):
    (x0, x1), (y0, y1) = plot.getViewBox().viewRange()
    return x0, x1, y0, y1


def test_the_spectrum_is_linear_counted_beyond_the_ranges_zoomable_and_double_click_resets(tmp_path):
    """Both spectra: linear counts, counted 2 Da beyond the ranges, first shown as the ranges with
    some margin; the wheel alone does not zoom (it scrolls the view, `install_wheel_scrolling`),
    Ctrl + wheel zooms, also out past the first view; the view can show more than what was counted,
    a real double-click returns to the first view, and the ranges stay drawn."""
    import pyqtgraph as pg
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from lime_apt.app._field_compute import SPECTRUM_MARGIN

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        pf = view._current_pair_field()
        for plot, window in ((view._spectrum_high, pf.spectrum_high), (view._spectrum_low, pf.spectrum_low)):
            assert not plot.getPlotItem().ctrl.logYCheck.isChecked()
            low = min(lo for lo, _ in window.ranges)
            high = max(hi for _, hi in window.ranges)
            assert window.edges[0] <= low - SPECTRUM_MARGIN + 1e-9
            assert window.edges[-1] >= high + SPECTRUM_MARGIN - 1e-9
            # the first view is the ranges with some margin, less than the counted window
            x0, x1, y0, y1 = _view_range(plot)
            assert (x0, x1) == pytest.approx(window.view, abs=1e-6)
            assert window.edges[0] < x0 and x1 < window.edges[-1]
            assert y0 == pytest.approx(0.0, abs=1e-9) and y1 > 0

        plot = view._spectrum_high
        window = pf.spectrum_high
        first = _view_range(plot)
        center = QPoint(plot.width() // 2, plot.height() // 2)
        # the wheel leaves the view as it is
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QWheelEvent

        from lime_apt.app._plot_common import install_wheel_scrolling

        wheel_filter = install_wheel_scrolling(app)
        try:
            event = QWheelEvent(
                QPointF(center), QPointF(plot.viewport().mapToGlobal(center)), QPoint(0, 0), QPoint(0, -120),
                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
            )
            app.sendEvent(plot.viewport(), event)
            app.processEvents()
            assert _view_range(plot) == pytest.approx(first, abs=1e-9)
            # Ctrl + wheel zooms, also out, past the first view to the surroundings of the peaks
            for _ in range(3):
                event = QWheelEvent(
                    QPointF(center), QPointF(plot.viewport().mapToGlobal(center)), QPoint(0, 0), QPoint(0, -120),
                    Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False,
                )
                app.sendEvent(plot.viewport(), event)
            app.processEvents()
        finally:
            app.removeEventFilter(wheel_filter)
        zoomed = _view_range(plot)
        assert zoomed[1] - zoomed[0] > first[1] - first[0]
        # the view can show more than what was counted (it is not limited to the window)
        plot.getViewBox().setXRange(window.edges[0] - 1.0, window.edges[-1] + 1.0, padding=0)
        assert _view_range(plot)[0] < window.edges[0]
        # ranges stay drawn while zoomed
        assert sum(isinstance(i, pg.LinearRegionItem) for i in plot.getPlotItem().items) == 1
        # a real double-click returns to the first view
        QTest.qWait(app.doubleClickInterval() + 100)
        point = plot.getViewBox().mapViewToScene(plot.getViewBox().viewRect().center())
        point = plot.mapFromScene(point)
        QTest.mousePress(plot.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseDClick(plot.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.qWait(50)
        assert _view_range(plot) == pytest.approx(first, abs=1e-6)
    finally:
        _close_widget(view)


def test_the_course_is_drawn_over_the_depth_with_the_mean_depth_of_each_section(tmp_path):
    """The x axis of the course is the depth below the top (0 at the left, the first ions), each
    section at the mean depth of its ions; the sections themselves are still of equal numbers of
    events. z of the test data is -0.01 nm per ion, so the depth of ion k is 0.01 k nm."""
    import pyqtgraph as pg

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        assert "Depth below the top of the reconstruction (nm)" in view._course_plot.getAxis("bottom").labelString()
        assert "decreases" not in view._course_plot.toolTip() and "z falls" in view._course_plot.toolTip()
        n = dataset.epos.z.size
        depth = view._result.course_depth
        sections = view._course_sections_spin.value()
        assert depth.mean.size == sections
        assert np.all(np.diff(depth.mean) > 0) and depth.mean[0] < depth.mean[-1]
        # events are spread evenly over the ion sequence, so the sections lie about evenly in depth
        assert depth.mean[0] == pytest.approx(0.01 * n * 0.5 / sections, rel=0.15)
        assert depth.mean[-1] == pytest.approx(0.01 * n * (1 - 0.5 / sections), rel=0.05)
        curve = next(i for i in view._course_plot.getPlotItem().items if isinstance(i, pg.PlotDataItem))
        x, _y = curve.getData()
        assert np.all(np.isin(x, depth.mean))
        # the first ions of the measurement are at the left
        assert x[0] == x.min() and x[0] < 0.2 * 0.01 * n
    finally:
        _close_widget(view)


def test_the_map_slider_names_the_depth_range_of_its_section(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        view._map_sections_spin.setValue(2)
        _wait_until_idle(app, view)
        depth = view._result.map_depth
        assert depth.low.size == 2 and depth.low[0] == pytest.approx(0.0, abs=1e-9) and depth.high[1] > depth.high[0]
        assert depth.high[0] <= depth.low[1] + 1e-9
        text = view._section_label.text()
        assert text == f"Section 1 of 2 (0–50 % of the events), depth {depth.q_low[0]:.1f}–{depth.q_high[0]:.1f} nm"
        view._section_slider.setValue(1)
        assert view._section_label.text().endswith(f"depth {depth.q_low[1]:.1f}–{depth.q_high[1]:.1f} nm")
    finally:
        _close_widget(view)


def test_the_map_colors_are_selectable_and_change_only_the_display(tmp_path, monkeypatch):
    """The default stays the diverging scale of the theme, symmetric about the field of the whole
    measurement; a sequential scale runs from the lowest to the highest field shown. The choice
    recolors without computing anything and is not part of the computed settings (the cache key)."""
    import pyqtgraph as pg

    from lime_apt.app._color_levels_common import LINEAR, SYMMETRIC
    from lime_apt.app._plot_common import default_diverging_colormap

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        result, key = view._result, view._result.request.key
        calls = _count_maps(monkeypatch)

        assert view._colormap_combo.currentText() == default_diverging_colormap()
        assert view._color_levels.scale()[0] == SYMMETRIC
        centered = view._color_levels.levels()
        assert centered[0] + centered[1] == pytest.approx(2 * view._color_levels.scale()[1])
        assert "viridis" in [view._colormap_combo.itemText(i) for i in range(view._colormap_combo.count())]

        view._colormap_combo.setCurrentText("viridis")
        app.processEvents()
        assert view._color_levels.scale()[0] == LINEAR
        low, high = view._color_levels.levels()
        values = np.asarray(view._map_image.image, dtype=float)
        finite = values[np.isfinite(values)]
        # from low to high field: the ends of the scale are those of the data (99 % of the bins)
        assert low >= finite.min() - 1e-9 and high <= finite.max() + 1e-9 and low < high
        first = pg.colormap.get("viridis", source="matplotlib").map(0.0, "byte")
        assert tuple(view._color_bar._colorMap.map(0.0, "byte")) == tuple(first)
        assert not view._color_levels.min_spin.isHidden() and view._color_levels.half_width_spin.isHidden()

        # nothing was computed, the result and its key are the very ones shown before
        assert view._result is result and view._result.request.key == key and calls["field_map"] == []

        view._colormap_combo.setCurrentText(default_diverging_colormap())
        assert view._color_levels.scale()[0] == SYMMETRIC and calls["field_map"] == []
    finally:
        _close_widget(view)


def test_a_color_scale_the_user_picked_stays_when_the_theme_changes_and_the_default_follows_it(tmp_path):
    from test_app import _with_theme

    from lime_apt.app._plot_common import LIGHT, default_diverging_colormap

    _app, _dataset, view = _setup(tmp_path)
    try:
        before = view._colormap_combo.currentText()

        def light_default():
            assert view._colormap_combo.currentText() == default_diverging_colormap() != before

        _with_theme(LIGHT, light_default)
        view._colormap_combo.setCurrentText("plasma")
        view._colormap_combo.activated.emit(view._colormap_combo.currentIndex())
        _with_theme(LIGHT, lambda: None)
        assert view._colormap_combo.currentText() == "plasma"
    finally:
        _close_widget(view)


def test_the_depth_direction_is_read_off_each_dataset_z_rising_gives_the_same_course_from_the_top(tmp_path):
    """A dataset whose z rises with the ion sequence (the other way round than the reconstructions
    examined): the first ions are still the top, depth 0 at the left, growing to the right."""
    from lime_apt.analysis.depth import CONVENTION_SIGN

    app, dataset, view = _setup(tmp_path, z_rises=True)
    try:
        _start(app, dataset, view)
        depth = view._result.course_depth
        assert depth.direction.sign == 1.0 and depth.direction.sign != CONVENTION_SIGN and not depth.direction.assumed
        n = dataset.epos.z.size
        assert np.all(np.diff(depth.mean) > 0)
        assert depth.low[0] == pytest.approx(0.0, abs=1e-9)
        assert depth.high[-1] == pytest.approx(0.01 * (n - 1), rel=1e-3)
        assert depth.mean[0] == pytest.approx(0.01 * n * 0.5 / view._course_sections_spin.value(), rel=0.15)
        assert "z rises" in view._course_plot.toolTip() and "from the data" in view._course_plot.toolTip()
        assert "assumed" not in view._result_note.text()
    finally:
        _close_widget(view)


def test_without_a_clear_direction_the_convention_is_taken_and_the_note_says_so(tmp_path):
    """z that does not follow the ion sequence (random, |r| < 0.5): depth = top - z as before, and the
    result note and the plot's tooltip say that this was assumed."""
    app, dataset, view = _setup(tmp_path, z_random=True)
    try:
        _start(app, dataset, view)
        direction = view._result.course_depth.direction
        assert direction.assumed and direction.sign == -1.0
        assert "Depth direction assumed" in view._result_note.text()
        assert "assumed" in view._course_plot.toolTip()
    finally:
        _close_widget(view)


def test_the_course_legend_names_only_the_pairs_that_have_a_curve(tmp_path):
    """Sb ++/+ has 1000 ions: in 20 sections of 50 none reaches the minimum, so nothing is drawn for
    it; the legend must not name it (it stood there without a curve), the tooltip says why."""
    import pyqtgraph as pg

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        assert view._course_sections_spin.value() == 20
        assert view.course_legend() == ["Al +++/++"]
        drawn = [i for i in view._course_plot.getPlotItem().items if isinstance(i, pg.PlotDataItem)]
        assert len(drawn) == 1
        assert "Not drawn" in view._course_plot.toolTip() and "Sb ++/+" in view._course_plot.toolTip()
        view._course_sections_spin.setValue(4)
        _wait_until_idle(app, view)
        assert view.course_legend() == ["Al +++/++", "Sb ++/+"]
        assert "Not drawn" not in view._course_plot.toolTip()
    finally:
        _close_widget(view)


def test_the_expanded_explanation_is_as_tall_as_its_text_needs_in_the_field_view(tmp_path):
    from test_app import _expand

    app, dataset, view = _setup(tmp_path)
    try:
        view.resize(1400, 1000)
        _start(app, dataset, view)
        card = view._explanation_label
        _expand(card)
        app.processEvents()
        assert card.isVisible() and card.height() <= card.sizeHint().height()
        assert card._body_container.height() == card._body_scroll.height()
    finally:
        if view._explanation_label.is_expanded():
            view._explanation_label._on_header_clicked()  # the state is shared by every card of the process
        _close_widget(view)


def test_a_range_file_is_needed(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.field_view import FieldView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    _write_epos(tmp_path / "f.epos")
    view = FieldView()
    try:
        view.show()
        view.set_dataset(Dataset(name="f", epos=read_epos(tmp_path / "f.epos"), ranges=None))
        _wait_until_idle(app, view)
        assert not view._no_ranges_label.isHidden() and view._content.isHidden()
        assert view._result is None and view._pairs_result is None
    finally:
        _close_widget(view)


def test_the_disclaimer_and_the_explanation_are_always_there(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        text = view._disclaimer_label.text()
        for part in ("Tegg et al. 2024", "doi:10.1093/mam/ozae047", "±15 %", "strictly for metals", "different for each element", "differences are more reliable"):
            assert part in text
        assert not view._disclaimer_label.isHidden() or True  # not shown yet; checked once shown
        _start(app, dataset, view)
        assert not view._disclaimer_label.isHidden() and view._disclaimer_label.wordWrap()
    finally:
        _close_widget(view)


def test_every_control_explains_itself_in_a_tooltip(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        for widget in (
            view._tolerance_spin, view._events_combo, view._exclude_check, view._background_check,
            *view._sideband_spins, view._show_combo, view._pair_combo, view._bin_spin,
            view._map_sections_spin, view._course_sections_spin, view._section_slider,
        ):  # fmt: skip
            assert len(widget.toolTip()) > 40, widget
        _start(app, dataset, view)
        assert "Poisson error (Tegg et al., eq. 19)" in view._results_table.item(0, 4).toolTip()
    finally:
        _close_widget(view)


def _count_assignments(monkeypatch):
    """The sizes of the blocks `analysis.field` assigns to the ranges, one entry per block read."""
    import lime_apt.analysis.field as field_module

    assigned = []
    real = field_module._range_index

    def counted(values, ranges):
        assigned.append(values.size)
        return real(values, ranges)

    monkeypatch.setattr(field_module, "_range_index", counted)
    return assigned


def _sub(tmp_path, name):
    path = tmp_path / str(name)
    path.mkdir()
    return path


def _fix_the_memory_decision(monkeypatch, keep_groups):
    """Decide whether the groups of the first pass are kept (all, or none) instead of reading the
    free memory of the machine the tests run on: `event_ratio` keeps them as far as the free memory
    less the reserve allows (`keep_groups=None`), so a loaded machine would read the ions twice."""
    import lime_apt.analysis.event_ratio as event_ratio_module

    monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: (1 << 50) if keep_groups else 0)


def test_the_first_computation_reads_the_ions_once_per_pair(tmp_path, monkeypatch):
    """Issue #91: the whole measurement, the course and the map of a pair come from one pass over
    the ions, whose groups are kept for the errors: every block is assigned to the ranges once per
    pair (here one block), not three times in two passes each. The memory decision is fixed (issue
    #108): with little free memory the groups are not kept and the ions are read again."""
    _fix_the_memory_decision(monkeypatch, keep_groups=True)
    app, dataset, view = _setup(tmp_path)
    assigned = _count_assignments(monkeypatch)
    try:
        _start(app, dataset, view)
        assert len(view._result.pairs) == 2
        assert len(assigned) == 2, assigned
        assert sum(assigned) == 2 * int(dataset.epos.m_n.size)
    finally:
        _close_widget(view)


def test_without_memory_for_the_groups_the_ions_are_read_again_with_the_same_result(tmp_path, monkeypatch):
    """Issue #108: the other branch. With no free memory the groups of the first pass are not kept,
    so every block is assigned twice per pair (the second pass for the errors), and every number is
    bit-identical to the run that kept them."""
    from test_field_threads import assert_same_ratio

    results = {}
    reads = {}
    for keep_groups in (True, False):
        _fix_the_memory_decision(monkeypatch, keep_groups)
        app, dataset, view = _setup(_sub(tmp_path, keep_groups))
        assigned = _count_assignments(monkeypatch)
        try:
            _start(app, dataset, view)
            assert len(view._result.pairs) == 2
            results[keep_groups] = [_overall(view, i) for i in range(2)]
            reads[keep_groups] = len(assigned)
        finally:
            _close_widget(view)
    assert reads == {True: 2, False: 4}
    for kept, again in zip(results[True], results[False], strict=True):
        assert_same_ratio(again, kept)


def test_a_computation_in_flight_shows_the_notice_and_cancel_goes_back_to_the_result_on_display(tmp_path, monkeypatch):
    import threading

    import lime_apt.app._field_compute as module

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        gate = threading.Event()
        original = module.compute_field_maps

        def gated(*args, **kwargs):
            assert gate.wait(30.0)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "compute_field_maps", gated)
        _set_combo(view._events_combo, "singles")
        app.processEvents()
        assert view.stale_hint.active and view.stale_hint.text() == "Computing… showing previous result"
        assert view._events_combo.currentData() == "singles"
        view.stale_hint.request_cancel()  # the status bar's Cancel button
        gate.set()
        _wait_until_idle(app, view)
        # what is on display is the result of "all ions" again, and the controls say so
        assert view._result.request.events == "all"
        assert view._events_combo.currentData() == "all"
        assert not view.stale_hint.active
    finally:
        gate.set()
        _close_widget(view)


def test_a_failing_computation_shows_the_banner(tmp_path, monkeypatch):
    import lime_apt.app._field_compute as module

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)

        def broken(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(module, "compute_field_maps", broken)
        _set_combo(view._events_combo, "singles")
        _wait_until_idle(app, view)
        assert not view._error_banner.isHidden()
        assert view._error_banner.text() == "Failed to compute the field: boom" or view._error_banner.text().startswith("Failed to compute the field")
    finally:
        _close_widget(view)


def test_nothing_ticked_computes_nothing_and_says_how_to_start(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.set_pair_ticked(_row(view, "Al"), False)
        view.set_pair_ticked(_row(view, "Sb"), False)
        _wait_until_idle(app, view)
        assert view._result is None and view.result_rows() == []
        assert view._message_label.text() == "Tick a pair to compute its field."
        assert view._course_plot.getPlotItem().items == [] or all(not hasattr(i, "getData") for i in view._course_plot.getPlotItem().items)
    finally:
        _close_widget(view)


def test_the_view_waits_for_its_first_showing(tmp_path):
    from test_app import _show_event

    app, dataset, view = _setup(tmp_path)
    try:
        view.set_dataset(dataset)  # not shown: the detection is deferred
        assert view._pairs_result is None and view._has_deferred_computation()
        view.show()
        _show_event(view)
        _wait_until_idle(app, view)
        assert view._pairs_result is not None and view._result is not None
    finally:
        _close_widget(view)


def test_a_few_stray_ions_do_not_stretch_the_depth_range_at_the_slider(tmp_path):
    """Three ions of each half of the measurement 5000 nm deep: the depth range shown for a section
    runs from the 0.1 % to the 99.9 % quantile of its ions' depths, not to the stray ions; they
    still belong to their section (they count for its mean depth)."""
    app, dataset, view = _setup(tmp_path, deep_outliers=3)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        view._map_sections_spin.setValue(2)
        _wait_until_idle(app, view)
        depth = view._result.map_depth
        n = dataset.epos.z.size
        regular_end = 0.01 * (n - 1)
        assert depth.high[0] == pytest.approx(5000.0) and depth.high[1] == pytest.approx(5000.0)
        assert depth.q_high[0] < 0.6 * regular_end and depth.q_high[1] <= regular_end + 0.1
        text = view._section_label.text()
        assert "5000" not in text and text.endswith(f"depth {depth.q_low[0]:.1f}–{depth.q_high[0]:.1f} nm")
        half = n // 2  # every ion counted: the mean depth includes the three stray ones
        assert depth.mean[0] > np.mean(0.01 * np.arange(half)) + 3 * 4900 / half * 0.9
    finally:
        _close_widget(view)
