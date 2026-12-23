"""Issue #100: ion names with subscript atom counts and superscript charges on the screen and in
image exports (`Sb₂Te₃²⁺`), the plain ASCII spelling everywhere data is written or remembered.

Three layers: the function (`core/ion_names.py`), the fonts that have to draw its characters, and
samples of the views -- each shows the new form where a user reads it and keeps the old one where
a program reads it (CSV, export metadata, the keys of remembered selections).
"""

from __future__ import annotations

import pytest

from lime_apt.core.ion_names import (
    DISPLAY_CHARACTERS,
    charge_suffix,
    formula,
    ion_name,
    plain_counts,
    species_name,
)

# --- the function ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("composition", "charge", "expected"),
    [
        ("Sb", 1, "Sb⁺"),  # charge 1: a bare plus, no "1"
        ("Te2", 2, "Te₂²⁺"),
        ("Sb2Te3", 3, "Sb₂Te₃³⁺"),
        ("SbTe", 2, "SbTe²⁺"),  # a count of 1 is not written
        ("Ge2Sb2Te5", 1, "Ge₂Sb₂Te₅⁺"),
        ("C12", 2, "C₁₂²⁺"),  # a count of several digits
        ([("Sb", 2), ("Te", 3)], 3, "Sb₂Te₃³⁺"),  # from a composition
        ([("Ga", 1), ("Ti", 1)], 2, "GaTi²⁺"),
        ("Sb2Te3", -1, "Sb₂Te₃⁻"),
        ("Sb2Te3", -2, "Sb₂Te₃²⁻"),
    ],
)
def test_ion_name_has_subscript_counts_and_a_superscript_charge(composition, charge, expected):
    assert ion_name(composition, charge) == expected


def test_an_element_listed_twice_is_not_merged_and_a_species_name_keeps_its_order():
    assert species_name("TeGe") == "TeGe"
    assert species_name("Sb2Te3") == "Sb₂Te₃"
    assert formula([("Te", 1), ("Ge", 2)]) == "TeGe₂"


@pytest.mark.parametrize("name", ["unranged", "ambiguous", "Cluster1", "Matrix", "all ions", "", "Sb2Te3 extra", "Xx2", "a_species_name"])
def test_a_name_that_is_not_a_composition_is_shown_unchanged(name):
    assert species_name(name) == name


def test_a_free_name_with_a_charge_keeps_its_name():
    assert ion_name("Cluster1", 2) == "Cluster1²⁺"


def test_charge_suffix():
    assert [charge_suffix(n) for n in (1, 2, 3, 10)] == ["⁺", "²⁺", "³⁺", "¹⁰⁺"]


def test_the_display_characters_are_the_ones_the_function_can_write():
    produced = set("".join(ion_name(f"Sb{n}", c) for n in range(10) for c in range(-10, 11) if c) + ion_name("Te", 1))
    assert produced - set("SbTe") == set(DISPLAY_CHARACTERS)


# --- the fonts ---------------------------------------------------------------------------------


def _qt():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _missing(font) -> str:
    from PySide6.QtGui import QRawFont

    raw = QRawFont.fromFont(font)
    assert raw.isValid()
    return "".join(c for c in DISPLAY_CHARACTERS if not raw.supportsCharacter(ord(c)))  # the code point: a str is misread


def test_the_export_font_and_its_fallback_have_every_character():
    """Carlito (shipped, the export's fallback and metric twin of Calibri) and, where installed,
    Calibri itself."""
    _qt()
    from PySide6.QtGui import QFont

    from lime_apt.app._fonts import (
        DEFAULT_EXPORT_FONT,
        FALLBACK_EXPORT_FONT,
        export_font_family,
        font_installed,
        register_fonts,
    )

    register_fonts()
    assert _missing(QFont(FALLBACK_EXPORT_FONT)) == ""
    if font_installed(DEFAULT_EXPORT_FONT):
        assert _missing(QFont(DEFAULT_EXPORT_FONT)) == ""
    assert _missing(QFont(export_font_family(DEFAULT_EXPORT_FONT))) == ""


def test_the_screen_font_has_every_character_or_names_the_ones_it_lacks():
    """The application's default font (Segoe UI on Windows, the desktop's on Linux). A character
    missing there is drawn by Qt from another font; this test says which, so the report can."""
    app = _qt()
    lacking = _missing(app.font())
    if lacking:
        pytest.skip(f"the screen font {app.font().family()!r} lacks {lacking!r}: Qt draws those from a fallback font")


# --- the views ---------------------------------------------------------------------------------


def _ranges_with_formulas():
    import numpy as np

    from lime_apt.io.rrng import RrngData

    return RrngData(
        species_names=["Sb", "Te2", "Sb2Te3", "Cluster1"],
        species_colors=[None] * 4,
        species_composition=[(("Sb", 1),), (("Te", 2),), (("Sb", 2), ("Te", 3)), (("Sb", 1),)],
        n_atoms=np.array([1, 2, 5, 1]),
        range_lower=np.array([120.0, 250.0, 500.0, 600.0]),
        range_upper=np.array([124.0, 262.0, 520.0, 610.0]),
        range_species=np.array([0, 1, 2, 3]),
        overlaps=[],
    )


def test_the_species_list_shows_the_new_form_and_deselecting_stores_the_plain_name():
    from PySide6.QtCore import Qt

    _qt()
    from test_app import _close_widget

    from lime_apt.app.species_selector_view import SpeciesSelectorView

    class _Dataset:
        ranges = _ranges_with_formulas()
        disabled_species = frozenset()

    dataset = _Dataset()
    dataset.disabled_species = set()  # an instance attribute: the list adds to it
    view = SpeciesSelectorView()
    try:
        view.set_dataset(dataset)
        shown = [view._list.item(i).text() for i in range(view._list.count())]
        assert shown == ["Sb", "Te₂", "Sb₂Te₃", "Cluster1"]
        view._list.item(2).setCheckState(Qt.CheckState.Unchecked)
        assert dataset.disabled_species == {"Sb2Te3"}  # the key stays what the range file says
    finally:
        _close_widget(view)


def test_the_range_table_of_the_mass_spectrum_shows_the_new_form():
    _qt()
    from test_app import _close_widget

    from lime_apt.app.mass_spectrum_view import MassSpectrumView

    view = MassSpectrumView()
    try:
        view._populate_range_table(_ranges_with_formulas())
        shown = [view._range_table.item(r, 1).text() for r in range(view._range_table.rowCount())]
        assert shown == ["Sb", "Te₂", "Sb₂Te₃", "Cluster1"]
    finally:
        _close_widget(view)


def test_a_decay_channel_has_the_plain_label_for_exports_and_the_new_form_for_the_screen():
    from lime_apt.analysis.decay_tracks import DecayIon, make_channel

    parent = DecayIon((("Sb", 2), ("Te", 3)), 3, "Sb2Te3")
    a = DecayIon((("Sb", 1), ("Te", 1)), 1, "SbTe")
    b = DecayIon((("Sb", 1), ("Te", 2)), 2, "SbTe2")
    channel = make_channel(1, parent, a, b)
    assert parent.label == "Sb2Te3 3+" and a.label == "SbTe+" and b.label == "SbTe2 2+"  # unchanged
    assert channel.label == "Sb2Te3 3+ -> SbTe2 2+ + SbTe+"  # unchanged (CSV, cache key, export names); lower m/q first
    assert parent.display_label == "Sb₂Te₃³⁺" and b.display_label == "SbTe₂²⁺"
    assert channel.equation == "Sb₂Te₃³⁺ → SbTe₂²⁺ + SbTe⁺"


def test_an_overlap_names_keep_their_isotopes_in_the_tooltip():
    from lime_apt.app._field_selection import ion_name as short_name
    from lime_apt.app._field_selection import isotopic_ion_name

    assert isotopic_ion_name("121Sb2 2+") == "¹²¹Sb₂²⁺"
    assert isotopic_ion_name("71Ga 50Ti 2+") == "⁷¹Ga⁵⁰Ti²⁺"
    assert isotopic_ion_name("123Te+") == "¹²³Te⁺"
    assert isotopic_ion_name("something else") == "something else"
    assert short_name("123Te2 2+", "isobar") == "¹²³Te₂²⁺"  # the count of an isobar is a subscript too


def test_a_data_export_reads_species_names_back_as_the_plain_spelling():
    """The export takes axis labels and tick names from the plot, which shows the display form."""
    pytest.importorskip("pyqtgraph")
    from lime_apt.app._plot_data import _plain_label

    assert _plain_label("local PME, Sb₂Te₃") == "local PME, Sb2Te3"
    assert _plain_label("Cluster1 concentration") == "Cluster1 concentration"
    assert plain_counts("Te₂ + Sb₂Te₃") == "Te2 + Sb2Te3"


def test_the_pme_ions_combo_shows_the_new_form_and_keeps_the_plain_name_as_key_and_in_metadata():
    pytest.importorskip("pyqtgraph")
    _qt()
    from test_app import _close_widget

    from lime_apt.app._plot_export import control_value
    from lime_apt.app.pme_volume_view import PmeVolumeView

    class _Dataset:
        ranges = _ranges_with_formulas()
        disabled_species = frozenset()
        epos = None
        effective_ranges = ranges

    view = PmeVolumeView()
    try:
        view._dataset = _Dataset()
        view._populate_ions_combo() if hasattr(view, "_populate_ions_combo") else None
        combo = view._ions_combo
        texts = [combo.itemText(i) for i in range(combo.count())]
        assert "Sb₂Te₃" in texts and "Te₂" in texts
        combo.setCurrentIndex(texts.index("Sb₂Te₃"))
        assert combo.currentData() == "species:Sb2Te3"  # the key
        assert control_value(combo) == "Sb2Te3"  # export metadata
        assert view._selected_species() == (2,)
    finally:
        _close_widget(view)


def test_the_decay_channel_table_and_its_tooltips_show_the_new_form_and_the_csv_the_old(tmp_path):
    from test_app import _close_widget
    from test_plot_export_views import _app
    from test_saxey_channel_table import NUMBER, _view

    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        channels = view.decay_channels()
        co_nb = next(p for p in channels.parents if p.label.startswith("CoNb"))
        header = panel._table.item(panel.row_of_group(co_nb), NUMBER).text()
        assert header.startswith("CoNb²⁺  (m/n ")
        number = next(c.number for c in channels.channels if c.parent == co_nb)
        channel = next(c for c in channels.channels if c.number == number)
        cell = panel._table.item(panel.row_of_channel(number), NUMBER + 1)
        assert cell.text() == "→ Co⁺ + Nb⁺"
        assert cell.toolTip() == "CoNb²⁺ → Co⁺ + Nb⁺" == channel.equation
        # the data export: the series name is the plain label, and no display character is written
        entry = exportable_plots(view)[0]
        text = export_data(entry, tmp_path / "saxey.csv").read_text(encoding="utf-8")
        assert f"decay track #{number} CoNb 2+ -> Co+ + Nb+" in text
        assert not set(text) & set(DISPLAY_CHARACTERS)
    finally:
        _close_widget(view)


def test_an_export_image_draws_each_character_as_a_glyph_not_a_replacement_box():
    """Each display character, drawn in the export font, differs from what the font draws for a
    code point it does not have (the replacement box, or nothing)."""
    _qt()
    from PySide6.QtGui import QColor, QFont, QImage, QPainter

    from lime_apt.app._fonts import DEFAULT_EXPORT_FONT, export_font_family

    font = QFont(export_font_family(DEFAULT_EXPORT_FONT))
    font.setPixelSize(40)

    def picture(char: str) -> bytes:
        image = QImage(60, 80, QImage.Format.Format_RGB32)
        image.fill(QColor("white"))
        painter = QPainter(image)
        painter.setFont(font)
        painter.drawText(10, 55, char)
        painter.end()
        return bytes(image.constBits())

    box = picture("")
    blank = picture("")
    for char in DISPLAY_CHARACTERS:
        drawn = picture(char)
        assert drawn != blank, f"{char!r} draws nothing"
        assert drawn != box, f"{char!r} is drawn as the replacement box"
