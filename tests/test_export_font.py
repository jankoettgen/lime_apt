"""The font of plot exports (issue #61): Calibri, Carlito where Calibri is missing.

Which font a PDF uses is read from the PDF itself: Qt embeds every font it draws text with as a
subset and names it in `/BaseFont` and `/FontName` (`ABCDEF+Calibri-0-400`), so the list of
embedded fonts names every font any text of the plot was set in -- an axis, a tick label, a
legend, a color bar or a 3D overlay left in the system font would add its own entry. Real views
(category axes, 3D overlays) are covered in `tests/test_plot_export_views.py`.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from test_app import _close_widget
from test_plot_export import _make_view, _settings, _snapshot

SVG_NS = "{http://www.w3.org/2000/svg}"


def pdf_font_families(data: bytes) -> set[str]:
    """The families of the fonts a PDF names (`/BaseFont`, `/FontName`), without the subset tag
    and the style suffix Qt adds: `-<index>-<weight>` where it takes the font from Windows' font
    system, the PostScript style (`-Regular`, `-Bold`, `-Italic`, ...) from fontconfig/FreeType on
    Linux."""
    names = re.findall(rb"/(?:BaseFont|FontName)\s*/([^\s/<>\[\]()]+)", data)
    families = set()
    for name in names:
        name = name.decode("latin-1").split("+", 1)[-1]
        name = re.sub(r"-\d+-\d+$", "", name)
        families.add(re.sub(r"-(?:Regular|Bold|Italic|Oblique|BoldItalic|BoldOblique)$", "", name))
    return families


def test_pdf_font_families_strips_the_subset_tag_and_both_forms_of_style_suffix():
    data = (
        b"/BaseFont /ABCDEF+Carlito-Regular /FontName /GHIJKL+Carlito-3-400 "
        b"/BaseFont /Carlito-BoldItalic /FontName /Calibri"
    )
    assert pdf_font_families(data) == {"Carlito", "Calibri"}


def pdf_embeds_font_files(data: bytes) -> bool:
    return b"/FontFile2" in data or b"/FontFile3" in data


def _calibri_missing(monkeypatch) -> None:
    """Simulate a machine without Calibri: the font lookup does not find it."""
    from lime_apt.app import _fonts

    real = _fonts.font_installed
    monkeypatch.setattr(_fonts, "font_installed", lambda family: family != "Calibri" and real(family))


def test_carlito_ships_with_lime_and_is_registered_with_qt():
    from PySide6.QtGui import QFontDatabase
    from test_plot_export import _app

    from lime_apt.app import _fonts

    _app()
    assert (_fonts.FONTS_DIR / "Carlito-Regular.ttf").is_file()
    assert "SIL Open Font License" in (_fonts.FONTS_DIR / "OFL.txt").read_text(encoding="utf-8")
    assert "Carlito" in _fonts.register_fonts()
    assert "Carlito" in _fonts.registered_families()
    assert QFontDatabase.hasFamily("Carlito")


def test_the_export_font_is_calibri_then_carlito():
    from test_plot_export import _app

    from lime_apt.app._fonts import export_font_family, font_installed

    _app()
    expected = "Calibri" if font_installed("Calibri") else "Carlito"
    assert export_font_family("Calibri") == expected
    assert export_font_family("No Such Font 61") == expected
    assert export_font_family("Carlito") == "Carlito"


def test_without_calibri_the_export_font_is_carlito(monkeypatch):
    from test_plot_export import _app

    from lime_apt.app._fonts import export_font_family

    _app()
    _calibri_missing(monkeypatch)
    assert export_font_family("Calibri") == "Carlito"
    assert export_font_family("No Such Font 61") == "Carlito"


def test_svg_font_family_names_the_fallbacks():
    from lime_apt.app._fonts import svg_font_family

    assert svg_font_family("Calibri") == "Calibri, Carlito, sans-serif"
    assert svg_font_family("Carlito") == "Calibri, Carlito, sans-serif"
    assert svg_font_family("Segoe UI") == "'Segoe UI', sans-serif"


@pytest.mark.parametrize("calibri", ["installed", "missing"])
def test_the_pdf_embeds_only_the_export_font_and_the_screen_keeps_its_font(tmp_path, monkeypatch, calibri):
    """Every text of the test plot (axis labels, tick labels, legend, text item, color bar) is
    set in Calibri -- or in Carlito, where Calibri is missing --, the PDF embeds that font and no
    other, the parameters record it under [Export], and the plot on screen is the same as before,
    fonts included."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._fonts import font_installed
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        if calibri == "missing":
            _calibri_missing(monkeypatch)
        elif not font_installed("Calibri"):
            pytest.skip("Calibri is not installed on this machine")
        expected = "Calibri" if calibri == "installed" else "Carlito"
        screen_family = QApplication.font().family()
        assert screen_family != expected
        axis = view.plot.getPlotItem().getAxis("bottom")
        before = _snapshot(view)
        written = export_plot(view.entry, tmp_path / "plot", _settings(fmt="pdf", write_metadata_file=True))
        data = written[0].read_bytes()
        assert pdf_font_families(data) == {expected}
        assert pdf_embeds_font_files(data)
        assert f"font = {expected}" in written[1].read_text(encoding="utf-8")
        assert _snapshot(view) == before
        assert expected not in axis.label.font().family()
    finally:
        _close_widget(view)


@pytest.mark.parametrize("calibri", ["installed", "missing"])
def test_the_svg_names_calibri_with_carlito_and_sans_serif_as_fallbacks(tmp_path, monkeypatch, calibri):
    from lime_apt.app._fonts import font_installed
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        if calibri == "missing":
            _calibri_missing(monkeypatch)
        elif not font_installed("Calibri"):
            pytest.skip("Calibri is not installed on this machine")
        path = export_plot(view.entry, tmp_path / "plot", _settings(fmt="svg"))[0]
        root = ET.fromstring(path.read_bytes())
        families = {element.get("font-family") for element in root.iter() if element.get("font-family") is not None}
        texts = [element for element in root.iter(f"{SVG_NS}text")]
        assert texts, "no text in the SVG"
        assert families == {"Calibri, Carlito, sans-serif"}
    finally:
        _close_widget(view)


def test_a_chosen_font_is_used_and_recorded(tmp_path):
    """Another installed font chosen in the dialog is used as it is (not replaced by Calibri)."""
    from lime_apt.app._fonts import font_installed
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        chosen = next((f for f in ("Arial", "DejaVu Sans", "Liberation Sans") if font_installed(f)), None)
        if chosen is None:
            pytest.skip("none of the fonts tried is installed")
        written = export_plot(view.entry, tmp_path / "plot", _settings(fmt="pdf", font_family=chosen, write_metadata_file=True))
        assert pdf_font_families(written[0].read_bytes()) == {chosen.replace(" ", "")}
        assert f"font = {chosen}" in written[1].read_text(encoding="utf-8")
    finally:
        _close_widget(view)
