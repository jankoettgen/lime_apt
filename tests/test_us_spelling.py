"""US spelling in the program's texts, "Color" and not "Colour" (issue #128); remembered settings keep their keys.

The meta analysis page wrote "Colour by", "Colour scale" and "colour" in its tooltips and plot
parameters, other texts "grey", "centred", "neighbouring" or "millimetre". The keys under which the
settings are remembered (`color_by_on`, `color_by`, `colormap`, ...) were US already and stay: a
value stored by an earlier version is read as before.
"""

from __future__ import annotations

import json
import re

import pytest
from test_ui_texts import ROOT, SOURCE, _texts

BRITISH = re.compile(
    r"\b(?:[Cc]olour(?:s|ed|ing)?|[Gg]rey(?:s|ed)?|[Cc]entred|[Nn]eighbour(?:s|ing)?|[Mm]illimetres?)\b"
)


def test_no_text_of_the_program_is_spelled_the_british_way():
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}: {match.group(0)!r}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, text in _texts(path)
        for match in BRITISH.finditer(text)
    ]
    assert not found, "British spelling in a text of the program:\n" + "\n".join(found)


def test_the_pattern_finds_the_british_spellings():
    assert BRITISH.findall("Colour by: the colours, coloured, greyed out, centred, neighbouring, millimetre") == [
        "Colour", "colours", "coloured", "greyed", "centred", "neighbouring", "millimetre"]  # fmt: skip
    assert not BRITISH.findall("Color by: the colors, colored, grayed out, centered, neighboring, millimeter")
    assert not BRITISH.findall("LEGEND_GREY, Greyscale")  # names in code are not texts


def test_the_meta_analysis_labels_read_color_and_its_remembered_settings_are_read_as_before():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel
    from test_app import _close_widget

    from lime_apt.app._settings_common import make_settings, view_settings_group
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    QApplication.instance() or QApplication([])
    settings = make_settings()
    group = view_settings_group("MetaAnalysisView")
    stored = {"color_by_on": False, "color_by": "pulse_rate_kHz", "colormap": "viridis", "reverse_colormap": True}
    for key, value in stored.items():  # as an earlier version stored them
        settings.setValue(f"{group}/{key}", json.dumps(value))
    settings.sync()
    view = MetaAnalysisView()
    try:
        assert view._color_check.text() == "Color by:" and not view._color_check.isChecked()
        assert view._color_combo.currentData() == "pulse_rate_kHz"
        assert view._colormap_combo.currentText() == "viridis" and view._reverse_check.isChecked()
        labels = [label.text() for label in view.findChildren(QLabel)]
        assert "Color scale:" in labels and not any("Colour" in text for text in labels)
        parameters = view.plot_parameters()
        assert "Color by" in parameters and "Color scale" in parameters and "Colour by" not in parameters
        view._view_settings.reset()
    finally:
        _close_widget(view)
