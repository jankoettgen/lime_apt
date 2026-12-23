"""The icons of the view tabs (issue #92, `app/_tab_icons.py`).

Every view has one; it draws something, in the colour asked for (the text colour of a light or a
dark palette), at pixel density 1 and 2; and the self-test's check finds a missing or broken file.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtSvg")

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import QApplication

from lime_apt.app import _tab_icons

VIEW_CLASSES = [
    "MassSpectrumView", "CompositionView", "MultiplicityView", "PulseStatisticsView", "DeadTimeView",
    "SaxeyView", "CorrelationsView", "PairCorrelationView", "CoevaporationView", "SuccessionView",
    "FieldView", "InterfaceView", "PmeVolumeView", "MetaAnalysisView",
]  # fmt: skip
TEXT_COLORS = {"light palette": QColor(32, 32, 32), "dark palette": QColor(230, 230, 230)}


@pytest.fixture(scope="module", autouse=True)
def _app():
    return QApplication.instance() or QApplication([])


def _opaque_pixels(pixmap):
    image = pixmap.toImage()
    return [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height()) if image.pixelColor(x, y).alpha() > 200]  # fmt: skip


def test_every_view_has_an_icon_file_and_no_file_is_unused():
    assert sorted(_tab_icons.TAB_ICONS) == sorted(VIEW_CLASSES)
    assert sorted(_tab_icons.TAB_ICONS.values()) == _tab_icons.icon_stems()
    assert len(_tab_icons.icon_stems()) == 14  # 13 tabs and the meta analysis entry (issue #114)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
@pytest.mark.parametrize("palette", sorted(TEXT_COLORS))
@pytest.mark.parametrize("stem", sorted(_tab_icons.TAB_ICONS.values()))
def test_an_icon_draws_in_the_text_colour_at_each_pixel_density(stem, palette, ratio):
    color = TEXT_COLORS[palette]
    pixmap = _tab_icons.render_pixmap(stem, color, 20, ratio)
    assert pixmap.width() == pixmap.height() == round(20 * ratio)
    assert pixmap.devicePixelRatio() == pytest.approx(ratio)
    solid = _opaque_pixels(pixmap)
    assert len(solid) >= 10  # not empty: a line drawing of 20 px has at least this many solid pixels
    # the colour asked for, not the black of `currentColor` (premultiplied alpha rounds by a unit or two)
    for c in solid:
        assert max(abs(c.red() - color.red()), abs(c.green() - color.green()), abs(c.blue() - color.blue())) <= 3


def test_a_denser_screen_gets_more_pixels_of_the_same_drawing():
    one = _tab_icons.render_pixmap("saxey", QColor("white"), 20, 1.0)
    two = _tab_icons.render_pixmap("saxey", QColor("white"), 20, 2.0)
    assert two.width() == 2 * one.width()
    assert len(_opaque_pixels(two)) > 2 * len(_opaque_pixels(one))  # sharper, not a scaled-up copy


def _approx(color):
    return pytest.approx(color.getRgb()[:3], abs=3)


def test_a_tab_icon_has_the_colour_of_each_state():
    normal, selected, disabled = QColor(200, 0, 0), QColor(0, 200, 0), QColor(0, 0, 200)
    icon = _tab_icons.tab_icon("field", normal, selected, disabled, 20, 2.0)
    assert isinstance(icon, QIcon) and not icon.isNull()

    def colour(mode, state):
        pixels = _opaque_pixels(icon.pixmap(QSize(20, 20), 2.0, mode, state))
        assert pixels
        return pixels[len(pixels) // 2].getRgb()[:3]

    assert colour(QIcon.Mode.Normal, QIcon.State.Off) == _approx(normal)
    assert colour(QIcon.Mode.Normal, QIcon.State.On) == _approx(selected)
    assert colour(QIcon.Mode.Selected, QIcon.State.Off) == _approx(selected)
    assert colour(QIcon.Mode.Disabled, QIcon.State.Off) == _approx(disabled)


def test_the_self_test_check_passes_for_the_shipped_icons():
    assert _tab_icons.check_icons() == []


def test_the_self_test_check_reports_a_missing_unused_and_broken_icon(monkeypatch):
    monkeypatch.setitem(_tab_icons.TAB_ICONS, "NewView", "no_such_icon")
    problems = _tab_icons.check_icons()
    assert any("no_such_icon.svg of NewView is missing" in p for p in problems)

    monkeypatch.undo()
    monkeypatch.delitem(_tab_icons.TAB_ICONS, "FieldView")
    assert any("field.svg belongs to no view" in p for p in _tab_icons.check_icons())

    monkeypatch.undo()
    monkeypatch.setattr(_tab_icons, "svg_source", lambda stem: b"<svg xmlns='http://www.w3.org/2000/svg' stroke='currentColor' width='24' height='24' viewBox='0 0 24 24'/>")  # fmt: skip
    problems = _tab_icons.check_icons()
    assert sum("draws nothing" in p for p in problems) == len(VIEW_CLASSES)
