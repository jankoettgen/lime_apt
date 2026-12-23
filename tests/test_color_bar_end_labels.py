"""A fixed color range ("Fix range to 0-1") is labelled at both ends (issue #73).

The 3D PME and interface views' color bar thinned its labels to round multiples of a spacing, so a
fixed range 0-1 showed 0.2, 0.4, 0.6, 0.8 and neither end. With the range fixed, 0 and 1 are
always labelled; the other labels give way to them. On screen and in the export, also at 14 pt.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
from gui_helpers import show_at
from test_app import _close_widget, _settle_layout
from test_color_bar_3d import KINDS
from test_color_bar_ticks import _label_rects
from test_plot_export_gl import _gl_entry
from test_plot_export_gl import _pme_view as _pme_view_with_data

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _check(axis, expect_ends=True):
    labels = _label_rects(axis)
    texts = [text for _rect, text in labels]
    if expect_ends:
        values = sorted(float(t) for t in texts)
        assert values[0] == 0.0 and values[-1] == 1.0, texts
        assert "0.0" in texts and "1.0" in texts, texts  # the same number of decimals throughout
        assert len({len(t.split(".")[1]) for t in texts}) == 1, texts
    for rect, text in labels:
        assert rect.top() >= -1e-6 and rect.bottom() <= axis.height() + 1e-6, (text, rect, axis.height())
    for (above, a), (below, b) in pairwise(labels):
        assert above.bottom() <= below.top(), (a, b, above, below)


@pytest.mark.parametrize("point_size", [None, 14])
@pytest.mark.parametrize("height", [900, 500])
@pytest.mark.parametrize("kind", KINDS)
def test_a_fixed_range_is_labelled_at_both_ends_on_screen(kind, height, point_size):
    from PySide6.QtGui import QFont
    from test_color_bar_3d import _shown

    view, widget, bar, _control = _shown(kind)
    try:
        show_at(view, 1200, height)
        if point_size is not None:
            font = QFont()
            font.setPointSize(point_size)
            bar.getAxis("right").setStyle(tickFont=font)
        view._fixed_range_checkbox.setChecked(False)
        view._fixed_range_checkbox.setChecked(True)
        _settle_layout(widget, bar)
        widget.grab()
        view._fixed_range_checkbox.setChecked(True)
        _settle_layout(widget, bar)
        _check(bar.getAxis("right"))
        view._fixed_range_checkbox.setChecked(False)
        _settle_layout(widget, bar)
        labels = [t for _r, t in _label_rects(bar.getAxis("right"))]
        assert labels  # an auto range keeps its round labels (no end labelling required)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("font_pt", [6, 9, 14])
@pytest.mark.parametrize("size_mm", [(120, 90), (80, 50)])
def test_a_fixed_range_is_labelled_at_both_ends_in_the_export(tmp_path, font_pt, size_mm):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QGraphicsScene

    from lime_apt.app._plot_export import ExportSettings, render_plot

    view = _pme_view_with_data(tmp_path)
    try:
        assert view._fixed_range_checkbox.isChecked()
        entry = _gl_entry(view)
        axis = entry.item.getAxis("right")
        scene = entry.item.scene()
        seen = []

        def spy(painter, target, source, mode=Qt.AspectRatioMode.KeepAspectRatio):
            if target.width() > 8:
                seen.append(_label_rects(axis) + [axis.height()])
            QGraphicsScene.render(scene, painter, target, source, mode)

        scene.render = spy
        try:
            render_plot(entry, ExportSettings(width_mm=size_mm[0], height_mm=size_mm[1], dpi=150, font_size_pt=font_pt, style="light"))
        finally:
            del scene.render
        *labels, height = seen[-1]
        strings = [t for _r, t in labels]
        texts = sorted(float(t) for t in strings)
        assert texts[0] == 0.0 and texts[-1] == 1.0, texts
        assert "0.0" in strings and "1.0" in strings and len({len(t.split(".")[1]) for t in strings}) == 1, strings
        for rect, text in labels:
            assert rect.top() >= -1e-6 and rect.bottom() <= height + 1e-6, (text, rect, height)
        for (above, a), (below, b) in pairwise(labels):
            assert above.bottom() <= below.top(), (a, b)
    finally:
        _close_widget(view)
