"""Field map: a bin whose ratio lies outside the range of the field model has a look of its own
(issue #91, Refs #72). Before, it was drawn in the same faint gray as a bin with too few ions. Now
it is a mid gray (`outside_model_cell`) crossed by a dash (`outside_model_mark`), in both themes
and in the export, and its hover text says why it has no field -- outside the model's range, or no
coefficients for the pair -- where the other says "too few ions". The values themselves (the image,
hence the CSV) do not change.

The test data's ratios (Al 3+/2+, about 0.02 to 0.05) all lie inside 1e-4 ... 1e4, so the tests
move the lower end of the range to 0.03 (`CSR_MIN`, read where the field is computed and where the
hover text names the range): some bins then lie below it.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_field_view import _setup, _start

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


@pytest.fixture
def narrow_model(monkeypatch):
    import lime_apt.analysis.field as field_module
    from lime_apt.app import field_view

    monkeypatch.setattr(field_module, "CSR_MIN", 0.03)
    monkeypatch.setattr(field_view, "CSR_MIN", 0.03)


def _kinds(view):
    """(map, outside, few): the detector map shown and its bins with a ratio but no field, and with
    ions but too few for a ratio or a bound (section 0)."""
    fm = view._result.pairs[view._pair_combo.currentIndex()].detector
    r = fm.result
    grid = lambda a: np.asarray(a).reshape(fm.shape)[:, :, 0]
    outside = grid(r.valid) & ~np.isfinite(grid(r.field))
    few = (grid(r.high) + grid(r.low) > 0) & ~grid(r.valid) & ~grid(r.bound)
    return fm, [tuple(b) for b in np.argwhere(outside)], [tuple(b) for b in np.argwhere(few)]


def _al(view):
    index = next(i for i in range(view._pair_combo.count()) if view._pair_combo.itemText(i).startswith("Al"))
    view._pair_combo.setCurrentIndex(index)


def _export_colors(view, style, points):
    """RGB of the export PNG at `points` = (ix, iy, fx, fy): bin (ix, iy) at the fraction (fx, fy)
    of its width and height."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QGraphicsScene

    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    fm = view._result.pairs[view._pair_combo.currentIndex()].detector
    entry = next(e for e in exportable_plots(view) if e.title == "Field map")
    view_box = view._map_plot.getViewBox()
    scene = entry.item.scene()
    seen = []

    def spy(painter, target, source, mode=Qt.AspectRatioMode.KeepAspectRatio):
        if target.width() > 8:
            found = []
            for ix, iy, fx, fy in points:
                x = fm.x_edges[ix] + fx * (fm.x_edges[ix + 1] - fm.x_edges[ix])
                y = fm.y_edges[iy] + fy * (fm.y_edges[iy + 1] - fm.y_edges[iy])
                p = view_box.mapViewToScene(QPointF(x, y))
                found.append(((p.x() - source.x()) * target.width() / source.width(), (p.y() - source.y()) * target.height() / source.height()))
            seen.append(found)
        QGraphicsScene.render(scene, painter, target, source, mode)

    scene.render = spy
    try:
        rendered = render_plot(entry, ExportSettings(width_mm=100, height_mm=100, dpi=150, style=style))
    finally:
        del scene.render
    image = QImage.fromData(rendered.data, "PNG").convertToFormat(QImage.Format.Format_RGB888)
    array = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    array = array[:, : image.width() * 3].reshape(image.height(), image.width(), 3)
    return [tuple(int(v) for v in array[round(y), round(x)]) for x, y in seen[-1]]


@pytest.mark.parametrize("style", ["light", "dark"])
def test_a_bin_outside_the_field_model_is_mid_gray_with_a_dash_apart_from_too_few_ions(tmp_path, narrow_model, style):
    from lime_apt.app import _plot_common

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _al(view)
        _fm, outside, few = _kinds(view)
        assert outside and few
        (ox, oy), (fx, fy) = outside[0], few[0]
        colors = _export_colors(view, style, [(ox, oy, 0.5, 0.2), (fx, fy, 0.5, 0.2), (ox, oy, 0.5, 0.5)])
        theme = _plot_common._THEME_COLORS[_plot_common.LIGHT if style == "light" else _plot_common.DARK]
        cell, mark = theme["outside_model_cell"][:3], theme["outside_model_mark"][:3]
        faint, background = theme["few_ions_cell"][:3], theme["background"][:3]
        assert colors[0] == tuple(cell), (style, colors[0], cell)
        assert colors[1] == tuple(faint), (style, colors[1], faint)
        # well apart from each other and from the background (gray levels)
        for other in (faint, background):
            assert abs(cell[0] - other[0]) >= 50, (style, cell, other)
        # the dash through the middle: closer to the mark's color than to the fill's
        center = np.array(colors[2])
        assert np.abs(center - mark).sum() < np.abs(center - cell).sum(), (style, colors[2])
    finally:
        _close_widget(view)


def test_the_dash_marks_exactly_the_bins_outside_the_model_and_the_values_stay(tmp_path, narrow_model):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _al(view)
        fm, outside, few = _kinds(view)
        xs, ys = view._outside_item.getData()
        assert xs.size == 2 * len(outside)
        dx, dy = fm.x_edges[1] - fm.x_edges[0], fm.y_edges[1] - fm.y_edges[0]
        marked = {(int((x - fm.x_edges[0]) // dx), int((y - fm.y_edges[0]) // dy)) for x, y in zip(xs[0::2], ys[0::2], strict=True)}
        assert marked == set(outside)
        values = np.asarray(view._map_image.image)
        assert all(np.isnan(values[ix, iy]) for ix, iy in outside + few)  # the image (and CSV) as before
        image = np.asarray(view._empty_image.image)
        assert all(image[ix, iy, 3] == 255 for ix, iy in outside + few)

        # log10 CSR has a value there: colored, no dash
        from test_field_view import _set_combo

        _set_combo(view._show_combo, "log10_csr")
        values = np.asarray(view._map_image.image)
        assert all(np.isfinite(values[ix, iy]) for ix, iy in outside)
        assert view._outside_item.getData()[0].size == 0
    finally:
        _close_widget(view)


def test_the_hover_text_tells_outside_the_model_from_too_few_ions(tmp_path, narrow_model):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _al(view)
        _fm, outside, few = _kinds(view)
        text = view.bin_text(*outside[0])
        assert "Outside the field model" in text and "0.03 … 10000" in text and "mid gray with a dash" in text
        assert "CSR" in text and "Too few" not in text and "nan" not in text
        text = view.bin_text(*few[0])
        assert "Too few ions" in text and "Outside" not in text
    finally:
        _close_widget(view)


def test_a_pair_without_coefficients_says_there_is_no_field_model_for_it(tmp_path, monkeypatch):
    import lime_apt.analysis.field as field_module

    monkeypatch.setattr(field_module, "csr_coefficients_for", lambda element, n_low: None)
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _al(view)
        _fm, outside, _few = _kinds(view)
        assert outside, "every bin with a ratio has no field"
        text = view.bin_text(*outside[0])
        assert "No field: the field model has no coefficients" in text and "Outside" not in text
        assert view._outside_item.getData()[0].size == 2 * len(outside)
    finally:
        _close_widget(view)
