"""The field map's bins without an ion and bins with too few (issue #71): a bin without a single ion
is not drawn -- the plot's background shows, white in the light design and in the export, dark in the
dark design --; a bin with ions, but fewer than the minimum, is a faint gray ("too few ions"). The
hatching of upper bounds and the CSV (empty bins left empty) are as before."""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_field_view import _setup, _start

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _bins(view):
    fm = view._result.pairs[0].detector
    r = fm.result
    ions = (r.high + r.low).reshape(fm.shape)[:, :, 0]
    plain = ~(r.valid | r.bound).reshape(fm.shape)[:, :, 0]
    return fm, [tuple(b) for b in np.argwhere((ions == 0) & plain)], [tuple(b) for b in np.argwhere((ions > 0) & plain)]


def _pixels_in_export(view, style, cells):
    """RGB of the export PNG at the centers of the map bins `cells` (found while the plot is drawn)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QGraphicsScene

    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    fm = view._result.pairs[0].detector
    entry = next(e for e in exportable_plots(view) if e.title == "Field map")
    view_box = view._map_plot.getViewBox()
    scene = entry.item.scene()
    seen = []

    def spy(painter, target, source, mode=Qt.AspectRatioMode.KeepAspectRatio):
        if target.width() > 8:
            points = []
            for ix, iy in cells:
                x = (fm.x_edges[ix] + fm.x_edges[ix + 1]) / 2
                y = (fm.y_edges[iy] + fm.y_edges[iy + 1]) / 2
                p = view_box.mapViewToScene(QPointF(x, y))
                points.append(((p.x() - source.x()) * target.width() / source.width(), (p.y() - source.y()) * target.height() / source.height()))
            seen.append(points)
        QGraphicsScene.render(scene, painter, target, source, mode)

    scene.render = spy
    try:
        rendered = render_plot(entry, ExportSettings(width_mm=100, height_mm=100, dpi=150, style=style))
    finally:
        del scene.render
    image = QImage.fromData(rendered.data, "PNG").convertToFormat(QImage.Format.Format_RGB888)
    array = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())[:, : image.width() * 3].reshape(image.height(), image.width(), 3)
    return [tuple(int(v) for v in array[round(y), round(x)]) for x, y in seen[-1]]


@pytest.mark.parametrize("style", ["light", "dark"])
def test_a_bin_without_ions_has_the_background_and_a_bin_below_the_minimum_the_faint_gray(tmp_path, style):
    from lime_apt.app import _plot_common

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        _fm, no_ion, few = _bins(view)
        assert no_ion and few
        colors = _pixels_in_export(view, style, [no_ion[0], few[0]])
        theme = _plot_common.LIGHT if style == "light" else _plot_common.DARK
        background = _plot_common._THEME_COLORS[theme]["background"][:3]
        faint = _plot_common._THEME_COLORS[theme]["few_ions_cell"][:3]
        assert colors[0] == tuple(background), (style, colors[0], background)
        assert colors[1] == tuple(faint), (style, colors[1], faint)
        assert faint != background
    finally:
        _close_widget(view)


def test_the_map_draws_ions_free_bins_transparent_and_the_csv_leaves_both_kinds_empty(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        fm, no_ion, few = _bins(view)
        image = np.asarray(view._empty_image.image)
        assert all(image[ix, iy, 3] == 0 for ix, iy in no_ion)
        assert all(image[ix, iy, 3] == 255 for ix, iy in few)
        values = np.asarray(view._map_image.image)
        assert all(np.isnan(values[ix, iy]) for ix, iy in no_ion + few)  # CSV: empty, as before
        assert view._hatch_item.getData()[0].size == 4 * fm.result.bound.sum()
    finally:
        _close_widget(view)
