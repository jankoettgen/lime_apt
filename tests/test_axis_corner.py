"""Axes and ticks at the corner of the plot area (issue #78).

As in MATLAB: ticks point outward only -- below the x-axis, left of the y-axis --, nothing reaches
into the plot area or beyond the axes, and the two axis lines meet in the corner as one line,
without a gap or an overhang. On screen and in every export format, at 1 and 2 pt.

Measured in the picture: the plot's data are hidden for the test, so whatever is drawn inside the
plot area is an axis' (ticks or line reaching in). And on every axis of every view, color bars and
category axes included, from the drawing specifications the axis paints from.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app, _built_view

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

DPI = 600
PLOTS = [("multiplicity_view", "MultiplicityView"), ("mass_spectrum_view", "MassSpectrumView")]


def _pixels(image) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB32)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return raw[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, 2::-1].astype(int)


def _raster(rendered, fmt) -> np.ndarray:
    """The exported file as pixels at `DPI`: the PNG itself, the PDF through QtPdf, the SVG
    through QtSvg."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QSize
    from PySide6.QtGui import QColor, QImage, QPainter

    size = QSize(round(rendered.width_mm / 25.4 * DPI), round(rendered.height_mm / 25.4 * DPI))
    if fmt == "png":
        return _pixels(QImage.fromData(rendered.data, "PNG"))
    if fmt == "pdf":
        from PySide6.QtPdf import QPdfDocument

        buffer = QBuffer()
        buffer.setData(QByteArray(rendered.data))
        buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        document = QPdfDocument()
        document.load(buffer)
        pixels = _pixels(document.render(0, size))
        document.close()
        return pixels
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(QByteArray(rendered.data))
    image = QImage(size, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    return _pixels(image)


def _hide_data(plot_item) -> None:
    """Everything in the plot area but the axes: data, bands, markers, the legend."""
    for item in list(plot_item.getViewBox().addedItems):
        item.setVisible(False)
    if plot_item.legend is not None:
        plot_item.legend.setVisible(False)


def _check_corner(pixels, left, bottom, top, right, width, tick, where, slack=0, fringe=0):
    """`left`, `bottom`, ...: the plot area's edges and `width` the axis line's, `tick` a tick's
    length, all in pixels of `pixels`. `slack`: pixels left out above the lower edge -- Qt's PDF
    writer places the whole page's content up to about 0.1 % higher, growing toward the bottom
    of the page (text and lines alike, about 2 px at 600 dpi there; measured against the PNG of the
    same export), which moves the plot area's lower edge with the line. `fringe`: pixels left out
    along the plot area's edges -- QtPdf's rasterizer antialiases an axis line's inner edge into the
    first row or column inside (about a quarter of full ink on Linux/Wayland; the PNG and pdftoppm
    show none): the line's edge, not a stroke in the area, which would be full ink over several
    pixels."""
    import math

    background = pixels[2, 2]
    ink = np.abs(pixels - background).sum(axis=2)
    w = width
    # Nothing inside the plot area: every pixel wholly inside it is background (a pixel the edge
    # runs through is partly covered by the axis line just outside, and antialiased in PDF/SVG).
    t, b, l, r = math.ceil(top), math.floor(bottom), math.ceil(left), math.floor(right)
    inside = ink[t + fringe : b - slack - fringe, l + fringe : r - fringe]
    assert inside.max() <= 60, f"{where}: drawn inside the plot area at {np.argwhere(inside > 60)[:5] + [t + fringe, l + fringe]}"
    # The corner square both lines cover is closed.
    corner = ink[round(bottom + 1) : round(bottom + w - 1 - slack), round(left - w + 1) : round(left - 1)]
    assert corner.size and corner.min() > 300, f"{where}: the corner is not closed ({corner.min() if corner.size else 'empty'})"
    # Beyond the axes at the corner, within a tick's reach: nothing (no line or tick sticks out).
    reach = round(w + tick)
    below = ink[round(bottom + w + 1) : round(bottom + reach), round(left - reach) : round(left - 1)]
    beside = ink[round(bottom + 1) : round(bottom + reach), round(left - reach) : round(left - w - 1)]
    assert below.max() <= 60, f"{where}: drawn below the x-axis, left of the plot area"
    assert beside.max() <= 60, f"{where}: drawn left of the y-axis, below the plot area"


@pytest.mark.parametrize("line_pt", [1.0, 2.0])
@pytest.mark.parametrize(("module", "name"), PLOTS, ids=[n for _, n in PLOTS])
def test_in_an_export_the_ticks_point_outward_and_the_corner_is_closed(tmp_path, module, name, line_pt):
    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        finish_svg,
        render_plot,
    )

    view = _built_view(tmp_path, module, name)
    try:
        entry = exportable_plots(view)[0]
        _hide_data(entry.item)
        for fmt in ("png", "pdf", "svg"):
            seen = {}

            def describe(*_args, seen=seen, entry=entry):
                item = entry.item
                view_box = item.getViewBox()  # its `rect()`: the boundingRect is 0.5 larger right and below
                seen["view box"] = view_box.mapRectToScene(view_box.rect()).translated(-item.sceneBoundingRect().topLeft())
                seen["tick"] = abs(item.getAxis("bottom").style["tickLength"])
                return {}

            # As on screen: a light export switches the theme, and the view draws its data again.
            settings = ExportSettings(width_mm=120, height_mm=80, dpi=DPI, line_width_pt=line_pt, fmt=fmt, style="screen")
            rendered = render_plot(entry, settings, describe=describe)
            if fmt == "svg":  # as `export_plot` writes it: cosmetic strokes made ordinary ones
                rendered.data = finish_svg(rendered.data, "", "", rendered.width_mm, rendered.height_mm)
            pixels = _raster(rendered, fmt)
            scale = DPI / 72
            box = seen["view box"]
            _check_corner(
                pixels, box.left() * scale, box.bottom() * scale, box.top() * scale, box.right() * scale,
                line_pt * scale, seen["tick"] * scale, f"{name} {fmt} {line_pt} pt", slack=2 if fmt == "pdf" else 0, fringe=1 if fmt == "pdf" else 0,
            )  # fmt: skip
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("module", "name"), PLOTS, ids=[n for _, n in PLOTS])
def test_on_screen_the_ticks_point_outward(tmp_path, module, name):
    from PySide6.QtCore import QRectF

    from lime_apt.app._plot_export import exportable_plots

    view = _built_view(tmp_path, module, name)
    try:
        entry = exportable_plots(view)[0]
        _hide_data(entry.item)
        entry.button.setVisible(False)  # the export button, a widget over the plot area
        _app().processEvents()
        image = entry.widget.grab().toImage()
        scale = image.devicePixelRatio()
        view_box = entry.item.getViewBox()
        box = QRectF(entry.widget.mapFromScene(view_box.mapRectToScene(view_box.rect())).boundingRect())
        pixels = _pixels(image)
        background = pixels[2, 2]
        ink = np.abs(pixels - background).sum(axis=2)
        inside = ink[round((box.top() + 1) * scale) : round((box.bottom() - 1) * scale), round((box.left() + 1) * scale) : round((box.right() - 1) * scale)]
        assert inside.max() <= 60, f"{name}: drawn inside the plot area on screen"
        assert entry.item.getAxis("bottom").style["tickLength"] > 0  # outward, with room for the ticks
    finally:
        _close_widget(view)


def _no_tick_at_the_corner_below(ink, left, bottom, width, tick, where):
    """Below the x-axis where the y-axis stands -- columns from the y-axis line's outer edge to a
    line width right of the corner, rows from below the x-axis line to a tick's reach: nothing.
    A tick at the corner (multiplicity 0, issue #78) would be drawn there."""
    rows = slice(round(bottom + width + 1), round(bottom + width + tick))
    columns = slice(round(left - width), round(left + 2 * width))
    region = ink[rows, columns]
    assert region.size and region.max() <= 60, f"{where}: a tick below the x-axis at the corner"


@pytest.mark.parametrize("fmt", ["png", "pdf", "svg", "screen"])
def test_the_multiplicity_axis_has_no_tick_at_zero(tmp_path, fmt):
    """Issue #78: there is no multiplicity 0. The view shows 0 to n + 1 (bars centered on the
    integers, room on both sides), and pyqtgraph laid a major tick on 0, unlabeled since its text
    would reach past the axis' end. The axis now starts its ticks at 1 (`IntegerTickAxisItem`'s
    `minimum`), and no tick is drawn at the corner, in an export or on screen."""
    from PySide6.QtCore import QRectF

    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        finish_svg,
        render_plot,
    )

    view = _built_view(tmp_path, "multiplicity_view", "MultiplicityView")
    try:
        entry = exportable_plots(view)[0]
        axis = entry.item.getAxis("bottom")
        assert axis.range[0] == 0.0  # the range starts at 0, the ticks at 1 (checked at the end)
        _hide_data(entry.item)
        if fmt == "screen":
            entry.button.setVisible(False)
            _app().processEvents()
            image = entry.widget.grab().toImage()
            scale = image.devicePixelRatio()
            view_box = entry.item.getViewBox()
            box = QRectF(entry.widget.mapFromScene(view_box.mapRectToScene(view_box.rect())).boundingRect())
            pixels = _pixels(image)
            ink = np.abs(pixels - pixels[2, 2]).sum(axis=2)
            width = max(1.0, scale)  # a 1 px line, at least one device pixel
            _no_tick_at_the_corner_below(ink, box.left() * scale, box.bottom() * scale, width, axis.style["tickLength"] * scale, "screen")
            _ticks_from_one(view, axis)
            return
        seen = {}

        def describe(*_args):
            view_box = entry.item.getViewBox()
            seen["view box"] = view_box.mapRectToScene(view_box.rect()).translated(-entry.item.sceneBoundingRect().topLeft())
            return {}

        settings = ExportSettings(width_mm=120, height_mm=80, dpi=DPI, line_width_pt=1.0, fmt=fmt, style="screen")
        rendered = render_plot(entry, settings, describe=describe)
        if fmt == "svg":
            rendered.data = finish_svg(rendered.data, "", "", rendered.width_mm, rendered.height_mm)
        pixels = _raster(rendered, fmt)
        ink = np.abs(pixels - pixels[2, 2]).sum(axis=2)
        scale = DPI / 72
        box = seen["view box"]
        _no_tick_at_the_corner_below(ink, box.left() * scale, box.bottom() * scale, scale, abs(axis.style["tickLength"]) * scale, fmt)
        _ticks_from_one(view, axis)
    finally:
        _close_widget(view)


def _ticks_from_one(view, axis) -> None:
    """The multiplicity axes (the distribution's and the late ions') lay no tick below 1, at
    whatever range."""
    for lo, hi in ((0.0, 4.0), (0.0, 16.0), (-3.0, 2.5)):
        values = [v for _spacing, level in axis.tickValues(lo, hi, 900) for v in level]
        assert values and min(values) >= 1, f"ticks {values} for {lo}-{hi}"
    late_axis = view._split_panel._late_plot.getAxis("bottom")
    assert all(v >= 1 for _spacing, level in late_axis.tickValues(0.0, 16.0, 900) for v in level)


def _linked_rect(axis):
    view = axis.linkedView()
    return view.mapRectToItem(axis, view.rect())


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_every_axis_of_every_view_draws_its_ticks_outward(tmp_path, module, name):
    """Every visible axis of every 2D plot of every view -- color bars and category axes
    included, on screen: its line lies outside the plot area, its ticks start at the line and
    point away from the plot area, with flat ends, and none lies beyond the plot area along the
    axis."""
    import pyqtgraph as pg
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainter, QPicture

    from lime_apt.app import _plot_common

    view = _built_view(tmp_path, module, name)
    try:
        checked = 0
        for graphics in view.findChildren(pg.GraphicsView):
            for item in graphics.scene().items():
                if not isinstance(item, pg.AxisItem) or not item.isVisible() or item.linkedView() is None:
                    continue
                if min(_linked_rect(item).width(), _linked_rect(item).height()) < 2:
                    continue  # a collapsed plot (the split-events panel): nothing to see
                picture = QPicture()
                painter = QPainter(picture)
                try:
                    specs = item.generateDrawSpecs(painter)
                finally:
                    painter.end()
                if specs is None:
                    continue
                (line_pen, start, end), ticks, _texts = specs
                inner = _linked_rect(item)
                width = _plot_common.axis_line_width(item)
                vertical = item.orientation in ("left", "right")
                across = 0 if vertical else 1
                edge = {"left": inner.left(), "right": inner.right(), "top": inner.top(), "bottom": inner.bottom()}[item.orientation]
                out = -1 if item.orientation in ("left", "top") else 1
                where = f"{name}: {type(item).__name__} {item.orientation}"
                assert (start[across] - edge) * out >= width / 2 - 1e-6, f"{where}: the axis line reaches into the plot area"
                lo, hi = (inner.top(), inner.bottom()) if vertical else (inner.left(), inner.right())
                # Along the axis the line ends at the other line's center or half a width inside
                # the edge; with its square cap it reaches no further than the other line's outer edge.
                assert line_pen.capStyle() == Qt.PenCapStyle.SquareCap, where
                ends = sorted((start[1 - across], end[1 - across]))
                assert lo - width / 2 - 1e-6 <= ends[0] and ends[1] <= hi + width / 2 + 1e-6, f"{where}: the line runs past the corner"
                # No tick at a corner, where the perpendicular axis stands (issue #78), major or minor.
                plot = item.parentItem()
                first, last = ("top", "bottom") if vertical else ("left", "right")
                corners = [
                    edge_value
                    for side, edge_value in ((first, lo), (last, hi))
                    if isinstance(plot, pg.PlotItem) and plot.axes.get(side, {}).get("item") is not None and plot.axes[side]["item"].isVisible()
                ]
                at_corner = [p1[1 - across] for _pen, p1, _p2 in ticks if any(abs(p1[1 - across] - c) < width + 1e-6 for c in corners)]
                assert not at_corner, f"{where}: ticks at the corner, at {at_corner}"
                for pen, p1, p2 in ticks:
                    assert pen.capStyle() == Qt.PenCapStyle.FlatCap, where
                    assert p1[across] == pytest.approx(start[across]), f"{where}: a tick does not start at the axis line"
                    assert (p2[across] - p1[across]) * out > 0, f"{where}: a tick points into the plot area"
                    along = p1[1 - across]
                    assert lo + width / 2 - 1e-6 <= along <= hi - width / 2 + 1e-6, f"{where}: a tick beyond the plot area at {along}"
                checked += 1
        if _plots(view):
            assert checked, f"{name}: no axis checked"
    finally:
        _close_widget(view)


def _specs_and_levels(axis):
    """The axis' drawing specifications and the tick levels pyqtgraph laid them out from (what
    `tickValues` returned while drawing, or the fixed ticks of `setTicks`)."""
    from PySide6.QtGui import QPainter, QPicture

    seen = []
    had = "tickValues" in axis.__dict__
    original = axis.tickValues

    def recording(*args):
        levels = original(*args)
        seen.append(levels)
        return levels

    axis.tickValues = recording
    picture = QPicture()
    painter = QPainter(picture)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
        if had:
            axis.tickValues = original
        else:
            del axis.tickValues
    if axis._tickLevels is not None:
        levels = [(None, [v for v, _t in level]) for level in axis._tickLevels]
    else:
        levels = seen[-1] if seen else []
    return specs, levels


def _linked_extent(axis, x: float, width: float) -> bool:
    """Whether `x` lies inside the plot area along the axis, clear of its ends by more than a
    line width (a tick there is neither at a corner nor left out for the edge)."""
    inner = _linked_rect(axis)
    lo, hi = (inner.top(), inner.bottom()) if axis.orientation in ("left", "right") else (inner.left(), inner.right())
    return lo + width < x < hi - width


def _position(axis, value: float) -> float:
    """Where pyqtgraph puts `value` along the axis (its own mapping in `generateDrawSpecs`)."""
    bounds = axis.mapRectFromParent(axis.geometry())
    lo, hi = axis.range
    if axis.orientation in ("left", "right"):
        scale = -bounds.height() / (hi - lo)
        return value * scale - (lo * scale - bounds.height())
    scale = bounds.width() / (hi - lo)
    return value * scale - lo * scale


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_no_tick_of_a_labeled_level_is_drawn_without_its_label(tmp_path, module, name):
    """Issue #78: pyqtgraph leaves out the label of a major tick whose text would reach past
    either end of the axis, and drew the tick anyway (multiplicity 16, the field's 120 and 61.2,
    the interface's -20, the Correlations view's 1 on a measured dataset). A tick of a level that
    carries labels is drawn only with its label; a level without any (minor ticks, the steps
    between the decades of a log axis) keeps its ticks."""
    import pyqtgraph as pg

    from lime_apt.app import _plot_common

    view = _built_view(tmp_path, module, name)
    try:
        for graphics in view.findChildren(pg.GraphicsView):
            for axis in graphics.scene().items():
                if not isinstance(axis, pg.AxisItem) or not axis.isVisible() or axis.linkedView() is None:
                    continue
                if min(_linked_rect(axis).width(), _linked_rect(axis).height()) < 2 or axis.range[1] == axis.range[0]:
                    continue
                specs, levels = _specs_and_levels(axis)
                if specs is None:
                    continue
                _line, ticks, texts = specs
                vertical = axis.orientation in ("left", "right")
                along = 1 if vertical else 0
                width = _plot_common.axis_line_width(axis)
                drawn = [p1[along] for _pen, p1, _p2 in ticks]
                labels = [r.center().y() if vertical else r.center().x() for r, _f, _t in texts]
                where = f"{name}: {type(axis).__name__} {axis.orientation}"
                earlier: list[float] = []  # positions of the levels before: their labels are theirs
                for spacing, values in levels:
                    positions = [_position(axis, v) for v in values]
                    own = [x for x in positions if not any(abs(x - e) <= 0.5 for e in earlier)]
                    earlier += positions
                    if not any(abs(x - c) <= 0.5 for x in own for c in labels):
                        # A level without labels of its own: its ticks stay, all of them.
                        missing = [x for x in own if not any(abs(x - d) <= width for d in drawn)]
                        inside = [x for x in missing if _linked_extent(axis, x, width)]
                        assert not inside, f"{where}: unlabeled ticks of a minor level left out at {inside[:5]}"
                        continue
                    for value, x in zip(values, positions, strict=True):
                        has_tick = any(abs(x - d) <= width for d in drawn)
                        has_label = any(abs(x - c) <= 0.5 for c in labels)
                        assert has_label or not has_tick, f"{where}: a tick at {value:g} (spacing {spacing}) without its label"
        if name == "MultiplicityView":  # 0 to n + 1: the tick at n + 1 had no label
            axis = view._plot.getAxis("bottom")
            specs, _levels = _specs_and_levels(axis)
            right_end = _linked_rect(axis).right()
            assert all(p1[0] < right_end - 2 for _pen, p1, _p2 in specs[1]), "a tick at the right end of the multiplicity axis"
    finally:
        _close_widget(view)


def test_a_log_axis_keeps_its_ticks_between_the_decades():
    """On a log axis pyqtgraph's minor level repeats the decades, which carry the major level's
    labels: that does not make it a labeled level, and its ticks at 2..9 x 10^n stay (a first
    version of the rule above dropped them: 10 ticks instead of 54 on the pulse statistics of
    a measured dataset)."""
    import math

    import pyqtgraph as pg

    from lime_apt.app._plot_common import restyle_view

    app = _app()
    plot = pg.PlotWidget()
    try:
        plot.resize(600, 500)
        plot.setLogMode(False, True)
        plot.plot([0.0, 1.0, 2.0], [1.0, 300.0, 1e5])
        restyle_view(plot)
        plot.show()
        for _ in range(5):
            app.processEvents()
        axis = plot.getAxis("left")
        specs, _levels = _specs_and_levels(axis)
        _line, ticks, texts = specs
        drawn = [p1[1] for _pen, p1, _p2 in ticks]
        wanted = [math.log10(k * 10.0**n) for n in range(4) for k in range(2, 10)]
        positions = [_position(axis, v) for v in wanted if axis.range[0] < v < axis.range[1]]
        missing = [x for x in positions if _linked_extent(axis, x, 1.0) and not any(abs(x - d) <= 1 for d in drawn)]
        assert len(positions) > 20 and not missing, f"{len(missing)} of {len(positions)} ticks between the decades left out"
        assert len(texts) >= 4  # the decades are labeled
    finally:
        _close_widget(plot)


def _plots(view) -> list:
    import pyqtgraph as pg

    return [item for graphics in view.findChildren(pg.GraphicsView) for item in graphics.scene().items() if isinstance(item, pg.PlotItem)]
