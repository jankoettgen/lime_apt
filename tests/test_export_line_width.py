"""One line width for every data line in an export (issue #27): curves, bar outlines and error
bars get exactly the line width set, whatever their width on screen; grid, frame and markers
keep their proportion to it. Bars have sharp (mitered) corners.

Measured on the PNG of the multiplicity view with correction, where the corrected bars and their
error bars are 2 px wide on screen and the observed ones 1 px: at 2 pt and 300 dpi both outlines
and both error bars must be 2 pt = 8.3 px wide. The positions are taken from the plot while it is
restyled for the export (`render_plot`'s `describe`), mapped from the scene onto the image.
"""

from __future__ import annotations

import numpy as np
import pytest
from gui_helpers import show_at
from synthetic import make_epos_file
from test_app import _close_widget
from test_plot_export_views import RRNG, _app, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

DPI = 300
LINE_PT = 2.0
LINE_PX = LINE_PT * DPI / 72.0


def _multiplicity_view_with_correction(tmp_path):
    """The multiplicity view of a small dataset (few events, so that the error bars are long
    enough in the picture to be measured beside the bars' outlines), corrected for ε = 0.8."""
    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = _app()
    rng = np.random.default_rng(1)
    make_epos_file(tmp_path / "d.epos", rng.choice([1, 2, 3], size=300, p=[0.55, 0.3, 0.15]), seed=1)
    (tmp_path / "d.rrng").write_text(RRNG)
    dataset = Dataset(
        name="d.epos",
        epos=read_epos(tmp_path / "d.epos"),
        ranges=read_rrng(tmp_path / "d.rrng"),
        source=describe_source(tmp_path / "d.epos", tmp_path / "d.rrng"),
    )
    view = MultiplicityView()
    show_at(view, 1200, 900)
    view.set_dataset(dataset)
    _pump_until_idle(app)
    view._efficiency_spin.setValue(0.80)
    view._correction_checkbox.setChecked(True)
    _pump_until_idle(app)
    return view


def _render_with_geometry(entry, settings):
    """`render_plot` of `entry`, and the bars and error bars of its plot as they stood in the
    export: per item its pen color, brush and its rectangles / lines in image pixels."""
    import pyqtgraph as pg
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPen

    from lime_apt.app._plot_export import render_plot

    captured = {}

    def describe(*_args):
        view_box = entry.item.getViewBox()
        scene_rect = entry.item.sceneBoundingRect()

        def to_scene(x, y):
            p = view_box.mapViewToScene(QPointF(float(x), float(y)))
            return (p.x() - scene_rect.left(), p.y() - scene_rect.top())

        bars, errors = [], []
        for item in view_box.addedItems:
            if not item.isVisible():
                continue
            if isinstance(item, pg.BarGraphItem):
                o = item.opts
                pen = QPen(pg.mkPen(o["pen"] if o["pen"] is not None else pg.getConfigOption("foreground")))
                rects = []
                for x, h in zip(np.broadcast_to(o["x"], np.shape(o["height"])), o["height"]):
                    w = o["width"]
                    rects.append((to_scene(x - w / 2, h), to_scene(x + w / 2, 0.0)))
                bars.append({"pen": pen, "brush": o.get("brush"), "rects": rects})
            elif isinstance(item, pg.ErrorBarItem):
                o = item.opts
                pen = QPen(pg.mkPen(o["pen"] if o["pen"] is not None else pg.getConfigOption("foreground")))
                lines = [(to_scene(x, y), to_scene(x, y + t)) for x, y, t in zip(o["x"], o["y"], o["top"])]
                errors.append({"pen": pen, "lines": lines})
        captured.update(scene=(scene_rect.width(), scene_rect.height()), bars=bars, errors=errors)
        return {}

    rendered = render_plot(entry, settings, describe=describe)
    sx = rendered.pixels[0] / captured["scene"][0]
    sy = rendered.pixels[1] / captured["scene"][1]

    def px(point):
        return (point[0] * sx, point[1] * sy)

    for bar in captured["bars"]:
        bar["rects"] = [(px(a), px(b)) for a, b in bar["rects"]]
    for error in captured["errors"]:
        error["lines"] = [(px(a), px(b)) for a, b in error["lines"]]
    return rendered, captured


def _image_array(data: bytes) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = QImage.fromData(data, "PNG").convertToFormat(QImage.Format.Format_RGB888)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.bytesPerLine() * image.height())
    return raw.reshape(image.height(), image.bytesPerLine())[:, : image.width() * 3].reshape(image.height(), image.width(), 3).astype(float)


def _is_line(pixels: np.ndarray, line, others) -> np.ndarray:
    """Pixels nearer to the line's color than to any of the `others` (background, fill)."""
    d_line = np.linalg.norm(pixels - np.asarray(line, dtype=float), axis=-1)
    return np.all([d_line < np.linalg.norm(pixels - np.asarray(o, dtype=float), axis=-1) for o in others], axis=0)


def _coverage(pixels: np.ndarray, line, others) -> np.ndarray:
    """The share of each pixel the line covers: a pixel is a mix of the line's color and one of the
    `others` (the background outside, the fill inside), and its share is where it lies on that
    segment of colors (0 = pure other, 1 = pure line), whichever of the others it is on the segment
    to. Counting pixels instead would put a half-covered edge pixel on either side of the line,
    depending on where the line sits against the pixel grid."""
    line = np.asarray(line, dtype=float)
    best_share = np.zeros(len(pixels))
    best_residual = np.full(len(pixels), np.inf)
    for other in others:
        other = np.asarray(other, dtype=float)
        axis = line - other
        share = np.clip((pixels - other) @ axis / (axis @ axis), 0.0, 1.0)
        residual = np.linalg.norm(pixels - (other + share[:, None] * axis), axis=-1)
        better = residual < best_residual
        best_share[better], best_residual[better] = share[better], residual[better]
    return best_share


def _run_width(image, row: float, column: float, line, others, reach: int = 25) -> float:
    """Width in pixels of the line in `row` through `column`: the sum of the shares of the pixels
    it covers, partly covered edge pixels included."""
    r, c = round(row), round(column)
    segment = image[r, c - reach : c + reach + 1]
    assert _is_line(segment, line, others).any(), f"no line at row {r}, column {c}"
    return float(_coverage(segment, line, others).sum())


def _rgb(color) -> tuple:
    return color.getRgb()[:3]


def test_observed_and_corrected_bars_and_error_bars_have_the_same_width_and_sharp_corners(tmp_path):
    import pyqtgraph as pg

    from lime_apt.app._plot_export import ExportSettings, exportable_plots

    view = _multiplicity_view_with_correction(tmp_path)
    try:
        entry = next(e for e in exportable_plots(view) if e.title == "Multiplicity distribution")
        settings = ExportSettings(width_mm=120.0, height_mm=90.0, dpi=DPI, line_width_pt=LINE_PT, fmt="png", style="light")
        rendered, geometry = _render_with_geometry(entry, settings)
        image = _image_array(rendered.data)
        background = tuple(image[2, 2])
        observed, corrected = geometry["bars"][0], geometry["bars"][1]
        assert observed["brush"] is not None and corrected["brush"] is None  # filled / outline only
        fill = _rgb(pg.mkBrush(observed["brush"]).color())
        observed_line, corrected_line = _rgb(observed["pen"].color()), _rgb(corrected["pen"].color())
        observed_errors, corrected_errors = geometry["errors"][0], geometry["errors"][1]

        # m = 1: the observed bar left of the multiplicity, the corrected one right of it.
        (ox0, oy_top), (_ox1, oy_bottom) = observed["rects"][0]
        (_cx0, cy_top), (cx1, cy_bottom) = corrected["rects"][0]
        widths = {
            "observed outline": _run_width(image, (oy_top + oy_bottom) / 2, ox0, observed_line, [background, fill]),
            "corrected outline": _run_width(image, (cy_top + cy_bottom) / 2, cx1, corrected_line, [background]),
        }
        for name, error, line in (("observed", observed_errors, observed_line), ("corrected", corrected_errors, corrected_line)):
            (x, y_bar), (_x, y_end) = error["lines"][0]
            assert abs(y_bar - y_end) > 3 * LINE_PX, f"{name} error bar too short to measure"
            widths[f"{name} error bar"] = _run_width(image, (y_bar + y_end) / 2, x, line, [background, fill])
        # Measured by coverage: 8.33 +- 0.02 px on four lines on two platforms; 0.1 px is far less
        # than the 1 px that counting pixels needed, and still tells 2 pt from 1.9 pt.
        for name, width in widths.items():
            assert width == pytest.approx(LINE_PX, abs=0.1), widths
        assert abs(widths["observed outline"] - widths["corrected outline"]) <= 0.1, widths
        assert abs(widths["observed error bar"] - widths["corrected error bar"]) <= 0.1, widths

        # Sharp corners: just inside the outer corner of the outline (half a line beyond the
        # bar's corner), where a beveled join leaves the background.
        half = LINE_PX / 2
        corners = {
            "observed, top left": (oy_top - half + 1.5, ox0 - half + 1.5, observed_line, [background, fill]),
            "corrected, top right": (cy_top - half + 1.5, cx1 + half - 1.5, corrected_line, [background]),
        }
        for name, (row, column, line, others) in corners.items():
            pixel = image[round(row), round(column)][None, :]
            assert _is_line(pixel, line, others)[0], f"{name} corner is cut: {pixel}"
    finally:
        _close_widget(view)


def test_the_screen_keeps_its_line_widths(tmp_path):
    """The export sets every pen back: on screen the corrected series stays 2 px wide."""
    import pyqtgraph as pg
    from PySide6.QtGui import QPen

    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    view = _multiplicity_view_with_correction(tmp_path)
    try:
        entry = next(e for e in exportable_plots(view) if e.title == "Multiplicity distribution")

        def widths():
            out = []
            for item in entry.item.getViewBox().addedItems:
                if isinstance(item, (pg.BarGraphItem, pg.ErrorBarItem)):
                    pen = item.opts["pen"]
                    out.append(None if pen is None else (QPen(pg.mkPen(pen)).widthF(), QPen(pg.mkPen(pen)).joinStyle()))
            return out

        before = widths()
        assert any(w is not None and w[0] == 2.0 for w in before), before
        render_plot(entry, ExportSettings(dpi=DPI, line_width_pt=LINE_PT, fmt="png"))
        assert widths() == before
    finally:
        _close_widget(view)


def test_curves_of_different_screen_widths_are_equally_wide_and_drawing_aids_keep_their_proportion():
    """Two data curves, 1 and 2 px on screen, both get the line width set; a bare `PlotCurveItem`
    (a grid or frame, 2 px) keeps twice the line width, as before."""
    import pyqtgraph as pg
    from PySide6.QtGui import QPen
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from lime_apt.app._plot_export import ExportSettings, register_plot, render_plot

    _app()

    class CurveView(QWidget):
        EXPORT_VIEW_TITLE = "Curves"

        def __init__(self) -> None:
            super().__init__()
            self._dataset = None
            self.plot = pg.PlotWidget(self)
            QVBoxLayout(self).addWidget(self.plot)
            self.thin = self.plot.plot([0, 1, 2], [0, 1, 0], pen=pg.mkPen((0, 0, 200), width=1))
            self.thick = self.plot.plot([0, 1, 2], [1, 0, 1], pen=pg.mkPen((200, 0, 0), width=2, style=pg.QtCore.Qt.PenStyle.DashLine))
            self.frame = pg.PlotCurveItem([0, 2, 2, 0, 0], [0, 0, 1, 1, 0], pen=pg.mkPen((0, 0, 0), width=2))
            self.plot.addItem(self.frame)
            self.entry = register_plot(self, self.plot, "Curves")

        def plot_parameters(self) -> dict:
            return {}

    view = CurveView()
    view.resize(600, 400)
    view.show()
    _app().processEvents()
    try:
        settings = ExportSettings(dpi=DPI, line_width_pt=LINE_PT, fmt="png")
        widths = {}

        def describe(*_args):
            for name in ("thin", "thick"):
                pen = QPen(pg.mkPen(getattr(view, name).curve.opts["pen"]))
                widths[name] = (pen.widthF(), pen.style())
            widths["frame"] = (QPen(pg.mkPen(view.frame.opts["pen"])).widthF(), None)
            return {}

        render_plot(view.entry, settings, measure_only=True, describe=describe)
        assert widths["thin"][0] == pytest.approx(LINE_PX)
        assert widths["thick"] == (pytest.approx(LINE_PX), pg.QtCore.Qt.PenStyle.DashLine)
        assert widths["frame"][0] == pytest.approx(2 * LINE_PX)
        assert QPen(pg.mkPen(view.thick.curve.opts["pen"])).widthF() == 2.0  # the screen as before
    finally:
        _close_widget(view)
