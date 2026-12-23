"""Plot export (issue #27): `app/_plot_export.py` on a test view with one item of every kind the
views use, independent of any real view. The registration of the real views is in
`tests/test_plot_export_views.py`."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from test_app import _close_widget

SVG_NS = "{http://www.w3.org/2000/svg}"


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _make_view(*, line_only: bool = False):
    """A view with a curve with symbols, error bars, bars, a legend, a text, a guide line and an
    image with a `RangeColorBarItem` (handles included) -- or, `line_only`, one horizontal black
    line of width 1 in an otherwise empty plot without axes."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from lime_apt.app import _plot_common
    from lime_apt.app._color_levels_common import RangeColorBarItem
    from lime_apt.app._plot_export import register_plot

    _app()

    class TestView(QWidget):
        EXPORT_VIEW_TITLE = "Test view"

        def __init__(self) -> None:
            super().__init__()
            self._dataset = None
            self.theme_calls = 0
            self.plot = pg.PlotWidget(self)
            QVBoxLayout(self).addWidget(self.plot)
            if line_only:
                for side in ("left", "bottom"):
                    self.plot.hideAxis(side)
                self.curve = self.plot.plot([0.0, 1.0], [0.5, 0.5], pen=pg.mkPen((0, 0, 0), width=1))
                self.plot.setXRange(0.0, 1.0, padding=0)
                self.plot.setYRange(0.0, 1.0, padding=0)
            else:
                self.plot.setLabel("bottom", "m/n", units="Da")
                self.plot.setLabel("left", "counts")
                self.plot.addLegend()
                self.curve = self.plot.plot([0, 1, 2, 3], [1, 3, 2, 4], pen=pg.mkPen(width=1), symbol="o", name="curve")
                self.plot.addItem(pg.ErrorBarItem(x=np.arange(4.0), y=np.array([1, 3, 2, 4.0]), height=np.full(4, 0.5)))
                self.plot.addItem(pg.BarGraphItem(x=np.arange(4.0), height=np.array([1, 2, 1, 2.0]), width=0.3))
                self.plot.addItem(pg.TextItem("note"))
                self.plot.addItem(pg.InfiniteLine(pos=2.0, angle=0, movable=False))
                self.image = pg.ImageItem(np.arange(16.0).reshape(4, 4))
                self.plot.addItem(self.image)
                self.bar = RangeColorBarItem(colorMap="viridis", label="counts", colorMapMenu=False)
                self.bar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
                self.bar.setLevels((0.0, 15.0))
            self.entry = register_plot(self, self.plot, "Test plot")
            _plot_common.on_theme_changed(self._apply_theme)
            self._apply_theme()

        def _apply_theme(self, *_args) -> None:
            self.theme_calls += 1
            _plot_common.restyle_view(self.plot)
            if not line_only:
                self.curve.setPen(pg.mkPen(_plot_common.theme_color("accent"), width=1))
                # A scale that follows the theme, like the Saxey and field views' default.
                self.bar.setColorMap(pg.colormap.get("magma" if _plot_common.get_theme() == _plot_common.LIGHT else "viridis"))

        def plot_parameters(self) -> dict:
            return {"Bin width [Da]": 0.1, "Mode": "Counts", "Range": [0, 500], "Log": False, "theme": _plot_common.get_theme()}

    view = TestView()
    view.resize(800, 600)
    view.show()
    for _ in range(5):
        _app().processEvents()
    return view


def _descendants(item):
    out = []
    for child in item.childItems():
        out.append(child)
        out.extend(_descendants(child))
    return out


def _pen(pen):
    import pyqtgraph as pg
    from PySide6.QtGui import QPen

    if pen is None:
        return None
    pen = QPen(pg.mkPen(pen))
    return (pen.color().getRgb(), round(pen.widthF(), 6), int(pen.style().value), pen.isCosmetic())


def _snapshot(view) -> dict:
    return snapshot_of(view.plot, view.plot.getPlotItem())


def snapshot_of(widget, root) -> dict:
    """Pens, fonts, visibility, flags, export mode, geometry and view range of `root` and every
    item in it, the size of `widget`, and the theme -- what an export changes and must set back.
    Geometries are rounded to 1e-6 px: a layout run again after the export can put an edge at
    1087.9999999999998 instead of 1088.0 (seen in the mass spectrum), float rounding, not a change."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QGraphicsWidget

    from lime_apt.app import _plot_common

    out = {
        "widget size": widget.size().toTuple(),
        "theme": _plot_common.get_theme(),
        "background": _plot_common.theme_color("background"),
        "config foreground": str(pg.getConfigOption("foreground")),
    }
    for n, item in enumerate([root, *_descendants(root)]):
        state = [type(item).__name__, item.isVisible(), int(item.flags().value), getattr(item, "_exportOpts", False)]
        if isinstance(item, QGraphicsWidget):
            state.append(tuple(round(v, 6) for v in item.geometry().getRect()))
        if isinstance(item, pg.AxisItem):
            font = item.style["tickFont"]
            state += [_pen(item.pen()), _pen(item.textPen()), font.toString() if font else None, dict(item.labelStyle), item.label.toHtml()]
            state.append(item.label.font().toString())  # the axis label's family (issue #61)
            state.append(item.style["tickLength"])
            # The room kept for the tick labels and the height and width that follow from it, and
            # the turn of a category axis' labels (issue #58): all decided while painting.
            state += [item.textWidth, item.textHeight, item.minimumHeight(), item.maximumHeight(), item.minimumWidth(), item.maximumWidth()]
            state.append(getattr(item, "label_angle", None))
        elif isinstance(item, pg.PlotCurveItem):
            state.append(_pen(item.opts["pen"]))
        elif isinstance(item, pg.ScatterPlotItem):
            state += [_pen(item.opts["pen"]), item.opts["size"], "paint" in item.__dict__]
        elif isinstance(item, (pg.ErrorBarItem, pg.BarGraphItem)):
            state.append(_pen(item.opts.get("pen")))
        elif isinstance(item, pg.InfiniteLine):
            state.append(_pen(item.pen))
        elif isinstance(item, pg.LabelItem):
            state += [dict(item.opts), item.text, item.item.font().toString()]
        elif isinstance(item, pg.TextItem):
            state.append(item.textItem.font().toString())
        elif isinstance(item, pg.ViewBox):
            state += [_pen(item.border), [tuple(r) for r in item.viewRange()], list(item.state["autoRange"])]
        out[n] = state
    return out


def _settings(**changes):
    from lime_apt.app._plot_export import ExportSettings

    return ExportSettings(**{"width_mm": 100.0, "height_mm": 70.0, "dpi": 150, **changes})


def _png_text_chunks(data: bytes) -> dict[str, str]:
    """iTXt chunks of a PNG, read with the PNG specification, not with the code under test."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, out = 8, {}
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"iTXt":
            keyword, rest = body.split(b"\x00", 1)
            compressed, _method = rest[0], rest[1]
            _language, rest = rest[2:].split(b"\x00", 1)
            _translated, text = rest.split(b"\x00", 1)
            out[keyword.decode("latin-1")] = (zlib.decompress(text) if compressed else text).decode("utf-8")
        pos += 12 + length
    return out


@pytest.mark.parametrize("fmt", ["png", "svg", "pdf"])
@pytest.mark.parametrize("style", ["light", "screen"])
def test_an_export_leaves_the_plot_exactly_as_it_was(tmp_path, fmt, style):
    """Weg A: pens, fonts, visibility, flags, geometry, view range, widget size and theme of the
    original are the same after an export as before (dark theme on screen, so a light export
    switches and sets back the theme)."""
    from lime_apt.app import _plot_common
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        assert _plot_common.get_theme() == _plot_common.DARK
        before = _snapshot(view)
        export_plot(view.entry, tmp_path / "plot", _settings(fmt=fmt, style=style))
        assert _snapshot(view) == before
        assert (tmp_path / f"plot.{fmt}").stat().st_size > 0
    finally:
        _close_widget(view)


@pytest.mark.parametrize("where", ["while restyling", "while rendering", "while embedding"])
def test_an_export_that_fails_still_leaves_the_plot_as_it_was(tmp_path, monkeypatch, where):
    """The same when the export raises halfway: after the size was set, in the final render of
    the scene, or while the metadata are embedded (after rendering). An exception inside an
    item's `paint` is not one of these: Qt catches and reports it itself, the render goes on."""
    from lime_apt.app import _plot_export

    view = _make_view()
    try:
        before = _snapshot(view)

        class Boom(Exception):
            pass

        if where == "while restyling":
            original = _plot_export._set_size

            def failing_set_size(*args, **kwargs):
                original(*args, **kwargs)
                raise Boom

            monkeypatch.setattr(_plot_export, "_set_size", failing_set_size)
        elif where == "while rendering":
            scene = view.plot.scene()
            original_render = type(scene).render

            def failing_render(self, painter, target=None, source=None, *args):
                if target is not None and target.width() > 8:  # not the scratch render of _settle
                    raise Boom
                return original_render(self, painter, target, source, *args)

            monkeypatch.setattr(type(scene), "render", failing_render)
        else:

            def failing_embedding(*args, **kwargs):
                raise Boom

            monkeypatch.setattr(_plot_export, "png_with_text", failing_embedding)
        with pytest.raises(Boom):
            _plot_export.export_plot(view.entry, tmp_path / "plot", _settings(fmt="png"))
        assert _snapshot(view) == before
        assert not (tmp_path / "plot.png").exists()
    finally:
        _close_widget(view)


def test_the_live_preview_leaves_the_plot_as_it_was():
    from PySide6.QtCore import QSize

    from lime_apt.app._plot_export import render_preview

    view = _make_view()
    try:
        before = _snapshot(view)
        image, size = render_preview(view.entry, _settings(), QSize(400, 300))
        assert not image.isNull() and image.width() <= 400 and image.height() <= 300
        assert size.width_mm == pytest.approx(100.0)
        assert _snapshot(view) == before
    finally:
        _close_widget(view)


def _line_thickness_fraction(data: bytes) -> list[float]:
    """Thickness of the horizontal line, as a fraction of the image width, measured in 21 columns:
    the summed darkness of each column (a 1 px black line sums to 1) over the width."""
    from PySide6.QtGui import QImage

    image = QImage.fromData(data, "PNG").convertToFormat(QImage.Format.Format_Grayscale8)
    width, height = image.width(), image.height()
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, image.bytesPerLine())[:, :width]
    darkness = (255.0 - pixels.astype(float)) / 255.0
    columns = np.linspace(0.2 * width, 0.8 * width, 21).astype(int)
    return [float(darkness[:, c].sum()) / width for c in columns]


def test_a_one_point_line_is_as_thick_relative_to_the_width_at_150_and_600_dpi():
    """Line widths are set in pt and converted with the DPI (pyqtgraph's pens are cosmetic): a
    1 pt line is 1/72 in thick at any resolution, here relative to a 100 mm wide image. Measured
    in 21 columns each; the spread across columns of one image is far below the 5 % allowed."""
    from lime_apt.app._plot_export import render_plot

    view = _make_view(line_only=True)
    try:
        expected = (25.4 / 72.0) / 100.0  # 1 pt over 100 mm
        results = {}
        for dpi in (150, 600):
            rendered = render_plot(view.entry, _settings(dpi=dpi, line_width_pt=1.0))
            assert rendered.pixels[0] == round(100 / 25.4 * dpi)
            fractions = _line_thickness_fraction(rendered.data)
            assert np.std(fractions) / np.mean(fractions) < 0.01
            results[dpi] = float(np.mean(fractions))
        assert results[600] == pytest.approx(results[150], rel=0.05)
        assert results[150] == pytest.approx(expected, rel=0.05)
        assert results[600] == pytest.approx(expected, rel=0.05)
        thick = float(np.mean(_line_thickness_fraction(render_plot(view.entry, _settings(dpi=300, line_width_pt=2.0)).data)))
        assert thick == pytest.approx(2 * expected, rel=0.05)
    finally:
        _close_widget(view)


def _dataset_with_source(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos

    epos_path = tmp_path / "sample.epos"
    make_epos_file(epos_path, [1, 2, 1, 3], seed=0)
    rrng_path = tmp_path / "sample.rrng"
    rrng_path.write_text("[Ions]\nNumber=1\nIon1=Fe\n[Ranges]\nNumber=1\nRange1=55.0000 57.0000 Vol:0.01177 Fe:1 Color:FF0000\n")
    return Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None, source=describe_source(epos_path, rrng_path)), rrng_path


def test_the_parameters_are_embedded_in_png_svg_and_pdf_and_written_beside_them(tmp_path):
    """Read back with readers independent of the writing code: the PNG's iTXt chunk by the PNG
    specification, the SVG's <metadata> with an XML parser, the PDF's document information
    (Subject) with Qt's PDF reader (pdfium). All three carry the same text, which is also the
    parameters file beside the export."""
    import hashlib

    from PySide6.QtPdf import QPdfDocument

    from lime_apt.app._plot_export import PNG_KEYWORD, export_plot

    view = _make_view()
    try:
        dataset, rrng_path = _dataset_with_source(tmp_path)
        view._dataset = dataset
        from lime_apt.app._shown_result import result_shown

        result_shown(view)  # the plot shows a result of this dataset (issue #137)
        texts = {}
        for fmt in ("png", "svg", "pdf"):
            written = export_plot(view.entry, tmp_path / f"plot_{fmt}", _settings(fmt=fmt, write_metadata_file=True))
            assert [p.name for p in written] == [f"plot_{fmt}.{fmt}", f"plot_{fmt}.txt"]
            data = written[0].read_bytes()
            if fmt == "png":
                texts[fmt] = _png_text_chunks(data)[PNG_KEYWORD]
            elif fmt == "svg":
                root = ET.fromstring(data)
                texts[fmt] = root.find(f"{SVG_NS}metadata").text
                assert root.find(f"{SVG_NS}title").text == "Test view: Test plot"
            else:
                document = QPdfDocument()
                assert document.load(str(written[0])) == QPdfDocument.Error.None_
                texts[fmt] = document.metaData(QPdfDocument.MetaDataField.Subject)
                assert document.metaData(QPdfDocument.MetaDataField.Title) == "Test view: Test plot"
                assert document.metaData(QPdfDocument.MetaDataField.Creator).startswith("LIME ")
                assert document.pagePointSize(0).width() == pytest.approx(100 / 25.4 * 72, abs=0.5)
                document.close()
            beside = written[1].read_text(encoding="utf-8")
            assert texts[fmt].replace("\r\n", "\n") == beside
        for fmt, text in texts.items():
            text = text.replace("\r\n", "\n")
            assert "[LIME]" in text and re.search(r"^version = \S+", text, re.MULTILINE)
            assert re.search(r"^commit = \S+", text, re.MULTILINE)
            assert "view = Test view" in text and "plot = Test plot" in text
            assert "Bin width [Da] = 0.1" in text and "Mode = Counts" in text and "Range = [0, 500]" in text
            assert "name = sample.epos" in text and "ions = 7" in text
            assert re.search(r"^size \[bytes\] = \d+", text, re.MULTILINE) and re.search(r"^modified = \d{4}-", text, re.MULTILINE)
            assert "name = sample.rrng" in text
            assert f"SHA-256 = {hashlib.sha256(rrng_path.read_bytes()).hexdigest()}" in text
            assert f"format = \"{fmt}\"" not in text and f"format = {fmt}" in text
            assert "line width [pt] = 1.0" in text and "font size [pt] = 9" in text
            assert "color scale = linear" in text
            assert re.search(r"^color range = \[0(\.0)?, 15(\.0)?\]", text, re.MULTILINE)
            assert re.search(r"^x range = \[", text, re.MULTILINE)
            assert ("resolution [dpi] = 150" in text) == (fmt == "png")
    finally:
        _close_widget(view)


def test_svg_strokes_are_ordinary_strokes_of_the_right_physical_width(tmp_path):
    """Qt writes cosmetic pens as `vector-effect="non-scaling-stroke"` (width in screen units,
    ignored by some programs); the export rewrites them. The curve, 1 pt wide, has a stroke
    width that is 1 pt in the SVG's physical size (viewBox units times width in mm)."""
    from lime_apt.app._plot_export import export_plot

    view = _make_view(line_only=True)
    try:
        path = export_plot(view.entry, tmp_path / "line", _settings(fmt="svg", line_width_pt=1.0))[0]
        text = path.read_text(encoding="utf-8")
        assert "non-scaling-stroke" not in text
        root = ET.fromstring(text)
        assert root.get("width") == "100.000mm" and root.get("height") == "70.000mm"
        view_box_width = float(root.get("viewBox").split()[2])
        mm_per_unit = 100.0 / view_box_width
        widths = []
        for group in root.iter(f"{SVG_NS}g"):
            if group.get("stroke") == "#000000" and any(child.tag in (f"{SVG_NS}polyline", f"{SVG_NS}path") for child in group):
                widths.append(float(group.get("stroke-width")) * mm_per_unit)
        assert widths, "the curve's stroke was not found"
        assert max(widths) == pytest.approx(25.4 / 72.0, rel=0.02)
    finally:
        _close_widget(view)


def test_without_the_parameters_file_only_the_image_is_written(tmp_path):
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        written = export_plot(view.entry, tmp_path / "plot.whatever", _settings(write_metadata_file=False))
        assert [p.name for p in written] == ["plot.png"]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["plot.png"]
    finally:
        _close_widget(view)


def test_export_settings_are_remembered():
    from lime_apt.app._plot_export import ExportSettings

    assert ExportSettings.load() == ExportSettings()
    chosen = ExportSettings(
        width_mm=88.0, height_mm=61.5, dpi=600, line_width_pt=0.5, font_size_pt=7, font_family="Arial", fmt="pdf",
        style="screen", write_metadata_file=False,
    )  # fmt: skip
    chosen.save()
    assert ExportSettings.load() == chosen


def test_a_light_export_restyles_only_the_exported_view():
    """The light style restyles the one view whose plot is exported (its `_apply_theme`, then
    back), not every open view as a theme switch would."""
    from lime_apt.app._plot_export import render_plot

    view, other = _make_view(), _make_view()
    try:
        calls_view, calls_other = view.theme_calls, other.theme_calls
        render_plot(view.entry, _settings(style="light"))
        assert view.theme_calls == calls_view + 2
        assert other.theme_calls == calls_other
    finally:
        _close_widget(view)
        _close_widget(other)


def test_a_view_that_is_computing_is_not_exported(tmp_path):
    """While a view's worker runs (or a stale result is shown) the plot does not match its
    controls, so the export refuses rather than record parameters that do not describe it."""
    from PySide6.QtCore import QThread

    from lime_apt.app._plot_export import export_plot

    view = _make_view()

    class Waiting(QThread):
        def run(self):
            self.msleep(300)

    worker = Waiting(view)
    try:
        worker.start()
        assert view.entry.busy_reason() == "The plot is being computed."
        with pytest.raises(RuntimeError, match="being computed"):
            export_plot(view.entry, tmp_path / "plot", _settings())
        worker.wait()
        assert view.entry.busy_reason() is None
    finally:
        worker.wait()
        _close_widget(view)


def test_a_log_count_color_scale_is_recorded_in_counts_not_in_log10(tmp_path):
    """A count map's bar works in log10 (`ColorLevelsControl`, LOG_COUNTS); the export records its
    range in counts, with the kind of scale and whether it is automatic."""
    from lime_apt.app._color_levels_common import ColorLevelsControl
    from lime_apt.app._plot_export import ExportSettings, plot_metadata

    view = _make_view()
    try:
        control = ColorLevelsControl(view.bar, view)
        control.set_auto_levels(0.0, 3.0)  # 1 to 1000 counts
        section = plot_metadata(view.entry, ExportSettings())["Plot"]
        assert section["color scale"] == "logarithmic, in counts"
        assert section["color range"] == [1.0, 1000.0]
        assert section["color range set"].startswith("auto")
    finally:
        _close_widget(view)


def test_a_plot_with_a_square_plot_area_keeps_the_frame_and_records_the_area_it_occupies(tmp_path):
    """A square plot is fitted into the frame set (issue #83; its height used to follow from the
    width): the page has the width and height asked for, and the parameters record them and the
    area the figure occupies, which fills the frame in one direction."""
    from lime_apt.app._plot_export import export_plot, register_plot, render_plot

    view = _make_view()
    try:
        square = register_plot(view, view.plot, "Square plot", square=True, button=False)
        settings = _settings(width_mm=100.0, height_mm=40.0, write_metadata_file=True)
        rendered = render_plot(square, settings, measure_only=True)
        assert (rendered.width_mm, rendered.height_mm) == pytest.approx((100.0, 40.0))
        occupied_w, occupied_h = rendered.occupied_mm
        assert occupied_h == pytest.approx(40.0, abs=0.2) and occupied_w < 100.0 - 20
        text = export_plot(square, tmp_path / "square", settings)[1].read_text(encoding="utf-8")
        assert "height [mm] = 40.0" in text
        assert f"occupied width [mm] = {round(occupied_w, 2)}" in text
    finally:
        _close_widget(view)


def test_the_parameters_describe_the_exported_picture_not_the_screen(tmp_path):
    """A light export of a dark screen: what depends on the theme (here the view's colormap,
    which follows the theme like the Saxey and field views' default) is recorded as exported,
    because the parameters are taken while the plot is restyled, not after it is set back."""
    from lime_apt.app import _plot_common
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        assert _plot_common.get_theme() == _plot_common.DARK
        text = export_plot(view.entry, tmp_path / "light", _settings(style="light", write_metadata_file=True))[1].read_text(encoding="utf-8")
        assert "colormap = magma" in text and "theme = light" in text
        text = export_plot(view.entry, tmp_path / "screen", _settings(style="screen", write_metadata_file=True))[1].read_text(encoding="utf-8")
        assert "colormap = viridis" in text and "theme = dark" in text
        assert view.bar.colorMap().name == "viridis"
    finally:
        _close_widget(view)


def test_maps_are_embedded_without_loss_in_pdf_and_svg(tmp_path):
    """Qt's PDF engine embeds an image as JPEG (lossy) whenever that is smaller; for a map that
    alters the colors, i.e. the data shown. The export asks for lossless images
    (`QPainter.RenderHint.LosslessImageRendering`): no DCTDecode stream in the PDF, and the SVG
    embeds its images as PNG. Found on the field map of a measured dataset, whose empty bins came out
    in several grays."""
    from lime_apt.app._plot_export import export_plot

    view = _make_view()
    try:
        view.image.setImage(np.random.default_rng(0).random((64, 64)))
        pdf = export_plot(view.entry, tmp_path / "map", _settings(fmt="pdf"))[0].read_bytes()
        filters = set(re.findall(rb"/Filter\s*/(\w+)", pdf))
        assert b"DCTDecode" not in filters and b"FlateDecode" in filters
        svg = export_plot(view.entry, tmp_path / "map", _settings(fmt="svg"))[0].read_text(encoding="utf-8")
        kinds = set(re.findall(r'href="data:image/(\w+)', svg))
        assert kinds == {"png"}
    finally:
        _close_widget(view)


def test_ticks_point_outward_on_screen_and_in_an_export(tmp_path):
    """Every axis's ticks point away from the plot (toward the tick labels), so they do not reach
    into bars, curves or maps; the color bar's too, so they do not cover its colors. On screen as
    soon as a view styles its plot (`restyle_view`, issue #78; pyqtgraph draws them inward), in an
    export also on an axis that was never styled -- and that one is set back afterwards."""
    import pyqtgraph as pg

    from lime_apt.app._plot_common import restyle_axes, restyle_view
    from lime_apt.app._plot_export import render_plot

    view = _make_view()  # styles its plot with `restyle_view`, not its color bar
    try:
        item = view.plot.getPlotItem()
        axes = [i for i in [item, *_descendants(item)] if isinstance(i, pg.AxisItem) and i.isVisible()]
        assert len(axes) >= 3  # left, bottom and the color bar's
        bar_axis = view.bar.getAxis("right")  # the scale; its other three sides draw the frame
        assert bar_axis in axes
        assert all(a.style["tickLength"] > 0 for a in axes if a.parentItem() is item)  # styled: outward
        assert bar_axis.style["tickLength"] < 0  # pyqtgraph's own: inward
        axes = [a for a in axes if a.parentItem() is item or a is bar_axis]
        on_screen = [a.style["tickLength"] for a in axes]
        seen = []

        def describe(*_size):
            seen.extend(a.style["tickLength"] for a in axes)
            return {}

        render_plot(view.entry, _settings(), describe=describe)
        assert seen and all(length > 0 for length in seen), seen
        assert [a.style["tickLength"] for a in axes] == on_screen
        assert "generateDrawSpecs" not in bar_axis.__dict__  # the export's drawing set back
        restyle_axes(view.bar)  # as every view does with its color bar
        assert bar_axis.style["tickLength"] > 0
        restyle_view(view.plot)  # again: changes nothing
        assert [a.style["tickLength"] for a in axes] == [abs(length) for length in on_screen]
    finally:
        _close_widget(view)
