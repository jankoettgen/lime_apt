"""Plot export of a 3D view (issue #27): the 3D PME view's image, cropped to its content, its
axis cross drawn with the export's line width, the axis labels beside the sample, and its color
bar at the export's font size."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import make_epos_file
from test_app import _close_widget

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

RRNG = """[Ions]
Number=1
Ion1=Al
[Ranges]
Number=1
Range1=1.0000 200.0000 Vol:0.01661 Al:1 Color:FF0000
"""


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pump_until_idle(app, seconds=60.0):
    import time

    from lime_apt.app import _busy

    deadline = time.monotonic() + seconds
    quiet = 0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
        quiet = quiet + 1 if _busy._count == 0 else 0
        if quiet >= 20:
            return
    raise AssertionError("background work did not finish")


def _pme_view(tmp_path, stretch=(1.0, 1.0, 1.0), bin_nm=8.0):
    """The 3D PME view, shown, on a synthetic dataset whose ions fill a 100 x 100 x 200 nm box,
    stretched by `stretch` along x, y and z, at voxels of `bin_nm` (8 nm: ~30 ions per voxel, so
    the volume is a solid block, not a few scattered voxels)."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.pme_volume_view import PmeVolumeView
    from lime_apt.io.epos import EPOS_DTYPE, read_epos
    from lime_apt.io.rrng import read_rrng

    app = _app()
    rng = np.random.default_rng(3)
    make_epos_file(tmp_path / "v.epos", rng.choice([1, 2, 3], size=60000, p=[0.5, 0.3, 0.2]), seed=3)
    if stretch != (1.0, 1.0, 1.0):
        records = np.fromfile(tmp_path / "v.epos", dtype=EPOS_DTYPE)
        for field, factor in zip("xyz", stretch, strict=True):
            records[field] *= factor
        records.tofile(tmp_path / "v.epos")
    (tmp_path / "v.rrng").write_text(RRNG)
    view = PmeVolumeView()
    view._bin_size_spin.setValue(bin_nm)
    view.resize(1200, 900)
    view.show()
    view.set_dataset(Dataset(name="v.epos", epos=read_epos(tmp_path / "v.epos"), ranges=read_rrng(tmp_path / "v.rrng")))
    _pump_until_idle(app)
    return view


def _gl_entry(view):
    from lime_apt.app._plot_export import exportable_plots

    return next(e for e in exportable_plots(view) if e.is_gl)


def _rgb(image) -> np.ndarray:
    """`image` (a QImage) as an (height, width, 3) array of 0-255 RGB."""
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height = image.width(), image.height()
    data = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
    return data.reshape(height, image.bytesPerLine())[:, : 3 * width].reshape(height, width, 3).copy()


def _luminance(rgb: np.ndarray) -> np.ndarray:
    """WCAG relative luminance of sRGB values 0-255."""
    c = rgb.astype(float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def _contrast_with_white(rgb: np.ndarray) -> np.ndarray:
    return 1.05 / (_luminance(rgb) + 0.05)


def _capture_layout(monkeypatch):
    """Records the `_GLLayout` an export paints (the 3D figure's layout, in pt)."""
    from lime_apt.app import _plot_export

    captured = []
    original = _plot_export._GLLayout.paint

    def paint(self, painter, px_per_pt):
        captured.append(self)
        return original(self, painter, px_per_pt)

    monkeypatch.setattr(_plot_export._GLLayout, "paint", paint)
    return captured


@pytest.mark.parametrize("font_pt", [6, 9, 14])
def test_the_color_bar_of_a_3d_export_is_drawn_at_the_set_font_size(tmp_path, font_pt):
    """The color bar beside the 3D image has the export's font size on paper, like every other
    plot: its axes' tick font is set to it and the bar is drawn at scale 1, not squeezed into a
    fixed width (it was: a 88 pt wide bar into 58.5 pt, 9 pt text came out at 6 pt)."""
    import pyqtgraph as pg
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtWidgets import QGraphicsScene

    from lime_apt.app._plot_export import ExportSettings, render_plot

    view = _pme_view(tmp_path)
    try:
        entry = _gl_entry(view)
        bar = entry.item
        axes = [i for i in bar.childItems() if isinstance(i, pg.AxisItem)] + [
            i for a in bar.childItems() for i in a.childItems() if isinstance(i, pg.AxisItem)
        ]
        scene = bar.scene()
        calls = []

        def spy(painter, target, source, mode=Qt.AspectRatioMode.KeepAspectRatio):
            fonts = [a.style["tickFont"].pixelSize() for a in axes if a.isVisible() and a.style["tickFont"] is not None]
            calls.append((QRectF(target), QRectF(source), fonts))
            QGraphicsScene.render(scene, painter, target, source, mode)

        scene.render = spy
        try:
            render_plot(entry, ExportSettings(width_mm=120, height_mm=90, dpi=150, font_size_pt=font_pt, style="light"))
        finally:
            del scene.render
        target, source, fonts = [c for c in calls if c[0].width() > 8][-1]  # not the layout's scratch paints
        assert fonts and all(f == font_pt for f in fonts), fonts
        scale = min(target.width() / source.width(), target.height() / source.height())
        assert font_pt * scale == pytest.approx(font_pt, rel=0.01), f"tick labels at {font_pt * scale:.2f} pt instead of {font_pt} pt"
    finally:
        _close_widget(view)


def test_the_axis_cross_of_a_3d_export_has_the_line_width_and_stands_out_on_a_light_background(tmp_path, monkeypatch):
    """The axis cross is drawn on the exported image with the export's line width, opaque, in
    colors with at least 3:1 contrast to the white background -- not the GL view's faint 1 px
    lines (yellow at 60 % opacity for y: invisible on white). Measured across each line at 15
    points: the pixels in the line's color. Since issue #67 the cross is drawn in the GL scene,
    as rods whose thickness follows the export's line width; the volume is hidden here, so that
    no part of a rod is behind the sample."""
    from PySide6.QtGui import QImage

    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path)
    try:
        view._volume_item.setVisible(False)
        dpi, line_pt = 150, 2.0
        rendered = render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=dpi, line_width_pt=line_pt, style="light"))
        layout = captured[-1]
        rgb = _rgb(QImage.fromData(rendered.data, "PNG"))
        px_per_pt = dpi / 72.0
        expected_px = line_pt * px_per_pt
        assert len(layout.axis_lines) == 3
        for line, color in layout.axis_lines:
            rgb_line = np.array(color.getRgb()[:3])
            assert _contrast_with_white(rgb_line) >= 3.0, f"axis color {tuple(rgb_line)}: {_contrast_with_white(rgb_line):.2f}:1 on white"
            d = np.array([line.dx(), line.dy()])
            d /= np.hypot(*d)
            normal = np.array([-d[1], d[0]])
            widths = []
            for t in np.linspace(0.15, 0.85, 15):
                mid = np.array([line.x1() + t * line.dx(), line.y1() + t * line.dy()]) * px_per_pt
                offsets = np.arange(-12, 12.5, 0.5)
                points = np.rint(mid[None, :] + offsets[:, None] * normal[None, :]).astype(int)
                points[:, 0] = points[:, 0].clip(0, rgb.shape[1] - 1)
                points[:, 1] = points[:, 1].clip(0, rgb.shape[0] - 1)
                # Pixels in the line's own color (opaque, drawn over volume or background alike).
                on_line = np.abs(rgb[points[:, 1], points[:, 0]].astype(int) - rgb_line).max(axis=1) <= 40
                widths.append(0.5 * np.count_nonzero(on_line))
            width = float(np.median(widths))
            assert expected_px - 1.5 <= width <= expected_px + 1.0, f"axis line {tuple(rgb_line)} {width} px wide, expected {expected_px:.1f}"
    finally:
        _close_widget(view)


def _sphere_view(tmp_path, opacity=100):
    """The 3D PME view on a ball of ions (radius 50 nm), with one ion at each corner of a box of
    +-70 nm around it: the bounding box, and with it the axis cross along its edges, stands clear
    of the ball (a corner ion alone is below the minimum occupancy, so not drawn). At the default
    camera (from +x and +z) the y axis runs behind the ball, through the middle of its outline."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.pme_volume_view import PmeVolumeView
    from lime_apt.io.epos import EPOS_DTYPE, read_epos
    from lime_apt.io.rrng import read_rrng

    app = _app()
    rng = np.random.default_rng(5)
    make_epos_file(tmp_path / "s.epos", rng.choice([1, 2, 3], size=60000, p=[0.5, 0.3, 0.2]), seed=5)
    records = np.fromfile(tmp_path / "s.epos", dtype=EPOS_DTYPE)
    n = records.size
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points = direction * (50.0 * rng.random(n) ** (1 / 3))[:, None]
    points[:8] = [[sx, sy, sz] for sx in (-70, 70) for sy in (-70, 70) for sz in (-70, 70)]
    for k, field in enumerate("xyz"):
        records[field] = points[:, k]
    records.tofile(tmp_path / "s.epos")
    (tmp_path / "s.rrng").write_text(RRNG)
    view = PmeVolumeView()
    view._bin_size_spin.setValue(8.0)
    view._opacity_spin.setValue(opacity)
    view.resize(1200, 900)
    view.show()
    view.set_dataset(Dataset(name="s.epos", epos=read_epos(tmp_path / "s.epos"), ranges=read_rrng(tmp_path / "s.rrng")))
    _pump_until_idle(app)
    return view


def test_the_sample_hides_the_part_of_an_axis_behind_it_in_a_3d_export(tmp_path, monkeypatch):
    """Issue #67: the axes were drawn opaque over the image, also where the sample lies in front of
    them. Pixel probe on the y axis, which at the default camera runs behind the ball: along its
    middle (30-70 % of its length, inside the ball's outline) the export shows the sample, not the
    axis color; near its start (outside the outline) it shows the axis color."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from lime_apt.app._gl_volume_common import EXPORT_AXIS_COLORS
    from lime_apt.app._plot_common import LIGHT
    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _sphere_view(tmp_path)
    try:
        dpi = 150
        entry = _gl_entry(view)
        y_line = next(line for line in entry.axis_lines() if line.label.text().startswith("y"))
        start, end = QPointF(y_line.start), QPointF(y_line.end)
        rendered = render_plot(entry, ExportSettings(width_mm=120, height_mm=90, dpi=dpi, line_width_pt=2.0, style="light"))
        layout = captured[-1]
        captured.clear()
        rgb = _rgb(QImage.fromData(rendered.data, "PNG"))
        axis_color = np.array(EXPORT_AXIS_COLORS[LIGHT]["y"])
        px_per_pt = dpi / 72.0

        def pixel(t):
            point = layout._to_page(QPointF(start.x() + t * (end.x() - start.x()), start.y() + t * (end.y() - start.y())))
            return rgb[round(point.y() * px_per_pt), round(point.x() * px_per_pt)].astype(int)

        def is_axis(color):
            return np.abs(color - axis_color).max() <= 40

        behind = [pixel(t) for t in np.linspace(0.3, 0.7, 21)]
        outside = [pixel(t) for t in np.linspace(0.02, 0.1, 5)]
        assert sum(is_axis(c) for c in outside) >= 4, f"the y axis should show outside the ball: {outside}"
        on_top = [tuple(c) for c in behind if is_axis(c)]
        assert not on_top, f"the y axis is drawn over the ball at {len(on_top)} of {len(behind)} points: {on_top[:3]}"
        assert all(np.abs(c - 255).max() > 12 for c in behind), "the ball should be there"
    finally:
        _close_widget(view)


_CAMERAS = {"default": None, "from above": (90, 0), "from the side": (0, 0), "obliquely from below": (-35, 40)}


@pytest.mark.parametrize("camera", list(_CAMERAS))
def test_every_axis_label_of_a_3d_export_lies_inside_the_image(tmp_path, monkeypatch, camera):
    """Issue #67: depending on the camera, labels were cut off. For four camera positions every
    axis label lies wholly inside the 3D image's rectangle on the page (so inside the page and off
    the color bar)."""
    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path)
    try:
        angles = _CAMERAS[camera]
        if angles is not None:
            view._gl_view.setCameraPosition(elevation=angles[0], azimuth=angles[1])
        for _ in range(10):
            _app().processEvents()
        width_mm, height_mm = 120, 90
        render_plot(_gl_entry(view), ExportSettings(width_mm=width_mm, height_mm=height_mm, dpi=150, font_size_pt=9, style="light"))
        layout = captured[-1]
        captured.clear()
        page_w, page_h = width_mm / 25.4 * 72, height_mm / 25.4 * 72
        image = layout.gl_rect.adjusted(-0.01, -0.01, 0.01, 0.01)
        assert {text for text, _ in layout.axis_labels} == {"x (nm)", "y (nm)", "z (nm)"}
        for text, rect in layout.axis_labels:
            assert image.contains(rect), f"{camera}: {text} {rect} not inside the image {layout.gl_rect}"
            assert rect.left() >= 0 and rect.top() >= 0 and rect.right() <= page_w and rect.bottom() <= page_h
            assert not rect.intersects(layout.bar_rect), f"{camera}: {text} on the color bar"
    finally:
        _close_widget(view)


def test_the_axes_on_screen_are_rods_in_the_scene_as_thick_as_the_export_line_width(tmp_path):
    """Issue #67: the screen shows the same axes as the export -- rods in the GL scene, in the
    export's colors, as thick as the export's line width (pt) at the screen's resolution -- and
    no 1 px `GLAxisItem` any more."""
    import pyqtgraph.opengl as gl

    from lime_apt.app._gl_volume_common import EXPORT_AXIS_COLORS
    from lime_apt.app._plot_common import LIGHT, get_theme
    from lime_apt.app._plot_export import ExportSettings

    view = _pme_view(tmp_path)
    try:
        view._volume_item.setVisible(False)
        assert not any(isinstance(item, gl.GLAxisItem) for item in view._gl_view.items)
        line_pt = ExportSettings.load().line_width_pt
        gl_view = view._gl_view
        image = gl_view.grabFramebuffer()
        ratio = image.width() / gl_view.width()
        expected_px = line_pt * gl_view.logicalDpiX() / 72.0 * ratio
        rgb = _rgb(image)
        colors = EXPORT_AXIS_COLORS[LIGHT if get_theme() == LIGHT else "dark"]
        for line in _gl_entry(view).axis_lines():
            axis = line.label.text()[0]
            color = np.array(colors[axis])
            d = np.array([line.end.x() - line.start.x(), line.end.y() - line.start.y()])
            if np.hypot(*d) < 40:
                continue  # an axis seen end-on
            d /= np.hypot(*d)
            normal = np.array([-d[1], d[0]])
            widths = []
            for t in np.linspace(0.2, 0.8, 9):
                mid = np.array([line.start.x() + t * (line.end.x() - line.start.x()), line.start.y() + t * (line.end.y() - line.start.y())]) * ratio
                offsets = np.arange(-10, 10.5, 0.5)
                points = np.rint(mid[None, :] + offsets[:, None] * normal[None, :]).astype(int)
                points[:, 0] = points[:, 0].clip(0, rgb.shape[1] - 1)
                points[:, 1] = points[:, 1].clip(0, rgb.shape[0] - 1)
                widths.append(0.5 * np.count_nonzero(np.abs(rgb[points[:, 1], points[:, 0]].astype(int) - color).max(axis=1) <= 40))
            width = float(np.median(widths))
            assert expected_px - 1.0 <= width <= expected_px + 1.5, f"{axis} axis {width} px on screen, expected {expected_px:.1f}"
    finally:
        _close_widget(view)


def test_a_3d_export_is_cropped_to_its_content(tmp_path, monkeypatch):
    """The 3D image is cut to the bounding box of what is not background (volume, axis cross,
    labels) plus a small margin, not the whole on-screen view with its empty space. Measured in
    the area the figure occupies (it is centered in the frame)."""
    from PySide6.QtGui import QImage

    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path)
    try:
        dpi, font_pt = 150, 9
        rendered = render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=dpi, font_size_pt=font_pt, style="light"))
        occupied = captured[-1].occupied
        px_per_pt = dpi / 72.0
        x0, y0 = round(occupied.left() * px_per_pt), round(occupied.top() * px_per_pt)
        x1, y1 = round(occupied.right() * px_per_pt), round(occupied.bottom() * px_per_pt)
        rgb = _rgb(QImage.fromData(rendered.data, "PNG"))[y0:y1, x0:x1]
        content = np.abs(rgb.astype(int) - 255).max(axis=2) > 12
        rows = np.flatnonzero(content.any(axis=1))
        cols = np.flatnonzero(content.any(axis=0))
        limit = font_pt * dpi / 72.0  # a margin of at most one line of text
        margins = {"left": cols[0], "top": rows[0], "bottom": rgb.shape[0] - 1 - rows[-1]}
        assert all(m <= limit for m in margins.values()), f"empty margins {margins} px, at most {limit:.0f} expected"
    finally:
        _close_widget(view)


def test_the_axis_labels_of_a_3d_export_do_not_lie_on_the_sample(tmp_path, monkeypatch):
    """Each axis label stands beyond its axis's end, where the 3D image shows background, not
    over the volume."""
    from lime_apt.app import _plot_common
    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path)
    try:
        render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=150, font_size_pt=9, style="light"))
        layout = captured[-1]
        background = np.array(_plot_common._THEME_COLORS[_plot_common.LIGHT]["background"][:3])
        image = _rgb(layout.image)
        content = np.abs(image.astype(int) - background).max(axis=2) > 12
        assert content.mean() > 0.05, "the test dataset should show a volume"
        assert {text for text, _ in layout.axis_labels} == {"x (nm)", "y (nm)", "z (nm)"}
        for text, rect in layout.axis_labels:
            region = layout.page_to_image(rect).toAlignedRect()
            x0, y0 = max(region.left(), 0), max(region.top(), 0)
            x1, y1 = min(region.right() + 1, image.shape[1]), min(region.bottom() + 1, image.shape[0])
            covered = content[y0:y1, x0:x1]
            assert covered.size == 0 or covered.mean() <= 0.02, f"{text} lies on the sample ({covered.mean():.0%} of its box)"
    finally:
        _close_widget(view)


def _chroma(rgb: np.ndarray) -> np.ndarray:
    return rgb.max(axis=2).astype(int) - rgb.min(axis=2).astype(int)


def _scale_bar_export(tmp_path, captured, with_bar: bool):
    """A light PNG export of the 3D PME view with the axes off (the scale bar shown) or, with
    `with_bar` False, with the scale bar hidden as well: its pixels and the rectangle (pt) the 3D
    image takes on the page. `captured` is `_capture_layout`'s list; it is emptied again, so no
    layout (and nothing of the deleted view) outlives the export."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage

    from lime_apt.app._plot_export import ExportSettings, render_plot

    tmp_path.mkdir(parents=True, exist_ok=True)
    view = _pme_view(tmp_path)
    try:
        view._show_axes_checkbox.setChecked(False)
        if not with_bar:
            view._scene.scale_bar_bar.hide()
            view._scene.scale_bar_label.hide()
        _app().processEvents()
        rendered = render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=150, font_size_pt=9, style="light"))
        gl_rect = QRectF(captured[-1].gl_rect)
        captured.clear()
        return _rgb(QImage.fromData(rendered.data, "PNG")), gl_rect
    finally:
        _close_widget(view)


def _image_part(rgb: np.ndarray, gl_rect, dpi: float = 150) -> np.ndarray:
    """The part of a PNG export that the 3D image takes (left of the color bar)."""
    px_per_pt = dpi / 72.0
    x0, y0 = max(0, round(gl_rect.left() * px_per_pt)), max(0, round(gl_rect.top() * px_per_pt))
    x1, y1 = round(gl_rect.right() * px_per_pt), round(gl_rect.bottom() * px_per_pt)
    return rgb[y0:y1, x0:x1]


def test_the_scale_bar_label_of_a_3d_export_stands_above_the_bar_without_touching_it(tmp_path, monkeypatch):
    """Issue #66: "20 nm" was drawn on the bar. Found in the PNG: the bar is the row with the
    longest run of dark gray pixels (the foreground, no hue), the label the dark gray pixels just
    above it; at least one row without any of them lies between the two."""
    rgb, gl_rect = _scale_bar_export(tmp_path, _capture_layout(monkeypatch), with_bar=True)
    part = _image_part(rgb, gl_rect)
    dark = (_chroma(part) < 30) & (part.max(axis=2) < 140)
    counts = dark.sum(axis=1)
    bar_row = int(np.argmax(counts))
    assert counts[bar_row] > 15, "no scale bar found"
    bar_rows = np.flatnonzero(counts >= 0.5 * counts[bar_row])
    bar_rows = bar_rows[np.abs(bar_rows - bar_row) <= 10]
    bar_top = int(bar_rows.min())
    columns = np.flatnonzero(dark[bar_row])
    c0, c1 = max(0, columns[0] - 60), columns[-1] + 60
    above = dark[max(0, bar_top - 60) : bar_top, c0:c1].any(axis=1)
    assert above.any(), "no label found above the bar"
    gap_rows = len(above) - 1 - int(np.flatnonzero(above)[-1])
    assert gap_rows >= 1, "the label touches or overlaps the bar"


def test_a_3d_export_keeps_the_sample_where_it_is_with_and_without_the_scale_bar(tmp_path, monkeypatch):
    """Issue #66: the cut used to take in the bar in the view's bottom-left corner, which pushed
    the sample out of the middle. The centroid of the sample (pixels with a hue, left of the color
    bar) lies at the same place with and without the bar, within 2 % of the image's width."""
    captured = _capture_layout(monkeypatch)
    px_per_pt = 150 / 72.0
    centroids = []
    for with_bar in (False, True):
        rgb, gl_rect = _scale_bar_export(tmp_path / str(with_bar), captured, with_bar)
        sample = _chroma(rgb) > 60
        sample[:, round(gl_rect.right() * px_per_pt) :] = False
        rows, cols = np.nonzero(sample)
        assert rows.size > 1000, "the test dataset should show a volume"
        centroids.append((cols.mean(), rows.mean(), gl_rect.width() * px_per_pt))
    (x0, y0, width), (x1, y1, _) = centroids
    assert abs(x1 - x0) <= 0.02 * width and abs(y1 - y0) <= 0.02 * width, centroids


def _recording_painter():
    """A `QPainter` that records each image drawn with a source rectangle, as (target, source),
    to stand in for `QPainter` in `_plot_export`."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QPainter

    drawn = []

    class Recording(QPainter):
        def drawImage(self, *args):
            if len(args) >= 3 and isinstance(args[0], QRectF) and isinstance(args[2], QRectF):
                drawn.append((QRectF(args[0]), QRectF(args[2])))
            return super().drawImage(*args)

    return Recording, drawn


def _line_rect(line):
    from PySide6.QtCore import QPointF, QRectF

    return QRectF(QPointF(line.x1(), line.y1()), QPointF(line.x2(), line.y2())).normalized()


# A slender sample (50 x 50 x 200 nm, upright) in a wide, low frame, and a wide one (250 x 250 x
# 60 nm) in a narrow, high frame: the height binds in the first, the width in the second.
_FRAMES = {
    "slender sample, wide frame": ((0.5, 0.5, 1.0), 8.0, (160.0, 60.0), "height"),
    "wide sample, high frame": ((2.5, 2.5, 0.3), 12.0, (120.0, 200.0), "width"),
}


@pytest.mark.parametrize("case", list(_FRAMES))
def test_a_3d_export_is_fitted_into_width_and_height_without_distortion(tmp_path, monkeypatch, case):
    """Width and height of a 3D export are both the user's: the page has exactly that size, and
    the cut image (with its color bar) is fitted into it without distortion and centered. The
    image is drawn with the aspect ratio of its source pixels; the figure fills the binding side
    of the frame, the color bar spans the image's height, and nothing lies outside the frame --
    the drawn elements stand inside the page, and no content touches the edge of the PNG."""
    from PySide6.QtGui import QImage

    from lime_apt.app import _plot_export
    from lime_apt.app._plot_export import ExportSettings, render_plot

    stretch, bin_nm, (width_mm, height_mm), binding = _FRAMES[case]
    captured = _capture_layout(monkeypatch)
    recording, drawn = _recording_painter()
    monkeypatch.setattr(_plot_export, "QPainter", recording)
    view = _pme_view(tmp_path, stretch, bin_nm)
    try:
        dpi, font_pt = 150, 9
        settings = ExportSettings(width_mm=width_mm, height_mm=height_mm, dpi=dpi, font_size_pt=font_pt, style="light")
        rendered = render_plot(_gl_entry(view), settings)
        layout = captured[-1]
        assert (rendered.width_mm, rendered.height_mm) == pytest.approx((width_mm, height_mm), abs=0.01)
        rgb = _rgb(QImage.fromData(rendered.data, "PNG"))
        px_per_mm = dpi / 25.4
        assert rgb.shape[:2] == (round(height_mm * px_per_mm), round(width_mm * px_per_mm))

        # The image: not distorted (target and source of the same aspect ratio).
        images = [(t, s) for t, s in drawn if s.width() > 8]
        assert len(images) == 1, images
        target, source = images[0]
        assert target.width() / target.height() == pytest.approx(source.width() / source.height(), rel=0.005)

        # Inside the page (pt): the image with its labels and axis lines, the color bar.
        page_w, page_h = width_mm / 25.4 * 72, height_mm / 25.4 * 72
        parts = {"image": layout.gl_rect, "color bar": layout.bar_rect}
        parts.update({text: rect for text, rect in layout.axis_labels})
        parts.update({f"axis line {i}": _line_rect(line) for i, (line, _) in enumerate(layout.axis_lines)})
        for name, part in parts.items():
            inside = part.left() >= -0.01 and part.top() >= -0.01 and part.right() <= page_w + 0.01 and part.bottom() <= page_h + 0.01
            assert inside, f"{name} {part} outside the page {page_w:.1f} x {page_h:.1f} pt"
        # The color bar spans the image's height.
        assert layout.bar_rect.top() == pytest.approx(layout.gl_rect.top(), abs=0.5)
        assert layout.bar_rect.bottom() == pytest.approx(layout.gl_rect.bottom(), abs=0.5)

        # The figure fills the binding side of the frame and is centered along the other one.
        occupied = layout.occupied
        assert occupied.center().x() == pytest.approx(page_w / 2, abs=0.05)
        assert occupied.center().y() == pytest.approx(page_h / 2, abs=0.05)
        if binding == "height":
            assert occupied.height() == pytest.approx(page_h, abs=0.5)
            assert occupied.width() < page_w - 100, "the slender sample should leave room at the sides"
        else:
            assert occupied.width() == pytest.approx(page_w, abs=0.5)
            assert occupied.height() < page_h - 100, "the wide sample should leave room above and below"

        # In the PNG: content (volume, axes, labels, color bar) off every edge, and on the image's
        # side within the cut's margin (half a line of text) of the binding edges. (The bar's own
        # layout leaves room right of its tick labels, so the right edge is not measured.)
        content = np.abs(rgb.astype(int) - 255).max(axis=2) > 12
        rows = np.flatnonzero(content.any(axis=1))
        cols = np.flatnonzero(content.any(axis=0))
        margins = {"left": cols[0], "right": rgb.shape[1] - 1 - cols[-1], "top": rows[0], "bottom": rgb.shape[0] - 1 - rows[-1]}
        assert min(margins.values()) >= 1, f"content touches the frame: {margins}"
        line_px = font_pt * dpi / 72.0
        if binding == "height":
            assert margins["top"] <= line_px and margins["bottom"] <= line_px, margins
            assert margins["left"] > 4 * line_px, margins
        else:
            assert margins["left"] <= line_px, margins
            assert margins["top"] > 4 * line_px and margins["bottom"] > 4 * line_px, margins
    finally:
        _close_widget(view)


def test_the_dialog_and_the_parameters_give_the_area_a_3d_export_occupies(tmp_path, monkeypatch):
    """The height of a 3D export can be set in the dialog; the dialog states the area the fitted
    figure occupies in the frame, and the parameters record it under [Export] next to the page
    size."""
    from lime_apt.app._plot_export import ExportSettings, plot_metadata, render_plot
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path, (0.5, 0.5, 1.0))
    dialog = None
    try:
        entry = _gl_entry(view)
        monkeypatch.setattr(ExportSettings, "load", classmethod(lambda cls: ExportSettings(width_mm=160, height_mm=60, style="light")))
        dialog = PlotExportDialog(entry, view)
        assert dialog._height_spin.isEnabled()
        dialog._height_spin.setValue(70.0)
        dialog.update_preview()
        settings = dialog.settings()
        assert settings.height_mm == 70.0

        def describe(width_mm, height_mm, occupied_mm, gl_image_dpi=None):
            return plot_metadata(entry, settings, (width_mm, height_mm), occupied_mm)

        rendered = render_plot(entry, settings, describe=describe)
        occupied = captured[-1].occupied
        occupied_mm = (occupied.width() / 72 * 25.4, occupied.height() / 72 * 25.4)
        assert occupied_mm[0] < 160 - 20 and occupied_mm[1] == pytest.approx(70, abs=0.5)
        assert rendered.occupied_mm == pytest.approx(occupied_mm, abs=0.01)
        export = rendered.meta["Export"]
        assert (export["width [mm]"], export["height [mm]"]) == (160.0, 70.0)
        assert (export["occupied width [mm]"], export["occupied height [mm]"]) == pytest.approx(occupied_mm, abs=0.01)
        text = dialog._size_label.text()
        assert f"{occupied_mm[0]:.1f} × {occupied_mm[1]:.1f} mm" in text, text
    finally:
        if dialog is not None:
            _close_widget(dialog)
        _close_widget(view)


def _content_columns(data: bytes) -> tuple[int, int, int]:
    """First and last column that is not white in a light PNG, and the image width."""
    from PySide6.QtGui import QImage

    rgb = _rgb(QImage.fromData(data, "PNG"))
    painted = np.flatnonzero((rgb < 245).any(axis=2).any(axis=0))
    return int(painted[0]), int(painted[-1]), rgb.shape[1]


def test_a_3d_export_with_its_color_bar_is_centered_as_it_looks(tmp_path):
    """The color bar's box reaches beyond its labels; that empty strip is left out, so the figure
    -- sample, axis labels, bar and its labels -- has as much room on the left as on the right."""
    from lime_apt.app._plot_export import ExportSettings, render_plot

    view = _pme_view(tmp_path)
    try:
        entry = _gl_entry(view)
        data = render_plot(entry, ExportSettings(width_mm=160, height_mm=60, dpi=150, style="light")).data
        first, last, width = _content_columns(data)
        left, right = first, width - 1 - last
        assert abs(left - right) <= 0.03 * width, (left, right, width)
    finally:
        _close_widget(view)


def test_a_3d_export_says_when_the_frame_is_too_small_for_the_figure(tmp_path, monkeypatch):
    from lime_apt.app._plot_export import ExportSettings, render_plot
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _pme_view(tmp_path)
    dialog = None
    try:
        entry = _gl_entry(view)
        assert not render_plot(entry, ExportSettings(width_mm=120, height_mm=80), measure_only=True).too_small
        tiny = ExportSettings(width_mm=15, height_mm=10, font_size_pt=14, style="light")
        assert render_plot(entry, tiny, measure_only=True).too_small
        monkeypatch.setattr(ExportSettings, "load", classmethod(lambda cls: tiny))
        dialog = PlotExportDialog(entry, view)
        dialog.update_preview()
        assert "too small" in dialog._size_label.text()
        dialog._width_spin.setValue(120.0)
        dialog._height_spin.setValue(80.0)
        dialog._font_spin.setValue(9)
        dialog.update_preview()
        assert "too small" not in dialog._size_label.text()
    finally:
        if dialog is not None:
            _close_widget(dialog)
        _close_widget(view)


def test_the_resolution_of_the_3d_image_is_its_cut_pixels_over_its_width_on_the_page(tmp_path, monkeypatch):
    """Not the whole GL view's pixels over the page width (what the dialog said before): the
    image is cut to the sample and fills only part of the page."""
    from lime_apt.app._plot_export import ExportSettings, plot_metadata, render_plot
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    captured = _capture_layout(monkeypatch)
    view = _pme_view(tmp_path)
    dialog = None
    try:
        entry = _gl_entry(view)
        settings = ExportSettings(width_mm=120, height_mm=80, style="light")

        def describe(width_mm, height_mm, occupied_mm, gl_image_dpi):
            return plot_metadata(entry, settings, (width_mm, height_mm), occupied_mm, gl_image_dpi)

        rendered = render_plot(entry, settings, describe=describe)
        layout = captured[-1]
        framebuffer_px_per_widget_px = entry.gl_view.grabFramebuffer().width() / entry.gl_view.width()
        cut_pixels = layout.crop.width() * framebuffer_px_per_widget_px
        expected = cut_pixels / (layout.gl_rect.width() / 72)
        assert rendered.gl_image_dpi == pytest.approx(expected, rel=1e-6)
        assert rendered.meta["Export"]["3D image resolution [dpi]"] == round(expected)
        whole_view = entry.gl_view.width() * framebuffer_px_per_widget_px / (120 / 25.4)
        assert abs(expected - whole_view) > 1  # the old figure was another number
        monkeypatch.setattr(ExportSettings, "load", classmethod(lambda cls: settings))
        dialog = PlotExportDialog(entry, view)
        dialog.update_preview()
        assert f"about {expected:.0f} dpi" in dialog._size_label.text()
    finally:
        if dialog is not None:
            _close_widget(dialog)
        _close_widget(view)
