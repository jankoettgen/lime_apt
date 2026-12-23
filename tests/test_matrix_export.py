"""Export of the species matrices -- co-evaporation and succession -- at any frame (issue #83).

The page has the width and height set; the matrix is the largest square that fits with its axes,
names and color bar, centered, its cells square. Measured in the file itself: the matrix is filled
with one color for the test, and its extent is read from the PNG and from the PDF rendered with
QtPdf. Every species name lies inside the page, and the plot on screen is the same afterwards.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from synthetic import make_epos_file
from test_app import _close_widget
from test_plot_export import snapshot_of

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

# Ten species with names of several lengths over the whole mass range of `make_epos_file`
# (1-200 Da), so every ion is ranged and the names turn below the matrix.
SPECIES = ["Sb2Te3", "Sb3Te4", "SbTe2", "Sb2Te2", "Te2", "GaSb", "TiO2", "Sb4Te3", "Si", "C"]
RRNG = "[Ions]\nNumber={n}\n{ions}\n[Ranges]\nNumber={n}\n{ranges}\n".format(
    n=len(SPECIES),
    ions="\n".join(f"Ion{i + 1}={name}" for i, name in enumerate(SPECIES)),
    ranges="\n".join(
        f"Range{i + 1}={1 + 19.9 * i:.4f} {1 + 19.9 * (i + 1):.4f} Vol:0.01 {name}:1 Color:FF0000"
        for i, name in enumerate(SPECIES)
    ),
)
# Square, wide, tall: each with room for a line of 9 pt text per name beside the matrix.
FRAMES = [(110.0, 110.0), (180.0, 100.0), (110.0, 170.0)]
DPI = 200
VIEWS = ["coevaporation", "succession"]


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    folder = tmp_path_factory.mktemp("matrix_export")
    rng = np.random.default_rng(3)
    make_epos_file(folder / "d.epos", rng.choice([1, 2], size=20000, p=[0.6, 0.4]), seed=3)
    (folder / "d.rrng").write_text(RRNG)
    return Dataset(
        name="d.epos", epos=read_epos(folder / "d.epos"), ranges=read_rrng(folder / "d.rrng"),
        source=describe_source(folder / "d.epos", folder / "d.rrng"),
    )  # fmt: skip


def _idle(app, seconds=120.0):
    from lime_apt.app import _busy

    deadline = time.monotonic() + seconds
    quiet = 0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
        quiet = quiet + 1 if _busy._count == 0 else 0
        if quiet >= 40:
            return
    raise AssertionError("background work did not finish")


def _view(kind, dataset, *, one_color=True):
    """The view, shown, with its matrix computed; the matrix then (`one_color`) filled with one
    value above the color range, so it is one color in the export (its top color) and its extent
    can be measured. Only for an export as on screen: a light export switches the theme, and the
    view draws its matrix again from its result."""
    app = _app()
    if kind == "coevaporation":
        from lime_apt.app.coevaporation_view import CoevaporationView

        view = CoevaporationView()
    else:
        from lime_apt.app.succession_view import DEFAULT_MIN_SINGLES, SuccessionView

        view = SuccessionView()
        assert DEFAULT_MIN_SINGLES > 100
        view._min_singles_spin.setValue(100)  # every species its own row, not "other"
    view.resize(1400, 950)
    view.show()
    view.set_dataset(dataset)
    _idle(app)
    image = view._matrix_image
    assert image.image is not None and min(image.image.shape) >= len(SPECIES)
    if not one_color:
        return view
    image.setImage(np.full(image.image.shape, 1e12), autoLevels=False)
    if kind == "succession":
        view._grid_item.setVisible(False)  # lines between the cells would cut the measured area
    _idle(app)
    return view


def _entry(view):
    from lime_apt.app._plot_export import exportable_plots

    (entry,) = [e for e in exportable_plots(view) if "matrix" in e.title.lower()]
    return entry


def _pixels(image) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB32)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return raw[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, 2::-1].astype(int)


def _png_pixels(data: bytes) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = QImage.fromData(data, "PNG")
    assert not image.isNull()
    return _pixels(image)


def _pdf_pixels(data: bytes, width_mm: float, height_mm: float) -> np.ndarray:
    """The PDF's page rendered by QtPdf at `DPI`."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QSize
    from PySide6.QtPdf import QPdfDocument

    buffer = QBuffer()
    buffer.setData(QByteArray(data))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    document = QPdfDocument()
    document.load(buffer)
    assert document.pageCount() == 1
    page = document.pagePointSize(0)
    assert page.width() == pytest.approx(width_mm / 25.4 * 72, abs=0.5)
    assert page.height() == pytest.approx(height_mm / 25.4 * 72, abs=0.5)
    size = QSize(round(width_mm / 25.4 * DPI), round(height_mm / 25.4 * DPI))
    pixels = _pixels(document.render(0, size))
    document.close()
    return pixels


def _matrix_extent(pixels: np.ndarray) -> tuple[int, int]:
    """Width and height (px) of the matrix: the most frequent color other than the background
    (the corner), and the columns and rows in which it covers at least half of what its fullest
    column or row has -- the color bar, which has the matrix color only in a short band at its
    end, and the text in the cells do not count."""
    background = pixels[0, 0]
    flat = pixels.reshape(-1, 3)
    other = flat[np.abs(flat - background).sum(axis=1) > 60]
    colors, counts = np.unique(other // 8, axis=0, return_counts=True)
    matrix_color = colors[np.argmax(counts)] * 8 + 4
    mask = np.abs(pixels - matrix_color).sum(axis=2) <= 36
    columns = np.flatnonzero(mask.sum(axis=0) >= 0.5 * mask.sum(axis=0).max())
    rows = np.flatnonzero(mask.sum(axis=1) >= 0.5 * mask.sum(axis=1).max())
    return columns[-1] - columns[0] + 1, rows[-1] - rows[0] + 1


def _content_bounds(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """Left, top, right, bottom (px, right and bottom exclusive) of what differs from the
    background (the corner)."""
    mask = np.abs(pixels - pixels[0, 0]).sum(axis=2) > 60
    columns, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1


def _record_names(monkeypatch, entry) -> list:
    """For each export rendered: the page rectangle and every species name's box on it (device
    units), taken when the plot is rendered onto the page."""
    from lime_apt.app._plot_common import CategoryAxisItem

    plot_item = entry.item
    scene_type = type(plot_item.scene())
    original = scene_type.render
    records = []

    def recording_render(self, painter, target=None, source=None, *args):
        if target is not None and target.width() > 8:  # not the scratch renders that settle the layout
            scale_x, scale_y = target.width() / source.width(), target.height() / source.height()
            boxes = []
            for side in ("bottom", "left"):
                axis = plot_item.getAxis(side)
                assert isinstance(axis, CategoryAxisItem)
                for polygon in axis.label_polygons:
                    box = axis.mapToScene(polygon).boundingRect()
                    boxes.append(
                        (
                            side,
                            target.left() + (box.left() - source.left()) * scale_x,
                            target.top() + (box.top() - source.top()) * scale_y,
                            target.left() + (box.right() - source.left()) * scale_x,
                            target.top() + (box.bottom() - source.top()) * scale_y,
                        )
                    )
            records.append((target, boxes))
        return original(self, painter, target, source, *args)

    monkeypatch.setattr(scene_type, "render", recording_render)
    return records


def _species_count(view) -> int:
    labels = view._matrix_plot.getPlotItem().getAxis("bottom")._tickLevels[0]
    return len(labels)


@pytest.mark.parametrize("frame", FRAMES, ids=["square", "wide", "tall"])
@pytest.mark.parametrize("kind", VIEWS)
def test_the_exported_matrix_is_square_with_every_name_on_the_page(dataset, monkeypatch, kind, frame):
    from lime_apt.app._plot_export import (
        PDF,
        PNG,
        SCREEN_STYLE,
        ExportSettings,
        render_plot,
    )

    width_mm, height_mm = frame
    view = _view(kind, dataset)
    try:
        entry = _entry(view)
        names = _species_count(view)
        assert names >= len(SPECIES)
        records = _record_names(monkeypatch, entry)
        for fmt in (PNG, PDF):
            settings = ExportSettings(width_mm=width_mm, height_mm=height_mm, dpi=DPI, fmt=fmt, style=SCREEN_STYLE)
            rendered = render_plot(entry, settings)
            # The page is the frame set, whatever its shape.
            assert (rendered.width_mm, rendered.height_mm) == pytest.approx((width_mm, height_mm), abs=0.01)
            if fmt == PNG:
                pixels = _png_pixels(rendered.data)
                assert pixels.shape[:2] == (round(height_mm / 25.4 * DPI), round(width_mm / 25.4 * DPI))
            else:
                pixels = _pdf_pixels(rendered.data, width_mm, height_mm)
            w, h = _matrix_extent(pixels)
            assert w / h == pytest.approx(1.0, rel=0.01), f"{fmt}: matrix {w} x {h} px"
            # As large as the frame allows: what is drawn reaches across the page in one direction,
            # and is centered in both.
            left, top, right, bottom = _content_bounds(pixels)
            rows, columns = pixels.shape[:2]
            assert right - left >= 0.97 * columns or bottom - top >= 0.97 * rows, f"{fmt}: content {left, top, right, bottom} on {columns} x {rows}"
            assert (left + right) / 2 == pytest.approx(columns / 2, abs=0.015 * columns)
            assert (top + bottom) / 2 == pytest.approx(rows / 2, abs=0.015 * rows)
            assert not rendered.too_small
            target, boxes = records[-1]
            assert len(boxes) == 2 * names, f"{fmt}: {len(boxes)} names drawn"
            outside = [b for b in boxes if b[1] < target.left() - 0.5 or b[2] < target.top() - 0.5 or b[3] > target.right() + 0.5 or b[4] > target.bottom() + 0.5]
            assert not outside, f"{fmt}: names beyond the page {target}: {outside}"
            assert rendered.occupied_mm is not None
            occupied_w, occupied_h = rendered.occupied_mm
            assert occupied_w <= width_mm + 0.05 and occupied_h <= height_mm + 0.05
            assert occupied_w == pytest.approx(width_mm, abs=0.2) or occupied_h == pytest.approx(height_mm, abs=0.2)
    finally:
        monkeypatch.undo()
        _close_widget(view)


@pytest.mark.parametrize("kind", VIEWS)
def test_a_frame_too_small_for_a_line_per_name_is_reported(dataset, kind):
    """60 mm leave less than a line of 9 pt text per name beside the matrix: the names overlap,
    and the export says the frame is too small; a frame with room does not."""
    from lime_apt.app._plot_export import ExportSettings, render_plot

    view = _view(kind, dataset)
    try:
        entry = _entry(view)
        assert render_plot(entry, ExportSettings(width_mm=60.0, height_mm=60.0), measure_only=True).too_small
        assert not render_plot(entry, ExportSettings(width_mm=110.0, height_mm=110.0), measure_only=True).too_small
        assert render_plot(entry, ExportSettings(width_mm=110.0, height_mm=110.0, font_size_pt=24), measure_only=True).too_small
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", VIEWS)
def test_a_frame_too_small_names_the_smallest_that_fits_at_the_font(dataset, kind):
    """Issue #83: the font keeps its size; a frame too small says which frame would do at it, in
    whole millimetres rounded up. That frame fits; 3 mm less in either direction does not. The
    dialog's size line names it with the font size."""
    import math

    from lime_apt.app._plot_export import ExportSettings, render_plot
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _view(kind, dataset)
    dialog = None
    try:
        entry = _entry(view)
        sizes = {}
        for font in (9, 14):
            small = render_plot(entry, ExportSettings(width_mm=60.0, height_mm=60.0, font_size_pt=font), measure_only=True)
            assert small.too_small and small.min_size_mm is not None
            width, height = (math.ceil(v - 1e-6) for v in small.min_size_mm)
            sizes[font] = (width, height)
            assert width > 60 or height > 60

            def too_small(w, h, font=font):
                return render_plot(entry, ExportSettings(width_mm=w, height_mm=h, font_size_pt=font), measure_only=True).too_small

            assert not too_small(width, height)
            assert not too_small(width + 40, height + 40)
            assert too_small(width - 3, height + 40)
            assert too_small(width + 40, height - 3)
        assert sizes[14][0] > sizes[9][0] and sizes[14][1] > sizes[9][1]  # a larger font needs a larger frame
        assert not render_plot(entry, ExportSettings(width_mm=110.0, height_mm=110.0), measure_only=True).min_size_mm

        dialog = PlotExportDialog(entry, view)
        dialog._width_spin.setValue(60.0)
        dialog._height_spin.setValue(60.0)
        dialog._font_spin.setValue(9)
        dialog.update_preview()
        width, height = sizes[9]
        assert f"needs at least {width} × {height} mm at 9 pt" in dialog._size_label.text()
    finally:
        _close_widget(dialog)
        _close_widget(view)


@pytest.mark.parametrize("kind", VIEWS)
def test_an_export_leaves_the_matrix_on_screen_as_it_was(dataset, kind):
    """Snapshot of the plot (pens, fonts, geometry, view range, ...) and the picture of the view
    on screen, before and after exports at every frame (light, so the theme is switched and set
    back), with the event loop run in between. Two pictures without an export are the same.

    The plot's buttons are hidden: pyqtgraph shows the auto-range button of the co-evaporation
    matrix (which can be zoomed) while the mouse is over the plot, and a pointer that happens to be
    over the new window, or a hover event that arrives late, showed it between the two snapshots,
    with no export involved (issue #87, under Linux). The export does not touch the buttons."""
    from lime_apt.app._plot_export import PDF, PNG, ExportSettings, render_plot

    app = _app()
    view = _view(kind, dataset, one_color=False)
    try:
        entry = _entry(view)
        entry.item.hideButtons()
        before = snapshot_of(view._matrix_plot, entry.item)
        minimum = view._matrix_plot.minimumSize().toTuple()
        picture = view.grab().toImage()
        _idle(app)
        assert view.grab().toImage() == picture  # the measure itself: no change without an export
        for width_mm, height_mm in FRAMES:
            for fmt in (PNG, PDF):
                render_plot(entry, ExportSettings(width_mm=width_mm, height_mm=height_mm, dpi=100, fmt=fmt))
                _idle(app)
        assert view._matrix_plot.minimumSize().toTuple() == minimum
        assert snapshot_of(view._matrix_plot, entry.item) == before
        assert view.grab().toImage() == picture
    finally:
        _close_widget(view)
