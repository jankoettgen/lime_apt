"""Category axes with species names (issue #58): the succession and co-evaporation matrices.

Where the names no longer fit side by side under a matrix, they are turned by 45 degrees, with
even less room by 90; the axis reserves the height for that, so nothing is cut off, and no name
is left out. On screen and in an export (#27), which sets the turn and the axis height back.

The boxes the tests check are the text rectangles as drawn, turned with the label: two turned
names stand side by side like slanted bars, and their upright bounding boxes would overlap
although the text does not.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from gui_helpers import show_at
from synthetic import EPOS_DTYPE
from test_app import _close_widget, _settle_layout, _wait_for_worker, _wait_until_idle
from test_plot_export import snapshot_of

pytest.importorskip("PySide6")

# Ten molecular species with names of five to six characters, as in a chalcogenide dataset.
SPECIES = [
    ("Sb2Te3", {"Sb": 2, "Te": 3}),
    ("Sb3Te4", {"Sb": 3, "Te": 4}),
    ("Sb2Te2", {"Sb": 2, "Te": 2}),
    ("SbTe2", {"Sb": 1, "Te": 2}),
    ("Sb3Te2", {"Sb": 3, "Te": 2}),
    ("Sb4Te3", {"Sb": 4, "Te": 3}),
    ("Sb3Te3", {"Sb": 3, "Te": 3}),
    ("Sb2Te", {"Sb": 2, "Te": 1}),
    ("SbTe3", {"Sb": 1, "Te": 3}),
    ("Sb4Te5", {"Sb": 4, "Te": 5}),
]
MASSES = [100.0 + 20.0 * i for i in range(len(SPECIES))]

NARROW = (620, 640)
WIDE = (1460, 860)


def _rrng() -> str:
    # [Ions] declares the elements the ranges are made of (here Sb and Te), not the species: the
    # species names come from each range's composition (Sb2Te3, ...).
    elements = sorted({element for _name, parts in SPECIES for element in parts})
    lines = ["[Ions]", f"Number={len(elements)}"]
    lines += [f"Ion{i + 1}={element}" for i, element in enumerate(elements)]
    lines += ["", "[Ranges]", f"Number={len(SPECIES)}"]
    for i, ((_name, parts), mass) in enumerate(zip(SPECIES, MASSES, strict=True)):
        composition = " ".join(f"{element}:{count}" for element, count in parts.items())
        lines.append(f"Range{i + 1}={mass - 0.5:.4f} {mass + 0.5:.4f} Vol:0.01 {composition} Color:{(i * 0x151515) % 0xFFFFFF:06X}")
    return "\n".join(lines) + "\n"


def _write_epos(path, n_events=20000, seed=0) -> None:
    """60 % single events, 40 % events of two ions; every ion one of the ten species at random."""
    rng = np.random.default_rng(seed)
    sizes = np.where(rng.random(n_events) < 0.6, 1, 2)
    n_ions = int(sizes.sum())
    records = np.zeros(n_ions, dtype=EPOS_DTYPE)
    records["m_n"] = np.asarray(MASSES)[rng.integers(0, len(SPECIES), n_ions)]
    radius = 30 * np.sqrt(rng.random(n_ions))
    phi = 2 * np.pi * rng.random(n_ions)
    records["det_x"], records["det_y"] = radius * np.cos(phi), radius * np.sin(phi)
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    records["ipp"][first] = sizes
    records["pslep"][first] = rng.geometric(0.02, n_events)
    records.tofile(path)


def _dataset(tmp_path):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos_path = tmp_path / "categories.epos"
    rrng_path = tmp_path / "categories.rrng"
    _write_epos(epos_path)
    rrng_path.write_text(_rrng())
    return Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=read_rrng(rrng_path))


def _view(kind: str, tmp_path, size):
    """(app, view, plot widget) with the dataset computed and the layout settled at `size`."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    if kind == "succession":
        from lime_apt.app.succession_view import SuccessionView

        view = SuccessionView()
        view._min_singles_spin.setValue(100)
    else:
        from lime_apt.app.coevaporation_view import CoevaporationView

        view = CoevaporationView()
    show_at(view, *size)
    view.set_dataset(_dataset(tmp_path))
    if kind == "succession":
        _wait_until_idle(app, view)
    else:
        _wait_for_worker(app, view)
    plot = view._matrix_plot
    _settle_layout(plot, plot)
    return app, view, plot


def _rendered(plot) -> None:
    """Paint the plot until every axis has laid out its labels for the size it has now.

    One `grab()` is not enough where the plot has not been painted by the event loop before (a
    window whose compositor has not asked for a frame yet, as under Wayland): a category axis
    decides the turn of its names while painting, and grows to the height they need in the pass
    after. Painted until the turn and the sizes of both axes stay the same for three passes."""
    from PySide6.QtWidgets import QApplication

    def state():
        return tuple(
            (getattr(axis, "label_angle", None), round(axis.width(), 1), round(axis.height(), 1))
            for axis in (plot.getAxis("bottom"), plot.getAxis("left"))
        )

    previous, unchanged = None, 0
    for _ in range(40):
        plot.grab()
        QApplication.processEvents()
        current = state()
        unchanged = unchanged + 1 if current == previous else 0
        previous = current
        if unchanged >= 3:
            return


def _label_polygons(axis):
    """The text rectangle of every label the axis draws, in the axis' coordinates, turned as
    drawn. From the axis' own record of its labels where it keeps one; otherwise (pyqtgraph's
    plain axis) from its draw specs, upright, with the full height of the font."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QFontMetricsF, QImage, QPainter, QPolygonF

    polygons = getattr(axis, "label_polygons", None)
    if polygons is not None:
        return list(polygons)
    image = QImage(4, 4, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        if axis.style["tickFont"] is not None:
            painter.setFont(axis.style["tickFont"])
        specs = axis.generateDrawSpecs(painter)
        metrics = QFontMetricsF(painter.font())
    finally:
        painter.end()
    out = []
    for rect, _flags, text in specs[2]:
        width, height = metrics.horizontalAdvance(text), metrics.height()
        center = rect.center()
        out.append(QPolygonF(QRectF(center.x() - width / 2, center.y() - height / 2, width, height)))
    return out


def _overlap_area(a, b) -> float:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainterPath

    path_a, path_b = QPainterPath(), QPainterPath()
    path_a.addPolygon(a)
    path_a.closeSubpath()
    path_b.addPolygon(b)
    path_b.closeSubpath()
    path_a.setFillRule(Qt.FillRule.WindingFill)
    overlap = path_a.intersected(path_b).boundingRect()
    return 0.0 if overlap.isEmpty() else overlap.width() * overlap.height()


def _check_labels(plot, name: str) -> tuple:
    """Every name of the axis drawn once, no two overlapping, all inside the plot widget and
    inside the area the axis draws in (its clip rectangle), none reaching into the ViewBox.
    Returns (axis, polygons)."""
    axis = plot.getAxis(name)
    names = [text for _value, text in axis._tickLevels[0]]
    polygons = _label_polygons(axis)
    assert len(polygons) == len(names), f"{name}: {len(polygons)} of {len(names)} names drawn"
    for (i, a), (j, b) in itertools.combinations(enumerate(polygons), 2):
        assert _overlap_area(a, b) < 0.5, f"{name}: the names {names[i]!r} and {names[j]!r} overlap"
    widget_rect = plot.rect()
    clip = axis.boundingRect()
    view_box = plot.getViewBox().sceneBoundingRect()
    for text, polygon in zip(names, polygons, strict=True):
        box = polygon.boundingRect()
        assert clip.adjusted(-0.5, -0.5, 0.5, 0.5).contains(box), f"{name}: {text!r} is cut off by the axis"
        in_scene = axis.mapToScene(polygon).boundingRect()
        in_widget = plot.mapFromScene(in_scene).boundingRect()
        assert widget_rect.adjusted(-1, -1, 1, 1).contains(in_widget), f"{name}: {text!r} lies outside the widget"
        if name == "bottom":
            assert in_scene.top() >= view_box.bottom() - 0.5, f"{text!r} reaches into the matrix"
        else:
            assert in_scene.right() <= view_box.left() + 0.5, f"{text!r} reaches into the matrix"
    return axis, polygons


@pytest.mark.parametrize("kind", ["succession", "coevaporation"])
def test_in_a_narrow_view_the_names_below_the_matrix_turn_and_none_overlaps_or_is_left_out(tmp_path, kind):
    _app, view, plot = _view(kind, tmp_path, NARROW)
    try:
        _rendered(plot)
        axis, _polygons = _check_labels(plot, "bottom")
        assert getattr(axis, "label_angle", 0) in (45, 90)
        _check_labels(plot, "left")
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", ["succession", "coevaporation"])
def test_in_a_wide_view_the_names_stay_horizontal(tmp_path, kind):
    _app, view, plot = _view(kind, tmp_path, WIDE)
    try:
        _rendered(plot)
        axis, polygons = _check_labels(plot, "bottom")
        assert getattr(axis, "label_angle", 0) == 0
        assert all(abs(p.boundingRect().height() - polygons[0].boundingRect().height()) < 0.5 for p in polygons)
        assert polygons[0].boundingRect().width() > polygons[0].boundingRect().height()  # upright text
        _check_labels(plot, "left")
    finally:
        _close_widget(view)


def test_the_turn_follows_the_room_and_the_axis_height_with_it(tmp_path):
    """Narrow, then wide, then narrow again in one view: the names turn and turn back, and the
    axis is taller for turned names than for horizontal ones."""
    from PySide6.QtWidgets import QApplication

    app, view, plot = _view("succession", tmp_path, NARROW)
    try:
        heights = {}
        for size in (NARROW, WIDE, NARROW):
            view.resize(*size)
            app.processEvents()
            _settle_layout(plot, plot)
            _rendered(plot)
            _settle_layout(plot, plot)
            _rendered(plot)
            axis, _polygons = _check_labels(plot, "bottom")
            heights.setdefault(axis.label_angle, set()).add(round(axis.height()))
        assert 0 in heights and (45 in heights or 90 in heights)
        turned = max(h for angle, hs in heights.items() if angle for h in hs)
        assert turned > max(heights[0])
        assert QApplication.instance() is app
    finally:
        _close_widget(view)


def test_an_export_turns_the_names_where_its_frame_is_narrow_and_sets_turn_and_height_back(tmp_path):
    """A matrix wide enough for horizontal names on screen, exported at the dialog's default
    size (120 x 90 mm, 9 pt), where they do not fit side by side: the export draws them turned,
    every one and none overlapping, and afterwards the axis has its turn and its height from
    before (`snapshot_of`, which records both)."""
    from lime_apt.app._plot_export import ExportSettings, export_plot, exportable_plots

    _app, view, plot = _view("succession", tmp_path, WIDE)
    try:
        _rendered(plot)
        axis = plot.getAxis("bottom")
        assert axis.label_angle == 0
        entry = next(e for e in exportable_plots(view) if e.title == "Successor matrix")
        root = entry.item
        before = snapshot_of(entry.widget, root)
        drawn = []
        original = type(axis).drawPicture

        def recording(painter, *specs):
            drawn.append((axis.label_angle, list(axis.label_polygons)))
            return original(axis, painter, *specs)

        axis.drawPicture = recording
        try:
            export_plot(entry, tmp_path / "matrix", ExportSettings(width_mm=120.0, height_mm=90.0, dpi=150, font_size_pt=9, write_metadata_file=False))
        finally:
            del axis.drawPicture
        turned = [polygons for angle, polygons in drawn if angle in (45, 90)]
        assert turned, [angle for angle, _polygons in drawn]
        for polygons in turned:
            assert len(polygons) == len(axis._tickLevels[0])
            for a, b in itertools.combinations(polygons, 2):
                assert _overlap_area(a, b) < 0.5
        assert snapshot_of(entry.widget, root) == before
        assert axis.label_angle == 0
    finally:
        _close_widget(view)


def test_the_matrix_is_squared_again_when_its_axis_grows_while_it_is_painted(tmp_path, monkeypatch):
    """A category axis grows to the height its turned names need while it is painted, and the
    ViewBox beside it shrinks without the plot widget being resized. Nothing squared the plot
    again then: it stayed non-square, below the room every name needs, and the names of the left
    axis overlapped (narrow succession matrix under Wayland, where the first frame comes late).
    Here the names are not laid out until the plot has settled -- as before a first paint -- and
    then the plot is painted: it must end up square with the side its names need."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import CategoryAxisItem

    monkeypatch.setattr(CategoryAxisItem, "_layout_labels", lambda *_args: None)
    _app, view, plot = _view("succession", tmp_path, NARROW)
    try:
        axis = plot.getAxis("bottom")
        before = axis.height()
        monkeypatch.undo()  # the names are laid out from the next paint on
        axis.picture = None
        _rendered(plot)
        grown = axis.height()
        assert axis.label_angle in (45, 90) and grown > before + 15, (before, grown)
        for _ in range(3):
            _settle_layout(plot, plot)
            QApplication.processEvents()
        assert abs(axis.height() - grown) < 1
        box = plot.getViewBox().geometry()
        assert abs(box.width() - box.height()) <= 3, box
        assert min(box.width(), box.height()) >= plot._min_side - 1, (box, plot._min_side)
        _rendered(plot)
        _check_labels(plot, "bottom")
        _check_labels(plot, "left")
    finally:
        _close_widget(view)
