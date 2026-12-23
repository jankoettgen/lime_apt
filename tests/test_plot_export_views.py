"""Plot export of the real views (issue #27): every view with a plot registers each of its plots,
implements `plot_parameters()` with serializable values, and an export leaves every plot as it
was. The views are found by scanning `lime_apt.app` for `*View` classes, so a new view is
covered without being added here."""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil

import numpy as np
import pytest
from synthetic import make_epos_file
from test_app import _close_widget
from test_export_font import pdf_font_families
from test_plot_export import snapshot_of

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=3
Range1=10.0000 30.0000 Vol:0.01661 Al:1 Color:FF0000
Range2=40.0000 80.0000 Vol:0.01661 Al:1 Color:FF8800
Range3=100.0000 180.0000 Vol:0.01094 Ni:1 Color:00FF00
"""


def _view_classes() -> list[tuple[str, str]]:
    from PySide6.QtWidgets import QWidget

    import lime_apt.app as app_package

    found = []
    for module_info in pkgutil.iter_modules(app_package.__path__):
        if not module_info.name.endswith("_view"):
            continue
        module = importlib.import_module(f"lime_apt.app.{module_info.name}")
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and name.endswith("View") and issubclass(cls, QWidget):
                found.append((module_info.name, name))
    return sorted(found)


VIEWS = _view_classes()


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dataset(tmp_path):
    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    make_epos_file(tmp_path / "d.epos", rng.choice([1, 2, 3], size=3000, p=[0.6, 0.3, 0.1]), seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    return Dataset(
        name="d.epos",
        epos=read_epos(tmp_path / "d.epos"),
        ranges=read_rrng(tmp_path / "d.rrng"),
        source=describe_source(tmp_path / "d.epos", tmp_path / "d.rrng"),
    )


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


def _built_view(tmp_path, module, name):
    app = _app()
    cls = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)
    view = cls()
    view.resize(1400, 1000)
    view.show()
    if hasattr(view, "set_dataset"):
        view.set_dataset(_dataset(tmp_path))
    _pump_until_idle(app)
    return view


def _plots_in(view) -> list:
    """Every plot the view shows: the PlotItems in its pyqtgraph widgets (color bars aside) and
    its 3D views."""
    import pyqtgraph as pg
    import pyqtgraph.opengl as gl

    plots = []
    for graphics in view.findChildren(pg.GraphicsView):
        for item in graphics.scene().items():
            if isinstance(item, pg.PlotItem) and not isinstance(item, pg.ColorBarItem):
                plots.append(item)
    plots.extend(view.findChildren(gl.GLViewWidget))
    return plots


def _covers(entry, plot) -> bool:
    if entry.is_gl:
        return entry.gl_view is plot
    return entry.item is plot or entry.contains(plot)


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_every_plot_of_every_view_is_registered_with_serializable_parameters(tmp_path, module, name):
    """A view with a plot registers every plot it shows for export and implements
    `plot_parameters()`; the parameters and the whole metadata of every plot are JSON."""
    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )

    view = _built_view(tmp_path, module, name)
    try:
        plots = _plots_in(view)
        entries = exportable_plots(view)
        if not plots:
            assert not entries
            return
        assert callable(getattr(type(view), "plot_parameters", None)), f"{name} has a plot but no plot_parameters()"
        assert isinstance(getattr(type(view), "EXPORT_VIEW_TITLE", None), str)
        missing = [plot for plot in plots if not any(_covers(entry, plot) for entry in entries)]
        assert not missing, f"{name}: plots not registered for export: {missing}"
        parameters = view.plot_parameters()
        assert isinstance(parameters, dict)
        json.dumps(parameters)
        for entry in entries:
            meta = plot_metadata(entry, ExportSettings())
            json.dumps(meta)
            assert meta["Plot"]["view"] == view.EXPORT_VIEW_TITLE
            if not hasattr(view, "set_dataset"):
                # the meta analysis (issue #114) is not a view of one dataset: its parameters name the
                # measurements, and there is no [Dataset] or [Range file] section
                assert meta["Dataset"] == {} and meta["Range file"] == {} and "Measurements" in meta["Parameters"]
                continue
            assert meta["Dataset"]["name"] == "d.epos" and meta["Dataset"]["ions"] == view._dataset.n_ions
            assert meta["Range file"]["name"] == "d.rrng"
    finally:
        _close_widget(view)


def _rod_vertices(scene) -> list | None:
    """The vertices of a 3D view's axis rods and grid, rounded, or None without a scene."""
    if scene is None:
        return None
    out = []
    for rod in [*scene.axis_rods.values(), scene.grid_rod]:
        mesh = rod.opts.get("meshdata")
        out.append(None if mesh is None or mesh.vertexes() is None else np.round(mesh.vertexes(), 4).tolist())
    return out


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_exporting_any_plot_of_a_view_leaves_it_as_it_was(tmp_path, module, name):
    """Every shown plot of every view, exported in light style (the theme switches) as a PNG:
    afterwards each plot is exactly as before (see `test_plot_export.snapshot_of`). For a 3D
    view, its color bar and the GL view's camera and size."""
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    view = _built_view(tmp_path, module, name)
    try:
        exported = 0
        for entry in exportable_plots(view):
            if entry.busy_reason() is not None:
                continue  # e.g. a plot of a mode not shown
            root = entry.item
            before = snapshot_of(entry.widget, root) if root is not None else {}
            camera = dict(entry.gl_view.opts) if entry.is_gl else None
            scene = getattr(view, "_scene", None) if entry.is_gl else None
            rods = _rod_vertices(scene)
            rendered = render_plot(entry, ExportSettings(width_mm=90, height_mm=60, dpi=100, style="light"))
            assert rendered.data[:8] == b"\x89PNG\r\n\x1a\n"
            if root is not None:
                assert snapshot_of(entry.widget, root) == before, f"{name}: {entry.title} changed"
            if camera is not None:
                assert dict(entry.gl_view.opts) == camera
            # The export draws the axis rods at its own line width (issue #67) and sets them back.
            assert _rod_vertices(scene) == rods, f"{name}: the axis rods kept the export's thickness"
            exported += 1
        if exportable_plots(view):
            assert exported, f"{name}: no plot could be exported"
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_every_text_of_every_exported_plot_is_set_in_the_export_font(tmp_path, module, name):
    """Issue #61: every shown plot of every view, exported as PDF, embeds the export font
    (Calibri, Carlito without it) and no other -- axes, ticks, legends, color bars, category axes
    (#58) and the overlays of the 3D views alike: text left in the screen's font would embed that
    font as well. The plot on screen keeps its fonts (`snapshot_of`)."""
    from lime_apt.app._fonts import export_font_family
    from lime_apt.app._plot_export import (
        PDF,
        ExportSettings,
        exportable_plots,
        render_plot,
    )

    view = _built_view(tmp_path, module, name)
    try:
        expected = {export_font_family("Calibri")}
        exported = 0
        for entry in exportable_plots(view):
            if entry.busy_reason() is not None:
                continue
            root = entry.item
            before = snapshot_of(entry.widget, root) if root is not None else {}
            rendered = render_plot(entry, ExportSettings(width_mm=90, height_mm=60, fmt=PDF))
            assert pdf_font_families(rendered.data) == expected, f"{name}: {entry.title}"
            if root is not None:
                assert snapshot_of(entry.widget, root) == before, f"{name}: {entry.title} changed"
            exported += 1
        if exportable_plots(view):
            assert exported, f"{name}: no plot could be exported"
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_every_data_line_of_every_exported_plot_has_the_line_width_set(tmp_path, module, name):
    """Issue #27: in an export every data line -- a `PlotDataItem`'s curve, a bar outline, an error
    bar -- is exactly the line width set, whatever its width on screen; a bare `PlotCurveItem`
    (grid, frame, marker, hatching) keeps its proportion to the screen. Read off the items while
    the plot is restyled for the export."""
    import pyqtgraph as pg
    from PySide6.QtGui import QPen

    from lime_apt.app._plot_export import (
        ExportSettings,
        _descendants,
        exportable_plots,
        render_plot,
    )

    settings = ExportSettings(width_mm=90, height_mm=60, dpi=144, line_width_pt=1.5)
    data_width = settings.line_width_pt * settings.dpi / 72.0
    view = _built_view(tmp_path, module, name)
    try:
        for entry in exportable_plots(view):
            if entry.is_gl or entry.busy_reason() is not None:
                continue
            screen = {}
            for item in [entry.item, *_descendants(entry.item)]:
                if isinstance(item, pg.PlotCurveItem) and item.opts.get("pen") is not None:
                    screen[id(item)] = QPen(pg.mkPen(item.opts["pen"])).widthF() or 1.0
            seen = []

            def describe(*_args, entry=entry, screen=screen, seen=seen):
                for item in [entry.item, *_descendants(entry.item)]:
                    if not item.isVisible():
                        continue
                    if isinstance(item, pg.PlotCurveItem):
                        pen = item.opts.get("pen")
                        if pen is None or QPen(pg.mkPen(pen)).style() == pg.QtCore.Qt.PenStyle.NoPen:
                            continue
                        width = QPen(pg.mkPen(pen)).widthF()
                        if isinstance(item.parentItem(), pg.PlotDataItem):
                            seen.append(("curve", width, data_width))
                        else:
                            seen.append(("aid", width, screen[id(item)] * data_width))
                    elif isinstance(item, (pg.BarGraphItem, pg.ErrorBarItem)):
                        pen = item.opts.get("pen")
                        if pen is not None and QPen(pg.mkPen(pen)).style() == pg.QtCore.Qt.PenStyle.NoPen:
                            continue
                        seen.append((type(item).__name__, QPen(pg.mkPen(pen)).widthF(), data_width))
                return {}

            render_plot(entry, settings, measure_only=True, describe=describe)
            for kind, width, expected in seen:
                assert width == pytest.approx(expected), f"{name}: {entry.title}: {kind} {width} instead of {expected}"
    finally:
        _close_widget(view)


def test_the_window_has_no_export_of_the_whole_view_any_more():
    """Issue #27: plots are exported one by one; the menu entry "Export view as PNG..." of the
    main window, which rendered the whole tab, is gone (with its code)."""
    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        menus = [action.menu() for action in window.menuBar().actions() if action.menu() is not None]
        assert menus
        texts = [action.text() for menu in menus for action in menu.actions()]
        assert not any("export" in text.lower() for text in texts), texts
        assert not hasattr(window, "_export_view_as_png")
        assert not hasattr(window, "_prompt_export_size")
    finally:
        _close_widget(window)


def test_a_loaded_dataset_knows_the_files_it_came_from(tmp_path):
    """`LoadWorker` records name, size and modification time of the .epos file and name and
    SHA-256 of the range file before reading them -- what an export records."""
    import hashlib

    from lime_apt.app.load_worker import LoadWorker

    _app()
    make_epos_file(tmp_path / "d.epos", [1, 2, 3], seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    worker = LoadWorker(tmp_path / "d.epos", tmp_path / "d.rrng")
    loaded = []
    worker.finished_dataset.connect(loaded.append)
    worker.run()  # in this thread: what the thread would do
    (dataset,) = loaded
    source = dataset.source
    assert source.epos_name == "d.epos" and source.epos_size == (tmp_path / "d.epos").stat().st_size
    assert source.epos_modified[:4].isdigit() and "T" in source.epos_modified
    assert source.rrng_name == "d.rrng"
    assert source.rrng_sha256 == hashlib.sha256((tmp_path / "d.rrng").read_bytes()).hexdigest()


FIELD_RRNG = """[Ions]
Number=1
Ion1=Al
[Ranges]
Number=2
Range1=13.2000 13.8000 Vol:0.01661 Al:1 Color:FF0000
Range2=26.5000 27.5000 Vol:0.01661 Al:1 Color:FF8800
"""


def test_the_field_views_pairs_are_recorded_with_their_ranges_in_da(tmp_path):
    """The field view's pairs carry range numbers internally; the export records the ranges as
    their bounds in Da, as in the range file."""
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = _app()
    rng = np.random.default_rng(1)
    make_epos_file(tmp_path / "f.epos", rng.choice([1, 2, 3], size=20000, p=[0.6, 0.3, 0.1]), seed=1)
    (tmp_path / "f.rrng").write_text(FIELD_RRNG)
    view = FieldView()
    view.resize(1400, 1000)
    view.show()
    try:
        view.set_dataset(Dataset(name="f.epos", epos=read_epos(tmp_path / "f.epos"), ranges=read_rrng(tmp_path / "f.rrng")))
        _pump_until_idle(app)
        view.set_pair_ticked(0, True)  # detected, but ticked by the user
        _pump_until_idle(app)
        pairs = view.plot_parameters()["pairs"]
        assert pairs, "no pair was computed"
        assert pairs[0]["element"] == "Al"
        assert pairs[0]["lower-charge ranges [Da]"] == [[26.5, 27.5]]
        assert pairs[0]["higher-charge ranges [Da]"] == [[13.2, 13.8]]
    finally:
        _close_widget(view)


def _keys(value) -> list[str]:
    if isinstance(value, dict):
        return [k for key, v in value.items() for k in (str(key), *_keys(v))]
    if isinstance(value, list):
        return [k for v in value for k in _keys(v)]
    return []


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_no_parameter_key_names_its_unit_twice(tmp_path, module, name):
    """A key of the recorded parameters names each unit once: "Opacity [%]", not "Opacity [%] [%]"
    (`control_parameters` appends a spin box's suffix itself, so a caption must not carry it)."""
    import re

    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )

    view = _built_view(tmp_path, module, name)
    try:
        for entry in exportable_plots(view):
            for key in _keys(plot_metadata(entry, ExportSettings())):
                units = re.findall(r"\[([^\]]*)\]", key)
                assert len(units) == len(set(units)), f"{name}, {entry.title}: {key!r}"
    finally:
        _close_widget(view)


def _integer_axes(view) -> list:
    """The axes of `view` whose quantity is an integer: multiplicity and pulse counts."""
    from lime_apt.app.correlations_view import CorrelationsView
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    if isinstance(view, MultiplicityView):
        return [view._plot.getAxis("bottom"), view._split_panel._late_plot.getAxis("bottom")]
    if isinstance(view, PulseStatisticsView):
        return [view._plot.getAxis("bottom")]
    if isinstance(view, CorrelationsView):
        return [view._plot.getAxis("bottom"), view._plot.getAxis("left"), view._profile_plot.getAxis("bottom")]
    return []


def _tick_values(axis, lo, hi) -> list[float]:
    return [v for _spacing, values in axis.tickValues(lo, hi, 600) for v in values]


@pytest.mark.parametrize("name", ["MultiplicityView", "PulseStatisticsView", "CorrelationsView"])
def test_an_integer_axis_has_no_ticks_between_integers(tmp_path, name):
    """Multiplicity and pulse counts are integers: their axes have ticks on integers only, also
    zoomed in so far that pyqtgraph would put (minor) ticks on halves. The Correlations view
    has them only while a field is an integer quantity."""
    module = {"MultiplicityView": "multiplicity_view", "PulseStatisticsView": "pulse_statistics_view"}.get(name, "correlations_view")
    view = _built_view(tmp_path, module, name)
    try:
        if name == "CorrelationsView":
            view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("multiplicity"))
            view._field_b_combo.setCurrentIndex(view._field_b_combo.findData("pslep"))
            _pump_until_idle(_app())
        axes = _integer_axes(view)
        assert axes
        for axis in axes:
            for lo, hi in ((0.5, 15.5), (0.3, 3.7), (1.2, 2.1), (0.0, 400.0)):
                values = _tick_values(axis, lo, hi)
                assert values, (axis.orientation, lo, hi)
                assert all(v == round(v) for v in values), f"{name} {axis.orientation}: {sorted(set(values))} for {lo}-{hi}"
        if name == "CorrelationsView":
            view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("mass"))
            _pump_until_idle(_app())
            assert any(v != round(v) for v in _tick_values(view._plot.getAxis("bottom"), 0.3, 3.7)), "m/n is not an integer axis"
    finally:
        _close_widget(view)


def test_a_dataset_loaded_in_the_app_names_its_range_file_in_the_export(tmp_path):
    """Issue #26 (follow-up): "Range file name = (loaded without a file name)" stood in an exported
    Saxey plot. That text is only for a dataset built in code without `source` (the report's
    screenshot script); loaded as in the app (`LoadWorker`), the export names the range file and
    its SHA-256."""
    import hashlib

    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )
    from lime_apt.app.load_worker import LoadWorker
    from lime_apt.app.saxey_view import SaxeyView

    QApplication.instance() or QApplication([])
    make_epos_file(tmp_path / "d.epos", [1, 2, 3] * 50, seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    worker = LoadWorker(tmp_path / "d.epos", tmp_path / "d.rrng")
    loaded = []
    worker.finished_dataset.connect(loaded.append)
    worker.run()
    (dataset,) = loaded
    view = SaxeyView()
    try:
        view.set_dataset(dataset)
        for entry in exportable_plots(view):
            meta = plot_metadata(entry, ExportSettings())
            assert meta["Range file"]["name"] == "d.rrng", (entry.title, meta["Range file"])
            assert meta["Range file"]["SHA-256"] == hashlib.sha256((tmp_path / "d.rrng").read_bytes()).hexdigest()
    finally:
        _close_widget(view)
