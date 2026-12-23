"""Export of a plot's data as CSV (issue #56, `lime_apt.app._plot_data`).

Every registered 2D plot of every view (found as in `test_plot_export_views.py`) exports its
data; the file is read back with `csv` and `numpy.genfromtxt(comments="#")`, and its values are
compared with the data of the plot's items, read here on their own: curves and histograms from
`xData`/`yData`, bars from their heights, maps from the image (counts on a log-count scale).
"""

from __future__ import annotations

import csv
import io
import math

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _built(module, name, dataset):
    import importlib

    app = _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    view.resize(1400, 1000)
    view.show()
    if hasattr(view, "set_dataset"):
        view.set_dataset(dataset)
    if name == "MultiplicityView":
        view._correction_checkbox.setChecked(True)
        view._split_panel.set_expanded(True)
    _pump_until_idle(app)
    return view


def _read(text: str) -> tuple[list[str], list[str], list[list[str]]]:
    """(comment lines, header, rows) of an exported CSV."""
    lines = text.splitlines()
    comments = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if not line.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    return comments, rows[0], rows[1:]


def _number(text: str) -> float:
    return math.nan if text == "" else float(text)


def _column(header, rows, name) -> np.ndarray:
    index = header.index(name)
    return np.array([_number(row[index]) for row in rows])


def _visible_items(entry):
    import pyqtgraph as pg

    from lime_apt.app._plot_data import _annotation, _main_plot_item

    plot_item = _main_plot_item(entry)
    hidden = {id(i) for i in entry.hidden_items()}
    for item in plot_item.getViewBox().addedItems:
        if id(item) in hidden or not item.isVisible() or _annotation(item)["exclude"]:
            continue
        is_map = isinstance(item, pg.ImageItem) and item.image is not None and np.ndim(item.image) == 2
        if is_map or isinstance(item, (pg.PlotDataItem, pg.ScatterPlotItem, pg.BarGraphItem)):
            yield item


def _has_data(entry) -> bool:
    """Whether the plot is shown and one of its visible data items holds data."""
    import pyqtgraph as pg

    if entry.busy_reason() is not None:
        return False
    for item in _visible_items(entry):
        if isinstance(item, pg.PlotDataItem) and (item.yData is None or len(item.yData) == 0):
            continue
        if isinstance(item, pg.ScatterPlotItem) and len(item.getData()[0]) == 0:
            continue
        return True
    return False


def _check_against_items(entry, header, rows) -> int:
    """Every visible data item's values are in the file, in order; returns how many items."""
    import pyqtgraph as pg

    from lime_apt.app._color_levels_common import LOG_COUNTS, ColorLevelsControl
    from lime_apt.app._plot_data import _annotation

    value_columns = [h for h in header if h in ("y", "value") or h.startswith(("y [", "value [")) or h.endswith(" fraction")]
    assert len(value_columns) == 1, header
    values = _column(header, rows, value_columns[0])
    series = [row[header.index("series")] for row in rows] if "series" in header else [""] * len(rows)
    used = np.zeros(len(rows), dtype=bool)
    checked = 0
    for item in _visible_items(entry):
        note = _annotation(item)
        if isinstance(item, pg.ImageItem):
            image = np.asarray(item.image, dtype=float)
            controls = entry.owner.findChildren(ColorLevelsControl)
            control = next((c for c in controls if any(r() is item for r in c.color_bar().img_list)), None)
            if control is not None and control.scale()[0] == LOG_COUNTS:
                image = np.where(np.isfinite(image), np.round(10.0**image), 0.0)  # no event: 0
            expected = image.ravel()  # [x, y] order (col-major images)
        elif isinstance(item, pg.PlotDataItem):
            if item.yData is None or len(item.yData) == 0:
                continue
            expected = np.asarray(item.yData, dtype=float)
        elif isinstance(item, pg.ScatterPlotItem):
            x, y = item.getData()
            if x is None or len(x) == 0:
                continue
            expected = np.asarray(y, dtype=float)
        else:  # bars
            expected = np.atleast_1d(np.asarray(item.opts["height"], dtype=float))
        if note["y"] is not None:
            expected = np.asarray(note["y"], dtype=float)
        # the rows of this item: the first unused run of the right length whose values match
        n = expected.size
        found = False
        for start in range(len(rows) - n + 1):
            if used[start : start + n].any():
                continue
            block = values[start : start + n]
            if np.allclose(block, expected, equal_nan=True, rtol=0, atol=0) and len(set(series[start : start + n])) == 1:
                used[start : start + n] = True
                found = True
                break
        assert found, f"{entry.title}: the values of {type(item).__name__} are not in the file"
        checked += 1
    assert used.all(), f"{entry.title}: rows in the file that no item shows"
    return checked


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_every_2d_plot_exports_its_data_as_readable_csv_matching_its_items(tmp_path, module, name):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built(module, name, _dataset(tmp_path))
    try:
        entries = exportable_plots(view)
        exported = 0
        for entry in entries:
            if not entry.has_data:
                assert entry.is_gl
                continue
            if not _has_data(entry):
                continue  # not shown in the current mode (the other mode's plot), or nothing in it yet
            path = export_data(entry, tmp_path / f"{entry.title}.csv")
            raw = path.read_bytes()
            text = raw.decode("utf-8")  # UTF-8
            assert "\r" not in text
            comments, header, rows = _read(text)
            assert comments[0] == "# LIME plot data" and any(c.startswith("# [Plot]") for c in comments)
            assert any(c.startswith("# x range = ") for c in comments)  # the shown range
            assert any(c.startswith("# [Data]") for c in comments)
            assert rows and all(len(row) == len(header) for row in rows)
            # numpy reads it, every row: the numbers with comments="#" (the header a row of NaN),
            # and the names too with skip_header set to the comment lines the metadata gives
            numbers = np.genfromtxt(io.StringIO(text), delimiter=",", comments="#", encoding="utf-8")
            assert np.atleast_2d(numbers).shape[0] == len(rows) + 1
            skip = int(next(c for c in comments if c.startswith("# comment lines = ")).split("= ")[1])
            assert skip == len(comments)
            table = np.genfromtxt(
                io.StringIO(text), delimiter=",", names=True, skip_header=skip, dtype=None, encoding="utf-8"
            )
            assert np.atleast_1d(table).size == len(rows) and len(table.dtype.names) == len(header)
            assert _check_against_items(entry, header, rows) >= 1
            assert "error bars" not in {row[header.index("series")] for row in rows} if "series" in header else True
            exported += 1
        # no plot data on this dataset: no plot (composition, species list), no pair (field: its
        # own test below), no interface to fit a plane to (interface: its proxigram below), no
        # measurement in a bare meta analysis (its own test, test_meta_analysis_view.py)
        assert exported or name in {"CompositionView", "SpeciesSelectorView", "FieldView", "InterfaceView", "MetaAnalysisView"}, name
    finally:
        _close_widget(view)


def test_numbers_have_full_precision_and_columns_their_units(tmp_path):
    """repr precision (a float read back is the same float), units in brackets from the axes."""
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built("mass_spectrum_view", "MassSpectrumView", _dataset(tmp_path))
    try:
        entry = exportable_plots(view)[0]
        _, header, rows = _read(export_data(entry, tmp_path / "spectrum.csv").read_text(encoding="utf-8"))
        assert header[:3] == ["series", "x_low [Da]", "x_high [Da]"]
        curve = view._curve
        x = np.asarray(curve.xData, dtype=float)
        main = [row for row in rows if row[0] == "all ions"]
        assert [float(row[1]) for row in main] == list(x[:-1])  # exact, not rounded
        assert [float(row[2]) for row in main] == list(x[1:])
        assert any(len(row[1].split(".")[-1]) > 6 for row in main)  # full precision, not %g
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    "module, name",
    [("saxey_view", "SaxeyView"), ("detector_view", "DeadTimeView"), ("correlations_view", "CorrelationsView")],
)
def test_maps_on_a_log_count_scale_export_counts_and_0_for_a_bin_without_an_event(tmp_path, module, name):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built(module, name, _dataset(tmp_path))
    try:
        entry = exportable_plots(view)[0]
        _, header, rows = _read(export_data(entry, tmp_path / "map.csv").read_text(encoding="utf-8"))
        assert header[:4] == [h for h in header if h.split(" ")[0] in ("x_low", "x_high", "y_low", "y_high")]
        assert header[-1] in ("value [pairs]", "value [ions]")
        cells = [row[-1] for row in rows]
        image = np.asarray(view._image.image, dtype=float).ravel()
        empty = ~np.isfinite(image)
        assert empty.any() and (~empty).any()
        assert all(cells[k] == "0" for k in np.flatnonzero(empty))  # 0, not empty: no event there
        counts = np.array([float(cells[k]) for k in np.flatnonzero(~empty)])
        assert np.all(counts >= 1) and np.all(counts == np.round(counts))  # counts, not log10
        assert np.allclose(np.log10(counts), image[~empty])
    finally:
        _close_widget(view)


def test_the_multiplicity_export_marks_unreliable_corrected_bars_and_uses_the_multiplicity_as_x(tmp_path):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built("multiplicity_view", "MultiplicityView", _dataset(tmp_path))
    try:
        view._reliable_spin.setValue(1)  # corrected m >= 2 drawn as not reliable (dashed)
        _pump_until_idle(_app())
        entry = exportable_plots(view)[0]
        _, header, rows = _read(export_data(entry, tmp_path / "m.csv").read_text(encoding="utf-8"))
        assert header == ["series", "x", "y [ions]", "error [ions]", "reliable"]
        observed = [row for row in rows if row[0] == "observed"]
        corrected = [row for row in rows if row[0] == "corrected"]
        assert [float(row[1]) for row in observed] == [1.0, 2.0, 3.0]  # not beside the multiplicity
        assert {float(row[1]): row[4] for row in corrected} == {1.0: "true", 2.0: "false", 3.0: "false"}
        assert all(row[4] == "" for row in observed)
    finally:
        _close_widget(view)


def test_a_3d_image_has_no_data_export_but_its_profile_has(tmp_path, monkeypatch):
    from lime_apt.app import _plot_export
    from lime_apt.app._plot_data import DATA_ACTION_TEXT
    from lime_apt.app._plot_export import (
        EXPORT_ACTION_TEXT,
        _scene_export,
        exportable_plots,
    )

    view = _built("pme_volume_view", "PmeVolumeView", _dataset(tmp_path))
    opened = []
    monkeypatch.setattr(_plot_export.ExportablePlot, "open_data_export", lambda self: opened.append(self))
    try:
        gl_entry, profile, the_map, histogram = exportable_plots(view)  # the 2D map of issue #76, the histogram of #152 last
        assert histogram.title == "Histogram" and histogram.has_data
        assert the_map.title == "2D map" and the_map.has_data
        assert gl_entry.is_gl and not gl_entry.has_data and gl_entry.button.menu() is None
        assert profile.has_data and [a.text() for a in profile.button.menu().actions()] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]
        scene_export = _scene_export(profile.widget.scene())

        class Event:
            def __init__(self, item):
                self.acceptedItem = item

        on_bar = scene_export.context_menus(Event(gl_entry.item))
        assert [a.text() for a in on_bar] == [EXPORT_ACTION_TEXT]
        on_profile = scene_export.context_menus(Event(profile.item.getViewBox()))
        assert [a.text() for a in on_profile] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]
        on_profile[1].trigger()
        assert opened == [profile]
    finally:
        _close_widget(view)


def test_the_field_view_exports_its_course_with_bounds_and_its_map_with_empty_and_bounded_bins(tmp_path):
    from test_field_view import _setup, _start, _wait_until_idle

    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    app, dataset, view = _setup(tmp_path, rare_al3=True)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        view._course_sections_spin.setValue(10)
        _wait_until_idle(app, view)
        course, detector_map, high, low = exportable_plots(view)
        for entry in (course, detector_map, high, low):
            _, header, rows = _read(export_data(entry, tmp_path / f"{entry.title}.csv").read_text(encoding="utf-8"))
            assert _check_against_items(entry, header, rows) >= 1
        _, header, rows = _read(export_data(course, tmp_path / "course.csv").read_text(encoding="utf-8"))
        assert {"x [nm]", "y [V/nm]", "error [V/nm]", "is upper bound"} <= set(header), header
        _, header, rows = _read(export_data(detector_map, tmp_path / "map.csv").read_text(encoding="utf-8"))
        assert header[-2:] == ["value [V/nm]", "upper bound [V/nm]"]
        values = view._map_image.image.ravel()
        assert (~np.isfinite(values)).any()
        assert all(rows[k][-2] == "" for k in np.flatnonzero(~np.isfinite(values)))
    finally:
        _close_widget(view)


def test_the_proxigram_exports_its_curve_with_its_error(tmp_path):
    """The interface view's proxigram (a 2D plot beside the 3D image), with values set directly:
    the synthetic dataset has no interface to fit a plane to."""
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built("interface_view", "InterfaceView", _dataset(tmp_path))
    try:
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        y = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
        err = np.array([0.01, 0.02, 0.03, 0.02, 0.01])
        view._proxigram_curve.setData(x, y)
        view._proxigram_errorbars.setData(x=x, y=y, top=err, bottom=err)
        entry = next(e for e in exportable_plots(view) if not e.is_gl)
        _, header, rows = _read(export_data(entry, tmp_path / "proxigram.csv").read_text(encoding="utf-8"))
        assert header == ["x [nm]", "y", "error"]
        assert [[float(v) for v in row] for row in rows] == [list(r) for r in zip(x, y, err, strict=True)]
    finally:
        _close_widget(view)


def test_the_sum_of_the_saxey_map_is_the_number_of_entries_of_the_pairs_in_its_range(tmp_path):
    """Every bin of a count map has a number, 0 where there is no event: the exported values add
    up to the pairs in the mass range, counted independently here -- twice, since the Saxey map is
    symmetric (each pair entered as (m1, m2) and (m2, m1))."""
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.core.pairs import event_pairs

    dataset = _dataset(tmp_path)
    view = _built("saxey_view", "SaxeyView", dataset)
    try:
        entry = exportable_plots(view)[0]
        _, header, rows = _read(export_data(entry, tmp_path / "saxey.csv").read_text(encoding="utf-8"))
        cells = [row[header.index("value [pairs]")] for row in rows]
        assert "" not in cells
        total = sum(float(cell) for cell in cells)
        lo, hi = view._mass_lo_spin.value(), view._mass_hi_spin.value()
        i, j = event_pairs(dataset.epos.mult, dataset.epos.event)
        m = np.asarray(dataset.epos.m_n, dtype=np.float64)
        inside = (m[i] >= lo) & (m[i] < hi) & (m[j] >= lo) & (m[j] < hi)
        assert inside.sum() > 0
        assert total == 2 * int(inside.sum())
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    "module, name, title",
    [
        ("multiplicity_view", "MultiplicityView", "Multiplicity distribution"),
        ("mass_spectrum_view", "MassSpectrumView", "Mass spectrum"),
        ("coevaporation_view", "CoevaporationView", "Co-evaporation matrix"),
    ],
)
def test_the_excel_csv_is_the_standard_one_with_semicolons_and_decimal_commas(tmp_path, module, name, title):
    """Read with csv (separator ;): every field equals the standard CSV's, a number after its
    decimal comma is replaced by a point; texts, flags and the metadata are the same; UTF-8 with
    a byte order mark."""
    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built(module, name, _dataset(tmp_path))
    try:
        entry = next(e for e in exportable_plots(view) if e.title == title)
        standard = export_data(entry, tmp_path / "standard.csv", CSV).read_bytes()
        excel = export_data(entry, tmp_path / "excel.csv", CSV_EXCEL_DE).read_bytes()
        assert not standard.startswith(b"\xef\xbb\xbf") and excel.startswith(b"\xef\xbb\xbf")
        s_comments, s_header, s_rows = _read(standard.decode("utf-8"))
        e_text = excel.decode("utf-8-sig")
        e_comments = [line for line in e_text.splitlines() if line.startswith("#")]
        e_rows = list(csv.reader(io.StringIO("\n".join(line for line in e_text.splitlines() if not line.startswith("#"))), delimiter=";"))
        # The metadata, unchanged -- except the time of the export, which may be the next second
        # for the second file (to the second, so the comparison failed when one lay in between),
        # and the line that says how the file is written (issue #118).
        def timeless(comments):
            return [line for line in comments if not line.startswith(("# exported = ", "# format = "))]

        assert e_comments != timeless(e_comments) and s_comments != timeless(s_comments)
        assert timeless(e_comments) == timeless(s_comments)
        assert "# format = CSV for Excel (German locale) (UTF-8 with byte order mark, semicolon, comma as decimal separator; empty field: no value)" in e_comments
        assert e_rows[0] == s_header
        assert len(e_rows) - 1 == len(s_rows)
        decimal_commas = 0
        for e_row, s_row in zip(e_rows[1:], s_rows, strict=True):
            assert len(e_row) == len(s_row)
            for e_cell, s_cell in zip(e_row, s_row, strict=True):
                try:
                    number = float(s_cell)
                except ValueError:
                    assert e_cell == s_cell  # a text or flag: as it is
                    continue
                assert "." not in e_cell
                decimal_commas += "," in e_cell
                assert float(e_cell.replace(",", ".")) == number
        assert decimal_commas > 0
    finally:
        _close_widget(view)


def test_the_save_dialog_offers_the_excel_csv_as_second_type_and_writes_it(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, FILE_TYPES
    from lime_apt.app._plot_export import exportable_plots

    view = _built("mass_spectrum_view", "MassSpectrumView", _dataset(tmp_path))
    asked = []

    def save_name(_parent, _caption, _start, filters, selected):
        asked.append((filters, selected))
        return str(tmp_path / "chosen.csv"), FILE_TYPES[CSV_EXCEL_DE]

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(save_name))
    try:
        exportable_plots(view)[0].open_data_export()
        (filters, selected), = asked
        assert filters.split(";;") == [FILE_TYPES[CSV], FILE_TYPES[CSV_EXCEL_DE]] and selected == FILE_TYPES[CSV]
        written = (tmp_path / "chosen.csv").read_bytes()
        assert written.startswith(b"\xef\xbb\xbf") and b";" in written.splitlines()[-1]
    finally:
        _close_widget(view)
