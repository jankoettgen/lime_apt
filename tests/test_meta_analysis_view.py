"""The meta analysis page (issue #114, `app/meta_analysis_view.py`).

On synthetic measurements written as .epos files (the hand-countable dataset of
`test_issue114_meta.py`, its events shuffled with different seeds, and with more Al2+ ions in some):
the page's results are those of `compare.extract` on the same files, bit for bit; a failure stays
with its row; a cancel leaves the measurement in progress as it was; a change of pixel size marks
results outdated; the session round trips through the page; the plot's colours, colour bar, point
clouds, fits and their table; the exported table and parameters. Issue #126: a legend of the marker
types only (the measurements by the colour bar, named only without one), inside without covering
a point or outside the plot, on screen and in an export alike; the local values of a side view; the
atom fraction of the decomposed composition as a quantity, mean and local.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from test_app import _close_widget
from test_issue114_meta import AL_HIGH, AL_LOW, ALO, RRNG, _dataset

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from lime_apt.analysis import compare
from lime_apt.io import compare_session as cs
from lime_apt.io.epos import EPOS_DTYPE, read_epos
from lime_apt.io.rrng import read_rrng

NI_RRNG = """[Ions]
Number=1
Ion1=Ni
[Ranges]
Number=1
Range1=57.5000 58.5000 Vol:0.01094 Ni:1 Color:00FF00
"""


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _write_epos(path, data, extra_high: int = 0, seed: int = 0) -> None:
    """`data` (an `EposData` of whole events in order) as an .epos file; `extra_high` more Al2+ single
    events in pixel A (another field there)."""
    x, y, z, m_n = (np.asarray(a, dtype=np.float64) for a in (data.x, data.y, data.z, data.m_n))
    mult, event = np.asarray(data.mult), np.asarray(data.event)
    if extra_high:
        rng = np.random.default_rng(seed)
        x = np.concatenate([x, rng.uniform(0.6, 9.5, extra_high)])
        y = np.concatenate([y, rng.uniform(1.0, 9.0, extra_high)])
        z = np.concatenate([z, rng.uniform(0.0, 50.0, extra_high)])
        m_n = np.concatenate([m_n, np.full(extra_high, AL_HIGH)])
        mult = np.concatenate([mult, np.ones(extra_high, dtype=mult.dtype)])
        event = np.concatenate([event, event[-1] + 1 + np.arange(extra_high)])
    records = np.zeros(x.size, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"], records["m_n"] = x, y, z, m_n
    first = np.r_[True, event[1:] != event[:-1]]
    records["ipp"][first] = mult[first]
    records["pslep"][first] = 1
    records.tofile(path)


@pytest.fixture
def files(tmp_path):
    """Four .epos files (more Al2+ from one to the next: rising field) and the Al range file."""
    paths = []
    for k in range(4):
        data, _ = _dataset(tmp_path, seed=k)
        path = tmp_path / f"m{k}.epos"
        _write_epos(path, data, extra_high=40 * k, seed=k)
        paths.append(str(path))
    (tmp_path / "al.rrng").write_text(RRNG)
    (tmp_path / "ni.rrng").write_text(NI_RRNG)
    return paths, str(tmp_path / "al.rrng"), str(tmp_path / "ni.rrng")


def _settle(app, view, timeout=60.0) -> None:
    """Process events until neither worker of the view runs and their signals are delivered."""
    deadline = time.monotonic() + timeout
    calm = 0
    while time.monotonic() < deadline:
        app.processEvents()
        busy = any(w is not None and w.isRunning() for w in (view._worker, view._scan_worker))
        calm = 0 if busy else calm + 1
        if calm >= 5:
            return
        time.sleep(0.01)
    raise AssertionError("the meta analysis did not finish")


def _view_with(files, n=4, compute=True):
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    app = _app()
    view = MetaAnalysisView()
    view.resize(1400, 1000)
    epos, al, _ni = files
    view.add_measurements(epos[:n], al)
    _settle(app, view)
    for k, m in enumerate(view.measurements()):
        m.metadata["laser_energy_pJ"] = 10.0 * (k + 1)
    view._pixel_spin.setValue(10.0)
    if compute:
        view.compute()
        _settle(app, view)
    return app, view


def test_the_results_are_those_of_compare_extract_on_the_files_bit_for_bit(files):
    _, view = _view_with(files)
    try:
        settings = view.extraction_settings()
        assert settings == compare.ExtractionSettings(10.0) and view.selected_pairs() == ["Al:1"]
        _epos, al, _ = files
        for m in view.measurements():
            assert view.status(m) == cs.DONE, m.failure
            expected = compare.extract(read_epos(m.epos.path), read_rrng(al), settings)
            assert m.result.means == expected.means and m.result.composition == expected.composition
            for name in compare.LocalMaps.ARRAYS:
                assert np.array_equal(getattr(m.result.maps, name), getattr(expected.maps, name), equal_nan=True), name
            assert m.result.fields["Al:1"].means == expected.fields["Al:1"].means
            for name in compare.PairField.ARRAYS:
                assert np.array_equal(getattr(m.result.fields["Al:1"], name), getattr(expected.fields["Al:1"], name), equal_nan=True)
            for name in compare.Extracted.DISTRIBUTION:
                assert np.array_equal(getattr(m.result, name), getattr(expected, name)), name
        fields = [m.result.fields["Al:1"].means["field"] for m in view.measurements()]
        assert fields == sorted(fields) and len(set(fields)) == 4  # more Al2+, higher field
    finally:
        _close_widget(view)


def test_a_failure_stays_with_its_row_and_the_others_are_computed(files, tmp_path):
    """A file that cannot be read fails its row; a range file without the pair shown is no failure
    (#125: every pair is computed), only that pair is "not in this file" there and not plotted."""
    from lime_apt.app.meta_analysis_view import MISSING

    app, view = _view_with(files, n=3, compute=False)
    try:
        _epos, al, ni = files
        view.set_range_file([1], ni)
        (tmp_path / "broken.epos").write_bytes(b"\0" * 45)  # not whole records
        view.add_measurements([str(tmp_path / "broken.epos")], al)
        _settle(app, view)
        view.compute()
        _settle(app, view)
        statuses = [view.status(m) for m in view.measurements()]
        assert statuses == [cs.DONE, cs.DONE, cs.DONE, cs.FAILED]
        assert view.measurements()[1].result.fields == {} and view.pair_status(view.measurements()[1], "Al:1") == MISSING
        assert view._table.item(1, 2).text() == "Al ++/+: not in this file"
        status_item = view._table.item(3, 1)
        assert status_item.text() == "failed" and status_item.toolTip() == view.measurements()[3].failure
        assert len([i for i in view._plot.getPlotItem().items if getattr(i, "zValue", lambda: 0)() == 5]) == 2
    finally:
        _close_widget(view)


def test_a_cancel_leaves_the_measurement_in_progress_and_the_rest_pending(files, monkeypatch):
    from lime_apt.app import meta_analysis_view as module

    app, view = _view_with(files, compute=False)
    calls = []
    original = compare.extract

    def slow(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            view._worker.request_cancel()  # while the second one is extracted
        return original(*args, **kwargs)

    monkeypatch.setattr(module.compare, "extract", slow)
    try:
        view.compute()
        assert view._cancel_button.isEnabled() and not view._compute_button.isEnabled()
        _settle(app, view)
        assert [view.status(m) for m in view.measurements()] == [cs.DONE, cs.PENDING, cs.PENDING, cs.PENDING]
        assert not view._progress.isVisible() and view._compute_button.isEnabled()
    finally:
        _close_widget(view)


def test_another_pixel_size_marks_the_results_outdated_and_computing_again_brings_them_back(files):
    app, view = _view_with(files, n=2)
    try:
        before = [m.result for m in view.measurements()]
        view._pixel_spin.setValue(5.0)
        assert [view.status(m) for m in view.measurements()] == ["outdated", "outdated"]
        assert view._table.item(0, 1).text() == "outdated" and not view._plotted()
        assert "outdated" in view._hint.text()
        view.compute()
        _settle(app, view)
        after = [m.result for m in view.measurements()]
        assert all(a is not b for a, b in zip(before, after, strict=True))
        assert all(m.result.settings["pixel_size"] == 5.0 for m in view.measurements())
        view._pixel_spin.setValue(10.0)  # back: the results of 5 nm are outdated now
        assert all(view.status(m) == "outdated" for m in view.measurements())
    finally:
        _close_widget(view)


def test_the_session_round_trips_through_the_page_without_touching_the_remembered_settings(files, tmp_path):
    from test_view_settings import _stored

    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    app, view = _view_with(files, n=3)
    path = tmp_path / f"series{cs.SUFFIX}"
    try:
        view._y_combo.setCurrentIndex(view._y_combo.findData("pmi"))
        view._fit_checks[2].setChecked(True)
        view.set_metadata(0, "note", "example only")
        view.save_session(path)
        saved = view.session
    finally:
        _close_widget(view)
    group = MetaAnalysisView.__name__
    other = MetaAnalysisView()
    try:
        stored_before = _stored(f"view_settings/v1/{group}")
        other.open_session(path)
        _settle(app, other)
        assert [m.id for m in other.measurements()] == [m.id for m in saved.measurements]
        assert [other.status(m) for m in other.measurements()] == [cs.DONE] * 3
        assert other._y_combo.currentData() == "pmi" and other._fit_checks[2].isChecked()
        assert other._pixel_spin.value() == 10.0 and other.extraction_settings() == saved.settings
        assert other.measurements()[0].metadata["note"] == "example only"
        assert _stored(f"view_settings/v1/{group}") == stored_before
        for a, b in zip(saved.measurements, other.measurements(), strict=True):
            assert a.result.means == b.result.means
    finally:
        _close_widget(other)


def test_colours_per_measurement_or_by_a_quantity_with_grey_for_none(files):
    import pyqtgraph as pg

    from lime_apt.app.meta_analysis_view import MEASUREMENT_COLORS, NO_VALUE_GREY

    _, view = _view_with(files, n=3)
    try:
        view._color_check.setChecked(False)  # on by default
        shown = view._plotted()
        colors, levels = view._colors(shown)
        assert colors == MEASUREMENT_COLORS[:3] and levels is None and not view._color_bar_shown
        view.measurements()[2].metadata["laser_energy_pJ"] = None
        view._color_check.setChecked(True)
        colors, levels = view._colors(view._plotted())
        assert levels == (10.0, 20.0) and colors[2] == NO_VALUE_GREY and colors[0] != colors[1]
        assert view._color_bar_shown and view._color_bar.levels() == (10.0, 20.0)
        view._reverse_check.setChecked(True)
        reversed_colors, _ = view._colors(view._plotted())
        assert reversed_colors[0] == colors[1] and reversed_colors[1] == colors[0]
        view._colormap_combo.setCurrentText("managua")
        assert view._color_bar_shown
        view._color_check.setChecked(False)
        assert not view._color_bar_shown
        clouds = [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]
        assert len(clouds) == 3  # field against PME: local points
        view._x_combo.setCurrentIndex(view._x_combo.findData("laser_energy_pJ"))
        assert not view._clouds_check.isEnabled()
        assert not [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]
    finally:
        _close_widget(view)


def test_a_reversed_colour_scale_stays_reversed_and_leaves_the_shared_scale_alone(files):
    """pyqtgraph hands out one shared object per colour map; reversing that one flipped it again at
    every redraw, and in every other view using the same scale."""
    import numpy as np

    from lime_apt.app._gl_volume_common import get_colormap

    _, view = _view_with(files, n=3)
    try:
        shared = get_colormap("viridis").getLookupTable(nPts=8)
        view._colormap_combo.setCurrentText("viridis")
        view._color_check.setChecked(True)
        view._reverse_check.setChecked(True)
        first, _ = view._colors(view._plotted())
        view._replot()
        view._replot()
        assert view._colors(view._plotted())[0] == first
        assert np.array_equal(get_colormap("viridis").getLookupTable(nPts=8), shared)
    finally:
        _close_widget(view)


def test_fits_through_their_points_show_no_r2_and_q_needs_a_degree_of_freedom(files):
    app, view = _view_with(files, n=3)
    try:
        for check in view._fit_checks.values():
            check.setChecked(True)
        rows = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        assert set(rows) == {"linear", "quadratic", "cubic"}
        assert rows["linear"]["r2"] is not None and not rows["linear"]["through_points"] and rows["linear"]["note"] == ""
        assert rows["quadratic"]["through_points"] and rows["quadratic"]["r2"] is None and rows["quadratic"]["q"] is None
        assert "goes through them" in rows["quadratic"]["note"]
        # no cubic through 3 points: a row with the reason instead of numbers
        assert "p0" not in rows["cubic"] and rows["cubic"]["note"] == "A cubic fit needs at least 4 points, 3 given."
        from lime_apt.app.meta_analysis_view import fit_column

        texts = [view._fit_table.item(r, fit_column("R²")).text() for r in range(view._fit_table.rowCount())]
        assert "— (through the points)" in texts
        notes = [view._fit_table.item(r, fit_column("Note")).text() for r in range(view._fit_table.rowCount())]
        assert "A cubic fit needs at least 4 points, 3 given." in notes
        epos, al, _ = files
        view.add_measurements(epos[3:4], al)
        _settle(app, view)
        view.compute()
        _settle(app, view)
        rows = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        quad = rows["quadratic"]
        x = [compare.mean_value(m.result, m.metadata, "field", "Al:1")[0] for m in view.measurements()]
        y = [compare.mean_value(m.result, m.metadata, "pme")[0] * 100.0 for m in view.measurements()]  # shown in %
        lin_fit, quad_fit = compare.poly_fit(x, y, 1), compare.poly_fit(x, y, 2)
        assert quad["q"] == compare.q_value(lin_fit, quad_fit) and quad["curvature"] == compare.curvature_sign(quad_fit)
        assert quad["r2_adjusted"] == quad_fit.r2_adjusted and rows["cubic"]["through_points"]
        view._weighted_check.setChecked(True)
        weighted = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        assert weighted["linear"]["weighted"] and weighted["linear"]["reduced_chi2"] is not None
        view._fit_clouds_check.setChecked(True)
        assert any(row["data"] == "local points" and not row["weighted"] for row in view.fit_rows())
    finally:
        _close_widget(view)


def test_a_fit_that_is_not_determined_shows_its_reason_instead_of_numbers(files):
    """All measurements at the same x (here the same laser energy): no fit is determined; the table,
    its export and the plot parameters say why, and no curve is drawn (#114; before, a straight
    line and a quadratic were shown with R² of -10^33)."""
    import pyqtgraph as pg

    _, view = _view_with(files, n=3)
    try:
        for k in range(3):
            view.set_metadata(k, "laser_energy_pJ", 20.0)
        for check in view._fit_checks.values():
            check.setChecked(True)
        view._x_combo.setCurrentIndex(view._x_combo.findData("laser_energy_pJ"))
        rows = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        assert set(rows) == {"linear", "quadratic", "cubic"}
        assert all("p0" not in row and row["r2"] is None and row["q"] is None for row in rows.values())
        assert "x at 2 different values at least; the 3 points have 1" in rows["linear"]["note"]
        assert "at least 4 points, 3 given" in rows["cubic"]["note"]
        from lime_apt.app.meta_analysis_view import fit_column

        table = view._fit_table
        cells = [[table.item(r, c).text() for c in range(table.columnCount())] for r in range(table.rowCount())]
        parameters, r2, note = fit_column("Parameters"), fit_column("R²"), fit_column("Note")
        assert all(row[parameters] == "—" and row[r2] == "—" and row[note] for row in cells)
        assert all(v is None for v in view._fit_columns()["R2"]) and all(view._fit_columns()["Note"])
        assert view.plot_parameters()["Fit 1"].startswith("linear to the means, n = 3: not given. A linear fit needs")
        plot = view._plot.getPlotItem()
        assert not [i for i in plot.items if isinstance(i, pg.PlotDataItem) and i.zValue() == 3]  # no curve
        view.set_metadata(2, "laser_energy_pJ", 25.0)  # two values of x: the line, not the quadratic
        rows = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        assert "p0" in rows["linear"] and rows["linear"]["note"] == "" and "have 2" in rows["quadratic"]["note"]
    finally:
        _close_widget(view)


def test_the_tooltips_of_pixel_size_and_local_points_name_the_view_and_every_local_quantity():
    """Since #126 the local values are those of the view chosen (top or side) and include the atom
    fractions: the tooltips say so (issue #118, found writing the user guide)."""
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    view = MetaAnalysisView()
    try:
        pixel = view._pixel_spin.toolTip()
        assert "View" in pixel and "side" in pixel and "on the top view (x–y)" not in pixel
        assert "atom fraction" in view._clouds_check.toolTip()
    finally:
        _close_widget(view)


def test_the_efficiency_corrected_pme_follows_each_measurements_efficiency(files):
    _, view = _view_with(files, n=2)
    try:
        view._y_combo.setCurrentIndex(view._y_combo.findData("pme_corrected"))
        view.set_metadata(0, "efficiency", 0.8)
        m0, m1 = view.measurements()
        assert compare.mean_value(m0.result, m0.metadata, "pme_corrected") == compare.corrected_pme(m0.result, 0.8)
        assert math.isnan(compare.mean_value(m1.result, m1.metadata, "pme_corrected")[0])
        assert view.plot_parameters()["Detection efficiencies"] == {m0.label: 0.8, m1.label: None}
    finally:
        _close_widget(view)


def test_metadata_cells_take_numbers_in_either_notation_and_refuse_text(files):
    _, view = _view_with(files, n=1, compute=False)
    try:
        from lime_apt.app.meta_analysis_view import COLUMN_KEYS

        column = COLUMN_KEYS.index("laser_energy_pJ")
        view._table.item(0, column).setText("12.5")
        assert view.measurements()[0].metadata["laser_energy_pJ"] == 12.5
        view._table.item(0, column).setText("abc")
        assert view.measurements()[0].metadata["laser_energy_pJ"] == 12.5 and view._error_banner.isVisible() is not None
        assert "not a number" in view._error_banner.text()
        assert view.measurements()[0].metadata["date"]  # proposed from the file
    finally:
        _close_widget(view)


def test_the_exported_table_and_plot_parameters_name_every_measurement(files, tmp_path):
    from lime_apt.app._plot_data import export_table, plot_data
    from lime_apt.app._plot_export import exportable_plots

    _, view = _view_with(files, n=2)
    try:
        columns = view.table_columns()
        assert columns["Status"] == [cs.DONE, cs.DONE] and columns["Laser energy [pJ]"] == [10.0, 20.0]
        assert columns["Al ++/+ isotopes"][0] == "27" and columns["Al ++/+ field [V/nm]"][0] == view.measurements()[0].result.fields["Al:1"].means["field"]
        written = export_table(view, "Measurements", columns, view.plot_parameters(), tmp_path / "t.csv")
        text = written.read_text(encoding="utf-8")
        assert "Laser energy [pJ]" in text and "Pixel size [nm] = 10.0" in text
        entry = next(e for e in exportable_plots(view) if e.title == "Meta analysis")
        table = plot_data(entry)
        assert table.n_rows >= 2
        parameters = view.plot_parameters()
        assert len(parameters["Measurements"]) == 2 and parameters["Fit 1"].startswith("linear to the means")
    finally:
        _close_widget(view)


# --- fixes after the first test (issue #114) --------------------------------------------------------


def _plotted_points(view):
    """(x, y) of every marker the plot shows -- means and local points --, error bar ends included;
    the fit curves are not points."""
    import pyqtgraph as pg

    xs, ys = [], []
    for item in view._plot.getPlotItem().items:
        if isinstance(item, pg.ScatterPlotItem):
            x, y = item.getData()
            xs += list(x)
            ys += list(y)
        elif isinstance(item, pg.ErrorBarItem):
            x, y = np.asarray(item.opts["x"]), np.asarray(item.opts["y"])
            w, h = np.asarray(item.opts["width"]) / 2, np.asarray(item.opts["height"]) / 2
            xs += list(x - w) + list(x + w)
            ys += list(y - h) + list(y + h)
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def _covers(view, xs, ys) -> bool:
    (x0, x1), (y0, y1) = view._plot.getPlotItem().getViewBox().viewRange()
    return bool(xs.size) and x0 <= xs.min() and xs.max() <= x1 and y0 <= ys.min() and ys.max() <= y1


def test_after_every_computation_and_change_of_axis_the_plot_shows_every_point(files):
    """A zoom or pan (a wheel turn over the plot while scrolling the page is enough) turns
    pyqtgraph's automatic range off, and the plot kept that range through later computations and
    other quantities on the axes: the x axis showed small values instead of the measurements."""
    app, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        box = view._plot.getPlotItem().getViewBox()
        box.scaleBy((0.2, 0.2))  # zoomed in: automatic range off
        view._pixel_spin.setValue(5.0)
        view.compute()
        _settle(app, view)
        assert _covers(view, *_plotted_points(view))
        for x_key, y_key in (("laser_energy_pJ", "pme"), ("laser_energy_pJ", "field"), ("field", "pmi")):
            box.scaleBy((0.2, 0.2))
            view._x_combo.setCurrentIndex(view._x_combo.findData(x_key))
            view._y_combo.setCurrentIndex(view._y_combo.findData(y_key))
            assert _covers(view, *_plotted_points(view)), (x_key, y_key)
    finally:
        _close_widget(view)


def test_the_colour_bars_frame_and_text_follow_the_theme_as_in_the_other_views(files):
    """The page did not restyle its colour bar on a change of theme: from dark to light its frame
    stayed grey (and from light to dark nearly black on black)."""
    from lime_apt.app._plot_common import DARK, LIGHT, get_theme, set_theme, theme_color

    before = get_theme()
    _, view = _view_with(files, n=3)
    try:
        view._color_check.setChecked(True)
        assert view._color_bar_shown
        for theme in (DARK, LIGHT, DARK):
            set_theme(theme)
            expected = theme_color("foreground")
            for side in ("left", "right", "top", "bottom"):
                axis = view._color_bar.getAxis(side)
                assert axis.pen().color().getRgb()[:3] == tuple(expected), (theme, side)
                assert axis.textPen().color().getRgb()[:3] == tuple(expected), (theme, side)
    finally:
        set_theme(before)
        _close_widget(view)


def test_pme_and_pmi_are_shown_in_percent_and_fitted_in_percent(files):
    import pyqtgraph as pg

    _, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        view._error_bars_check.setChecked(True)
        for check in view._fit_checks.values():
            check.setChecked(True)
        minimum = view.min_counts()
        for y_key in ("pme", "pmi"):
            view._y_combo.setCurrentIndex(view._y_combo.findData(y_key))
            plot = view._plot.getPlotItem()
            assert plot.getAxis("left").labelText == f"{y_key.upper()} [%]"
            means = [i for i in plot.items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 5]
            bars = [i for i in plot.items if isinstance(i, pg.ErrorBarItem)]
            clouds = [i for i in plot.items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]
            expected = [100 * m.result.means[y_key] for m in view.measurements()]
            assert [float(i.getData()[1][0]) for i in means] == expected
            assert [float(b.opts["height"][0]) for b in bars] == [2 * 100 * m.result.means[f"{y_key}_err"] for m in view.measurements()]
            for cloud, m in zip(clouds, view.measurements(), strict=True):
                assert np.array_equal(cloud.getData()[1], 100 * compare.local_points(m.result, "field", y_key, minimum, "Al:1")[1])
            x = [m.result.fields["Al:1"].means["field"] for m in view.measurements()]
            for row in view.fit_rows():
                if row["data"] == "means":
                    fit = compare.poly_fit(x, expected, _DEGREE[row["fit"]])
                    assert [row[f"p{k}"] for k in range(_DEGREE[row["fit"]] + 1)] == list(fit.coefficients)
            from lime_apt.app.meta_analysis_view import fit_column

            header = view._fit_table.horizontalHeaderItem(fit_column("Parameters")).text()
            assert "p0 [%]" in header and "p1 [%/(V/nm)]" in header
            assert "[%/(V/nm)]" in view.plot_parameters()["Fit 1"]
        view._y_combo.setCurrentIndex(view._y_combo.findData("pme_corrected"))
        view.set_metadata(0, "efficiency", 0.8)
        m0 = view.measurements()[0]
        value, _error = compare.corrected_pme(m0.result, 0.8)
        means = [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 5]
        assert float(means[0].getData()[1][0]) == 100 * value
        assert view._plot.getPlotItem().getAxis("left").labelText == "PME, efficiency corrected [%]"
        columns = view.table_columns()
        for key in ("pme", "pme_err", "pmi", "pmi_err"):
            assert key not in columns
            name = f"{key[:3].upper()}{' error' if key.endswith('_err') else ''} [%]"
            assert columns[name] == [100 * m.result.means[key] for m in view.measurements()]
        fits = view._fit_columns()
        assert "p0 [%]" in fits and "p1 [%/(V/nm)]" in fits and "p0" not in fits
    finally:
        _close_widget(view)


_DEGREE = {"linear": 1, "quadratic": 2, "cubic": 3}


def _legend(view) -> dict:
    """label -> the legend sample's item."""
    return {label.text: sample.item for sample, label in view._legend.items}


def _grey(color) -> bool:
    r, g, b = color.getRgb()[:3]
    return r == g == b


def test_the_legend_explains_the_marker_types_in_neutral_grey(files):
    """Issue #126: outlined marker = mean value, transparent marker = local value, dashed line =
    polynomial fit; the measurements are told apart by the colour bar, not named."""
    from PySide6.QtCore import Qt

    _, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        assert view._color_bar_shown
        assert list(_legend(view)) == ["Mean value", "Local value", "Polynomial fit"]
        legend = _legend(view)
        mean, local, fit = legend["Mean value"].opts, legend["Local value"].opts, legend["Polynomial fit"].opts
        assert mean["size"] == 12 and mean["pen"].widthF() > 0 and _grey(mean["brush"].color())  # outlined
        assert local["size"] == 6 and local["pen"].style() == Qt.PenStyle.NoPen  # no outline
        assert _grey(local["brush"].color()) and local["brush"].color().alpha() < 255  # transparent
        assert fit["pen"].style() == Qt.PenStyle.DashLine and _grey(fit["pen"].color())
        for check in view._fit_checks.values():
            check.setChecked(True)
        legend = _legend(view)
        styles = {name: legend[f"Polynomial fit, {name}"].opts["pen"].style() for name in ("linear", "quadratic", "cubic")}
        assert styles == {"linear": Qt.PenStyle.DashLine, "quadratic": Qt.PenStyle.DotLine, "cubic": Qt.PenStyle.CustomDashLine}
        assert legend["Polynomial fit, cubic"].opts["pen"].widthF() < legend["Polynomial fit, quadratic"].opts["pen"].widthF()
        view._fit_clouds_check.setChecked(True)
        assert "Polynomial fit to local values, linear" in _legend(view)
        for text in _legend(view):  # no measurement, no isotope, no peaks
            assert not any(m.label in text for m in view.measurements()) and "²⁷" not in text and "Field from" not in text
        view._x_combo.setCurrentIndex(view._x_combo.findData("laser_energy_pJ"))
        assert "Local value" not in _legend(view)  # none on this axis
    finally:
        _close_widget(view)


def test_without_a_colour_bar_the_legend_names_the_measurements(files):
    from lime_apt.app.meta_analysis_view import MARKERS, MEASUREMENT_COLORS

    _, view = _view_with(files)
    try:
        view._color_check.setChecked(False)
        legend = _legend(view)
        labels = [m.label for m in view.measurements()]
        assert list(legend)[-len(labels):] == labels and "Mean value" in legend
        for k, label in enumerate(labels):
            opts = legend[label].opts
            assert opts["symbol"] == MARKERS[k] and opts["brush"].color().getRgb()[:3] == MEASUREMENT_COLORS[k]
    finally:
        _close_widget(view)


def test_colour_by_is_on_by_default_and_a_remembered_choice_stays(files):
    from lime_apt.app.meta_analysis_view import MEASUREMENT_COLORS, MetaAnalysisView

    _, view = _view_with(files, n=3)
    try:
        assert view._color_check.isChecked() and view._color_combo.currentData() == "laser_energy_pJ"
        assert view._color_bar_shown and view._color_bar.levels() == (10.0, 30.0)
        for m in view.measurements():  # no measurement has a value: coloured per measurement
            m.metadata["laser_energy_pJ"] = None
        view._replot()
        assert view._colors(view._plotted()) == (MEASUREMENT_COLORS[:3], None) and not view._color_bar_shown
        assert "laser pulse energy" in view._hint.text()
        view._color_check.setChecked(False)  # remembered
    finally:
        _close_widget(view)
    second = MetaAnalysisView()
    try:
        assert not second._color_check.isChecked()
    finally:
        _close_widget(second)


def test_the_plot_takes_the_style_of_the_earlier_evaluation_script(files):
    import pyqtgraph as pg

    _, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        plot = view._plot.getPlotItem()
        assert plot.getAxis("bottom").labelText == "Field [V/nm]" and plot.getAxis("left").labelText == "PME [%]"
        assert plot.getViewBox().viewRange()[1][0] == 0.0
        plot.getViewBox().setRange(yRange=(0.0, 400.0), padding=0)  # the PMEs of 6-33 % lie low
        view._place_legend()
        assert view._legend_corner[1] == 0  # the legend at the top
        plot.getViewBox().setRange(yRange=(-200.0, 40.0), padding=0)  # now they lie high
        view._place_legend()
        assert view._legend_corner[1] == 1
        view.view_all()
        assert view._color_bar.getAxis("left").labelText == "laser energy [pJ]"
        means = [i for i in plot.items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 5]
        assert all(i.opts["pen"].style() != 0 and i.opts["pen"].widthF() > 0 for i in means)  # a rim
        assert plot.titleLabel.text == ""  # no material entered
        for k in range(4):
            view.set_metadata(k, "specimen", "Sb2Te3")
        assert plot.titleLabel.text == "Sb2Te3"
        view.set_metadata(3, "specimen", "GeTe")
        assert plot.titleLabel.text == ""  # not the same for all
        view._x_combo.setCurrentIndex(view._x_combo.findData("laser_energy_pJ"))
        view._y_combo.setCurrentIndex(view._y_combo.findData("field"))
        assert plot.getAxis("bottom").labelText == "Laser energy [pJ]"
        assert plot.getViewBox().viewRange()[1][0] != 0.0  # from 0 only for PME and PMI
    finally:
        _close_widget(view)


WARN_RRNG = """[Ions]
Number=3
Ion1=Al
Ion2=O
Ion3=Fe
[Ranges]
Number=5
Range1=13.3000 13.7000 Vol:0.01661 Al:1 Color:FF0000
Range2=26.5000 27.5000 Vol:0.01661 Al:1 Color:FF0000
Range3=42.5000 43.5000 Vol:0.02000 Al:1 O:1 Color:00FF00
Range4=55.5000 56.5000 Vol:0.01177 Fe:1 Color:0000FF
Range5=27.8000 28.2000 Vol:0.01177 Fe:1 Color:0000FF
"""


def test_the_pair_warning_of_the_field_view_is_shown_in_the_table(files, tmp_path):
    """The range file has Fe2+ (56Fe2+ at 28 Da), so 54Fe2+ (26.97 Da) on Al+ is an ion of the range
    file on a peak of the pair, a warning in the Field view; the row shows the same sign and lists the
    overlap in its tooltip."""
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    (tmp_path / "warn.rrng").write_text(WARN_RRNG)
    app = _app()
    view = MetaAnalysisView()
    try:
        epos, _al, _ni = files
        view.add_measurements(epos[:1], str(tmp_path / "warn.rrng"))
        _settle(app, view)
        assert view.selected_pairs() == ["Fe:1"]  # proposed: the first pair without a warning
        view.set_pairs(["Al:1"])
        item = view._table.item(0, 2)
        assert item.text().startswith("Al ++/+")
        assert not item.icon().isNull() and "Fe" in item.toolTip()
        assert view.table_columns()["Al ++/+ overlaps"][0]
        assert view._pairs_menu.actions()[0].text().startswith("Al ++/+") and not view._pairs_menu.actions()[0].icon().isNull()
        view.compute()
        _settle(app, view)
        assert view.status(view.measurements()[0]) == cs.DONE  # computed all the same
    finally:
        _close_widget(view)


# --- every pair kept, several in one plot (issue #125) ----------------------------------------------


@pytest.fixture
def pair_files(tmp_path):
    """Three .epos files of the three-pair dataset (`test_compare_pairs`; more Si2+ from one to the
    next) and its range file."""
    from test_compare_pairs import PAIRS_RRNG, pairs_dataset

    paths = []
    for k in range(3):
        path = tmp_path / f"p{k}.epos"
        _write_epos(path, pairs_dataset(seed=k, extra_si_high=30 * k))
        paths.append(str(path))
    (tmp_path / "pairs.rrng").write_text(PAIRS_RRNG)
    return paths, str(tmp_path / "pairs.rrng")


def _pair_view(pair_files, pairs=("Al:1",)):
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    app = _app()
    view = MetaAnalysisView()
    view.resize(1400, 1000)
    epos, rrng = pair_files
    view.add_measurements(epos, rrng)
    _settle(app, view)
    for k, m in enumerate(view.measurements()):
        m.metadata["laser_energy_pJ"] = 10.0 * (k + 1)
    view._pixel_spin.setValue(10.0)
    view.set_pairs(list(pairs))
    view.compute()
    _settle(app, view)
    return app, view


def _means_items(view):
    import pyqtgraph as pg

    return [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 5]


def test_every_pair_is_kept_and_switching_the_pair_needs_no_computing(pair_files, monkeypatch):
    from lime_apt.app import meta_analysis_view as module

    _, view = _pair_view(pair_files)
    try:
        assert view.available_pairs() == ["Al:1", "Al:2", "Si:1"]
        assert all(set(m.result.fields) == {"Al:1", "Al:2", "Si:1"} for m in view.measurements())

        def forbidden(*args, **kwargs):
            raise AssertionError("computed again")

        monkeypatch.setattr(module.compare, "extract", forbidden)
        monkeypatch.setattr(module.compare, "extract_fields", forbidden)
        view.set_pairs(["Si:1"])
        assert not view.is_computing() and all(view.status(m) == cs.DONE for m in view.measurements())
        assert [float(i.getData()[0][0]) for i in _means_items(view)] == [m.result.fields["Si:1"].means["field"] for m in view.measurements()]
        assert not view._compute_button.isEnabled()  # nothing to compute
    finally:
        _close_widget(view)


def test_a_custom_isotope_choice_computes_only_that_pair_again(pair_files, monkeypatch):
    from lime_apt.app import meta_analysis_view as module

    app, view = _pair_view(pair_files, pairs=("Al:1", "Si:1"))
    try:
        before = {m.id: m.result for m in view.measurements()}
        al = {m.id: m.result.fields["Al:1"] for m in view.measurements()}
        view.set_isotopes("Si:1", (28,))
        for m in view.measurements():
            assert view.status(m) == cs.DONE
            assert view.pair_status(m, "Si:1") == module.OUTDATED and view.pair_status(m, "Al:1") == cs.DONE
        assert "Si ++/+ outdated" in view._table.item(0, 1).text()
        assert len(_means_items(view)) == 3  # Al only until Si is computed again
        calls = []
        original = module.compare.extract_fields

        def counted(*args, **kwargs):
            calls.append(tuple(args[3]))
            return original(*args, **kwargs)

        def forbidden(*args, **kwargs):
            raise AssertionError("the whole measurement computed again")

        monkeypatch.setattr(module.compare, "extract", forbidden)
        monkeypatch.setattr(module.compare, "extract_fields", counted)
        assert view._compute_button.isEnabled()
        view.compute()
        _settle(app, view)
        assert calls == [("Si:1",)] * 3
        _epos, rrng = pair_files
        for m, path in zip(view.measurements(), pair_files[0], strict=True):
            assert m.result is before[m.id] and m.result.fields["Al:1"] is al[m.id]
            assert view.pair_status(m, "Si:1") == cs.DONE and m.result.fields["Si:1"].requested == (28,)
            expected = original(read_epos(path), read_rrng(rrng), view.extraction_settings(), ["Si:1"],
                                (m.result.maps.h_edges, m.result.maps.v_edges))["Si:1"]  # fmt: skip
            assert m.result.fields["Si:1"].means == expected.means
        assert len(_means_items(view)) == 6
        view.set_isotopes("Si:1", None)  # back to the proposed isotopes: computed with (28,), outdated
        assert all(view.pair_status(m, "Si:1") == module.OUTDATED for m in view.measurements())
    finally:
        _close_widget(view)


def test_several_pairs_are_series_with_their_own_marker_outline_fits_and_legend(pair_files):
    from lime_apt.app.meta_analysis_view import SERIES_MARKERS, series_colors

    _, view = _pair_view(pair_files, pairs=("Al:1", "Si:1"))
    try:
        view._clouds_check.setChecked(True)
        view._fit_checks[1].setChecked(True)
        view._fit_clouds_check.setChecked(True)
        items = _means_items(view)
        assert len(items) == 6
        by_series = {}
        for item in items:
            symbol, pen = item.opts["symbol"], item.opts["pen"]
            by_series.setdefault((symbol, pen.color().getRgb()[:3]), []).append(item)
        assert len(by_series) == 2 and all(len(v) == 3 for v in by_series.values())
        assert {s for s, _ in by_series} == set(SERIES_MARKERS[:2])
        assert {c for _, c in by_series} == {tuple(c) for c in series_colors()[:2]}
        fills = [[i.opts["brush"].color().getRgb() for i in v] for v in by_series.values()]
        assert fills[0] == fills[1]  # the laser energy fills the markers of both series alike
        rows = view.fit_rows()
        assert {(r["data"], r["series"]) for r in rows} == {
            ("means", "Al ++/+"), ("means", "Si ++/+"), ("local points", "Al ++/+"), ("local points", "Si ++/+")}
        legend = _legend(view)
        assert [t for t in legend if t.startswith("CSR")] == ["CSR Al²⁺/Al⁺", "CSR Si²⁺/Si⁺"]  # no isotopes
        for s, text in enumerate(("CSR Al²⁺/Al⁺", "CSR Si²⁺/Si⁺")):
            opts = legend[text].opts
            assert opts["symbol"] == SERIES_MARKERS[s] and opts["pen"].color().getRgb()[:3] == tuple(series_colors()[s])
        assert not any("Field from" in t or "²⁸" in t for t in legend) and "Polynomial fit" in legend
        assert not any(m.label in t for m in view.measurements() for t in legend)
        peaks = view.plot_parameters()["Peaks"]  # the isotopes go with the export's parameters
        assert peaks == {"Al ++/+": "²⁷Al²⁺ / ²⁷Al⁺", "Si ++/+": "²⁸Si²⁺ + ²⁹Si²⁺ / ²⁸Si⁺ + ²⁹Si⁺"}
        assert _covers(view, *_plotted_points(view))
        assert view._fit_columns()["Series"][0] in ("Al ++/+", "Si ++/+")
        view._x_combo.setCurrentIndex(view._x_combo.findData("laser_energy_pJ"))  # no field: one series
        assert len(_means_items(view)) == 3 and {r["series"] for r in view.fit_rows()} == {""}
    finally:
        _close_widget(view)


def test_the_exported_table_has_the_field_of_each_selected_pair(pair_files):
    _, view = _pair_view(pair_files, pairs=("Al:1", "Si:1"))
    try:
        columns = view.table_columns()
        for label, key in (("Al ++/+", "Al:1"), ("Si ++/+", "Si:1")):
            assert columns[f"{label} field [V/nm]"] == [m.result.fields[key].means["field"] for m in view.measurements()]
            assert f"{label} field error [V/nm]" in columns and f"{label} overlaps" in columns
        assert "Al +++/++ field" not in columns and "Si ++/+ isotopes" in columns
        assert view.plot_parameters()["Pairs"] == ["Al ++/+", "Si ++/+"]
    finally:
        _close_widget(view)


def test_a_session_of_version_1_opens_with_its_pair(tmp_path):
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    app = _app()
    view = MetaAnalysisView()
    try:
        view.open_session(Path(__file__).parent / "reference" / "compare_session_v1.limecompare")
        _settle(app, view)
        assert view.selected_pairs() == ["Al:1"] and view.status(view.measurements()[0]) == cs.DONE
        assert len(_means_items(view)) == 1  # the computed one; its files do not exist here
    finally:
        _close_widget(view)


# --- issue #126: legend placement, side view, atom fraction ----------------------------------------


def _legend_rect_in_data(view):
    """The legend's rectangle in the plot's data coordinates."""
    box = view._plot.getPlotItem().getViewBox()
    return box.mapSceneToView(view._legend.sceneBoundingRect()).boundingRect()


def _points_under_legend(view) -> int:
    xs, ys = _plotted_points(view)
    rect = _legend_rect_in_data(view)
    inside = (xs >= rect.left()) & (xs <= rect.right()) & (ys >= rect.top()) & (ys <= rect.bottom())
    return int(np.count_nonzero(inside))


def _legend_outside(view) -> bool:
    plot = view._plot.getPlotItem()
    legend = view._legend.sceneBoundingRect()
    return (not legend.intersects(plot.getViewBox().sceneBoundingRect())
            and plot.sceneBoundingRect().contains(legend) and legend.width() > 0)  # fmt: skip


def test_the_legend_inside_covers_no_point_and_outside_lies_beside_the_plot(files):
    from gui_helpers import show_at

    app, view = _view_with(files)
    try:
        show_at(view, 1400, 1000)
        view._clouds_check.setChecked(True)
        view._color_check.setChecked(False)  # the longest legend: every measurement named
        for x_key, y_key in (("field", "pme"), ("laser_energy_pJ", "pme"), ("field", "pmi"), ("laser_energy_pJ", "field")):
            view._x_combo.setCurrentIndex(view._x_combo.findData(x_key))
            view._y_combo.setCurrentIndex(view._y_combo.findData(y_key))
            app.processEvents()
            assert view._legend.parentItem() is view._plot.getPlotItem().getViewBox()
            assert _points_under_legend(view) == 0, (x_key, y_key)
            assert _covers(view, *_plotted_points(view))
        assert view._legend_combo.currentData() == "inside"  # the default
        view._legend_combo.setCurrentIndex(view._legend_combo.findData("outside"))
        app.processEvents()
        assert view._legend.parentItem() is view._plot.getPlotItem() and _legend_outside(view)
        assert view.plot_parameters()["Legend"] == "outside"
        view._color_check.setChecked(True)  # beside the colour bar too
        app.processEvents()
        assert _legend_outside(view) and not view._legend.sceneBoundingRect().intersects(view._color_bar.sceneBoundingRect())
    finally:
        _close_widget(view)
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    second = MetaAnalysisView()  # remembered
    try:
        assert second._legend_combo.currentData() == "outside"
    finally:
        _close_widget(second)


@pytest.mark.parametrize("key", ["pme", "pmi"])
def test_a_pme_or_pmi_axis_runs_from_zero_to_a_margin_above_the_highest_point(files, key):
    """Not 0-100 % (#114): from 0 to the highest mean plus its error, or local point, plus
    `VIEW_MARGIN` of that; also after pyqtgraph's "View All" and "A", and in an export, with the
    legend inside covering no point."""
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot
    from lime_apt.app.meta_analysis_view import VIEW_MARGIN

    _, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        view._y_combo.setCurrentIndex(view._y_combo.findData(key))
        box = view._plot.getPlotItem().getViewBox()
        ys = view._extent[1]
        top = float(np.max(ys[np.isfinite(ys)]))
        means = _means_items(view)
        assert means and top >= max(float(np.max(i.data["y"])) for i in means)
        assert 0.0 < top < 60.0  # a 0-100 % axis would waste most of the plot
        view._legend_combo.setCurrentIndex(view._legend_combo.findData("outside"))  # no room for a legend
        assert box.viewRange()[1] == pytest.approx([0.0, top * (1.0 + VIEW_MARGIN)], rel=1e-12)
        for trigger in (box.menu.viewAll.trigger, lambda: view._plot.getPlotItem().autoBtn.clicked.emit(None)):
            box.setRange(yRange=(-5.0, 300.0), xRange=(0.0, 1.0), padding=0)  # zoomed away
            trigger()
            assert box.viewRange()[1] == pytest.approx([0.0, top * (1.0 + VIEW_MARGIN)], rel=1e-12)
        view._legend_combo.setCurrentIndex(view._legend_combo.findData("inside"))
        lo, hi = box.viewRange()[1]
        assert lo == 0.0 and top < hi < 100.0 and _points_under_legend(view) == 0
        seen = {}

        def describe(*_args):
            seen["range"] = box.viewRange()[1]
            seen["under"] = _points_under_legend(view)
            return {}

        (entry,) = exportable_plots(view)
        render_plot(entry, ExportSettings(width_mm=120.0, height_mm=80.0, dpi=150), describe=describe)
        assert seen["range"][0] == 0.0 and top < seen["range"][1] < 100.0 and seen["under"] == 0
    finally:
        _close_widget(view)


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_an_export_places_the_legend_as_the_screen_does(files, where):
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    _, view = _view_with(files)
    try:
        view._clouds_check.setChecked(True)
        view._color_check.setChecked(False)
        view._legend_combo.setCurrentIndex(view._legend_combo.findData(where))
        seen = {}

        def describe(*_args):
            seen["outside"] = _legend_outside(view)
            seen["under"] = _points_under_legend(view)
            seen["inside the plot"] = view._plot.getPlotItem().getViewBox().sceneBoundingRect().contains(
                view._legend.sceneBoundingRect())
            return {}

        (entry,) = exportable_plots(view)
        render_plot(entry, ExportSettings(width_mm=120.0, height_mm=80.0, dpi=150), describe=describe)
        if where == "outside":
            assert seen["outside"]
        else:
            assert seen["inside the plot"] and seen["under"] == 0
    finally:
        _close_widget(view)


def test_a_side_view_marks_the_results_outdated_and_computes_the_local_values_of_that_side(files, tmp_path):
    from lime_apt.app.meta_analysis_view import OUTDATED
    from lime_apt.core.projection import Projection

    app, view = _view_with(files, n=2)
    try:
        assert view.extraction_settings().projection == Projection()  # top by default
        view._projection.theta_spin.setValue(37.0)
        view._projection.view_combo.setCurrentIndex(view._projection.view_combo.findData("side"))
        assert view.extraction_settings().projection == Projection("side", 37.0)
        assert all(view.status(m) == OUTDATED for m in view.measurements()) and not _means_items(view)
        assert "projection" in view._table.item(0, 1).toolTip()
        view.compute()
        _settle(app, view)
        settings = view.extraction_settings()
        for m in view.measurements():
            assert view.status(m) == cs.DONE
            expected = compare.extract(read_epos(m.epos.path), read_rrng(files[1]), settings)
            for name in compare.LocalMaps.ARRAYS:
                assert np.array_equal(getattr(m.result.maps, name), getattr(expected.maps, name)), name
            assert np.array_equal(m.result.maps.atoms, expected.maps.atoms)
        assert view.plot_parameters()["Projection of the local values"] == "side, θ = 37°"
        view.save_session(tmp_path / f"s{cs.SUFFIX}")
        view._projection.view_combo.setCurrentIndex(view._projection.view_combo.findData("top"))
        view.open_session(tmp_path / f"s{cs.SUFFIX}")
        _settle(app, view)
        assert view.extraction_settings().projection == Projection("side", 37.0)
        assert all(view.status(m) == cs.DONE for m in view.measurements())
    finally:
        _close_widget(view)


def test_the_decomposed_atom_fraction_is_a_quantity_with_its_element_mean_and_local(files):
    import pyqtgraph as pg

    _, view = _view_with(files, n=3)
    try:
        combo = view._element_combo
        assert [combo.itemText(k) for k in range(combo.count())] == ["Al", "O"]
        assert "decomposed" in view._x_combo.itemText(view._x_combo.findData("atom_fraction"))
        assert view._color_combo.findData("atom_fraction") >= 0
        view._x_combo.setCurrentIndex(view._x_combo.findData("atom_fraction"))
        combo.setCurrentIndex(combo.findText("O"))
        view._clouds_check.setChecked(True)
        plot = view._plot.getPlotItem()
        assert plot.getAxis("bottom").labelText == "O atom fraction (decomposed) [at.%]"
        xs = [float(i.getData()[0][0]) for i in _means_items(view)]
        assert xs == [100.0 * m.result.composition["O"][0] for m in view.measurements()]
        clouds = [i for i in plot.items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]
        assert view._clouds_check.isEnabled() and len(clouds) == 3
        minimum = view.min_counts()
        for item, m in zip(clouds, view.measurements(), strict=True):
            x, _y = compare.local_points(m.result, "composition:O", "pme", minimum)
            assert np.array_equal(item.getData()[0], 100.0 * x)
        assert view.plot_parameters()["x"] == "O atom fraction (decomposed) (at.%)"
        assert view.session.view["element"] == "O"
        view._min_composition_spin.setValue(375)  # pixel B has 380 ranged ions, A 370 in the first file
        clouds = [i for i in plot.items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]
        assert clouds[0].getData()[0].size == 1  # the first file's pixel A is left out
        for item, m in zip(clouds, view.measurements(), strict=True):
            x, _y = compare.local_points(m.result, "composition:O", "pme", view.min_counts())
            assert np.array_equal(item.getData()[0], 100.0 * x)
    finally:
        _close_widget(view)


def test_the_mean_atom_fractions_are_those_of_the_composition_tab_bit_for_bit(files):
    """The Composition tab's own worker, run on the same file and range file."""
    from lime_apt.app.composition_view import CompositionWorker

    _, view = _view_with(files, n=2)
    try:
        epos_paths, al, _ = files
        for m, path in zip(view.measurements(), epos_paths[:2], strict=True):
            epos = read_epos(path)
            got = []
            worker = CompositionWorker(epos.m_n, epos.event, read_rrng(al))
            worker.finished_result.connect(got.append)
            worker.run()  # in this thread: the signal is delivered at once
            atoms = got[0].atoms
            for k, element in enumerate(atoms.element_names):
                assert view._shown_value(m, f"composition:{element}") == (100.0 * atoms.atom_fraction[k], 100.0 * atoms.atom_fraction_err[k])
                assert compare.mean_value(m.result, {}, f"composition:{element}") == (atoms.atom_fraction[k], atoms.atom_fraction_err[k])
            del worker
    finally:
        _close_widget(view)


def test_a_session_of_version_2_opens_and_computing_adds_the_local_atoms(files, tmp_path):
    import shutil

    app = _app()
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    shutil.copy(Path(__file__).parent / "reference" / "compare_session_v2.limecompare", tmp_path / "v2.limecompare")
    view = MetaAnalysisView()
    try:
        view.open_session(tmp_path / "v2.limecompare")
        _settle(app, view)
        (m,) = view.measurements()
        assert view.status(m) == cs.DONE and m.result.maps.atoms is None and len(_means_items(view)) == 1
        assert view._compute_button.isEnabled() and "atom" in view._hint.text()
        epos, al, _ = files
        m.epos, m.rrng = cs.FileRef.of(epos[0]), cs.FileRef.of(al, with_hash=True)
        view.compute()
        _settle(app, view)
        assert view.status(m) == cs.DONE and m.result.maps.elements == ("Al", "O") and m.result.maps.atoms is not None
        assert not view._compute_button.isEnabled()
    finally:
        _close_widget(view)


def _window(files):
    """A main window (not shown) with one dataset loaded."""
    from test_app import _pump_events

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow

    app = _app()
    window = MainWindow()
    epos, al, _ni = files
    try:
        window._on_dataset_loaded(Dataset(name="m0", epos=read_epos(epos[0]), ranges=read_rrng(al)))
        _pump_events(app, seconds=1.0)
    except BaseException:
        _close_widget(window)
        raise
    return app, window


def test_the_entry_above_the_dataset_list_shows_the_page_and_a_dataset_brings_its_tabs_back(files):
    from test_app import _pump_events

    from lime_apt.app.main_window import META_ENTRY_TEXT

    app, window = _window(files)
    try:
        assert window._meta_entry.item(0).text() == META_ENTRY_TEXT == "Meta analysis"
        assert not window._meta_entry.item(0).icon().isNull()
        assert not window.meta_analysis_shown() and window._right_area.currentWidget() is window._view_area
        window._meta_entry.setCurrentRow(0)  # a click on the entry
        assert window.meta_analysis_shown() and window._current_view() is window._meta_view
        assert not window._dataset_list.selectedItems() and window._dataset_list.currentRow() == 0
        epos, al, _ni = files
        window._meta_view.add_measurements(epos[:2], al)
        _settle(app, window._meta_view)
        window._dataset_list.itemPressed.emit(window._dataset_list.item(0))  # back to the dataset
        assert not window.meta_analysis_shown() and window._dataset_list.item(0).isSelected()
        assert not window._meta_entry.selectedItems()
        window._meta_entry.itemPressed.emit(window._meta_entry.item(0))
        assert window.meta_analysis_shown() and len(window._meta_view.measurements()) == 2  # its state stayed
        # a dataset loaded while the page is shown: its tabs come up
        from lime_apt.app.load_worker import Dataset

        window._on_dataset_loaded(Dataset(name="m1", epos=read_epos(epos[1]), ranges=read_rrng(al)))
        _pump_events(app, seconds=1.0)
        assert not window.meta_analysis_shown() and window._dataset_list.currentRow() == 1
    finally:
        _close_widget(window)


def test_the_entry_taking_the_focus_does_not_show_the_page(files):
    """The entry is the first widget of the focus chain, so a shown window gives it the focus, and a
    list that gets the focus without a current row makes its first row current (unselected). That
    showed the page instead of the dataset's tabs at every start of the app; only selecting the
    entry (a click, the space key) shows it."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication

    _, window = _window(files)
    try:
        for reason in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.TabFocusReason):
            window._meta_entry.setCurrentRow(-1)
            window._show_dataset_tabs()
            QApplication.sendEvent(window._meta_entry, QFocusEvent(QEvent.Type.FocusIn, reason))
            assert window._meta_entry.currentRow() == 0  # what Qt does on focus
            assert not window.meta_analysis_shown(), reason
            assert window._current_view() is window._view_area.currentWidget().currentWidget()
        window._meta_entry.item(0).setSelected(True)  # the space key on the focused entry
        assert window.meta_analysis_shown()
    finally:
        _close_widget(window)


def test_the_page_does_not_raise_the_windows_minimum_size_above_the_limit(files):
    from test_window_size import _WINDOW_SURROUND, MAX_MIN_HEIGHT, MAX_MIN_WIDTH

    _, window = _window(files)
    try:
        window._show_meta_analysis()
        hint = window._meta_view.minimumSizeHint()
        assert hint.width() + _WINDOW_SURROUND[0] <= MAX_MIN_WIDTH and hint.height() + _WINDOW_SURROUND[1] <= MAX_MIN_HEIGHT, hint
        assert window._right_area.minimumSizeHint() == window._meta_view.minimumSizeHint() or window._right_area.minimumSizeHint().height() <= MAX_MIN_HEIGHT
    finally:
        _close_widget(window)


def test_closing_the_window_stops_a_running_computation(files, monkeypatch):
    from lime_apt.app import meta_analysis_view as module

    app, window = _window(files)
    started = []
    original = compare.extract

    def watched(*args, **kwargs):
        started.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module.compare, "extract", watched)
    try:
        epos, al, _ni = files
        view = window._meta_view
        view.add_measurements(epos, al)
        _settle(app, view)
        view.compute()
        window.close()  # closeEvent: cancel and wait
        assert not view.is_computing()
        app.processEvents()
        assert len(started) <= len(epos)
    finally:
        _close_widget(window)


def test_masses_are_those_of_the_synthetic_dataset():
    """Guard for the helpers above: the masses the files are made of."""
    assert (AL_LOW, AL_HIGH, ALO) == (27.0, 13.5, 43.0)


# --- issue #130: the legend at any export size, and switched off ------------------------------------


def _export_geometry(view, **settings):
    """What an export of the plot shows: points under the legend, whether the legend lies within the
    plot item and clear of or inside the plot area, and the plot area's share of the page's width."""
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    seen = {}

    def describe(*_args):
        plot = view._plot.getPlotItem()
        seen["height_share"] = plot.getViewBox().height() / plot.height()
        seen["size_pt"] = (plot.width(), plot.height())
        frame = plot.getViewBox().sceneBoundingRect()
        legend = view._legend.sceneBoundingRect()
        shown = view._legend.isVisible()
        page = plot.sceneBoundingRect().adjusted(-0.5, -0.5, 0.5, 0.5)
        seen.update(
            shown=shown,
            under=_points_under_legend(view) if shown else 0,
            in_page=page.contains(legend),
            whole=frame.adjusted(-0.5, -0.5, 0.5, 0.5).contains(legend) or not frame.intersects(legend),
            inside=frame.intersects(legend),
            width_share=frame.width() / page.width(),
        )
        return {}

    (entry,) = exportable_plots(view)
    seen["warning"] = render_plot(entry, ExportSettings(dpi=100, **settings), describe=describe).warning
    return seen


def _legend_screen_state(view):
    app = _app()
    app.processEvents()
    plot = view._plot.getPlotItem()
    return (view._legend.parentItem() is plot, view._legend_room_shown, view._legend.columnCount,
            view._legend.pos().toTuple(), plot.getViewBox().viewRange())  # fmt: skip


def _long_legend(view):
    """Every measurement named in the legend, with long names."""
    for k, m in enumerate(view.measurements()):
        m.metadata["label"] = f"Chalcogenide thin-film specimen {k}"
    view._clouds_check.setChecked(True)
    view._fit_checks[1].setChecked(True)
    view._fit_checks[2].setChecked(True)
    view._color_check.setChecked(False)
    view._replot()


SIZES = [(90, 90, 9), (120, 90, 9), (160, 90, 9), (90, 60, 9), (90, 90, 14), (160, 50, 9)]


@pytest.mark.parametrize("where", ["inside", "outside"])
@pytest.mark.parametrize("color_bar", [False, True])
def test_at_any_export_size_the_legend_covers_nothing_and_is_whole(files, where, color_bar):
    """Issue #130: at narrow sizes the legend, two columns wide, reached beyond the plot area and was
    cut off; where it was higher than 80 % of the area it covered data; outside it squeezed the plot
    area to a strip."""
    from gui_helpers import show_at

    from lime_apt.app.meta_analysis_view import LEGEND_MIN_PLOT, LEGEND_MIN_PLOT_HEIGHT

    _, view = _view_with(files)
    try:
        show_at(view, 1400, 1000)
        _long_legend(view)
        view._color_check.setChecked(color_bar)
        view._legend_combo.setCurrentIndex(view._legend_combo.findData(where))
        before = _legend_screen_state(view)
        for width, height, font in SIZES:
            seen = _export_geometry(view, width_mm=width, height_mm=height, font_size_pt=font)
            case = (width, height, font, seen)
            assert seen["under"] == 0 and seen["whole"], case
            # the figure has the size asked for, not one shrunk to fit afterwards
            assert seen["size_pt"] == pytest.approx((width / 25.4 * 72, height / 25.4 * 72), abs=0.5), case
            assert seen["width_share"] > LEGEND_MIN_PLOT - 0.01, case
            # the plot keeps its room, or the export says that it cannot; the usual sizes never need to
            assert bool(seen["warning"]) == (not seen["in_page"]), case
            assert seen["height_share"] > LEGEND_MIN_PLOT_HEIGHT - 0.01, case
            if (height, font) == (90, 9) and color_bar:  # no names in the legend
                assert not seen["warning"], case
            if where == "outside":
                assert not seen["inside"], case
        assert _legend_screen_state(view) == before  # the export leaves the screen as it was
    finally:
        _close_widget(view)


def test_a_legend_inside_that_fits_stays_inside(files):
    from gui_helpers import show_at

    _, view = _view_with(files)
    try:
        show_at(view, 1400, 1000)
        view._legend_combo.setCurrentIndex(view._legend_combo.findData("inside"))
        for width in (120, 160):
            assert _export_geometry(view, width_mm=width, height_mm=90)["inside"], width
    finally:
        _close_widget(view)


def test_without_the_legend_an_export_keeps_no_room_for_it(files):
    from gui_helpers import show_at

    _, view = _view_with(files)
    try:
        show_at(view, 1400, 1000)
        view._legend_combo.setCurrentIndex(view._legend_combo.findData("outside"))
        before = _legend_screen_state(view)
        with_legend = _export_geometry(view, width_mm=160, height_mm=90)
        without = _export_geometry(view, width_mm=160, height_mm=90, legend=False)
        assert not without["shown"] and without["width_share"] > with_legend["width_share"] + 0.1
        assert view._legend.isVisible() and _legend_screen_state(view) == before
    finally:
        _close_widget(view)


def test_the_dialog_warns_where_the_legend_leaves_the_plot_no_room(files):
    from gui_helpers import show_at

    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    _, view = _view_with(files)
    try:
        show_at(view, 1400, 1000)
        _long_legend(view)
        (entry,) = exportable_plots(view)
        dialog = PlotExportDialog(entry)
        try:
            dialog._width_spin.setValue(60.0)
            dialog._height_spin.setValue(40.0)
            dialog.update_preview()
            assert "legend does not fit" in dialog._size_label.text()
            dialog._legend_check.setChecked(False)
            dialog.update_preview()
            assert "legend" not in dialog._size_label.text()
        finally:
            _close_widget(dialog)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", ["prototype", "garbage"])
def test_a_session_that_cannot_be_opened_shows_a_banner_and_keeps_the_page(files, tmp_path, monkeypatch, kind):
    """Issue #132: the prototype file before version 1 raised `KeyError: 'arrays'`."""
    from PySide6.QtWidgets import QFileDialog
    from test_compare_session import prototype_session

    from lime_apt.app import meta_analysis_view

    path = tmp_path / "old.limecompare"
    if kind == "prototype":
        prototype_session(path)
    else:
        path.write_bytes(b"not a session")
    _, view = _view_with(files, n=2, compute=False)
    try:
        before = [m.id for m in view.measurements()]
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
        logged = []  # only the message: a captured record would keep the traceback and with it the view
        monkeypatch.setattr(meta_analysis_view.log, "exception", logged.append)
        view._on_open()
        assert logged == ["The session could not be opened"]
        text = view._error_banner.text()
        assert "The session could not be opened" in text and "old.limecompare" in text, text
        assert ("development version" in text) == (kind == "prototype"), text
        assert [m.id for m in view.measurements()] == before
    finally:
        _close_widget(view)
