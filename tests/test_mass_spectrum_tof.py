"""Mass spectrum view: the spectrum over the time of flight (issue #123).

"x-axis: m/n (Da) | ToF (ns)" switches the histogram between the mass-to-charge ratio (the default,
exactly as before) and the raw time of flight of the `.epos` file (`EPOS_DTYPE`: ns). The ranges are
ranges of m/n and are left out of the ToF view, with the range table beside it.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _view(tmp_path):
    from lime_apt.app.mass_spectrum_view import MassSpectrumView

    app = _app()
    dataset = _dataset(tmp_path)
    view = MassSpectrumView()
    view.resize(1400, 800)
    view.show()
    view.set_dataset(dataset)
    _pump_until_idle(app)
    return app, view, dataset


def _switch(app, view, axis):
    view._x_axis_combo.setCurrentIndex(view._x_axis_combo.findData(axis))
    _pump_until_idle(app)


def _expected(values, bin_width):
    lo, hi = float(np.min(values)), float(np.max(values))
    edges = np.linspace(lo, hi, round((hi - lo) / bin_width) + 1)
    return edges, np.histogram(values, bins=edges)[0]


def test_the_default_is_m_over_n_and_bit_identical_to_the_mass_spectrum(tmp_path):
    from lime_apt.analysis.spectrum import mass_spectrum

    _, view, dataset = _view(tmp_path)
    try:
        assert view._x_axis_combo.currentData() == "mn"
        m_n = dataset.epos.m_n
        expected = mass_spectrum(m_n, 0.1, (float(np.min(m_n)), float(np.max(m_n))))
        assert np.array_equal(view._last_edges, expected.edges) and np.array_equal(view._last_counts, expected.counts)
        assert view._plot.getAxis("bottom").labelText == "m/n"
        assert view._plot.getAxis("bottom").labelUnits == "Da"
        assert view._range_curves and view._range_table.isVisibleTo(view)
    finally:
        _close_widget(view)


def test_the_tof_spectrum_is_the_histogram_of_the_raw_time_of_flight_in_ns(tmp_path):
    app, view, dataset = _view(tmp_path)
    try:
        _switch(app, view, "tof")
        tof = np.asarray(dataset.epos.tof)
        edges, counts = _expected(tof, view._tof_bin_width_spin.value())
        assert np.array_equal(view._last_edges, edges) and np.array_equal(view._last_counts, counts)
        assert counts.sum() == tof.size  # every ion, whatever the multiplicity
        assert view._plot.getAxis("bottom").labelUnits == "ns"
        assert "time of flight" in view._plot.getAxis("bottom").labelText
        assert np.array_equal(np.asarray(view._curve.xData), edges)
    finally:
        _close_widget(view)


def test_the_bin_width_has_a_control_of_its_own_in_ns_and_recomputes(tmp_path):
    app, view, dataset = _view(tmp_path)
    try:
        assert view._bin_width_spin.isVisibleTo(view) and not view._tof_bin_width_spin.isVisibleTo(view)
        _switch(app, view, "tof")
        assert view._tof_bin_width_spin.isVisibleTo(view) and not view._bin_width_spin.isVisibleTo(view)
        assert view._tof_bin_width_spin.suffix().strip() == "ns" and view._bin_width_spin.suffix().strip() == "Da"
        view._tof_bin_width_spin.setValue(5.0)
        _pump_until_idle(app)
        edges, counts = _expected(np.asarray(dataset.epos.tof), 5.0)
        assert np.array_equal(view._last_edges, edges) and np.array_equal(view._last_counts, counts)
        assert view._bin_width_spin.value() == pytest.approx(0.1)  # the Da width is untouched
    finally:
        _close_widget(view)


def test_the_ranges_and_their_table_are_left_out_of_the_tof_view_and_back_in_m_over_n(tmp_path):
    app, view, _ = _view(tmp_path)
    try:
        assert len(view._range_curves) > 0
        _switch(app, view, "tof")
        assert view._range_curves == [] and not view._range_table.isVisibleTo(view)
        assert "m/n" in view._range_hint_label.text() and view._range_hint_label.isVisibleTo(view)
        view.refresh_species_selection()  # a species (de)selected meanwhile must not bring them back
        assert view._range_curves == []
        _switch(app, view, "mn")
        assert len(view._range_curves) > 0 and view._range_table.isVisibleTo(view)
        assert not view._range_hint_label.isVisibleTo(view)
    finally:
        _close_widget(view)


def test_log_y_and_the_zoom_work_on_the_tof_axis(tmp_path):
    app, view, _ = _view(tmp_path)
    try:
        _switch(app, view, "tof")
        view._log_checkbox.setChecked(True)
        assert view._plot.getPlotItem().ctrl.logYCheck.isChecked()
        view._plot.setXRange(1000.0, 2000.0, padding=0)
        assert view._plot.getViewBox().viewRange()[0] == pytest.approx([1000.0, 2000.0])
        view._reset_zoom()
        low, high = view._plot.getViewBox().viewRange()[0]
        assert low <= view._last_edges[0] + 1e-9 and high >= view._last_edges[-1] - 1e-9
    finally:
        _close_widget(view)


def test_the_data_export_and_the_parameters_name_the_axis(tmp_path):
    from test_plot_data import _read

    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    app, view, _ = _view(tmp_path)
    try:
        entry = exportable_plots(view)[0]
        _, header, _rows = _read(export_data(entry, tmp_path / "mn.csv").read_text(encoding="utf-8"))
        assert header[:3] == ["series", "x_low [Da]", "x_high [Da]"]
        assert view.plot_parameters()["x-axis"] == "m/n (Da)"
        _switch(app, view, "tof")
        _, header, _rows = _read(export_data(entry, tmp_path / "tof.csv").read_text(encoding="utf-8"))
        assert header[:2] == ["x_low [ns]", "x_high [ns]"]
        assert "series" not in header  # only the curve of all ions: no range series in the ToF view
        parameters = view.plot_parameters()
        assert parameters["x-axis"] == "time of flight (ns)" and "Bin width [ns]" in parameters and "Bin width [Da]" not in parameters
        assert "ranges" in parameters["colored areas"] and "m/n" in parameters["colored areas"]
    finally:
        _close_widget(view)


def test_the_axis_and_the_tof_bin_width_are_remembered_and_reset(tmp_path):
    from lime_apt.app.mass_spectrum_view import MassSpectrumView

    app, view, _ = _view(tmp_path)
    try:
        _switch(app, view, "tof")
        view._tof_bin_width_spin.setValue(2.0)
        _pump_until_idle(app)
    finally:
        _close_widget(view)
    second = MassSpectrumView()
    try:
        assert second._x_axis_combo.currentData() == "tof" and second._tof_bin_width_spin.value() == 2.0
        assert "x_axis" in second._view_settings.names() and "bin_width" in second._view_settings.names()
        assert second._view_settings.default("x_axis") == "mn"
    finally:
        _close_widget(second)


def test_the_explanation_and_the_tooltips_say_what_the_tof_view_leaves_out(tmp_path):
    _, view, _ = _view(tmp_path)
    try:
        card = view._explanation_label
        for text in (card._details, view._x_axis_combo.toolTip()):
            assert "time of flight" in text and "ns" in text
            assert "ranges" in text and "m/n" in text
        assert "time of flight" in card._summary or "time of flight" in card._details
        details = card._details
        assert "raw" in details and "not corrected" in details and "voltage" in details and "flight path" in details
        assert "wider" in details and "changes" in details  # peaks are broader: the voltage changes during the run
        assert "ns" in view._tof_bin_width_spin.toolTip() and "Da" in view._bin_width_spin.toolTip()
    finally:
        _close_widget(view)


def test_without_a_range_file_the_tof_view_works(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.mass_spectrum_view import MassSpectrumView
    from lime_apt.io.epos import read_epos

    app = _app()
    make_epos_file(tmp_path / "n.epos", np.random.default_rng(1).choice([1, 2], size=500), seed=1)
    dataset = Dataset(name="n", epos=read_epos(tmp_path / "n.epos"), ranges=None)
    view = MassSpectrumView()
    try:
        view.show()
        view.set_dataset(dataset)
        _pump_until_idle(app)
        _switch(app, view, "tof")
        assert view._last_counts.sum() == dataset.epos.tof.size and view._range_curves == []
    finally:
        _close_widget(view)


def _drawn_labels(axis) -> list[str]:
    """The labels the axis draws now (its text specs), as painted into a picture."""
    from PySide6.QtGui import QPainter, QPicture

    picture = QPicture()
    painter = QPainter(picture)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return [text for _rect, _flags, text in (specs[2] if specs else [])]


def test_the_log_axis_labels_only_powers_of_ten_on_both_x_axes(tmp_path):
    """Between the powers of ten there are ticks without a number (pyqtgraph labels the ticks 2, 3, ... of a
    decade as well when the spectrum spans fewer than about four decades, as the time-of-flight spectrum does
    -- a label that then also stood cut off at the top of the plot): the same setting for both axes."""
    import re

    app, view, _ = _view(tmp_path)
    try:
        view._bin_width_spin.setValue(10.0)  # hundreds of ions per bin: a few decades of counts
        view._tof_bin_width_spin.setValue(100.0)
        _pump_until_idle(app)
        view._log_checkbox.setChecked(True)
        classes = []
        for axis_name in ("mn", "tof"):
            _switch(app, view, axis_name)
            axis = view._plot.getAxis("left")
            classes.append(type(axis))
            assert axis.logMode
            labels = [text for text in _drawn_labels(axis) if text]
            assert labels, axis_name
            assert all(re.fullmatch(r"1|10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]*", text) for text in labels), (axis_name, labels)
        assert classes[0] is classes[1]
        # a tick inside a decade has no number, whatever the range
        import numpy as np

        values = [2.0 + np.log10(3), 3.0, 3.0 + np.log10(2)]
        strings = view._plot.getAxis("left").tickStrings(values, 1.0, 1.0)
        assert strings[0] == "" and strings[2] == "" and strings[1].startswith("10")
    finally:
        _close_widget(view)
