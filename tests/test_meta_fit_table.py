"""The fit table of the meta analysis (issue #128): q with the sign of the curvature, q and the curvature
visible without scrolling in a window 1400 px wide, and the slope and curvature at the center of the
data in the table, its export ("Export fit parameters…") and the exported plot's parameters.
"""

from __future__ import annotations

import csv
import json
import math
import zipfile

import pytest
from test_app import _close_widget
from test_meta_analysis_view import (  # noqa: F401  (`files`: a fixture)
    _settle,
    _view_with,
    files,
)

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from lime_apt.analysis import compare
from lime_apt.app._plot_data import format_table_csv


def _means_fit(view, degree):
    x = [m.result.fields["Al:1"].means["field"] for m in view.measurements()]
    y = [100 * m.result.means["pme"] for m in view.measurements()]
    return compare.poly_fit(x, y, degree)


def test_the_table_export_and_parameters_give_slope_and_curvature_at_the_center(files):  # noqa: F811
    from lime_apt.app.meta_analysis_view import fit_column

    _, view = _view_with(files)
    try:
        for check in view._fit_checks.values():
            check.setChecked(True)
        rows = {row["fit"]: row for row in view.fit_rows() if row["data"] == "means"}
        table = view._fit_table
        export = view._fit_columns()
        # The file holds the series (a column named "series" was taken for the plot's series name and
        # written empty, issue #142).
        text = format_table_csv(view, "Fit parameters", export, {})
        lines = [line for line in text.splitlines() if not line.startswith("#")]
        assert [row["Series"] for row in csv.DictReader(lines)] == ["Al ++/+"] * len(view.fit_rows())
        for degree, name in ((1, "linear"), (2, "quadratic")):
            fit = _means_fit(view, degree)
            d = compare.derivatives_at_center(fit)
            row = rows[name]
            assert (row["x_center"], row["slope_center"], row["curvature_center"]) == (d.center, d.slope, d.curvature)
            assert (row["slope_center_err"], row["curvature_center_err"]) == (d.slope_error, d.curvature_error)
            r = [table.item(k, fit_column("Fit")).text() for k in range(table.rowCount())].index(name)
            assert table.item(r, fit_column("Slope at center")).text()
            curvature = table.item(r, fit_column("Curvature at center")).text()
            assert curvature == "0" if degree == 1 else curvature not in ("", "0")
        assert rows["quadratic"]["q"] == compare.q_value(_means_fit(view, 1), _means_fit(view, 2))
        assert math.copysign(1.0, rows["quadratic"]["q"]) == rows["quadratic"]["curvature"]
        header = table.horizontalHeaderItem(fit_column("Slope at center")).text()
        assert header == "Slope at center [%/(V/nm)]"
        assert table.horizontalHeaderItem(fit_column("Curvature at center")).text() == "Curvature at center [%/(V/nm)²]"
        for title in ("Center x [V/nm]", "Slope at center [%/(V/nm)]", "Slope at center error [%/(V/nm)]",
                      "Curvature at center [%/(V/nm)²]", "Curvature at center error [%/(V/nm)²]"):  # fmt: skip
            assert title in export, (title, list(export))
        assert export["Slope at center [%/(V/nm)]"][:3] == [rows[n]["slope_center"] for n in ("linear", "quadratic", "cubic")]
        parameters = view.plot_parameters()
        assert all("at the center x̄ = " in parameters[f"Fit {k}"] and "slope " in parameters[f"Fit {k}"] for k in (1, 2, 3))
    finally:
        _close_widget(view)


def test_q_and_the_curvature_show_without_scrolling_in_a_window_1400_px_wide(files):  # noqa: F811
    from PySide6.QtCore import Qt

    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.meta_analysis_view import fit_column

    app, view = _view_with(files)
    window = MainWindow()
    try:
        _close_widget(view)  # the page of the main window is the one measured
        meta = window._meta_view
        epos, al, _ni = files
        meta.add_measurements(epos, al)
        _settle(app, meta)
        meta._pixel_spin.setValue(10.0)
        meta.compute()
        _settle(app, meta)
        for check in meta._fit_checks.values():
            check.setChecked(True)
        meta._weighted_check.setChecked(True)  # the longest texts of the data column
        meta._fit_clouds_check.setChecked(True)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        window.resize(1400, 900)
        window.show()
        window._show_meta_analysis()
        for _ in range(20):
            app.processEvents()
        assert window.width() == 1400 and window.meta_analysis_shown()
        table = meta._fit_table
        header = table.horizontalHeader()
        assert table.horizontalScrollBar().value() == 0
        for title in ("q", "Curvature"):
            column = fit_column(title)
            right = header.sectionViewportPosition(column) + header.sectionSize(column)
            assert 0 <= header.sectionViewportPosition(column) and right <= table.viewport().width(), (title, right, table.viewport().width())
        # the data column cut short says what it holds in full as a tooltip
        data = [table.item(r, fit_column("Data")) for r in range(table.rowCount())]
        assert any("local points" in item.text() for item in data) and all(item.toolTip() == item.text() for item in data)
    finally:
        _close_widget(window)


def test_a_reopened_session_computes_q_again_with_the_sign_of_the_curvature(files, tmp_path):  # noqa: F811
    """q is not saved in the session file: nothing an older version wrote can carry the old sign."""
    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    app, view = _view_with(files)
    other = MetaAnalysisView()
    try:
        view._fit_checks[2].setChecked(True)
        path = tmp_path / "s.limecompare"
        view.save_session(path)
        with zipfile.ZipFile(path) as archive:
            saved = archive.read("session.json").decode("utf-8")
        json.loads(saved)
        assert '"q"' not in saved and "curvature" not in saved
        other.resize(1400, 1000)
        other.open_session(path)
        _settle(app, other)
        quadratic = next(row for row in other.fit_rows() if row["data"] == "means" and row["fit"] == "quadratic")
        assert quadratic["q"] == compare.q_value(_means_fit(other, 1), _means_fit(other, 2))
        assert math.copysign(1.0, quadratic["q"]) == compare.curvature_sign(_means_fit(other, 2))
    finally:
        _close_widget(other)
        _close_widget(view)
