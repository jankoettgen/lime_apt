"""Logarithmic axes write a number at the powers of ten only, in every view that has one (issue #128).

The mass spectrum's count axis did so since issue #123 (`DecadeLabelZoomAxisItem`); the pulse statistics
(always logarithmic) and the pair correlation's g(r) (logarithmic on request) labelled the ticks 2, 3, ...
9 of a decade as well whenever the plot spanned fewer than about four decades.
"""

from __future__ import annotations

import math
import re

import pytest
from test_app import _close_widget
from test_mass_spectrum_tof import _drawn_labels
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

# pyqtgraph writes the decades 10^-4 .. 1 as decimals ("%0.1g"), the others with a superscript exponent
_DECADE = re.compile(r"1|0\.0{0,3}1|10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]*")


def _check_decades_only(axis) -> None:
    assert axis.logMode
    labels = [text for text in _drawn_labels(axis) if text]
    assert all(_DECADE.fullmatch(text) for text in labels), labels
    # a tick inside a decade has no number, whatever the range shown
    strings = axis.tickStrings([2.0 + math.log10(3.0), 3.0, 3.0 + math.log10(2.0)], 1.0, 1.0)
    assert strings[0] == "" and strings[2] == "" and strings[1].startswith("10"), strings


def test_the_pulse_statistics_count_axis_labels_only_powers_of_ten(tmp_path):
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    app = _app()
    view = PulseStatisticsView()
    try:
        view.resize(1200, 700)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        _check_decades_only(view._plot.getAxis("left"))
    finally:
        _close_widget(view)


def test_the_g_of_r_axis_labels_only_powers_of_ten_on_a_log_scale(tmp_path):
    from lime_apt.app.detector_view import PairCorrelationView

    app = _app()
    view = PairCorrelationView()
    try:
        view.resize(1200, 700)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        view._log_checkbox.setChecked(True)
        _pump_until_idle(app)
        assert view._last_result is not None
        _check_decades_only(view._plot.getAxis("left"))
        # the linear scale keeps its ordinary labels
        view._log_checkbox.setChecked(False)
        _pump_until_idle(app)
        axis = view._plot.getAxis("left")
        assert axis.tickStrings([0.5, 1.0, 1.5], 1.0, 0.5) == ["0.5", "1.0", "1.5"]
    finally:
        _close_widget(view)
