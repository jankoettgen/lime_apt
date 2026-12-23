"""The density axis of the pair correlation's mode 2 is in 1/mm, unscaled (issue #118, step 2d).

pyqtgraph gives an axis with a unit an SI prefix of its own choosing: the densities of mode 2 (area 1
over tens of millimetres, so mostly below 1/mm) were drawn a thousand times larger, with the label
"Probability density (m1/mm)" -- found in the user guide's picture. The other views with units switch
the prefix off (`enableAutoSIPrefix(False)`); this one does too now, on both axes.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")


def test_the_density_axis_has_no_si_prefix(tmp_path):
    from lime_apt.app.detector_view import PairCorrelationView

    app = _app()
    view = PairCorrelationView()
    try:
        view.resize(900, 600)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        _pump_until_idle(app)
        assert view._last_result is not None
        for side in ("left", "bottom"):
            axis = view._plot.getAxis(side)
            assert axis.autoSIPrefixScale == 1.0, side
        label = view._plot.getAxis("left").labelString()
        assert "(1/mm)" in label and "m1/mm" not in label
    finally:
        _close_widget(view)
