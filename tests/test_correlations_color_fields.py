"""Correlations: the fields "Color min" and "max" are shown with the 2D histogram only (issue #118,
step 2d). In the PME profile there is no color scale, and the fields stood there without effect."""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")


def test_the_color_fields_follow_the_mode(tmp_path):
    from lime_apt.app.correlations_view import CorrelationsView

    app = _app()
    view = CorrelationsView()
    try:
        view.resize(1200, 800)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        fields = (view._color_levels.min_label, view._color_levels.min_spin, view._color_levels.max_label, view._color_levels.max_spin)
        assert all(w.isVisibleTo(view) for w in fields)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("pme_profile"))
        _pump_until_idle(app)
        assert not any(w.isVisibleTo(view) for w in fields)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("histogram"))
        _pump_until_idle(app)
        assert all(w.isVisibleTo(view) for w in fields)
    finally:
        _close_widget(view)
