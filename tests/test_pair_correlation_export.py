""""Export data…" of the pair correlation's mode 2 writes the densities as computed (issue #118, step 2d).

On the logarithmic axis an empty bin is drawn at a floor (half the smallest positive density), since
log10(0) cannot be drawn; the data export read that floor back as if it were the density -- found when
the exports were run for the user guide. An empty bin is 0 in the file now, whatever the axis.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")


@pytest.mark.parametrize("log", [True, False])
def test_the_exported_densities_are_the_computed_ones(tmp_path, log):
    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.detector_view import PairCorrelationView

    app = _app()
    view = PairCorrelationView()
    try:
        view.resize(900, 600)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        view._log_checkbox.setChecked(log)
        _pump_until_idle(app)
        result = view._last_result
        expected = {
            "Within multiple events": np.nan_to_num(result.multiple_density, nan=0.0),
            "Successive single hits": np.nan_to_num(result.single_density, nan=0.0),
        }
        assert any((d == 0).any() for d in expected.values()), "the case needs an empty bin"
        (entry,) = exportable_plots(view)
        table = plot_data(entry)
        y_column = next(c for c in table.columns if c.startswith("y"))
        blocks = [b for b in table.blocks if len(b.columns.get(y_column, ())) > 0]  # an empty one writes no row
        assert sorted(b.name for b in blocks) == sorted(expected)
        for block in blocks:
            assert np.array_equal(np.asarray(block.columns[y_column], dtype=float), expected[block.name]), block.name
    finally:
        _close_widget(view)


@pytest.mark.parametrize("log", [True, False])
def test_mode_1_exports_every_bin_with_a_g_also_g_0_on_the_log_axis(tmp_path, log):
    """g(r): one row per bin that has a g (a control pair), g = 0 included; the logarithmic axis
    cannot draw 0 and left those bins out of the export too (issue #118, step 2d)."""
    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.detector_view import PairCorrelationView

    app = _app()
    view = PairCorrelationView()
    try:
        view.resize(900, 600)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        view._log_checkbox.setChecked(log)
        _pump_until_idle(app)
        result = view._last_result
        finite = np.isfinite(result.g)
        assert (result.g[finite] == 0).any(), "the case needs a bin with g = 0"
        centers = (result.bin_edges[:-1] + result.bin_edges[1:]) / 2
        (entry,) = exportable_plots(view)
        table = plot_data(entry)
        (block,) = [b for b in table.blocks if len(b.columns.get("y", ())) > 0]
        x_column = next(c for c in table.columns if c.startswith("x"))
        assert np.array_equal(np.asarray(block.columns[x_column], dtype=float), centers[finite])
        assert np.array_equal(np.asarray(block.columns["y"], dtype=float), result.g[finite])
        assert np.array_equal(np.asarray(block.columns["error"], dtype=float), np.nan_to_num(result.g_err[finite]))
    finally:
        _close_widget(view)
