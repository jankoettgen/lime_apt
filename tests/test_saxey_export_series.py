"""The map of the Saxey export is named "Saxey histogram" where tracks make the file one of several
series (issue #118, step 2d: it was "series 1", the name the data export gives an unnamed series)."""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")


def test_the_map_is_the_series_saxey_histogram_beside_the_tracks(tmp_path):
    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.saxey_view import SaxeyView

    app = _app()
    view = SaxeyView()
    try:
        view.resize(1200, 900)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        entry = next(e for e in exportable_plots(view) if e.title == "Saxey histogram")
        # A track drawn makes the file long format: draw one by hand, as "Show decay tracks" does.
        import numpy as np
        import pyqtgraph as pg

        from lime_apt.app._plot_data import annotate_export

        track = pg.PlotDataItem(np.array([30.0, 40.0]), np.array([40.0, 30.0]))
        annotate_export(track, name="decay track #1 test")
        view._plot.addItem(track)
        names = [block.name for block in plot_data(entry).blocks]
        assert names == ["Saxey histogram", "decay track #1 test"]
        view._plot.removeItem(track)
    finally:
        _close_widget(view)
