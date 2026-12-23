"""Issue #88: the dead-time histogram's color scale is logarithmic (default) or linear.

Switching only changes how the cached counts are drawn: no new computation, the settings are
remembered like other display settings, the plot export and its metadata follow, the data export
stays in counts."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _built(tmp_path):
    from lime_apt.app.detector_view import DeadTimeView

    app = _app()
    view = DeadTimeView()
    view.resize(1400, 1000)
    view.show()
    view.set_dataset(_dataset(tmp_path))
    _pump_until_idle(app)
    return view


def _counts(view) -> np.ndarray:
    return view._counts


def _pixel_lut_index(view, i: int, j: int) -> int:
    """The index into the color table of the bin (i, j), read back from the rendered image."""
    image = view._image
    image.render()
    rgb = image.qimage.pixelColor(i, j)
    lut = np.asarray(image.lut)
    matches = np.flatnonzero(np.all(lut[:, :3] == (rgb.red(), rgb.green(), rgb.blue()), axis=1))
    assert matches.size, "pixel color not in the color table"
    return int(matches[0])


def test_default_is_the_logarithmic_scale_unchanged(tmp_path):
    from lime_apt.app._color_levels_common import LOG_COUNTS, auto_range, count_ticks

    view = _built(tmp_path)
    try:
        assert view._log_color_checkbox.isChecked()
        counts = _counts(view).astype(np.float64)
        with np.errstate(divide="ignore"):
            expected = np.where(counts > 0, np.log10(counts), np.nan)
        assert np.array_equal(view._image.image, expected, equal_nan=True)
        assert view._color_levels.scale()[0] == LOG_COUNTS
        assert tuple(view._color_levels.levels()) == pytest.approx(auto_range(expected))
        assert view._color_bar.axis._tickLevels == count_ticks()
    finally:
        _close_widget(view)


def test_linear_scale_colors_are_linear_in_the_count(tmp_path):
    from lime_apt.app._color_levels_common import LINEAR

    view = _built(tmp_path)
    try:
        log_levels = tuple(view._color_levels.levels())
        view._log_color_checkbox.setChecked(False)
        counts = _counts(view).astype(np.float64)
        # Empty bins are not drawn on either scale.
        assert np.array_equal(view._image.image, np.where(counts > 0, counts, np.nan), equal_nan=True)
        assert view._color_levels.scale()[0] == LINEAR
        lo, hi = view._color_levels.levels()
        # Lower end: the smallest possible count of an occupied bin; upper end: the log scale's
        # automatic end, in counts, so that a switch changes the scale only.
        assert lo == 1.0
        assert hi == pytest.approx(10.0 ** log_levels[1])
        assert hi == round(hi)
        n = len(view._image.lut)
        occupied = np.argwhere(counts > 0)
        rng = np.random.default_rng(0)
        picks = [tuple(occupied[k]) for k in rng.choice(len(occupied), size=min(40, len(occupied)), replace=False)]
        picks.append(tuple(np.argwhere(counts == counts.max())[0]))
        for i, j in picks:
            reference = int(np.clip((counts[i, j] - lo) / (hi - lo) * n, 0, n - 1))
            assert abs(_pixel_lut_index(view, i, j) - reference) <= 1, (i, j, counts[i, j])
        # An empty bin is transparent (the plot background), not the lowest color.
        empty = np.argwhere(counts == 0)
        assert len(empty)
        view._image.render()
        assert view._image.qimage.pixelColor(int(empty[0][0]), int(empty[0][1])).alpha() == 0
        # Linear ticks: no count-decade labels at log10 positions.
        assert view._color_bar.axis._tickLevels is None
    finally:
        _close_widget(view)


def test_switching_does_not_recompute(tmp_path, monkeypatch):
    from lime_apt.app import detector_view

    view = _built(tmp_path)
    try:
        calls = []
        monkeypatch.setattr(detector_view, "dead_time_histogram", lambda *a, **k: calls.append(1))
        starts = []
        monkeypatch.setattr(detector_view.DeadTimeWorker, "start", lambda self: starts.append(1))
        log_image = np.array(view._image.image)
        view._log_color_checkbox.setChecked(False)
        view._log_color_checkbox.setChecked(True)
        assert calls == [] and starts == []
        assert np.array_equal(view._image.image, log_image, equal_nan=True)
    finally:
        _close_widget(view)


def test_the_setting_is_remembered_and_reset_sets_it_back_to_log(tmp_path):
    from test_view_settings import _stored

    # The second view gets a folder of its own: on Windows the first dataset's file stays mapped
    # and cannot be written again.
    second_folder = tmp_path / "second"
    second_folder.mkdir()
    open_views = []
    try:
        view = _built(tmp_path)
        open_views.append(view)
        view._log_color_checkbox.setChecked(False)
        assert json.loads(_stored(view._view_settings.group)["log_color"]) is False
        _close_widget(open_views.pop())
        view = _built(second_folder)
        open_views.append(view)
        assert not view._log_color_checkbox.isChecked()
        assert view._color_levels.scale()[0] == "linear"
        view._view_settings.reset_button().click()
        _pump_until_idle(_app())
        assert view._log_color_checkbox.isChecked()
        assert view._color_levels.scale()[0] == "log_counts"
        assert "log_color" not in _stored(view._view_settings.group)
    finally:
        for view in open_views:
            _close_widget(view)


def test_export_records_the_setting_and_the_data_export_stays_in_counts(tmp_path):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )

    view = _built(tmp_path)
    try:
        entry = exportable_plots(view)[0]
        assert view.plot_parameters()["Logarithmic color scale"] is True
        view._log_color_checkbox.setChecked(False)
        _pump_until_idle(_app())
        assert view.plot_parameters()["Logarithmic color scale"] is False
        meta = plot_metadata(entry, ExportSettings())
        assert meta["Parameters"]["Logarithmic color scale"] is False
        assert meta["Plot"]["color scale"] == "linear"
        text = export_data(entry, tmp_path / "map.csv").read_text(encoding="utf-8")
        rows = [r for r in csv.reader(line for line in text.splitlines() if line and not line.startswith("#"))]
        assert rows[0][-1] == "value [pairs]"
        values = [float(r[-1]) for r in rows[1:]]
        counts = _counts(view).ravel()
        assert sorted(values) == sorted(float(c) for c in counts)
    finally:
        _close_widget(view)


def test_linear_upper_end_is_the_log_scales_automatic_end_for_spread_out_counts(tmp_path):
    """The synthetic result holds only 1s; counts with a long tail show that the upper end is the
    99.5 % point on both scales (and so not the maximum), and a user-set range survives."""
    view = _built(tmp_path)
    try:
        rng = np.random.default_rng(3)
        counts = rng.poisson(3.0, size=(150, 150)).astype(np.float64)
        counts[:5] = 0.0
        counts[0, 0] = 5000.0  # an outlier the automatic end must not follow
        view._counts = counts
        view._log_color_checkbox.setChecked(False)
        view._show_counts()
        lo, hi = view._color_levels.levels()
        expected = float(np.percentile(counts[counts > 0], 99.5, method="higher"))
        assert (lo, hi) == (1.0, expected) and expected < counts.max()
        view._log_color_checkbox.setChecked(True)
        assert view._color_levels.levels()[1] == pytest.approx(np.log10(expected))
        view._log_color_checkbox.setChecked(False)
        view._color_levels.max_spin.setValue(40.0)
        view._color_levels.min_spin.setValue(2.0)
        assert tuple(view._color_levels.levels()) == (2.0, 40.0)
        view._show_counts()  # a new result keeps a hand-set range
        assert tuple(view._color_levels.levels()) == (2.0, 40.0)
    finally:
        _close_widget(view)
