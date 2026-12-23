""""Fix range to 0-1" switched while the 3D volume or Interface tab computes (issue #157).

A worker gets the state of the check box when it starts (`fixed_range`) and computes the color
range of its result with it (`lo`/`hi`, and the voxels' color index from them). Switching the check
box starts no computation: it sets the range of the result on display (`_on_fixed_range_toggled`).
A result that was still being computed then arrived with the range of the previous state, while
the check box showed the new one. The view now sets the range of an arriving result from the check
box as it is, with the same function the check box uses, when it differs from the worker's.

Each computation is held at a gate (`gui_helpers.WorkerGate`) while the check box is clicked; at
rest the result's range, color index and color levels are those of a view that had the new state
before it computed, its values are unchanged, and no computation was added.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

# The three tabs and modes, the worker of the computation that is held, and the voxel size before
# and after the change that starts it, with the minimum occupancy. The 3D volume's and the
# isosurface's voxels are coarse: finer ones give a data range of exactly 0 to 1 on this dataset, the
# same as fixed, and the test would show nothing.
CASES = {
    "3d volume": ("PmeVolumeWorker", 30.0, 25.0, 40),
    "2d map": ("PmeMapWorker", 10.0, 8.0, 5),
    "interface plane": ("InterfaceWorker", 10.0, 8.0, 5),
    "interface isosurface": ("IsoFeatureWorker", 30.0, 25.0, 40),
}


def _app():
    from test_plot_export_views import _app

    return _app()


def _settle(app, view):
    from test_epos_dtypes import _pump_until_settled

    _pump_until_settled(app, view)
    assert view._running_method is None


def _view(app, dataset, case, fixed):
    """The tab of `case` with "Fix range to 0-1" in state `fixed` from the start, computed."""
    from test_app import _showing

    from lime_apt.app._settings_common import make_settings

    make_settings().clear()
    _, bin_size, _, min_counts = CASES[case]
    if case in ("3d volume", "2d map"):
        from lime_apt.app.pme_volume_view import PmeVolumeView

        view = PmeVolumeView()
        if case == "2d map":
            view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
    else:
        from lime_apt.app.interface_view import InterfaceView

        view = InterfaceView()
        if case == "interface isosurface":
            view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
    view._bin_size_spin.setValue(bin_size)
    view._min_counts_spin.setValue(min_counts)
    view._fixed_range_checkbox.setChecked(fixed)
    _showing(view)
    view.set_dataset(dataset)
    _settle(app, view)
    assert view._fixed_range_checkbox.isChecked() == fixed
    return view


def _result(view, case):
    return view._last_map if case == "2d map" else view._last_result


def _levels(view, case):
    levels = view._map_levels if case == "2d map" else view._color_levels
    return tuple(levels.levels())


def _data_range(result, case):
    """The finite minimum and maximum of the values the result's colors are of."""
    import numpy as np

    if case == "2d map":
        values = result.the_map.pme_map
    elif case == "3d volume":
        values = result.volume.pme_volume
    else:
        values = result.field
    return float(np.nanmin(values)), float(np.nanmax(values))


def _values(result):
    """Everything of a result but the check box state it was computed with."""
    return {k: v for k, v in vars(result).items() if k != "fixed_range"}


def _count_starts(monkeypatch):
    from lime_apt.app import _busy

    started = []
    start = _busy.BusyThread.start

    def counting(self, *args, **kwargs):
        started.append(type(self).__name__)
        start(self, *args, **kwargs)

    monkeypatch.setattr(_busy.BusyThread, "start", counting)
    return started


@pytest.mark.parametrize("switch", ["on to off", "off to on"])
@pytest.mark.parametrize("case", list(CASES))
def test_the_range_of_a_result_follows_the_check_box_switched_while_it_was_computed(tmp_path, monkeypatch, case, switch):
    from gui_helpers import WorkerGate
    from test_app import _close_widget
    from test_epos_dtypes import _same, _shown
    from test_pme_map_view import _ranged_dataset

    from lime_apt.app import interface_view, pme_volume_view

    app = _app()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    worker_name, _, new_bin_size, _ = CASES[case]
    module = pme_volume_view if case in ("3d volume", "2d map") else interface_view
    gate = WorkerGate(monkeypatch, getattr(module, worker_name))
    before = switch == "on to off"
    view = reference = None
    try:
        view = _view(app, _ranged_dataset(tmp_path / "a"), case, fixed=before)
        started = _count_starts(monkeypatch)
        gate.closed = True
        view._bin_size_spin.setValue(new_bin_size)
        gate.wait_held(app, 1)
        view._fixed_range_checkbox.click()  # as a user does
        assert view._fixed_range_checkbox.isChecked() == (not before)
        gate.open()
        _settle(app, view)
        assert started == [worker_name], f"the check box started a computation: {started}"

        reference = _view(app, _ranged_dataset(tmp_path / "b"), case, fixed=not before)
        reference._bin_size_spin.setValue(new_bin_size)
        _settle(app, reference)
        got, expected = _result(view, case), _result(reference, case)
        assert _data_range(expected, case) != (0.0, 1.0), "the data's own range must differ from 0-1"
        assert (got.lo, got.hi) == (expected.lo, expected.hi)
        assert _levels(view, case) == _levels(reference, case)
        _same(_values(got), _values(expected), f"{case} result")
        _same(_shown(view), _shown(reference), f"{case} shown")
    finally:
        gate.open()
        for v in (view, reference):
            if v is not None:
                _settle(app, v)
                _close_widget(v)
