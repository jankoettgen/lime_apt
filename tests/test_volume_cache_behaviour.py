"""The 3D views do not count the ions again for a threshold, smoothing, minimum occupancy (interface)
or profile axis (3D PME) change (issue #68): counted are the calls of `np.histogramdd`, so this
runs on the code before the voxel-count cache too, where every such change counted again."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dataset(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    rng = np.random.default_rng(0)
    path = tmp_path / "d.epos"
    make_epos_file(path, rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=0)
    return Dataset(name="d", epos=read_epos(path), ranges=None)


def _wait_for_new_result(app, view, before, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = view._worker
        if worker is not None and worker is not before and not worker.isRunning() and view._last_result is not None:
            app.processEvents()
            return worker
        time.sleep(0.01)
    raise AssertionError("no new result")


@pytest.mark.parametrize(
    "view_name, change",
    [("interface", "threshold"), ("interface", "sigma"), ("interface", "min_counts"), ("pme", "axis"), ("pme", "min_counts")],
)
def test_a_change_that_leaves_the_counts_alone_does_not_count_again(monkeypatch, tmp_path, view_name, change):
    app = _app()
    from test_app import _close_widget, _showing

    from lime_apt.app import interface_view as iv
    from lime_apt.app import pme_volume_view as pv

    calls = []
    histogramdd = np.histogramdd

    def counting(*args, **kwargs):
        calls.append(1)
        return histogramdd(*args, **kwargs)

    monkeypatch.setattr(np, "histogramdd", counting)
    view = iv.InterfaceView() if view_name == "interface" else pv.PmeVolumeView()
    try:
        _showing(view)
        view.set_dataset(_dataset(tmp_path))
        worker = _wait_for_new_result(app, view, None)
        counted = len(calls)
        assert counted > 0
        if change == "threshold":
            view._threshold_spin.setValue(view._threshold_spin.value() - 0.05)
        elif change == "sigma":
            view._sigma_spin.setValue(view._sigma_spin.value() + 1.0)
        elif change == "min_counts":
            view._min_counts_spin.setValue(view._min_counts_spin.value() + 2)
        else:
            view._axis_combo.setCurrentIndex((view._axis_combo.currentIndex() + 1) % view._axis_combo.count())
        worker = _wait_for_new_result(app, view, worker)
        assert len(calls) == counted, f"{len(calls) - counted} more np.histogramdd calls"
        view._bin_size_spin.setValue(view._bin_size_spin.value() + 1.0)  # another voxel size counts again
        _wait_for_new_result(app, view, worker)
        assert len(calls) > counted
    finally:
        _close_widget(view)
