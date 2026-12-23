"""Pair correlation without work that does not depend on the change (issue #68).

- `pair_correlation` with explicit bin edges (as the view passes them) makes no pass over the real
  pairs for the extremes of their distances: `np.histogram_bin_edges` returns explicit edges as they
  are, so that pass changed nothing. With a bin count it is still needed.
- The pair correlation view keeps the detector radius of its dataset (the bound of the bin edges):
  another bin width, mode, window or multiplicity range does not compute it again; another dataset
  or range file does.

Counted are the calls of `np.hypot`, so this runs on the code before too, where every setting
computed the radius again and the real pairs were walked twice.
"""

import time

import numpy as np
import pytest

from lime_apt.analysis.detector import pair_correlation
from lime_apt.core.pairs import event_pairs


def _ions(n_events=900, seed=2):
    rng = np.random.default_rng(seed)
    mult = rng.choice([1, 2, 3, 4], size=n_events, p=[0.4, 0.3, 0.2, 0.1])
    event = np.repeat(np.arange(n_events), mult)
    det_x = rng.uniform(-40, 40, event.size).astype(">f4")
    det_y = rng.uniform(-40, 40, event.size).astype(">f4")
    i, j = event_pairs(np.repeat(mult, mult), event)
    return det_x, det_y, event, i, j


def _counting_hypot(monkeypatch):
    calls = []
    hypot = np.hypot

    def counting(a, b, *args, **kwargs):
        if np.size(a):  # an empty call only gives the dtype
            calls.append(np.size(a))
        return hypot(a, b, *args, **kwargs)

    monkeypatch.setattr(np, "hypot", counting)
    return calls


def test_explicit_edges_make_one_pass_over_the_real_pairs(monkeypatch):
    det_x, det_y, event, i, j = _ions()
    edges = np.arange(0.0, 114.0, 0.5)
    calls = _counting_hypot(monkeypatch)
    result = pair_correlation(det_x, det_y, event, i, j, edges, window=20, mixes=3, seed=1)
    # one block of real pairs (the histogram) and one per mix; before, the real pairs twice
    assert len(calls) == 1 + 3, calls
    assert np.array_equal(result.bin_edges, edges)


def test_a_bin_count_still_takes_the_range_from_the_distances(monkeypatch):
    det_x, det_y, event, i, j = _ions()
    calls = _counting_hypot(monkeypatch)
    result = pair_correlation(det_x, det_y, event, i, j, 30, window=20, mixes=3, seed=1)
    assert len(calls) == 2 + 3, calls  # the extremes, the histogram, the mixes
    monkeypatch.undo()
    used = result.real_hist.sum()
    assert used > 0
    d = np.hypot(det_x[i] - det_x[j], det_y[i] - det_y[j])
    assert result.bin_edges[0] >= d.min() - 1e-6 and result.bin_edges[-1] <= d.max() + 1e-6


# --- the view's detector radius ----------------------------------------------------------------

pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dataset(tmp_path, name="d", seed=0, ranges=None, epos=None):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    if epos is None:
        rng = np.random.default_rng(seed)
        path = tmp_path / f"{name}.epos"
        make_epos_file(path, rng.choice([1, 2, 3], size=3000, p=[0.5, 0.35, 0.15]), seed=seed)
        epos = read_epos(path)
    return Dataset(name=name, epos=epos, ranges=ranges)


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


def test_the_view_computes_the_detector_radius_once_per_dataset_and_range_file(monkeypatch, tmp_path):
    app = _app()
    from test_app import _close_widget, _showing

    from lime_apt.app import detector_view as dv
    from lime_apt.io.rrng import read_rrng

    rrng = tmp_path / "r.rrng"
    rrng.write_text("[Ions]\nNumber=1\nIon1=Al\n[Ranges]\nNumber=1\nRange1=26.5 27.5 Vol:0.01661 Al:1 Color:33FFFF\n")
    calls = _counting_hypot(monkeypatch)
    first = _dataset(tmp_path)
    n_ions = first.epos.det_x.size

    def radius_calls():
        # the radius is the one `np.hypot` over all ions; pair distances come in other sizes
        return sum(1 for size in calls if size == n_ions)

    view = dv.PairCorrelationView()
    try:
        _showing(view)
        view.set_dataset(first)
        worker = _wait_for_new_result(app, view, None)
        assert radius_calls() == 1
        view._bin_width_spin.setValue(view._bin_width_spin.value() * 2)
        worker = _wait_for_new_result(app, view, worker)
        view._parameter_spin.setValue(view._parameter_spin.value() + 7)
        worker = _wait_for_new_result(app, view, worker)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        worker = _wait_for_new_result(app, view, worker)
        assert radius_calls() == 1, "another bin width, window or mode computed the radius again"

        assert n_ions not in calls[1:], "a pair distance block as large as the dataset: choose other data"

        # the same ions with a range file, as when the dataset is loaded again with one
        view.set_dataset(_dataset(tmp_path, ranges=read_rrng(rrng), epos=first.epos))
        worker = _wait_for_new_result(app, view, worker)
        assert radius_calls() == 2, "a new range file did not compute the radius again"
        view._bin_width_spin.setValue(view._bin_width_spin.value() / 2)
        worker = _wait_for_new_result(app, view, worker)
        assert radius_calls() == 2
        calls.clear()
        second = _dataset(tmp_path, name="e", seed=1)
        n_ions = second.epos.det_x.size
        view.set_dataset(second)
        _wait_for_new_result(app, view, worker)
        assert radius_calls() == 1, "a new dataset did not compute the radius"
    finally:
        _close_widget(view)
