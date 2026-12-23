"""Cancel and restart in the interface and 3D PME views (follow-up of issue #68, `app/_restart_run.py`).

The counting is slowed down (one ion block of 1000 per `np.histogramdd` call, 30 ms each, one
thread), so a computation runs for about two seconds and a test can act while it runs:

- Cancel (the status-bar notice's button, `StaleResultHint.request_cancel`) ends it early, shows
  nothing of it and stores no voxel counts (`LastResult`), also when it comes during the proxigram,
  after the counting; the controls go back to the result on display.
- A setting changed while it runs cancels it and gives the result of the new values, once.

Where a test acts while a computation runs, it holds the counting at a gate (`_Gate`) first: the
worker waits inside a block, so the computation cannot end, nor reach its next cancel check, before
the test is done acting. Without it the outcome depended on the machine's load: three threshold
changes with `processEvents()` between them gave 2 starts on an idle machine and 3 or 4 under CPU
load, when a canceled computation ended between two changes and the next one started with the value
in between (the result shown was that of the last values every time).

On the code before (`BusyThread` workers, controls locked while computing) the views have no
`stale_hint`, and a setting changed during a computation was dropped.
"""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

SLOW_SECONDS = 0.03
BLOCK = 1000


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(app, condition, timeout=30.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            app.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def _plane_dataset(tmp_path):
    """About 32 000 ions in 100 x 100 x 200 nm; the ions of multiple events lie below z = 100 nm,
    single events above it, so the local PME has an isosurface at 0.5 there (a plane)."""
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import EPOS_DTYPE, read_epos

    rng = np.random.default_rng(0)
    multiplicities = rng.choice([1, 2, 3], size=20000, p=[0.6, 0.3, 0.1])
    path = tmp_path / "plane.epos"
    make_epos_file(path, multiplicities, seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    mult = np.repeat(multiplicities, multiplicities)
    records["z"] = np.where(mult > 1, rng.uniform(0, 100, mult.size), rng.uniform(100, 200, mult.size))
    records.tofile(path)
    return Dataset(name="plane", epos=read_epos(path), ranges=None)


class _Gate:
    """Holds the counting inside a block (`np.histogramdd`) while closed; open at first."""

    def __init__(self):
        self._open = threading.Event()
        self._open.set()
        self.waiting = threading.Event()  # set once the worker waits at the closed gate

    def passing(self):
        if not self._open.is_set():
            self.waiting.set()
            self._open.wait(10)

    def close(self, app):
        """Close it and wait until the worker waits there: until `open`, the computation running
        neither ends nor checks for a cancel."""
        self.waiting.clear()
        self._open.clear()
        _wait(app, self.waiting.is_set, what="the counting to wait at the gate")

    def open(self):
        self._open.set()


class _Calls(list):
    """The call times of the slowed `np.histogramdd`, with its `gate`."""

    def __init__(self):
        super().__init__()
        self.gate = _Gate()


def _slow_down(monkeypatch):
    """Every `np.histogramdd` call takes 30 ms more, on blocks of 1000 ions and one thread; returns
    the list of call times (`_Calls`, with the gate that can hold the counting)."""
    from lime_apt.core import histogram

    calls = _Calls()
    histogramdd = np.histogramdd

    def slow(*args, **kwargs):
        calls.append(time.monotonic())
        calls.gate.passing()
        time.sleep(SLOW_SECONDS)
        return histogramdd(*args, **kwargs)

    monkeypatch.setattr(np, "histogramdd", slow)
    monkeypatch.setattr(histogram, "VOLUME_BLOCK", BLOCK)
    monkeypatch.setattr(histogram, "thread_count", lambda *args, **kwargs: 1)
    return calls


@pytest.fixture
def slow_counts(monkeypatch):
    calls = _slow_down(monkeypatch)
    yield calls
    calls.gate.open()  # never leave a worker waiting (the test's own `finally` may come too late)


def _make_view(kind):
    """The view, shown, with settings that suit `_plane_dataset` (set before it has a dataset)."""
    from test_app import _showing

    from lime_apt.app import interface_view as iv
    from lime_apt.app import pme_volume_view as pv

    view = iv.InterfaceView() if kind == "interface" else pv.PmeVolumeView()
    view._bin_size_spin.setValue(10.0)
    view._min_counts_spin.setValue(5)
    if kind == "interface":
        view._threshold_spin.setValue(0.5)
    _showing(view)
    return view


def _count_results(view):
    """Wrap the view's result slots (connected when a computation starts) to count what is shown."""
    shown = []
    for name in ("_on_result", "_on_proxigram_result"):
        original = getattr(view, name, None)
        if original is None:
            continue

        def spy(result, _original=original, _name=name):
            shown.append(_name)
            _original(result)

        setattr(view, name, spy)
    return shown


def _idle(view):
    worker = view._worker
    return worker is not None and not worker.isRunning() and getattr(view, "_running_method", None) is None


@pytest.mark.parametrize("kind", ["interface", "pme"])
def test_cancel_ends_the_computation_early_and_keeps_nothing(tmp_path, slow_counts, kind):
    app = _app()
    from test_app import _close_widget

    from lime_apt.app._stale_hint import COMPUTING_TEXT

    view = _make_view(kind)
    try:
        shown = _count_results(view)
        view.set_dataset(_plane_dataset(tmp_path))
        _wait(app, lambda: len(slow_counts) >= 3, what="the counting to run")
        assert view.stale_hint.active and view.stale_hint.text() == COMPUTING_TEXT
        at_cancel = len(slow_counts)
        started = time.monotonic()
        view.stale_hint.request_cancel()  # what the status bar's Cancel button does
        _wait(app, lambda: _idle(view), what="the computation to stop")
        elapsed = time.monotonic() - started
        # about 64 blocks x 2 volumes x 30 ms were left: stopped within a block or two
        assert elapsed < 1.0, f"took {elapsed:.2f} s to stop"
        assert len(slow_counts) <= at_cancel + 4
        assert shown == [] and view._last_result is None
        assert view._volume_cache._entry is None, "a canceled computation stored its counts"
        assert not view.stale_hint.active
    finally:
        _close_widget(view)


def test_cancel_during_the_proxigram_stores_no_counts(tmp_path, monkeypatch):
    """The counts are complete when the proxigram starts; a cancel then keeps nothing either."""
    app = _app()
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    entered, release = threading.Event(), threading.Event()
    build = iv._build_proxigram

    def gated(*args, **kwargs):
        entered.set()
        release.wait(10)
        return build(*args, **kwargs)

    monkeypatch.setattr(iv, "_build_proxigram", gated)
    view = _make_view("interface")
    try:
        shown = _count_results(view)
        view.set_dataset(_plane_dataset(tmp_path))
        _wait(app, entered.is_set, what="the proxigram to start")
        view.stale_hint.request_cancel()
        release.set()
        _wait(app, lambda: _idle(view), what="the computation to stop")
        assert shown == [] and view._last_result is None
        assert view._volume_cache._entry is None, "a canceled computation stored its counts"
    finally:
        release.set()
        _close_widget(view)


def _expected_points(view):
    """The isosurface points of the view's current settings, computed directly."""
    from lime_apt.analysis.interface import isosurface_points, smooth_volume
    from lime_apt.analysis.multiplicity import (
        multiplicity_counts,
        multiplicity_volume_from_counts,
    )

    epos = view._dataset.epos
    bin_size = view._bin_size_spin.value()
    counts = multiplicity_counts(epos.x, epos.y, epos.z, epos.mult, bin_size)
    field = multiplicity_volume_from_counts(counts, view._min_counts_spin.value()).pme_volume
    if view._smooth_checkbox.isChecked():
        field = smooth_volume(field, view._sigma_spin.value(), bin_size)
    points, _ = isosurface_points(field, counts.x_edges, counts.y_edges, counts.z_edges, view._threshold_spin.value())
    return points


def _count_starts(view):
    """Wrap the view's `_start_run` to record the method of every computation started."""
    starts = []
    start_run = view._start_run

    def counting_start(method, worker):
        starts.append(method)
        start_run(method, worker)

    view._start_run = counting_start
    return starts


def _assert_result_of_current_settings(view, kind):
    from lime_apt.analysis.multiplicity import (
        multiplicity_counts,
        multiplicity_volume_from_counts,
    )
    from lime_apt.app.interface_view import _proxigram_edges

    result = view._last_result
    epos = view._dataset.epos
    if kind == "pme":
        counts = multiplicity_counts(epos.x, epos.y, epos.z, epos.mult, view._bin_size_spin.value())
        expected = multiplicity_volume_from_counts(counts, view._min_counts_spin.value()).pme_volume
        assert np.array_equal(result.volume.pme_volume, expected, equal_nan=True)
    else:
        assert result.bin_size == view._bin_size_spin.value()
        assert np.array_equal(result.points, _expected_points(view))
        assert result.proxigram is not None
        assert np.array_equal(
            result.proxigram.edges,
            _proxigram_edges(view._proxigram_bin_width_spin.value(), view._proxigram_max_distance_spin.value()),
        )
    assert not view.stale_hint.active


@pytest.mark.parametrize(
    "kind, change",
    [
        ("interface", "threshold"),
        ("interface", "threshold three times"),
        ("interface", "bin_size"),
        ("interface", "proxigram_bin_width"),
        ("pme", "min_counts"),
        ("pme", "bin_size"),
    ],
)
def test_a_change_during_the_computation_gives_the_result_of_the_new_values(tmp_path, slow_counts, kind, change):
    """The computation is held at the gate while the test changes the settings: every change
    finds it running, and exactly one more computation starts, with the last values."""
    app = _app()
    from test_app import _close_widget

    view = _make_view(kind)
    try:
        shown = _count_results(view)
        starts = _count_starts(view)
        view.set_dataset(_plane_dataset(tmp_path))
        _wait(app, lambda: len(slow_counts) >= 3, what="the counting to run")
        slow_counts.gate.close(app)
        if change == "threshold":
            view._threshold_spin.setValue(0.55)
        elif change == "threshold three times":
            for value in (0.45, 0.55, 0.6):
                view._threshold_spin.setValue(value)
                app.processEvents()
        elif change == "bin_size":
            view._bin_size_spin.setValue(8.0)
        elif change == "proxigram_bin_width":
            view._proxigram_bin_width_spin.setValue(2.0)
        else:
            view._min_counts_spin.setValue(9)
        app.processEvents()
        assert len(starts) == 1, f"computations started while the first one was held: {starts}"
        slow_counts.gate.open()
        _wait(app, lambda: shown and _idle(view), timeout=60, what="the result")
        assert shown == ["_on_result"], f"shown: {shown}"  # the first computation showed nothing
        assert len(starts) == 2, f"computations started: {starts}"
        _assert_result_of_current_settings(view, kind)
    finally:
        slow_counts.gate.open()
        _close_widget(view)


def test_a_cancel_that_ends_between_two_changes_still_shows_only_the_last_values(tmp_path, slow_counts):
    """Each canceled computation ends before the next change (the test waits for the restart), so
    the values in between start computations of their own. What counts is that none of them is
    shown and that the result on display is that of the last values, not how many started."""
    app = _app()
    from test_app import _close_widget

    view = _make_view("interface")
    try:
        shown = _count_results(view)
        starts = _count_starts(view)
        view.set_dataset(_plane_dataset(tmp_path))
        _wait(app, lambda: len(slow_counts) >= 3, what="the counting to run")
        for value in (0.45, 0.55, 0.6):
            n_started = len(starts)
            view._threshold_spin.setValue(value)
            _wait(app, lambda n=n_started: len(starts) > n, what=f"the computation for {value} to start")
            assert shown == [], f"an intermediate result was shown: {shown}"
        _wait(app, lambda: shown and _idle(view), timeout=60, what="the result")
        assert shown == ["_on_result"], f"shown: {shown}"
        assert view._threshold_spin.value() == 0.6
        _assert_result_of_current_settings(view, "interface")
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", ["interface", "pme"])
def test_cancel_sets_the_controls_back_to_the_result_on_display(tmp_path, monkeypatch, kind):
    app = _app()
    from test_app import _close_widget

    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT, StaleHintBar

    view = _make_view(kind)
    try:
        view.set_dataset(_plane_dataset(tmp_path))
        _wait(app, lambda: view._last_result is not None and _idle(view), what="the first result")
        first = view._last_result
        calls = _slow_down(monkeypatch)
        view._bin_size_spin.setValue(8.0)  # another voxel size: counted anew
        _wait(app, lambda: len(calls) >= 3, what="the counting to run")
        assert view.stale_hint.active and view.stale_hint.text() == COMPUTING_PREVIOUS_TEXT
        bar = StaleHintBar(24, view)  # the status bar's notice: the same button as the other views'
        assert bar.show_state(view.stale_hint) and bar._cancel_button.text() == "Cancel"
        bar.click_cancel()
        _wait(app, lambda: _idle(view), what="the computation to stop")
        assert view._last_result is first
        assert view._bin_size_spin.value() == 10.0, "the controls did not go back to the result on display"
        assert not view.stale_hint.active
    finally:
        _close_widget(view)
