"""One computation per dataset and settings, whoever asks (issue #94, decision 10): requesters of a
running computation wait for its result, a requester that cancels stops the computation only if
nobody else waits, and in the app the tile and the Saxey view asking together count "Decay
channels" exactly once and both show the result."""

import threading
import time

import pytest
from test_app import _close_widget, _showing
from test_saxey_decay_channels import _wait_saxey

from lime_apt.app._shared_computations import SharedComputations, shared_of
from lime_apt.core.pairs import Cancelled

KEY = ("kind", 1)


class _Blocking:
    """A computation that waits until released (or cancelled) and counts its runs."""

    def __init__(self):
        self.calls = 0
        self.release = threading.Event()
        self.started = threading.Event()
        self.cancelled = threading.Event()

    def __call__(self, stop, progress):
        self.calls += 1
        progress("phase one")
        self.started.set()
        while not self.release.wait(0.01):
            if stop.is_set():
                self.cancelled.set()
                raise Cancelled
        return f"result {self.calls}"


def _waiter(handle, cancel=None, seen=None):
    out = {}

    def run():
        try:
            out["result"] = handle.wait(cancel, seen.append if seen is not None else None)
        except Cancelled:
            out["cancelled"] = True
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion
            out["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread, out


def test_two_requesters_run_one_computation_and_both_get_its_result():
    shared, compute = SharedComputations(), _Blocking()
    first = shared.join(KEY, "Saxey view", compute)
    assert not first.joined and compute.started.wait(5)
    second = shared.join(KEY, "Multiplicity view", compute)
    assert second.joined and second.origin == "Saxey view" and shared.origin_of(KEY) == "Saxey view"
    seen = []
    (t1, out1), (t2, out2) = _waiter(first), _waiter(second, seen=seen)
    time.sleep(0.15)
    compute.release.set()
    t1.join(5)
    t2.join(5)
    assert out1 == out2 == {"result": "result 1"} and compute.calls == 1
    assert seen == ["phase one"]  # the phase reaches the requester that joined
    assert shared.origin_of(KEY) is None
    # a requester arriving after the end, before anyone has stored the result, gets it without a run
    late = shared.join(KEY, "Saxey view", compute)
    assert late.joined and late.wait() == "result 1" and compute.calls == 1
    shared.forget()
    compute.release.set()
    assert shared.join(KEY, "Saxey view", compute).wait() == "result 2"


def test_a_cancel_stops_the_computation_only_when_nobody_else_waits():
    shared, compute = SharedComputations(), _Blocking()
    first, second = shared.join(KEY, "a", compute), shared.join(KEY, "b", compute)
    cancel_first, cancel_second = threading.Event(), threading.Event()
    (t1, out1), (t2, out2) = _waiter(first, cancel_first), _waiter(second, cancel_second)
    assert compute.started.wait(5)
    cancel_first.set()
    t1.join(5)
    assert out1 == {"cancelled": True}
    time.sleep(0.15)
    assert not compute.cancelled.is_set() and t2.is_alive()  # the other still waits: it goes on
    cancel_second.set()
    t2.join(5)
    assert out2 == {"cancelled": True}
    assert compute.cancelled.is_set()  # the last one left: stopped, and stopped before `wait` returned
    assert shared.origin_of(KEY) is None
    # nothing was kept: the next request computes
    compute.release.set()
    assert shared.join(KEY, "a", compute).wait() == "result 2"


def test_a_failed_computation_fails_every_requester_and_other_keys_run_side_by_side():
    shared = SharedComputations()

    def fails(stop, progress):
        time.sleep(0.05)
        raise ValueError("no peak")

    handles = [shared.join(KEY, "a", fails), shared.join(KEY, "b", fails)]
    for handle in handles:
        with pytest.raises(ValueError, match="no peak"):
            handle.wait()
    one, two = _Blocking(), _Blocking()
    h1, h2 = shared.join(("kind", 1), "a", one), shared.join(("kind", 2), "a", two)
    assert one.started.wait(5) and two.started.wait(5)  # different settings: both run
    one.release.set()
    two.release.set()
    assert (h1.wait(), h2.wait()) == ("result 1", "result 1")

    class Bare:
        pass

    bare = Bare()
    assert shared_of(bare) is shared_of(bare)  # a stand-in dataset gets one, once


def _counting(monkeypatch):
    """`count_decay_channels` counted and held back until released."""
    from lime_apt.app import decay_channels_panel as panel

    calls, release, original = [], threading.Event(), panel.count_decay_channels

    def count(dataset, pairs, channels, rel_fwhm, cancel=None):
        calls.append(rel_fwhm)
        while not release.wait(0.01):
            if cancel is not None and cancel.is_set():
                raise Cancelled
        return original(dataset, pairs, channels, rel_fwhm, cancel)

    monkeypatch.setattr(panel, "count_decay_channels", count)
    return calls, release


def _process_until(app, condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            app.processEvents()
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def _two_views(app, tmp_path):
    from test_multiplicity_dissociation_tile import F, _dataset, _wait

    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.saxey_view import SaxeyView

    dataset = _dataset(tmp_path, seed=4)
    dataset.peak_width.set_manual(F)
    saxey, tile_view = _showing(SaxeyView()), _showing(MultiplicityView())
    saxey._view_settings.reset()
    saxey.set_dataset(dataset)
    _wait_saxey(app, saxey)
    tile_view.set_dataset(dataset)
    _wait(app, tile_view, "_worker", lambda: tile_view._last_result is not None)
    # as the main window connects them
    saxey.decay_result_ready.connect(tile_view.refresh_assigned_channels)
    tile_view.decay_result_ready.connect(saxey.refresh_decay_from_cache)
    return dataset, saxey, tile_view


def test_tile_and_saxey_section_together_count_once_and_both_show_the_result(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from test_multiplicity_dissociation_tile import _decay_key

    app = QApplication.instance() or QApplication([])
    calls, release = _counting(monkeypatch)
    dataset, saxey, tile_view = _two_views(app, tmp_path)
    try:
        panel = saxey._decay_panel
        panel.set_expanded(True)
        panel.compute_requested.emit()  # "Compute" in the Saxey view: the count starts and is held
        _process_until(app, lambda: len(calls) == 1)
        tile_view._dissociation_checkbox.setChecked(True)  # the tile: sector first, then the channels
        tile = tile_view._dissociation_tile
        _process_until(app, lambda: "in the Saxey view" in tile.detail_label.text())
        assert tile.detail_label.text().split("\n")[0] == "counting the decay channels in the Saxey view …"
        assert calls == [dataset.peak_width.manual]  # still one count
        release.set()
        _process_until(app, lambda: panel.result() is not None and tile_view._dissociation_shown is not None)
        assert len(calls) == 1
        counted = dataset.results.get(_decay_key(dataset))
        assert counted is not None and panel.result() is counted
        assert tile_view._assigned_shown is not None and "without the assigned decay channels" in tile.detail_label.text()
    finally:
        release.set()
        _close_widget(saxey)
        _close_widget(tile_view)


def test_the_saxey_section_waits_for_the_tiles_count_and_a_cancel_there_leaves_it_running(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from test_multiplicity_dissociation_tile import _decay_key

    app = QApplication.instance() or QApplication([])
    calls, release = _counting(monkeypatch)
    dataset, saxey, tile_view = _two_views(app, tmp_path)
    try:
        tile_view._dissociation_checkbox.setChecked(True)
        _process_until(app, lambda: len(calls) == 1)  # the tile counts the channels (held)
        panel = saxey._decay_panel
        panel.set_expanded(True)
        panel.compute_requested.emit()
        _process_until(app, lambda: "Multiplicity view" in panel._status.text())
        assert panel._status.text() == "Counting in the Multiplicity view: waiting for its result…"
        panel.cancel_requested.emit()  # cancelled here: the tile still waits, so the count goes on
        _process_until(app, lambda: not saxey._decay_worker.isRunning())
        assert panel._status.text() == "Cancelled." and tile_view._dissociation_worker.isRunning()
        release.set()
        _process_until(app, lambda: tile_view._dissociation_shown is not None and panel.result() is not None)
        assert len(calls) == 1  # one count; the Saxey view shows the tile's result
        assert panel.result() is dataset.results.get(_decay_key(dataset))
    finally:
        release.set()
        _close_widget(saxey)
        _close_widget(tile_view)
