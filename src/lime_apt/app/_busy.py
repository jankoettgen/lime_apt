"""Shared "is anything computing right now" signal, for `main_window.py`'s loading-animation spinner.

Every per-dataset view runs its own recompute on a `QThread` worker (see
"Code conventions" in CONTRIBUTING.md): `BusyThread` gives every one of those
workers — `MassSpectrumWorker`, `PulseStatisticsWorker`,
`InterfaceWorker`/`BoundsWorker`, `LoadWorker`, and so on — a uniform way to
report when it starts and stops running, entirely by being a `QThread`
subclass instead of `QThread` itself. No view, and no call site that starts
one of these workers, needs to change: `start()` and the automatic
`finished` signal every worker already has are the only two hooks this
needs, and both already exist on every one of them.

The running count is process-global state, on one `QObject` singleton
(`_tracker`) — the same "one module-level notifier, subscribed to by
`on_...`, changed by an internal function" shape `_plot_common.py`'s own
theme notifier (`_ThemeNotifier`/`_notifier`/`on_theme_changed`) already
uses, followed here for the same reason: there is exactly one of these per
process, and `main_window.py` is the sole subscriber, so a full dependency-
injected object would only add ceremony without adding anything a module-
level singleton doesn't already give for free.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal

from lime_apt.app import _diagnostics
from lime_apt.app._shown_result import dataset_of_owner


class _BusyTracker(QObject):
    count_changed = Signal(int)


_tracker = _BusyTracker()
_count = 0


def _increment() -> None:
    global _count
    _count += 1
    _tracker.count_changed.emit(_count)


def _decrement() -> None:
    global _count
    _count = max(0, _count - 1)
    _tracker.count_changed.emit(_count)


def busy_count() -> int:
    """How many `BusyThread`s are running right now, across every view and dataset."""
    return _count


def on_busy_count_changed(slot: Callable[[int], None]) -> None:
    """Subscribe `slot(count)` to every change in how many `BusyThread`s are currently running.

    `count` is the *total* across every worker of every kind, in every
    currently-open dataset, at once — not per-view and not per-worker-type
    — since the whole point is one loading animation for "is anything at
    all computing right now", not one per view.
    """
    _tracker.count_changed.connect(slot)


class BusyThread(QThread):
    """A `QThread` that reports itself to the shared busy count for as long as it is running.

    `start()` increments the count and connects this thread's own
    `finished` signal (emitted automatically once `run()` returns,
    success or failure alike — a worker's `run()` catches its own
    exceptions and emits a `failed` signal rather than letting one
    propagate, but `finished` fires either way) to decrement it again;
    nothing else about how a worker is started or awaited changes.

    `force_finish()` exists for exactly one situation `finished` cannot
    cover on its own: `main_window.py`'s `_stop_dataset_workers` calls
    `blockSignals(True)` on a view's still-running worker before
    `wait()`-ing for it, when the view (and its dataset) is being removed
    while that worker is still going — deliberately, so a result or
    failure signal cannot land in a view that is about to be deleted. That
    same block also silences `finished`, which would otherwise leave this
    thread's own count permanently incremented by one. Call `force_finish()`
    on a `BusyThread` found still `isRunning()` *before* blocking its
    signals, to account for it as finished immediately instead.
    """

    def start(self, *args, **kwargs) -> None:
        # The dataset this computation is for (issue #137): its result carries it to the display
        # (`_shown_result.result_shown`), whatever dataset the view has by the time it arrives.
        self.computed_on = dataset_of_owner(self)
        _increment()
        self.finished.connect(self._on_finished)
        # The trace (`_diagnostics`): one line at the start and one at the end, with how it ended.
        self._lime_outcome = "finished"
        if not getattr(self, "_lime_traced", False):
            self._lime_traced = True
            for name, slot in (("failed", self._trace_failed), ("cancelled", self._trace_cancelled)):
                signal = getattr(self, name, None)
                if signal is not None and hasattr(signal, "connect"):
                    signal.connect(slot)
        _diagnostics.computation_started(self)
        super().start(*args, **kwargs)

    def _trace_failed(self, *args) -> None:
        self._lime_outcome = "failed" + (f" ({_diagnostics.failure_text(args[0])})" if args else "")

    def _trace_cancelled(self, *_args) -> None:
        self._lime_outcome = "canceled"

    def _on_finished(self) -> None:
        _decrement()
        _diagnostics.computation_ended(self, getattr(self, "_lime_outcome", "finished"))

    def force_finish(self) -> None:
        self.finished.disconnect(self._on_finished)
        _decrement()
        _diagnostics.computation_ended(self, "stopped (its dataset is closed)")


class CancellableBusyThread(BusyThread):
    """A `BusyThread` whose computation can be stopped between two blocks (issue #46).

    `request_cancel()` sets `cancel_event`, which the worker passes to the analysis as `cancel`;
    the analysis then raises `lime_apt.core.pairs.Cancelled` at its next block, and the worker's
    `run()` emits `canceled` instead of a result. A computation that has no block loop to check
    in (or is past its last block) runs to its end; the worker then discards its result.
    """

    cancelled = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()
