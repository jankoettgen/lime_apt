"""Cancel and restart for the interface and 3D PME views (follow-up of issue #68).

Both views compute one result from all of their settings, on a `CancellableBusyThread`, and keep
no results but the last voxel counts (`_result_cache.LastResult`). Their controls stay usable
while a computation runs. A setting that changes meanwhile cancels the computation running (it
stops before its next block) and, once it has stopped, starts one with the values in force by
then; further changes while it stops only update what is started then. So the result that
arrives is always that of the current settings, and a threshold dragged across several values
computes the last one only, not each in turn.

The views have the Cancel button of the Saxey, pair correlation and successor matrix views: the
same `StaleResultHint` (`_stale_hint.py`), shown by the main window in its status bar beside the
loading animation, with the same text. Cancel stops the computation; the result on display stays,
and the controls go back to its settings -- unless another setting was chosen meanwhile, which
then starts at once. A canceled computation shows nothing of what it computed and stores nothing
(its worker checks the cancel event before it emits or caches anything).

`RestartOnChangeMixin` holds that logic. The view provides

- `_settings_snapshot() -> dict`: the values of its computed settings, taken when a computation
  starts (its result's settings once displayed), and of anything else the result depends on that
  can change while it runs (the species selection); a request with the settings of the
  computation running does not restart it;
- `_apply_settings(snapshot)`: set the controls to `snapshot`; the computations it would start are
  suppressed (`_restoring`), what else depends on the controls (enabled fields, labels) updates;
- `_view_settings` (`_view_settings.ViewSettings`), saved after a restore;

starts every computation with `_start_run(method_name, worker)` -- `method_name` the view's method
that starts this kind of computation, so a restart can call it again -- calls
`_restart_if_running(method_name)` before, and stops there when it returns True, and calls
`_note_result_shown()` when it displays a result. `_RESTART_ORDER` ranks the methods: a restart
runs the highest of the one asked for, the one running and one noted already (the interface
view's full computation includes the proxigram, so a proxigram change during it restarts the
full computation, whose plane the proxigram needs).
"""

from __future__ import annotations

from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._stale_hint import StaleResultHint


class RestartOnChangeMixin:
    """See the module docstring. Call `_init_restart_run()` in `__init__`."""

    _RESTART_ORDER: tuple[str, ...] = ("_recompute",)  # lowest rank first

    def _init_restart_run(self) -> None:
        self._running_method: str | None = None  # the kind of computation in flight
        self._running_worker = None
        self._running_settings: dict | None = None  # its settings, as taken at its start
        self._restart_method: str | None = None  # started once the computation in flight has stopped
        self._cancelled_by_user = False
        self._shown_settings: dict | None = None  # settings of the result on display
        self._restoring = False
        self._stale_hint = StaleResultHint(self)
        self._stale_hint.cancel_requested.connect(self.cancel_running)

    @property
    def stale_hint(self) -> StaleResultHint:
        """The view's `StaleResultHint` (state of the notice; the main window shows it)."""
        return self._stale_hint

    def _restart_if_running(self, method_name: str) -> bool:
        """If a computation runs: cancel it, note `method_name` (or a higher-ranked one) to start
        once it has stopped, and return True; else False (start now). A request with the settings
        of the computation running leaves it alone (a reset starts each computation of the view
        once, one after the other: the second finds the first running for the same values)."""
        if self._running_method is None:
            return False
        if self._restart_method is None and self._settings_snapshot() == self._running_settings:
            return True  # the computation running is already the one asked for
        candidates = [method_name, self._running_method] + ([self._restart_method] if self._restart_method else [])
        self._restart_method = max(candidates, key=self._RESTART_ORDER.index)
        self._running_worker.request_cancel()
        return True

    def _start_run(self, method_name: str, worker) -> None:
        """Start `worker` (unstarted, `CancellableBusyThread`) as the computation of `method_name`."""
        if self._running_worker is not None:
            self._running_worker.wait()  # a finished thread's last moments, before it is replaced
        self._running_method = method_name
        self._running_worker = worker
        self._running_settings = self._settings_snapshot()
        self._cancelled_by_user = False
        # Bound methods, not lambdas capturing `self` (see "Code conventions" in CONTRIBUTING.md). `finished` arrives after
        # the worker's result, failure or cancellation (queued in the order they were sent), and
        # no other computation starts before it, so every one of them belongs to this one.
        worker.finished.connect(self._on_run_finished)
        self._stale_hint.show_computing(self._shown_settings is not None)
        worker.start()

    def _note_result_shown(self) -> None:
        """A result of the computation in flight is on display now; it carries the dataset its
        worker computed on (issue #137, `_shown_result`)."""
        self._shown_settings = self._running_settings
        result_shown(self)

    def _forget_shown_result(self) -> None:
        """Nothing is on display any more (another dataset, a failure)."""
        self._shown_settings = None
        result_cleared(self)

    def cancel_running(self) -> None:
        """Stop the computation in flight (the Cancel button), if there is one."""
        if self._running_method is not None:
            self._cancelled_by_user = True
            self._running_worker.request_cancel()

    def _on_run_finished(self) -> None:
        self._running_method = None
        restart, self._restart_method = self._restart_method, None
        by_user, self._cancelled_by_user = self._cancelled_by_user, False
        self._stale_hint.clear()
        if restart is not None:
            getattr(self, restart)()  # the settings chosen meanwhile start now
        elif by_user and self._shown_settings is not None:
            self._restoring = True
            try:
                self._apply_settings(self._shown_settings)
            finally:
                self._restoring = False
            self._view_settings.save()  # remember what is shown again, not the canceled choice
