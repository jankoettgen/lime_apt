"""One computation per dataset and settings, whoever asks for it (issue #94, decision 10).

"Decay channels" is counted by the multiplicity view's tile and by the Saxey view's section, the
candidate search (stage A) by its button and as the first step of the search for tracks with an
unranged fragment (stage B). Each takes minutes on a large dataset, and two views asking for the
same one must not run it twice side by side.

`SharedComputations` lives on the `Dataset` (`Dataset.shared`). A worker thread asks for a
computation with `join(key, origin, compute)` -- the key is the result's cache key, i.e. everything
that determines it -- and waits for the result with the handle's `wait(cancel)`:

- no computation runs for the key: it is started, in a thread of its own, and the handle says so
  (`joined` is False);
- one runs: the handle joins it (`joined`, `origin`: the view that started it, for the status text
  "counting in the Multiplicity view"), and `wait` returns its result too.

Every requester can stop waiting (its own `cancel` event; `wait` raises `Cancelled`). The shared
computation is cancelled only when the last requester has left; the leaving requester then waits
until its thread has stopped (at its next block), so no computation outlives the workers that
asked for it -- closing a dataset stops its views' workers (`MainWindow._stop_dataset_workers`)
and with them every shared computation. A computation started for a key whose cancelled
predecessor has not stopped yet waits for it first: never two at once.

The result of the last finished computation of each kind (`key[0]`) is kept, so a requester that
arrives after the computation ended but before the first requester's view has stored the result
(a queued signal later) gets it without a second run. The results themselves are small (channel
tables, hit lists).

`compute(cancel, progress)` runs in the computation's thread: `cancel` is the event to hand to
the analysis, `progress(text)` announces a phase, which every waiting requester passes on
(`wait(..., on_progress=...)`).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Any

from lime_apt.core.pairs import Cancelled

_POLL_SECONDS = 0.05


class _Entry:
    def __init__(self, key: Hashable, origin: str, compute: Callable, predecessor: threading.Thread | None) -> None:
        self.key = key
        self.origin = origin
        self.compute = compute
        self.predecessor = predecessor
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.waiters = 0
        self.phase = ""
        self.thread: threading.Thread | None = None

    def set_phase(self, text: str) -> None:
        self.phase = text


class SharedHandle:
    """A requester's place in a shared computation (`SharedComputations.join`)."""

    def __init__(self, owner: SharedComputations, entry: _Entry, joined: bool) -> None:
        self._owner = owner
        self._entry = entry
        self.joined = joined  # the computation was already running (or just finished)
        self.origin = entry.origin  # who started it
        self._left = False

    def wait(self, cancel: threading.Event | None = None, on_progress: Callable[[str], None] | None = None) -> Any:
        """The computation's result. Raises `Cancelled` when `cancel` is set meanwhile (the
        computation goes on if others wait for it) or when the computation itself was cancelled,
        and the computation's own exception if it failed."""
        entry = self._entry
        phase = ""
        try:
            while not entry.done.wait(_POLL_SECONDS):
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                if on_progress is not None and entry.phase != phase:
                    phase = entry.phase
                    on_progress(phase)
        finally:
            self.leave()
        if entry.error is not None:
            raise entry.error
        return entry.result

    def leave(self) -> None:
        """Stop waiting. The last requester to leave an unfinished computation cancels it and waits
        for its thread to stop."""
        if self._left:
            return
        self._left = True
        self._owner._leave(self._entry)


class SharedComputations:
    """The running shared computations of one dataset (module docstring). Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[Hashable, _Entry] = {}
        self._last: dict[Hashable, tuple[Hashable, Any]] = {}

    def join(self, key: tuple, origin: str, compute: Callable[[threading.Event, Callable[[str], None]], Any]) -> SharedHandle:
        """Ask for the computation of `key`: join the one running for it, else start `compute` in a
        thread of its own. `origin` names the asking view for the others' status texts."""
        with self._lock:
            entry = self._running.get(key)
            if entry is not None and not entry.cancel.is_set():
                entry.waiters += 1
                return SharedHandle(self, entry, True)
            last = self._last.get(key[0])
            if last is not None and last[0] == key:
                finished = _Entry(key, origin, compute, None)
                finished.result = last[1]
                finished.done.set()
                finished.waiters = 1
                return SharedHandle(self, finished, True)
            # a cancelled computation of this key may still be stopping: the new one waits for it
            predecessor = entry.thread if entry is not None else None
            entry = _Entry(key, origin, compute, predecessor)
            entry.waiters = 1
            entry.thread = threading.Thread(target=self._run, args=(entry,), name=f"shared-{key[0]}", daemon=True)
            self._running[key] = entry
            entry.thread.start()
            return SharedHandle(self, entry, False)

    def origin_of(self, key: Hashable) -> str | None:
        """The view that started the computation running for `key`; None if none runs."""
        with self._lock:
            entry = self._running.get(key)
            return entry.origin if entry is not None and not entry.cancel.is_set() else None

    def forget(self) -> None:
        """Drop the kept results (the dataset's result cache was cleared)."""
        with self._lock:
            self._last.clear()

    def _run(self, entry: _Entry) -> None:
        if entry.predecessor is not None:
            entry.predecessor.join()
            entry.predecessor = None
        try:
            if entry.cancel.is_set():
                raise Cancelled
            entry.result = entry.compute(entry.cancel, entry.set_phase)
            if entry.cancel.is_set():
                raise Cancelled
        except BaseException as exc:  # noqa: BLE001 - handed to every requester by `wait`
            entry.result = None
            entry.error = exc
        with self._lock:
            if self._running.get(entry.key) is entry:
                del self._running[entry.key]
            if entry.error is None:
                self._last[entry.key[0]] = (entry.key, entry.result)
        entry.compute = None
        entry.done.set()

    def _leave(self, entry: _Entry) -> None:
        with self._lock:
            entry.waiters -= 1
            abandon = entry.waiters <= 0 and not entry.done.is_set()
            if abandon:
                entry.cancel.set()
        if abandon and entry.thread is not None and entry.thread is not threading.current_thread():
            entry.thread.join()


def shared_of(dataset) -> SharedComputations:
    """`dataset.shared`; a dataset object without one (a stand-in built in a test) gets one."""
    shared = getattr(dataset, "shared", None)
    if shared is None:
        shared = SharedComputations()
        dataset.shared = shared
    return shared
