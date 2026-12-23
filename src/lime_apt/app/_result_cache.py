"""Per-dataset cache of computed view results, and the request logic that uses it (issue #46).

The Saxey and the pair correlation view each compute on a `QThread`, which for a large dataset
takes minutes. A result, once computed, is kept until the dataset is closed: switching back to a
setting already computed (raw -> significance -> raw -> significance) shows the image at once.

`ResultCache` is the store: least-recently-used, bounded in bytes over all of one dataset's
entries (`DEFAULT_LIMIT_BYTES`), an entry's size being the sum of the `nbytes` of the arrays in
it. A single result above the bound is shown but not stored. It lives on the `Dataset`
(`Dataset.results`), like `Dataset.pairs`, and is discarded with it: a reload builds a new
`Dataset`, and `MainWindow._remove_dataset` clears it.

The key of an entry is everything that determines the result, and nothing else (`saxey_view`
and `detector_view` build them from the request they hand to their worker): the view, the mode,
the mass range or bin width, the multiplicity range, and for an event-mixing control its window,
number of mixes and seed. Pure display -- color scale and limits, theme, range bands, zoom, the
y-axis of g(r) -- is not part of it, nor are the species ranges: the histograms are computed from
`m_n`, the detector position, `event`, `pslep` and the pairs alone.

The successor matrix view (`succession_view.py`) is the exception that does depend on the species:
its classes come from `assign_species`, so its key holds `species_assignment_key` of the ranges in
use (`Dataset.effective_ranges`, i.e. with the species deselected in the species list removed) next
to its settings.

`CachedRunMixin` is the request logic for a view with one background computation (its
`_worker`, which `MainWindow._stop_dataset_workers` finds by scanning the view's attributes): a
request is answered from the cache, or by waiting for the identical computation already running,
or is started -- or, while another computation runs, queued, the newest queued request replacing
an older one. Every finished computation is cached; it is displayed only while its setting is
still the wanted one, so a stale result never overwrites the display. While the displayed image
does not belong to the wanted setting (a computation is running for it) the view's
`StaleResultHint` (`_stale_hint.py`) holds that state and announces changes with its `changed`
signal, for the main window to show in its status bar; the mixin keeps it up to date.

Stopping: a computation is only stopped when nobody can use its result any more (the dataset is
closed, `MainWindow._stop_dataset_workers`) or on request, with the hint's Cancel button
(`cancel_running`). Otherwise the computation of a setting that is no longer the chosen one runs
to its end and goes into the cache -- switching back to it then shows it at once. A canceled
computation caches nothing: a setting queued meanwhile starts at once, and without one the view
goes back to the result on display, with the controls set back to its settings
(`_restore_controls`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np

from lime_apt.app._shown_result import result_cleared, result_shown

# Upper bound for all cached results of one dataset together.
DEFAULT_LIMIT_BYTES = 1 << 30  # 1 GiB


def result_nbytes(result: Any) -> int:
    """Size of a result: the sum of `nbytes` of its arrays (the fields of a dataclass that are
    NumPy arrays; a number or a tuple in it does not count). A result that holds its arrays in
    nested objects (the field view's) gives its own size with `cache_nbytes()`."""
    own = getattr(result, "cache_nbytes", None)
    if callable(own):
        return int(own())
    if dataclasses.is_dataclass(result):
        values = (getattr(result, field.name) for field in dataclasses.fields(result))
    else:
        values = (result,)
    return sum(int(value.nbytes) for value in values if isinstance(value, np.ndarray))


class ResultCache:
    """Least-recently-used store of computed results, bounded in bytes."""

    def __init__(self, limit_bytes: int = DEFAULT_LIMIT_BYTES) -> None:
        self.limit_bytes = limit_bytes
        self._entries: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._nbytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    @property
    def nbytes(self) -> int:
        """Total size of the stored results."""
        return self._nbytes

    def keys(self) -> list[Hashable]:
        """The keys, least recently used first."""
        return list(self._entries)

    def peek(self, key: Hashable) -> Any | None:
        """The stored result, or None, leaving the order of use as it is."""
        entry = self._entries.get(key)
        return None if entry is None else entry[0]

    def get(self, key: Hashable) -> Any | None:
        """The stored result, now the most recently used, or None."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: Hashable, result: Any) -> bool:
        """Store `result`, evicting the least recently used entries until it fits. Returns False,
        and stores nothing, for a result that alone exceeds the limit (the entries already
        there stay)."""
        size = result_nbytes(result)
        if size > self.limit_bytes:
            self._discard(key)
            return False
        self._discard(key)
        while self._entries and self._nbytes + size > self.limit_bytes:
            oldest = next(iter(self._entries))
            self._discard(oldest)
        self._entries[key] = (result, size)
        self._nbytes += size
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._nbytes = 0

    def _discard(self, key: Hashable) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._nbytes -= entry[1]


def species_assignment_key(ranges) -> tuple | None:
    """What decides which species an ion is assigned to, as a hashable cache key part: the species
    names and the ranges (bounds and species index), not their colors, atom counts or file path.
    A view whose result depends on the species assignment (`assign_species`) puts this in its
    key, so another range file, or the same one with a species deselected
    (`Dataset.effective_ranges`), is another key -- and the same ranges again is the same key,
    however often `effective_ranges` rebuilds the object. None for no ranges."""
    if ranges is None:
        return None
    digest = hashlib.blake2b(digest_size=16)
    for array in (ranges.range_lower, ranges.range_upper, ranges.range_species):
        digest.update(np.ascontiguousarray(array).tobytes())
    return (tuple(ranges.species_names), digest.hexdigest())


def compact_species(species: np.ndarray, n_species: int) -> np.ndarray:
    """`assign_species`' result as int16 when every value fits (indices up to `n_species`, -1 and
    -2), else unchanged: a quarter of the memory to keep in a `LastResult` (the successor matrix,
    the 3D PME of a selection), the same values (issue #68)."""
    info = np.iinfo(np.int16)
    if species.dtype != np.int16 and n_species <= info.max and (species.size == 0 or species.min() >= info.min):
        return species.astype(np.int16)
    return species


class IdentityKey:
    """A key part that is equal only to a key part of the very same object (a dataset, a loaded
    range file): such objects hold arrays and cannot be compared by value."""

    __slots__ = ("obj",)

    def __init__(self, obj) -> None:
        self.obj = obj

    def __eq__(self, other) -> bool:
        return isinstance(other, IdentityKey) and other.obj is self.obj

    def __hash__(self) -> int:
        return id(self.obj)


class LastResult:
    """One view's last intermediate result under its key (issue #68): the voxel counts of the 3D
    views, the species assignment of the successor matrix and of the 3D PME of a selection. Only
    the last entry is kept -- a new
    key replaces it -- so the memory it holds is bounded by one result. Shared between the view
    (main thread) and its worker (which reads and stores), hence the lock. The key holds
    everything the result depends on, the dataset and its range file as `IdentityKey`s; a view
    clears it when it gets another dataset."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entry: tuple[Hashable, Any] | None = None

    def get(self, key: Hashable) -> Any | None:
        with self._lock:
            entry = self._entry
        return entry[1] if entry is not None and entry[0] == key else None

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._entry = (key, value)

    def clear(self) -> None:
        with self._lock:
            self._entry = None


def result_cache_of(dataset) -> ResultCache | None:
    """The dataset's `ResultCache` (`Dataset.results`), or None for a stand-in without one."""
    return getattr(dataset, "results", None)


class _Job:
    """One requested computation: which cache and key it belongs to, and how to build its worker."""

    def __init__(self, dataset, cache: ResultCache | None, key: Hashable, make_worker: Callable) -> None:
        self.dataset = dataset
        self.cache = cache
        self.key = key
        self.make_worker = make_worker

    def is_same_as(self, other: _Job | None) -> bool:
        return other is not None and self.cache is other.cache and self.key == other.key


class CachedRunMixin:
    """Request logic of a view with cached results and one background worker; see the module
    docstring. Put it before `QWidget` in the bases and call `_init_cached_run()` first.

    The view provides `_dataset`, `_pairs` (the shared within-event pairs, or None; a view whose
    worker emits None for them keeps it None) and

    - `_show_result(key, result)`: display `result`, which belongs to the wanted setting `key`;
    - `_on_failed(message)`: report that computing the wanted setting failed;
    - `_clear_result(key)`: remove the result on display, before `_on_failed` reports that
      computing `key` failed (issue #137: nothing older stays on display under the error);
    - `_cache_form(key, result)`: what to keep of a fresh `result`, and to display in its place
      (the cached form of a result is what every later display uses, so the two cannot differ);
    - `_stale_hint`: its `StaleResultHint` (a QObject, not a widget), whose `cancel_requested` is connected to
      `cancel_running`;
    - `_restore_controls(key)`: set the controls (without recomputing) to the settings of `key`,
      the result on display;
    - optionally `_parts_key(key)` (issue #68): the key of what a result of `key` shares with the
      results of other settings (its `parts` attribute), or None. `_shared_parts(key)` then finds
      the parts of a cached result of another setting with the same parts key, for the
      computation of `key` to start from (the successor matrix: the data pass and the
      permutations computed so far, under a key without the number of permutations). The parts
      live in the cached results themselves, so they go with them.

    and calls `_request(key, make_worker)` whenever a setting changes or is (re)selected.
    `make_worker` builds the unstarted `BusyThread` for that setting from values captured at
    request time; the worker has `finished_result(result, i, j)` (`i`, `j` the within-event
    pairs, or None for both), `failed(message)` and `canceled()` signals.
    """

    _worker = None

    @property
    def stale_hint(self):
        """The view's `StaleResultHint` (state of the notice; the main window shows it), or None."""
        return getattr(self, "_stale_hint", None)

    def _init_cached_run(self) -> None:
        self._worker = None
        self._running: _Job | None = None  # the computation in flight
        self._wanted: _Job | None = None  # what the display should show
        self._queued: _Job | None = None  # started when the running one is done
        self._shown: tuple[ResultCache | None, Hashable] | None = None  # (cache, key) on display
        self._cancelled: _Job | None = None  # the job whose worker reported being canceled

    def _parts_key(self, key: Hashable) -> Hashable | None:
        """What results of `key` share with those of other settings, as a key; None: nothing."""
        return None

    def _shared_parts(self, cache: ResultCache | None, key: Hashable, more=None):
        """The `parts` of a result in `cache` whose `_parts_key` is that of `key` -- of the one
        `more(parts)` ranks highest, if given --, or None. Looks the entries up without making
        them the most recently used."""
        wanted = self._parts_key(key)
        if cache is None or wanted is None:
            return None
        found = [
            parts
            for k in cache.keys()  # noqa: SIM118 - a ResultCache is not iterable, keys() is its list
            if self._parts_key(k) == wanted and (parts := getattr(cache.peek(k), "parts", None)) is not None
        ]
        if not found:
            return None
        return max(found, key=more) if more is not None else found[-1]

    def _forget_requests(self) -> None:
        """A new dataset: nothing requested or queued for the old one is wanted any more, and
        nothing of it stays on display. A computation in flight finishes into the old dataset's cache."""
        self._wanted = None
        self._queued = None
        self._shown = None  # the view clears its display for the new dataset
        result_cleared(self)

    def _request(self, key: Hashable, make_worker: Callable) -> None:
        job = _Job(self._dataset, result_cache_of(self._dataset), key, make_worker)
        self._wanted = job
        cached = job.cache.get(key) if job.cache is not None else None
        if cached is not None:
            self._queued = None
            self._display(job, cached)
        elif job.is_same_as(self._running):
            self._queued = None  # the running computation is this one: wait for it
        elif self._running is not None:
            self._queued = job
        else:
            self._start_job(job)
        self._refresh_stale_hint()

    def _display(self, job: _Job, result) -> None:
        self._show_result(job.key, result)
        self._shown = (job.cache, job.key)
        result_shown(self, job.dataset)  # the result carries its dataset (issue #137)

    def _refresh_stale_hint(self) -> None:
        """Show the hint while the wanted setting is being computed and its image is not the one
        on display; hide it otherwise (result shown, cache hit, failure, nothing wanted)."""
        wanted = self._wanted
        computing = wanted is not None and (
            wanted.is_same_as(self._running) or wanted.is_same_as(self._queued)
        )
        shown = self._shown
        current = (
            wanted is not None and shown is not None and shown[0] is wanted.cache and shown[1] == wanted.key
        )
        if computing and not current:
            self._stale_hint.show_computing(shown is not None)
        else:
            self._stale_hint.clear()

    def _start_job(self, job: _Job) -> None:
        if self._worker is not None:
            self._worker.wait()  # a finished thread's last moments, before it is replaced
        worker = job.make_worker()
        self._running = job
        self._worker = worker
        # Bound methods, not lambdas capturing `self` and the job: the worker is the view's child,
        # so a lambda held by its signals kept the view alive through Qt (see "Code conventions" in CONTRIBUTING.md). The job a
        # signal belongs to is `_running`: only `_on_job_finished` clears it, and a worker's
        # result, failure and cancellation arrive before its `finished` (queued in the order they
        # were sent), so no other job can be running by then.
        worker.finished_result.connect(self._on_worker_result)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.finished.connect(self._on_job_finished)
        worker.start()

    def _on_worker_result(self, result, i: np.ndarray | None, j: np.ndarray | None) -> None:
        self._on_job_result(self._running, result, i, j)

    def _on_worker_failed(self, message: str) -> None:
        self._on_job_failed(self._running, message)

    def _on_worker_cancelled(self) -> None:
        self._on_job_cancelled(self._running)

    def _on_job_result(self, job: _Job, result, i: np.ndarray | None, j: np.ndarray | None) -> None:
        # The pairs belong to the job's dataset, whichever dataset the view shows by now. A worker
        # that computes nothing from pairs (the successor matrix) passes None for both.
        if i is not None:
            from lime_apt.app.load_worker import remember_pairs

            held = remember_pairs(job.dataset, (i, j))
            if job.dataset is self._dataset and self._pairs is None:
                self._pairs = held
        kept = self._cache_form(job.key, result)
        if job.cache is not None:
            job.cache.put(job.key, kept)
        if job.is_same_as(self._wanted):
            self._display(job, kept)
        self._refresh_stale_hint()

    def _on_job_failed(self, job: _Job, message: str) -> None:
        if job.is_same_as(self._wanted):
            # Nothing older stays on display under the error (issue #137): the result shown was
            # that of another setting, and the controls show the one that failed.
            self._shown = None
            result_cleared(self)
            self._clear_result(job.key)
            self._on_failed(message)
        self._refresh_stale_hint()

    def cancel_running(self) -> None:
        """Stop the computation in flight (the hint's Cancel button), if there is one."""
        if self._running is not None and self._worker is not None:
            self._worker.request_cancel()

    def _on_job_cancelled(self, job: _Job) -> None:
        self._cancelled = job  # nothing is cached; `_on_job_finished` settles the view

    def _on_job_finished(self) -> None:
        self._running = None
        cancelled, self._cancelled = self._cancelled, None
        queued, self._queued = self._queued, None
        if queued is not None:
            self._request(queued.key, queued.make_worker)  # a setting chosen meanwhile starts now
            return
        shown = self._shown
        if cancelled is not None and cancelled.is_same_as(self._wanted):
            # What was wanted is gone: the result on display is the wanted one again, and the
            # controls say so. (Without one -- the first computation canceled -- nothing is shown.)
            self._wanted = None
            if shown is not None and shown[0] is cancelled.cache:
                self._restore_controls(shown[1])
        self._refresh_stale_hint()
