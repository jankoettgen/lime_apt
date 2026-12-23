"""Python's cyclic garbage collection only in the main (GUI) thread (issue #42, #51).

The automatic collection runs in whichever thread happens to allocate when a threshold is
crossed. Run in a worker thread, it destroys there whatever Qt objects have become cyclic garbage
-- pyqtgraph's parentless context menus, GL items -- and a Qt widget destroyed outside the GUI
thread is undefined behavior. Seen: menus destroyed in a worker (issue #42), and a full test run
that hung for over 20 minutes, the worker holding the GIL in the collection while waiting for the
main thread, which waited for the GIL (issue #51; forced in a script, 2 of 10 runs hung).

`collect_garbage_in_main_thread` turns the automatic collection off for the whole process and has
a `MainThreadGarbageCollector`, a child of the main window, collect from a timer in the main
thread instead -- the pattern of pyqtgraph's `GarbageCollector`: every `INTERVAL_MS` it looks at
`gc.get_count()` and collects generation 0 only once more objects than the generation-0 threshold
were allocated, generation 1 after that many generation-0 collections, generation 2 after that
many generation-1 collections, as the automatic collection would. `MainWindow._remove_dataset`
still collects in full right after a dataset is closed.

Measured on a dataset of 65 million ions with the automatic collection off, over 8.5 minutes of loading,
opening every tab and changing settings in six views (measurement script outside the repository): no full collection
found anything unreachable after the start, so between two collections memory does not grow by
cyclic garbage; 50 new container objects per 10 s at rest, up to about 2500 while working. A
generation-0 collection takes under 1 ms, a full one 60-110 ms (about 190 000 tracked objects): so
a full collection only rarely, as the thresholds give.
"""

from __future__ import annotations

import gc

from PySide6.QtCore import QObject, QTimer

# How often the counts are looked at. A look costs nothing; a generation-0 collection, once due,
# under a millisecond.
INTERVAL_MS = 1000


class MainThreadGarbageCollector(QObject):
    """Collects on a timer in the thread it lives in (the main thread); see the module docstring."""

    def __init__(self, parent: QObject, interval_ms: int = INTERVAL_MS) -> None:
        super().__init__(parent)
        self.threshold = gc.get_threshold()
        self.collections = [0, 0, 0]  # per generation, for tests and measurements
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.check)
        self._timer.start(interval_ms)

    def check(self) -> None:
        young, middle, old = gc.get_count()
        if young <= self.threshold[0]:
            return
        gc.collect(0)
        self.collections[0] += 1
        if middle + 1 > self.threshold[1]:
            gc.collect(1)
            self.collections[1] += 1
            if old + 1 > self.threshold[2]:
                gc.collect(2)
                self.collections[2] += 1


def collect_garbage_in_main_thread(window: QObject) -> MainThreadGarbageCollector:
    """Turn the automatic collection off and collect from a timer owned by `window` instead. Call
    once, in the main thread, when the application starts (`lime_apt.app.main`)."""
    gc.disable()
    return MainThreadGarbageCollector(window)
