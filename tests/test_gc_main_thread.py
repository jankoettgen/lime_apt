"""Garbage is collected only in the main thread once the app is set up (`_gc_main_thread`).

Built as a measurement script outside the repository: a Saxey view is deleted the way the app deletes
views, which leaves pyqtgraph's parentless context menus as cyclic garbage; a worker thread then
allocates Python objects while the main thread waits, as workers do. Every menu reports the thread
its C++ object is destroyed in. Without the setup, the automatic collection runs in the worker
(issue #42; with a closed main window in the garbage it also hung, issue #51). With it, nothing is
destroyed in the worker, and the collector's next check destroys everything in the main thread.

The test suite does not run `lime_apt.app.main`, so the automatic collection stays on there, and
`conftest.py` still collects after every test; this test turns it back on when it is done.
"""

import gc
import threading
import time

import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")

# The setup under test; the counter-check on the old state replaces this one line.
from lime_apt.app._gc_main_thread import collect_garbage_in_main_thread


def test_with_the_app_setup_no_qt_object_is_destroyed_in_a_worker_and_the_collector_frees_them():
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtWidgets import QApplication, QMenu, QWidget

    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    main = threading.get_ident()
    thresholds = gc.get_threshold()
    owner = QWidget()  # stands for the main window, which owns the collector
    gc.collect()
    try:
        gc.set_threshold(10, 2, 2)  # would make an automatic collection run in the worker at once
        collector = collect_garbage_in_main_thread(owner)

        before = {shiboken6.getCppPointer(w)[0] for w in QApplication.topLevelWidgets()}
        plot = SaxeyView()
        plot.resize(600, 500)
        plot.show()
        app.processEvents()
        plot.close()
        plot.deleteLater()
        QCoreApplication.sendPostedEvents(plot, QEvent.Type.DeferredDelete)
        del plot
        app.processEvents()
        destroyed_in_main = []
        menus = [
            w for w in QApplication.topLevelWidgets()
            if shiboken6.isValid(w) and isinstance(w, QMenu) and shiboken6.getCppPointer(w)[0] not in before
        ]
        assert len(menus) > 5
        for menu in menus:
            menu.destroyed.connect(
                lambda *_: destroyed_in_main.append(threading.get_ident() == main), Qt.ConnectionType.DirectConnection
            )
        n_menus = len(menus)
        del menus, menu  # the cycles inside pyqtgraph are now the only owners

        done = threading.Event()

        def allocate():
            junk = []
            end = time.monotonic() + 3.0
            while time.monotonic() < end and len(destroyed_in_main) < n_menus:
                junk.append([{"k": k} for k in range(200)])
                if len(junk) > 200:
                    junk.clear()
            done.set()

        worker = threading.Thread(target=allocate)
        worker.start()
        worker.join(timeout=30)  # the main thread waits without allocating
        assert not worker.is_alive(), "the worker never finished"
        assert destroyed_in_main.count(False) == 0, f"{destroyed_in_main.count(False)} of {n_menus} menus destroyed in the worker"
        assert destroyed_in_main == [], "something collected although only the collector may"

        keep = [[] for _ in range(50)]  # allocated since: generation 0 is due
        collector.check()  # the timer's next tick, in the main thread
        del keep
        app.processEvents()
        assert collector.collections[0] >= 1
        if len(destroyed_in_main) < n_menus:  # a young collection may not reach older cycles
            gc.collect()
        assert len(destroyed_in_main) == n_menus and all(destroyed_in_main)
    finally:
        gc.set_threshold(*thresholds)
        gc.enable()
        _close_widget(owner)


def test_the_collector_collects_generation_0_only_above_its_threshold_and_older_ones_staggered():
    """Generation 0 once more objects than its threshold were allocated, generation 1 after that
    many generation-0 collections, 2 after that many of 1 -- as the automatic collection would."""
    from PySide6.QtWidgets import QApplication, QWidget

    from lime_apt.app._gc_main_thread import MainThreadGarbageCollector

    QApplication.instance() or QApplication([])
    thresholds = gc.get_threshold()
    owner = QWidget()
    try:
        gc.disable()
        gc.collect()
        gc.set_threshold(100, 2, 2)
        collector = MainThreadGarbageCollector(owner, interval_ms=60_000)
        collector.check()
        assert collector.collections == [0, 0, 0]  # nothing allocated: nothing collected
        keep = []
        for _ in range(9):
            keep.append([[] for _ in range(150)])
            collector.check()
        assert collector.collections[0] == 9
        assert collector.collections[1] == 3  # every 3rd: count[1] exceeds 2
        assert collector.collections[2] == 1  # every 3rd of those
    finally:
        gc.set_threshold(*thresholds)
        gc.enable()
        _close_widget(owner)
