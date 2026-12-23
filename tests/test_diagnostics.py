"""What the log tells about a session (`app/_diagnostics.py`, crash report of 2026-11-26).

A colleague's LIME stopped twice without a traceback, and nobody could say what had been done before
(many datasets loaded, probably). So the log now has a head per session (versions, commit, system,
RAM, commit limit, page file, screens), a trace of what was done (datasets, tabs, dialogs, exports,
computations with their parameters, duration and outcome, OpenGL contexts), the memory (on every
load, before and after every computation, every 30 s when it changed; a WARNING when the commit left
falls below the reserve), Qt's messages and exceptions in threads and in `__del__`. The last steps go
into `crash.log`, and so into the next start's message; Help -> "Save diagnostic report..." zips the
logs. Before, none of that was there.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import warnings
import zipfile

import pytest
from synthetic import make_epos_file

pytest.importorskip("PySide6")

from lime_apt.app import _crash_log, _diagnostics
from lime_apt.core.threads import (
    MEMORY_RESERVE_BYTES,
    MemoryState,
    memory_state,
)

GiB = 1 << 30


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def fresh(monkeypatch):
    """No crash log attached and an empty trace, whatever ran before."""
    monkeypatch.setattr(_diagnostics, "_crash_log", None)
    monkeypatch.setattr(_diagnostics, "_steps", type(_diagnostics._steps)(maxlen=_diagnostics.KEPT_STEPS))
    monkeypatch.setattr(_diagnostics, "_head", [])
    monkeypatch.setattr(_diagnostics, "_cache_bytes", None)


# --- 1. the session's head --------------------------------------------------------------------------


def test_the_session_head_names_versions_commit_system_memory_and_screens(fresh):
    app = _app()
    lines = _diagnostics.session_head("9.9.9", "0123456789ab+dirty", app)
    text = "\n".join(lines)
    assert lines[0] == "LIME 9.9.9, commit 0123456789ab+dirty (git checkout, uncommitted changes: yes)"
    for name in ("Python ", "Qt ", "PySide6 ", "pyqtgraph ", "NumPy ", "SciPy ", "PyOpenGL "):
        assert name in text, name
    assert "logical processors" in text and "system " in text
    assert "RAM " in text
    if memory_state().commit_binds:
        assert "commit limit " in text and "page file about " in text
    else:  # Linux with overcommit (issue #129)
        assert "commit limit not binding (vm.overcommit_memory " in text and "page file" not in text
    screens = next(line for line in lines if line.startswith("screens: "))
    assert " at " in screens and "%" in screens
    assert any(line.startswith(f"Qt platform {app.platformName()}, platform theme ") for line in lines)
    assert "uncommitted changes: no" in _diagnostics.session_head("0123456789ab", "0123456789ab", app)[0]
    if sys.platform == "win32":
        assert "?" not in lines[3]  # RAM, commit limit and page file all known on Windows


def test_the_head_goes_into_the_log_and_the_crash_log(fresh, tmp_path, caplog):
    crash = _crash_log.CrashLog(tmp_path / "crash.log", None)
    crash._open("LIME test started")
    try:
        _diagnostics.attach(crash)
        with caplog.at_level(logging.INFO, logger="lime_apt"):
            lines = _diagnostics.log_session_head("9.9.9", "abc", _app())
        text = crash.path.read_text(encoding="utf-8")
        for line in lines:
            assert line in caplog.text and line in text
    finally:
        crash.close()


# --- 3. memory ---------------------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="memory is read on Windows and Linux")
def test_the_memory_of_the_system_and_of_the_process_is_read():
    state = memory_state()
    assert state.total_ram and state.free_ram and state.working_set and state.private
    assert 0 < state.free_ram <= state.total_ram
    line = _diagnostics.memory_line(state, caches=3 * GiB)
    assert line.startswith("process ") and "working set" in line and "private" in line
    assert "RAM " in line and line.endswith("result caches 3.00 GiB")
    if state.commit_binds:  # Windows, or Linux with strict overcommit
        assert state.commit_limit is not None and state.commit_left is not None and state.commit_left <= state.commit_limit
        assert "commit " in line and " left of " in line
    else:
        assert state.commit_left is None and "available (MemAvailable)" in line and " left of " not in line


# /proc/meminfo of an 8 GiB machine with more committed than the limit (issue #129: -4.7 GiB "left").
_MEMINFO = """MemTotal:        8021668 kB
MemFree:          512000 kB
MemAvailable:    {available} kB
CommitLimit:    16231992 kB
Committed_AS:   21160000 kB
"""


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_on_linux_the_commit_counts_only_with_strict_overcommit(tmp_path, mode):
    """Issue #129: with overcommit (vm.overcommit_memory 0 or 1, the default 0) `Committed_AS`
    exceeds `CommitLimit` without harm, and the commit "left" was negative in every line of the log.
    It is given only with strict overcommit (2); otherwise `MemAvailable`, labelled so."""
    from lime_apt.core.threads import _linux_memory_state

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(_MEMINFO.format(available=1953000), encoding="ascii")
    status = tmp_path / "status"
    status.write_text("VmRSS:  400000 kB\nRssAnon:  300000 kB\n", encoding="ascii")
    overcommit = tmp_path / "overcommit_memory"
    overcommit.write_text(f"{mode}\n", encoding="ascii")
    state = _linux_memory_state(str(meminfo), str(status), str(overcommit))
    assert state.total_ram == 8021668 * 1024 and state.free_ram == 1953000 * 1024 and state.overcommit_mode == mode
    line = _diagnostics.memory_line(state)
    short = _diagnostics._memory_short(state)
    if mode == 2:
        assert state.commit_binds and state.commit_left == (16231992 - 21160000) * 1024 < 0
        assert "commit -4.70 GiB left of 15.48 GiB" in line and "commit -4.70 GiB left" in short
        assert _diagnostics.commit_low(state)
    else:
        assert not state.commit_binds and state.commit_left is None and state.commit_limit is None
        assert "RAM 1.86 GiB available (MemAvailable) of 7.65 GiB" in line
        assert f"commit limit not binding (vm.overcommit_memory {mode})" in line
        assert "left" not in line and "left" not in short and "available (MemAvailable)" in short
        assert not _diagnostics.commit_low(state), "no warning from a commit that does not bind"
        meminfo.write_text(_MEMINFO.format(available=900000), encoding="ascii")
        assert _diagnostics.commit_low(_linux_memory_state(str(meminfo), str(status), str(overcommit)))


def test_with_overcommit_the_watch_warns_from_the_available_memory_only(fresh, monkeypatch, caplog):
    _app()
    states = []
    monkeypatch.setattr(_diagnostics, "memory_state", lambda: states[-1])
    watch = _diagnostics.MemoryWatch()
    try:
        with caplog.at_level(logging.INFO, logger="lime_apt"):
            states.append(MemoryState(8 * GiB, 2 * GiB, None, None, 1 * GiB, 1 * GiB, overcommit_mode=0))
            watch.check("dataset loaded")
            assert not [r for r in caplog.records if r.levelno == logging.WARNING]
            states.append(MemoryState(8 * GiB, GiB // 2, None, None, 1 * GiB, 1 * GiB, overcommit_mode=0))
            watch.check("again")
            (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert "512 MiB available (MemAvailable)" in warning.getMessage() and "commit" not in warning.getMessage()
    finally:
        watch.stop()
        watch.deleteLater()


def test_the_watch_logs_on_request_on_change_and_warns_once_when_commit_runs_low(fresh, monkeypatch, caplog):
    _app()
    states = []
    monkeypatch.setattr(_diagnostics, "memory_state", lambda: states[-1])
    plenty = MemoryState(32 * GiB, 10 * GiB, 64 * GiB, 30 * GiB, 2 * GiB, 1 * GiB)
    watch = _diagnostics.MemoryWatch()
    try:
        with caplog.at_level(logging.INFO, logger="lime_apt"):
            states.append(plenty)
            watch.check("dataset loaded")
            watch._on_timeout()  # nothing changed: nothing logged
            assert caplog.text.count("memory") == 1 and "memory (dataset loaded): process 2.00 GiB" in caplog.text
            states.append(MemoryState(32 * GiB, 10 * GiB, 64 * GiB, 30 * GiB - (32 << 20), 2 * GiB, 1 * GiB))
            watch._on_timeout()  # 32 MiB: below the threshold
            assert caplog.text.count("memory") == 1
            low = MemoryState(32 * GiB, 1 * GiB, 64 * GiB, 3 * GiB, 20 * GiB, 19 * GiB)
            states.append(low)
            watch._on_timeout()
            watch.check("again")
            warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert len(warnings) == 1 and "3.00 GiB of commit left" in warnings[0].getMessage()
            assert f"reserve of {MEMORY_RESERVE_BYTES / GiB:.2f} GiB" in warnings[0].getMessage()
            states.append(plenty)
            watch._on_timeout()
            states.append(low)
            watch._on_timeout()  # low again after it rose: warned again
            assert sum(r.levelno == logging.WARNING for r in caplog.records) == 2
    finally:
        watch.stop()
        watch.deleteLater()


# --- 2. computations ---------------------------------------------------------------------------------


def _run_worker(behaviour: str, caplog):
    from dataclasses import dataclass

    from PySide6.QtCore import Signal

    from lime_apt.app._busy import CancellableBusyThread

    @dataclass(frozen=True)
    class Request:
        mode: str
        bin_width: float
        mass_range: tuple

    class ToyWorker(CancellableBusyThread):
        finished_result = Signal(object)
        failed = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            import numpy as np

            self._request = Request("significance", 0.05, (0.0, 120.0))
            self._n_mixes = 3
            self._values = np.zeros(1000)  # not a parameter

        def run(self) -> None:
            if behaviour == "fail":
                self.failed.emit("no pairs\nin this range")
            elif behaviour == "cancel":
                self.cancelled.emit()
            else:
                self.finished_result.emit(1)

    app = _app()
    worker = ToyWorker()
    with caplog.at_level(logging.INFO, logger="lime_apt"):
        worker.start()
        worker.wait()
        for _ in range(5):
            app.processEvents()
    worker.deleteLater()
    return [r.getMessage() for r in caplog.records if r.name == "lime_apt.trace"]


def test_a_computation_is_traced_with_its_parameters_duration_outcome_and_memory(fresh, caplog):
    started, ended = _run_worker("ok", caplog)
    assert started.startswith("computation started: ToyWorker [")
    assert "mode='significance'" in started and "bin_width=0.05" in started and "mass_range=(0.0, 120.0)" in started
    assert "n_mixes=3" in started and "values" not in started
    assert "private" in started and ("commit" in started if memory_state().commit_binds else "available (MemAvailable)" in started)
    assert ended.startswith("computation finished: ToyWorker after ") and " s; process " in ended


def test_a_failed_and_a_canceled_computation_say_so(fresh, caplog):
    assert _run_worker("fail", caplog)[-1].startswith("computation failed (no pairs in this range): ToyWorker after ")
    caplog.clear()
    assert _run_worker("cancel", caplog)[-1].startswith("computation canceled: ToyWorker after ")


# --- 4. errors that went nowhere ---------------------------------------------------------------------


@pytest.fixture
def hooks(monkeypatch):
    from PySide6.QtCore import qInstallMessageHandler

    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    monkeypatch.setattr(_diagnostics, "_hooks_installed", False)
    monkeypatch.setattr(_diagnostics, "_qt_counts", {})
    _diagnostics.install_error_hooks()
    yield
    qInstallMessageHandler(None)
    logging.captureWarnings(False)


def test_exceptions_in_threads_and_in_del_and_qt_messages_go_into_the_log(hooks, caplog):
    from PySide6.QtCore import qWarning

    class Broken:
        def __del__(self):
            raise ValueError("broken in __del__")

    def fail():
        raise RuntimeError("boom in a thread")

    with caplog.at_level(logging.INFO, logger="lime_apt"):
        thread = threading.Thread(target=fail, name="worker-x")
        thread.start()
        thread.join()
        Broken()  # dropped at once: __del__ raises, nobody can catch it
        for _ in range(_diagnostics.QT_MESSAGE_REPEATS + 5):
            qWarning("QWindowsWindow::setGeometry: Unable to set geometry")
    assert "Unhandled exception in thread worker-x" in caplog.text and "RuntimeError: boom in a thread" in caplog.text
    assert "ValueError: broken in __del__" in caplog.text
    qt = [r for r in caplog.records if r.name == "lime_apt.qt"]
    assert len(qt) == _diagnostics.QT_MESSAGE_REPEATS and qt[0].levelno == logging.WARNING
    assert "Unable to set geometry" in qt[0].getMessage() and "not logged again" in qt[-1].getMessage()


def test_python_warnings_go_into_the_log(hooks, caplog):
    """A RuntimeWarning (numpy, pyqtgraph) went to stderr, which the Windows program does not have."""
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("invalid value encountered in divide", RuntimeWarning, stacklevel=1)
    records = [r for r in caplog.records if r.name == "py.warnings"]
    assert len(records) == 1 and records[0].levelno == logging.WARNING
    assert "RuntimeWarning: invalid value encountered in divide" in records[0].getMessage()


# --- 4. the last steps in crash.log and at the next start ---------------------------------------------

_CHILD = """
import faulthandler, sys
from pathlib import Path
from lime_apt.app import _crash_log, _diagnostics

_crash_log.COMPACT_BYTES = int(sys.argv[3])
crash = _crash_log.start(Path(sys.argv[1]))
_diagnostics.attach(crash)
_diagnostics.note("LIME 9.9.9, commit abc (git checkout, uncommitted changes: no)")
for i in range(int(sys.argv[2])):
    _diagnostics.step(f"dataset loaded: data_{i}.epos, {i} dataset(s) loaded " + "x" * 50)
crash.memory("12:00:00 process 1.00 GiB working set")
_diagnostics.step("computation started: SaxeyWorker (SaxeyView, data.epos) [mode='significance']")
print(Path(crash.path).stat().st_size)
faulthandler._sigsegv()
"""


def _crash_child(logs, n_steps: int, compact_bytes: int) -> subprocess.CompletedProcess:
    import os

    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    return subprocess.run(
        [sys.executable, "-c", _CHILD, str(logs), str(n_steps), str(compact_bytes)],
        capture_output=True, text=True, timeout=300, env=env, check=False,
    )  # fmt: skip


@pytest.mark.parametrize("compact_bytes", [256 * 1024, 4096], ids=["whole", "compacted"])
def test_the_next_start_reports_the_last_steps_of_a_crashed_run(tmp_path, caplog, compact_bytes):
    logs = tmp_path / "logs"
    completed = _crash_child(logs, 200, compact_bytes)
    assert completed.returncode != 0
    text = (logs / _crash_log.CRASH_LOG_NAME).read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("LIME ") and "LIME 9.9.9, commit abc" in text
    assert "Windows fatal exception" in text or "Fatal Python error" in text  # the stack after the steps
    if compact_bytes == 4096:
        assert len(text.encode()) < 4096 + 8192  # rewritten, not grown with every step
        assert "data_0.epos" not in text

    with caplog.at_level(logging.ERROR, logger="lime_apt"):
        previous = _crash_log.take_previous(logs)
    assert previous is not None and previous.has_stack and len(previous.steps) == _crash_log.KEPT_STEPS
    assert previous.steps[-1].endswith("computation started: SaxeyWorker (SaxeyView, data.epos) [mode='significance']")
    assert "data_199.epos" in previous.steps[-2] and "data_171.epos" in previous.steps[0]
    assert len(set(previous.steps)) == len(previous.steps)  # a rewrite repeats no line
    assert previous.memory == "12:00:00 process 1.00 GiB working set"
    assert "last 30 steps:" in caplog.text and "data_199.epos" in caplog.text and "data_100.epos" not in caplog.text
    assert "last memory: 12:00:00 process" in caplog.text and "LIME 9.9.9, commit abc" in caplog.text

    holder = _crash_log.CrashLog(None, previous)
    message = _crash_log.status_message(holder)
    assert message.startswith("LIME closed unexpectedly last time (last step: ")
    assert "computation started: SaxeyWorker" in message and message.endswith("see crash-last.log (Help → Open log folder).")
    tooltip = _crash_log.status_tooltip(holder)
    assert tooltip.count("\n") == _crash_log.KEPT_STEPS and "data_199.epos" in tooltip


# --- 5. the report -----------------------------------------------------------------------------------


def test_the_diagnostic_report_holds_the_logs_crash_logs_and_system_but_no_data(fresh, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for name in ("lime-apt.log", "lime-apt.log.1", "crash-last.log", "crash-4711.log"):
        (logs / name).write_bytes(f"content of {name}\n".encode())
    for name in ("data.epos", "ranges.rrng", "settings.ini", "notes.txt"):
        (logs / name).write_text("not for the report\n", encoding="utf-8")
    _diagnostics.note("LIME 9.9.9, commit abc (git checkout, uncommitted changes: no)")
    _diagnostics.step("dataset loaded: a.epos, 10 ions")
    written = _diagnostics.write_diagnostic_report(tmp_path / "report", logs)
    assert written == tmp_path / "report.zip"
    with zipfile.ZipFile(written) as archive:
        names = sorted(archive.namelist())
        assert names == ["crash-4711.log", "crash-last.log", "lime-apt.log", "lime-apt.log.1", "system.txt"]
        system = archive.read("system.txt").decode("utf-8")
        assert archive.read("lime-apt.log.1").decode() == "content of lime-apt.log.1\n"
    assert "LIME 9.9.9, commit abc" in system and "memory now: process " in system
    assert "dataset loaded: a.epos, 10 ions" in system


# --- the main window ---------------------------------------------------------------------------------


def test_the_main_window_traces_loading_tabs_and_removal_and_offers_the_report(fresh, tmp_path, caplog):
    from test_app import _close_widget
    from test_plot_export_views import _pump_until_idle

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos

    app = _app()
    path = tmp_path / "trace_me.epos"
    n_ions = make_epos_file(path, [1, 2, 3, 1, 2] * 200, seed=1)
    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=None, source=describe_source(path, None))
    window = MainWindow()
    try:
        help_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Help")
        assert "Save &diagnostic report…" in [a.text() for a in help_menu.actions()]
        with caplog.at_level(logging.INFO, logger="lime_apt"):
            window._on_dataset_loaded(dataset)
            tabs = window._view_area.widget(0)
            tabs.setCurrentIndex(3)
            _pump_until_idle(app)
            window._remove_dataset(0)
            _pump_until_idle(app)
        trace = [r.getMessage() for r in caplog.records if r.name == "lime_apt.trace"]
        loaded = next(line for line in trace if line.startswith("dataset loaded: "))
        assert f"trace_me.epos, {n_ions} ions, 1000 events" in loaded
        assert f"{_diagnostics.gib(path.stat().st_size)} mapped from the file" in loaded
        assert "network drive: no" in loaded and loaded.endswith("1 dataset(s) loaded")
        assert any(line == f"tab shown: {tabs.tabText(3)} (trace_me.epos)" for line in trace)
        assert "dataset removed: trace_me.epos; 0 dataset(s) loaded" in trace
        assert "memory (dataset loaded): process " in caplog.text and "memory (dataset removed)" in caplog.text
    finally:
        _close_widget(window)


def test_the_status_bar_names_the_last_steps_of_a_crashed_run_until_the_next_message(fresh):
    from test_app import _close_widget

    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        window.show_previous_crash("LIME closed unexpectedly last time (last step: x); see crash-last.log", "a\nb")
        assert window.statusBar().currentMessage().startswith("LIME closed unexpectedly")
        assert window.statusBar().toolTip() == "a\nb"
        window.statusBar().showMessage("Loaded something", 5000)
        assert window.statusBar().toolTip() == ""
    finally:
        _close_widget(window)


def test_sizes_are_gib_from_one_gib_and_mib_below():
    assert _diagnostics.gib(3 * GiB) == "3.00 GiB" and _diagnostics.gib(GiB) == "1.00 GiB"
    assert _diagnostics.gib(18 << 20) == "18 MiB" and _diagnostics.gib(None) == "?"


def test_the_log_keeps_five_files_of_five_megabytes():
    from lime_apt.app import _log_file

    assert _log_file.MAX_BYTES == 5 * 1024 * 1024 and _log_file.BACKUP_COUNT == 4
