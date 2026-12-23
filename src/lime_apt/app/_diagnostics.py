"""What the log tells about a session, so that a crash can be explained without the user (crash report
of 2026-11-26).

A colleague's LIME stopped twice without a traceback, and nobody could say what had been done before.
`_crash_log` keeps the stack of such a crash; this module makes the log tell the rest:

- **The session's head** (`log_session_head`, from `main()`): LIME's version and commit (a git
  checkout's with "+dirty" for uncommitted changes), Python, Qt, PySide6, pyqtgraph, NumPy, SciPy,
  the system, the logical processors, RAM, the commit limit and the page file, the screens and their
  scaling, Qt's platform and platform theme (and what LIME set for them on Linux, `_platform_env`).
  The OpenGL driver follows when the first 3D view checks it (`_opengl`, `note`).
- **The trace** (`step`): one INFO line per thing the user did or LIME started -- a dataset loaded or
  removed (with its ions, its memory, whether it lies on a network drive and how many are loaded
  then), a tab or dataset shown, the meta analysis, a dialog, an export, a computation started and
  ended (`computation_started` / `computation_ended`, called by `_busy.BusyThread` for every worker:
  its view, its scalar parameters, its duration, and finished / failed / canceled / stopped), an
  OpenGL context created or destroyed. The last steps also go into `crash.log`, so the next start
  can say what came last.
- **The memory** (`MemoryWatch`, `memory_line`): the process's working set and private commit, free
  RAM, the commit still left (commit limit less what is committed: an allocation beyond it fails,
  in native code often as a crash without a traceback) and the size of the result caches. On every
  load, before and after every computation (in its trace line), and every `WATCH_INTERVAL_MS` when
  something changed by `WATCH_CHANGE_BYTES` or more. A WARNING when the commit left falls below the
  memory reserve of the threads (`core.threads.MEMORY_RESERVE_BYTES`), once until it rises again.
  Linux overcommits unless `vm.overcommit_memory` is 2, so there the commit limit binds nothing
  and its "left" can be negative (issue #129): the log then gives `MemAvailable`, labelled so, and
  warns when that falls below `MIN_FREE_BYTES`, what the threads leave free at the least.
- **Errors that went nowhere** (`install_error_hooks`): exceptions in Python threads
  (`threading.excepthook`), exceptions nobody can raise (`sys.unraisablehook`, e.g. in `__del__`),
  Qt's own messages (`qInstallMessageHandler`: OpenGL, windows, ...) and Python's warnings
  (`logging.captureWarnings`: a RuntimeWarning of numpy or pyqtgraph; the Windows program has no
  stderr). A Qt message repeated more than `QT_MESSAGE_REPEATS` times is logged that often and then
  counted, not repeated; a Python warning, by Python's default filters, once per place in the code.
- **The report** (`write_diagnostic_report`, Help -> "Save diagnostic report..."): a ZIP of the log
  files, the crash logs and the session's head with the memory and the last steps of now. No data
  files, no range files.

Cost: no line per ion or block, and no memory query in a loop. A computation adds two lines and two
memory queries (microseconds) to work of milliseconds at the least. No analysis logic here.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
import threading
import time
import weakref
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from lime_apt.core.threads import (
    MEMORY_RESERVE_BYTES,
    MIN_FREE_BYTES,
    MemoryState,
    memory_state,
)

log = logging.getLogger("lime_apt.diagnostics")
trace_log = logging.getLogger("lime_apt.trace")

KEPT_STEPS = 30  # in memory, for the diagnostic report (crash.log keeps its own)
WATCH_INTERVAL_MS = 30_000
WATCH_CHANGE_BYTES = 64 << 20  # a change in any memory figure that is logged by the watch
QT_MESSAGE_REPEATS = 20
_PARAMETERS = 12  # scalar parameters at most in a computation's line
_VALUE_CHARS = 60
_MESSAGE_CHARS = 300
REPORT_SYSTEM_NAME = "system.txt"
_REPORT_PATTERNS = ("lime-apt.log*", "crash*.log")

_crash_log = None  # this run's `_crash_log.CrashLog`, once `attach` is called
_head: list[str] = []
_steps: deque[str] = deque(maxlen=KEPT_STEPS)
_cache_bytes: Callable[[], int] | None = None


def attach(crash_log) -> None:
    """Send the steps, the fixed lines and the memory lines to `crash_log` too (`main()`)."""
    global _crash_log
    _crash_log = crash_log


def note(line: str) -> None:
    """A fixed line about the session (the OpenGL driver): logged, and kept in crash.log."""
    log.info("%s", line)
    _head.append(line)
    if _crash_log is not None:
        _crash_log.note(line)


def step(text: str) -> None:
    """One line of the trace: logged (INFO, `lime_apt.trace`), kept for the report and crash.log."""
    trace_log.info("%s", text)
    line = f"{datetime.now().astimezone().strftime('%H:%M:%S')} {text}"
    _steps.append(line)
    if _crash_log is not None:
        _crash_log.step(line)


def recent_steps() -> list[str]:
    return list(_steps)


def set_cache_counter(counter: Callable[[], int] | None) -> None:
    """`counter()` gives the bytes of the result caches of every loaded dataset (the main window's
    bound method, held weakly: a closed window is not kept alive by it)."""
    global _cache_bytes
    _cache_bytes = None if counter is None else (weakref.WeakMethod(counter) if hasattr(counter, "__self__") else (lambda: counter))


def _cache_size() -> int | None:
    counter = None if _cache_bytes is None else _cache_bytes()
    if counter is None:
        return None
    try:
        return int(counter())
    except Exception:  # noqa: BLE001 - a log line must not fail what it describes
        return None


# --- sizes and memory ------------------------------------------------------------------------------


def gib(n: int | None) -> str:
    """Bytes as GiB with two decimals, below 1 GiB as whole MiB ("?" if unknown)."""
    if n is None:
        return "?"
    return f"{n / 2**30:.2f} GiB" if abs(n) >= 2**30 else f"{n / 2**20:.0f} MiB"


def memory_line(state: MemoryState | None = None, caches: int | None = None) -> str:
    """The memory of the moment in one line (module docstring)."""
    state = memory_state() if state is None else state
    text = f"process {gib(state.working_set)} working set, {gib(state.private)} private; "
    if state.commit_binds:
        text += f"RAM {gib(state.free_ram)} free of {gib(state.total_ram)}; commit {gib(state.commit_left)} left of {gib(state.commit_limit)}"
    else:
        text += f"RAM {gib(state.free_ram)} available (MemAvailable) of {gib(state.total_ram)}; {_overcommit_text(state)}"
    if caches is not None:
        text += f"; result caches {gib(caches)}"
    return text


def _overcommit_text(state: MemoryState) -> str:
    mode = "?" if state.overcommit_mode is None else state.overcommit_mode
    return f"commit limit not binding (vm.overcommit_memory {mode})"


def commit_low(state: MemoryState) -> bool:
    """Memory short: the commit left below the reserve where the commit limit binds, else the
    available memory below `MIN_FREE_BYTES` (module docstring)."""
    if state.commit_binds:
        return state.commit_left is not None and state.commit_left < MEMORY_RESERVE_BYTES
    return state.free_ram is not None and state.free_ram < MIN_FREE_BYTES


def _shortage_text(state: MemoryState) -> str:
    """What is short, for the WARNING: the commit left and the reserve, or the available memory."""
    if state.commit_binds:
        return f"{gib(state.commit_left)} of commit left (reserve {gib(MEMORY_RESERVE_BYTES)})"
    return f"{gib(state.free_ram)} available (MemAvailable; at least {gib(MIN_FREE_BYTES)} kept free)"


class MemoryWatch(QObject):
    """The memory in the log every `WATCH_INTERVAL_MS` when it changed, and on request (`check`);
    a WARNING when the commit left falls below the reserve. Owned by the main window."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._last: MemoryState | None = None
        self._last_caches: int | None = None
        self._low = False
        self._timer = QTimer(self)
        self._timer.setInterval(WATCH_INTERVAL_MS)
        self._timer.timeout.connect(self._on_timeout)

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _on_timeout(self) -> None:
        self.check(None)

    def _changed(self, state: MemoryState, caches: int | None) -> bool:
        if self._last is None:
            return True
        pairs = [(getattr(state, f.name), getattr(self._last, f.name)) for f in fields(MemoryState)]
        pairs.append((caches, self._last_caches))
        return any(
            (a is None) != (b is None) or (a is not None and abs(a - b) >= WATCH_CHANGE_BYTES) for a, b in pairs
        )

    def check(self, reason: str | None) -> MemoryState:
        """Log the memory: always with a `reason` (e.g. "dataset loaded"), on the timer only when it
        changed. Returns the state read."""
        state = memory_state()
        caches = _cache_size()
        if reason is not None or self._changed(state, caches):
            line = memory_line(state, caches)
            log.info("memory%s: %s", "" if reason is None else f" ({reason})", line)
            if _crash_log is not None:
                _crash_log.memory(f"{datetime.now().astimezone().strftime('%H:%M:%S')} {line}")
            self._last, self._last_caches = state, caches
        low = commit_low(state)
        if low and not self._low:
            if state.commit_binds:
                log.warning(
                    "Memory is short: %s of commit left, less than the reserve of %s (RAM plus page file nearly "
                    "used up; an allocation beyond it fails, and in native code can end LIME without a message). "
                    "Close datasets that are not needed.",
                    gib(state.commit_left), gib(MEMORY_RESERVE_BYTES),
                )  # fmt: skip
            else:
                log.warning(
                    "Memory is short: %s available (MemAvailable), less than %s (the system may end a process "
                    "to free memory). Close datasets that are not needed.",
                    gib(state.free_ram), gib(MIN_FREE_BYTES),
                )  # fmt: skip
        self._low = low
        return state


# --- computations ----------------------------------------------------------------------------------


def _short(value) -> str | None:
    """`value` as a short text if it is a scalar parameter (a number, a text, a flag, a short tuple
    of those), else None."""
    if isinstance(value, bool) or value is None or isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return repr(value if len(value) <= _VALUE_CHARS else value[: _VALUE_CHARS - 1] + "…")
    if isinstance(value, tuple) and len(value) <= 4 and all(isinstance(v, bool | int | float | str) or v is None for v in value):
        return repr(value)
    type_name = type(value).__module__
    if type_name.startswith("numpy") and getattr(value, "ndim", 1) == 0:
        return repr(value.item())
    return None


def computation_parameters(worker) -> str:
    """The scalar parameters of a worker: its own attributes and the fields of a request object
    (a dataclass) it holds, `name=value`, at most `_PARAMETERS`; arrays and datasets left out."""
    found: list[str] = []
    for name, value in vars(worker).items():
        if name.startswith("_lime_"):
            continue
        key = name.lstrip("_")
        if is_dataclass(value) and not isinstance(value, type):
            for f in fields(value):
                text = _short(getattr(value, f.name, None))
                if text is not None:
                    found.append(f"{f.name}={text}")
            continue
        text = _short(value)
        if text is not None:
            found.append(f"{key}={text}")
    if len(found) > _PARAMETERS:
        found = found[:_PARAMETERS] + ["…"]
    return ", ".join(found)


def _dataset_name(worker) -> str | None:
    for owner in (worker, _parent(worker)):
        dataset = getattr(owner, "_dataset", None)
        name = getattr(dataset, "name", None)
        if isinstance(name, str):
            return name
    path = getattr(worker, "_epos_path", None)
    return Path(path).name if path is not None else None


def _parent(worker):
    try:
        return worker.parent()
    except RuntimeError:  # the parent is gone
        return None


def computation_name(worker) -> str:
    """The worker's class, its view (its parent) and its dataset."""
    parent = _parent(worker)
    where = [] if parent is None else [type(parent).__name__]
    dataset = _dataset_name(worker)
    if dataset is not None:
        where.append(dataset)
    return type(worker).__name__ + (f" ({', '.join(where)})" if where else "")


def _memory_short(state: MemoryState) -> str:
    if state.commit_binds:
        return f"process {gib(state.private)} private, RAM {gib(state.free_ram)} free, commit {gib(state.commit_left)} left"
    return f"process {gib(state.private)} private, RAM {gib(state.free_ram)} available (MemAvailable)"


def computation_started(worker) -> None:
    """A computation starts (`_busy.BusyThread.start`): its line, with the memory before it."""
    worker._lime_name = computation_name(worker)
    worker._lime_started = time.perf_counter()
    parameters = computation_parameters(worker)
    state = memory_state()
    step(f"computation started: {worker._lime_name}" + (f" [{parameters}]" if parameters else "") + f"; {_memory_short(state)}")
    if commit_low(state):
        log.warning("computation started with %s", _shortage_text(state))


def computation_ended(worker, outcome: str) -> None:
    """A computation ended (`_busy.BusyThread`): how, after how long, with the memory after it."""
    started = getattr(worker, "_lime_started", None)
    seconds = "" if started is None else f" after {time.perf_counter() - started:.1f} s"
    name = getattr(worker, "_lime_name", None) or type(worker).__name__
    step(f"computation {outcome}: {name}{seconds}; {_memory_short(memory_state())}")


def failure_text(message) -> str:
    text = " ".join(str(message).split())
    return text if len(text) <= _MESSAGE_CHARS else text[: _MESSAGE_CHARS - 1] + "…"


# --- datasets --------------------------------------------------------------------------------------


def dataset_memory(dataset) -> tuple[int, int]:
    """(bytes mapped from the file, bytes of the dataset's own arrays in memory) of a loaded dataset:
    the fields read from the .epos file are views of its mapping; `mult` and `event` are its own."""
    from lime_apt.io.epos import EPOS_DTYPE

    epos = dataset.epos
    arrays = [getattr(epos, f.name) for f in fields(epos)]
    own = sum(int(a.nbytes) for a in arrays if getattr(a, "filename", None) is None)
    mapped = int(epos.x.size) * EPOS_DTYPE.itemsize if any(getattr(a, "filename", None) for a in arrays) else 0
    source = getattr(dataset, "source", None)
    if source is not None and mapped:
        mapped = int(source.epos_size)
    return mapped, own


def network_text(dataset) -> str:
    """"network drive: yes (why)" or "network drive: no" for a loaded dataset's .epos file."""
    from lime_apt.core.threads import network_reason_of

    try:
        reason = network_reason_of(dataset.epos.m_n)
    except Exception:  # noqa: BLE001 - a log line must not fail the load
        return "network drive: ?"
    return "network drive: no" if reason is None else f"network drive: yes ({reason})"


# --- the session's head ----------------------------------------------------------------------------


def _version_of(distribution: str, module: str | None = None) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        loaded = sys.modules.get(module or distribution.lower())
        return str(getattr(loaded, "__version__", "?"))


def _source(commit: str) -> str:
    if getattr(sys, "frozen", False):
        return "Windows program"
    if commit == "unknown":
        return "installed package"
    dirty = commit.endswith("+dirty")
    return f"git checkout, uncommitted changes: {'yes' if dirty else 'no'}"


def _screens_text(app) -> str:
    if app is None:
        return "screens: ?"
    parts = []
    primary = app.primaryScreen()
    for screen in app.screens():
        size = screen.size()
        scale = round(screen.devicePixelRatio() * 100)
        parts.append(
            f"{size.width()} x {size.height()} at {scale} %, {screen.logicalDotsPerInch():.0f} dpi"
            + (" (primary)" if screen is primary or screen == primary else "")
        )
    return "screens: " + ("; ".join(parts) if parts else "none")


def _platform_lines(app) -> list[str]:
    """Qt's platform and theme, and what LIME set for them on Linux (`_platform_env`, issue #129)."""
    from lime_apt.app import _platform_env

    name = app.platformName() if app is not None else "?"
    theme = os.environ.get(_platform_env.PLATFORM_THEME_VARIABLE) or "none"
    return [f"Qt platform {name}, platform theme {theme}"] + _platform_env.notes()


def session_head(version: str, commit: str, app=None) -> list[str]:
    """The lines of the session's head (module docstring)."""
    from PySide6 import __version__ as pyside_version
    from PySide6.QtCore import qVersion

    state = memory_state()
    page_file = None
    if state.commit_limit is not None and state.total_ram is not None:
        page_file = max(0, state.commit_limit - state.total_ram)
    if state.commit_binds:
        commit_text = f"commit limit {gib(state.commit_limit)} (page file about {gib(page_file)})"
    else:
        commit_text = _overcommit_text(state)
    return [
        f"LIME {version}, commit {commit} ({_source(commit)})",
        (
            f"Python {platform.python_version()} ({platform.architecture()[0]}), Qt {qVersion()}, PySide6 {pyside_version}, "
            f"pyqtgraph {_version_of('pyqtgraph')}, NumPy {_version_of('numpy')}, SciPy {_version_of('scipy')}, "
            f"PyOpenGL {_version_of('PyOpenGL', 'OpenGL')}"
        ),
        f"system {platform.platform()}, {os.cpu_count()} logical processors",
        (
            f"RAM {gib(state.total_ram)}, {commit_text}, memory reserve of the threads {gib(MEMORY_RESERVE_BYTES)}"
        ),
        _screens_text(app),
        *_platform_lines(app),
    ]


def log_session_head(version: str, commit: str, app=None) -> list[str]:
    """Log the session's head and keep it in crash.log and for the report."""
    lines = session_head(version, commit, app)
    for line in lines:
        note(line)
    return lines


# --- errors that went nowhere ----------------------------------------------------------------------

_qt_counts: dict[str, int] = {}
_hooks_installed = False


def _thread_hook(args) -> None:
    if args.exc_type is SystemExit:
        return
    name = getattr(args.thread, "name", "?")
    log.error("Unhandled exception in thread %s", name, exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


def _unraisable_hook(unraisable) -> None:
    message = unraisable.err_msg or "Exception ignored"
    try:
        target = repr(unraisable.object)
    except Exception:  # noqa: BLE001 - the object may be half destroyed
        target = "?"
    exc_info = None
    if unraisable.exc_type is not None:
        exc_info = (unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback)
    log.error("%s: %s", message, target[:_MESSAGE_CHARS], exc_info=exc_info)


def _qt_level(kind) -> int:
    from PySide6.QtCore import QtMsgType

    return {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }.get(kind, logging.WARNING)


def qt_message(kind, context, message: str) -> None:
    """Qt's message handler: Qt's messages into the log, each text at most `QT_MESSAGE_REPEATS` times."""
    count = _qt_counts.get(message, 0) + 1
    _qt_counts[message] = count
    if count > QT_MESSAGE_REPEATS:
        return
    suffix = " (repeated; not logged again)" if count == QT_MESSAGE_REPEATS else ""
    category = getattr(context, "category", None)
    prefix = f"{category}: " if category and category != "default" else ""
    logging.getLogger("lime_apt.qt").log(_qt_level(kind), "%s%s%s", prefix, message, suffix)


def install_error_hooks() -> None:
    """`threading.excepthook`, `sys.unraisablehook`, Qt's message handler and Python's warnings into
    the log (`main()`)."""
    global _hooks_installed
    if _hooks_installed:
        return
    from PySide6.QtCore import qInstallMessageHandler

    threading.excepthook = _thread_hook
    sys.unraisablehook = _unraisable_hook
    qInstallMessageHandler(qt_message)
    # Logger "py.warnings", which reaches the log file through the root logger. Python's default
    # filters show a warning once per place in the code, so a warning in a loop is one line.
    logging.captureWarnings(True)
    _hooks_installed = True


# --- the report ------------------------------------------------------------------------------------


def report_files(log_directory: Path) -> list[Path]:
    """The files of the log folder a report holds: the logs and the crash logs, nothing else."""
    found: list[Path] = []
    for pattern in _REPORT_PATTERNS:
        found += sorted(p for p in log_directory.glob(pattern) if p.is_file() and p not in found)
    return found


def report_system_text() -> str:
    """The report's `system.txt`: the session's head, the memory now and the last steps."""
    head = _head or ["(no session head: LIME was not started through its main window)"]
    lines = [f"Diagnostic report of LIME, written {datetime.now().astimezone().isoformat(timespec='seconds')}", ""]
    lines += head
    lines += ["", f"memory now: {memory_line(caches=_cache_size())}", "", f"last {len(_steps)} steps:"]
    lines += [f"  {line}" for line in _steps]
    return "\n".join(lines) + "\n"


def write_diagnostic_report(path: Path, log_directory: Path) -> Path:
    """A ZIP at `path` of the log files and crash logs in `log_directory` and `system.txt`. A file
    held open by another program is copied as far as it can be read."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        path = path.with_suffix(".zip")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(REPORT_SYSTEM_NAME, report_system_text())
        for file in report_files(log_directory):
            try:
                archive.writestr(file.name, file.read_bytes())
            except OSError as exc:
                archive.writestr(f"{file.name}.unreadable.txt", f"{file.name} could not be read: {exc}\n")
    step(f"diagnostic report saved: {path.name}")
    return path
