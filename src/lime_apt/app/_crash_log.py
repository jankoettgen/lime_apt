"""A stack for the next crash that leaves no traceback (crash report of 2026-11-26).

A crash in native code -- an access violation in a driver or a library, a read error of a file mapped
from a network drive -- ends the process without a Python exception: the log simply stops. Python's
`faulthandler` writes the stack of every thread when that happens, but only to a file it was given.

`start(directory)` (called by `main()` right after the log is configured, before the window is built):

- **The previous run.** A `crash.log` left in the log folder means the previous LIME did not end
  normally: a clean exit deletes its file. It is renamed to `crash-last.log` (kept for a bug report),
  copied into the log as an error, and `CrashLog.previous` describes it, so that the window can say so
  in its status bar (`STATUS_TEXT`). A file another LIME running now still holds open cannot be
  renamed on Windows; it is left alone (that instance is not dead). Linux renames an open file
  without complaint, so there each LIME holds an exclusive `fcntl.flock` on its own crash log for
  the whole run, and a file whose lock cannot be taken is left alone the same way (issue #129: a
  second LIME took the first one's crash log, and a crash of the first then went to
  `crash-last.log`, where the next start overwrote it).
- **This run.** A new `crash.log` with a first line (version, start time, process), and
  `faulthandler.enable` on it for all threads. At a normal end of the interpreter (`atexit`) the
  handler is switched off and the file deleted: its absence is the marker of a clean end. If
  `crash.log` exists already (a second LIME holds it), `crash-<process id>.log` is used; the next
  start picks those up too.
- **What the user did.** `note` adds a fixed line (the commit, the system, OpenGL), `step` a line of
  the trace (`_diagnostics.step`: a dataset loaded, a tab, a computation started or ended, an
  export), `memory` the memory of the moment. The file keeps the fixed lines, the last
  `KEPT_STEPS` steps and the last memory line: past `COMPACT_BYTES` it is rewritten with just those
  (faulthandler writes at the end of the file, wherever that is). The next start logs those
  (`take_previous`), and the status bar names the last step, with the last steps in its tooltip.

What `faulthandler` catches on Windows: access violations, illegal instructions, stack overflow, an
in-page error of a mapped file (0xC0000006), heap corruption (0xC0000374) and the other fatal
exceptions; not a process killed from outside or a power loss -- then the file holds only its first
line, which says that much. No analysis logic here; no Qt, so that it works before the GUI imports.
"""

from __future__ import annotations

import atexit
import faulthandler
import logging
import os
import re
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

CRASH_LOG_NAME = "crash.log"
LAST_CRASH_LOG_NAME = "crash-last.log"
_LEFT_OVER = re.compile(r"^crash(-\d+)?\.log$")  # crash.log and crash-<pid>.log, not crash-last.log
STATUS_TEXT = "LIME closed unexpectedly last time; see crash-last.log (Help → Open log folder)."
# What faulthandler writes first when it reports a fatal error (Windows exception or signal).
_FATAL_MARKERS = ("Fatal Python error", "fatal exception")
STEP_PREFIX = "step "  # a line of the trace in the crash log
MEMORY_PREFIX = "memory "
KEPT_STEPS = 30
COMPACT_BYTES = 256 * 1024  # the file is rewritten with the kept lines past this size
_STATUS_STEP_CHARS = 120  # of the last step in the status bar

log = logging.getLogger("lime_apt")

if sys.platform != "win32":
    import fcntl
else:
    fcntl = None  # Windows: a file held open cannot be renamed anyway


def lock(file) -> bool:
    """Take an exclusive lock on the open `file` without waiting (not on Windows, see the module
    docstring): False if another LIME holds it, True otherwise (also where there are no locks)."""
    if fcntl is None:
        return True
    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        return True  # a file system without locks: as before
    return True


def _held_by_a_running_lime(path: Path) -> bool:
    """Whether another LIME running now holds `path` (its lock, `lock`); Windows refuses the rename
    instead."""
    if fcntl is None:
        return False
    try:
        with open(path, "rb") as file:
            return not lock(file)  # the lock goes with the file
    except OSError:
        return False


@dataclass(frozen=True)
class PreviousRun:
    """The crash log of a run that did not end normally."""

    path: Path  # where it is now (`crash-last.log`)
    text: str
    has_stack: bool  # faulthandler reported a fatal error, with the threads' stacks
    steps: tuple[str, ...] = ()  # the last steps of the trace (time and text), oldest first
    memory: str | None = None  # the last memory line


def _split(text: str) -> tuple[list[str], list[str], str | None, list[str]]:
    """The fixed lines, the steps (without their prefix), the last memory line and the fatal error
    report (from its first line on) of a crash log's text."""
    fixed, steps, memory, fatal = [], [], None, []
    for line in text.splitlines():
        if fatal or any(marker in line for marker in _FATAL_MARKERS):
            fatal.append(line)
        elif line.startswith(STEP_PREFIX):
            steps.append(line[len(STEP_PREFIX) :])
        elif line.startswith(MEMORY_PREFIX):
            memory = line[len(MEMORY_PREFIX) :]
        else:
            fixed.append(line)
    return fixed, steps, memory, fatal


class CrashLog:
    """This run's crash log (`start`)."""

    def __init__(self, path: Path | None, previous: PreviousRun | None) -> None:
        self.path = path
        self.previous = previous
        self._file = None
        self._fixed: list[str] = []
        self._steps: deque[str] = deque(maxlen=KEPT_STEPS)
        self._memory: str | None = None

    def _open(self, header: str) -> None:
        # "x": never truncate a file of another LIME that runs now (Windows lets two processes open it).
        self._file = open(self.path, "x", encoding="utf-8")  # noqa: SIM115 - open for the whole run
        lock(self._file)  # Linux: until the end of the run (module docstring)
        self._fixed.append(header)
        self._file.write(header + "\n")
        self._file.flush()
        faulthandler.enable(file=self._file, all_threads=True)
        atexit.register(self.close)

    def note(self, line: str) -> None:
        """Add a fixed line (e.g. the commit, known once the GUI is imported), kept for the whole run."""
        self._write(line)  # first: a rewrite in it must not hold the line already
        self._fixed.append(line)

    def step(self, line: str) -> None:
        """Add a line of the trace; the last `KEPT_STEPS` are kept."""
        self._write(STEP_PREFIX + line)
        self._steps.append(line)

    def memory(self, line: str) -> None:
        """Add the memory of the moment; the last one is kept."""
        self._write(MEMORY_PREFIX + line)
        self._memory = line

    def _write(self, line: str) -> None:
        if self._file is None:
            return
        try:
            if self._file.tell() > COMPACT_BYTES:
                self._compact()
            self._file.write(line + "\n")
            self._file.flush()
        except (OSError, ValueError):
            pass  # a full disk: the crash log is a help, never a reason to fail

    def _compact(self) -> None:
        """Rewrite the file with the fixed lines, the kept steps and the last memory line (the line
        about to be written follows)."""
        self._file.seek(0)
        self._file.truncate()
        lines = self._fixed + [STEP_PREFIX + step for step in self._steps]
        if self._memory is not None:
            lines.append(MEMORY_PREFIX + self._memory)
        self._file.write("".join(line + "\n" for line in lines))

    def close(self) -> None:
        """The normal end: no handler, no file."""
        if self._file is None:
            return
        faulthandler.disable()
        if fcntl is not None:
            # Linux: deleted while still locked, so that no other LIME takes it for a crash between
            # the two -- and not after the close, when a new LIME may have made a file of that name.
            self._unlink()
        self._file.close()
        self._file = None
        if fcntl is None:
            self._unlink()  # Windows cannot delete a file held open

    def _unlink(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def status_message(crash_log: CrashLog) -> str | None:
    """What the status bar says at the start: `STATUS_TEXT` after a run that did not end normally,
    with its last step if it has one."""
    previous = crash_log.previous
    if previous is None:
        return None
    if not previous.steps:
        return STATUS_TEXT
    last = previous.steps[-1]
    if len(last) > _STATUS_STEP_CHARS:
        last = last[: _STATUS_STEP_CHARS - 1] + "\u2026"
    head, tail = STATUS_TEXT.split(";", 1)
    return f"{head} (last step: {last});{tail}"


def status_tooltip(crash_log: CrashLog) -> str | None:
    """The last steps of the run that did not end normally, for the status bar's tooltip, or None."""
    previous = crash_log.previous
    if previous is None or not previous.steps:
        return None
    return "The last steps before LIME closed:\n" + "\n".join(previous.steps)


def _version() -> str:
    try:
        return importlib_metadata.version("lime-apt")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def take_previous(directory: Path) -> PreviousRun | None:
    """Rename the crash logs that runs which did not end normally left in `directory` to
    `crash-last.log` and return the last of them (oldest first; every one is logged), or None."""
    left = sorted(
        (p for p in directory.glob("crash*.log") if _LEFT_OVER.match(p.name)), key=lambda p: p.stat().st_mtime
    )
    previous = None
    for path in left:
        last = directory / LAST_CRASH_LOG_NAME
        if _held_by_a_running_lime(path):
            continue
        try:
            os.replace(path, last)
        except OSError:
            continue  # held open by a LIME that runs now
        text = last.read_text(encoding="utf-8", errors="replace")
        has_stack = any(marker in text for marker in _FATAL_MARKERS)
        fixed, steps, memory, fatal = _split(text)
        steps = steps[-KEPT_STEPS:]
        previous = PreviousRun(last, text, has_stack, tuple(steps), memory)
        how = "with a fatal error report" if has_stack else "without a fatal error report (ended from outside, or a failure faulthandler cannot catch)"
        parts = fixed + [f"last {len(steps)} steps:"] + [f"  {step}" for step in steps]
        if memory is not None:
            parts.append(f"last memory: {memory}")
        log.error("LIME closed unexpectedly last time, %s. The crash log (now %s):\n%s", how, last.name, "\n".join(parts + fatal))
    return previous


def start(directory: Path) -> CrashLog:
    """Take the previous run's crash log (`take_previous`) and start this run's (module docstring)."""
    directory.mkdir(parents=True, exist_ok=True)
    previous = take_previous(directory)
    header = f"LIME {_version()} started {datetime.now().astimezone().isoformat(timespec='seconds')}, process {os.getpid()}"
    for name in (CRASH_LOG_NAME, f"crash-{os.getpid()}.log"):
        crash = CrashLog(directory / name, previous)
        try:
            crash._open(header)
        except OSError as exc:
            log.warning("crash log %s not written: %s", crash.path, exc)
            continue
        return crash
    return CrashLog(None, previous)
