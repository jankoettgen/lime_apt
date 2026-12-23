"""A crash without a traceback leaves a stack in crash.log, reported at the next start (crash report of
2026-11-26, `app/_crash_log.py`).

A colleague's log simply stopped twice: a crash in native code ends the process without a Python
exception. `main()` now enables `faulthandler` on `crash.log` in the log folder; a clean exit deletes
it, so a file left there at the next start means the previous run died. It is renamed to
`crash-last.log`, copied into the log, and the status bar says so.

The crashes run in child processes (`faulthandler._sigsegv()`, an access violation; it suppresses
Windows' error dialog itself): `faulthandler` is global, and the test process keeps pytest's.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys

import pytest

from lime_apt.app import _crash_log

# The child: argv[1] the log folder, argv[2] what happens after the start.
_CHILD = """
import faulthandler, os, sys
from pathlib import Path
from lime_apt.app import _crash_log

crash = _crash_log.start(Path(sys.argv[1]))
crash.note("a note before any stack")
if sys.argv[2] == "crash":
    faulthandler._sigsegv()
elif sys.argv[2] == "killed":
    os._exit(3)  # no atexit: as if ended from outside
elif sys.argv[2] == "second":
    other = _crash_log.start(Path(sys.argv[1]))  # crash.log is held: another file
    print(other.path.name)
"""

# `main()` itself, through its self-test switch with the self-test replaced: argv[2] "crash" crashes
# in it, "ok" passes.
_MAIN_CHILD = """
import faulthandler, sys
from pathlib import Path
from lime_apt.app import _log_file, self_test

_log_file.log_directory = lambda: Path(sys.argv[1])
self_test.run_self_test = (lambda **_: faulthandler._sigsegv()) if sys.argv[2] == "crash" else (lambda **_: 0)
from lime_apt.app.main import main

main(["lime-apt-gui", "--self-test"])
"""


def _run(script: str, logs, mode: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    return subprocess.run(
        [sys.executable, "-c", script, str(logs), mode], capture_output=True, text=True, timeout=300, env=env, check=False
    )


def test_a_crash_leaves_the_stack_and_the_next_start_reports_it(tmp_path, caplog):
    logs = tmp_path / "logs"
    completed = _run(_CHILD, logs, "crash")
    assert completed.returncode != 0
    text = (logs / _crash_log.CRASH_LOG_NAME).read_text(encoding="utf-8")
    first = text.splitlines()[0]
    assert first.startswith("LIME ") and " started " in first and ", process " in first
    assert "a note before any stack" in text
    assert "Fatal Python error" in text or "Windows fatal exception" in text
    assert "Current thread" in text or "Thread 0x" in text  # the stack of the threads

    with caplog.at_level(logging.ERROR, logger="lime_apt"):
        previous = _crash_log.take_previous(logs)
    assert previous is not None and previous.has_stack
    assert previous.path == logs / _crash_log.LAST_CRASH_LOG_NAME and previous.path.read_text(encoding="utf-8") == text
    assert not (logs / _crash_log.CRASH_LOG_NAME).exists()
    assert "LIME closed unexpectedly last time, with a fatal error report" in caplog.text
    assert "a note before any stack" in caplog.text
    assert _crash_log.status_message(_crash_log.CrashLog(None, previous)) == _crash_log.STATUS_TEXT


def test_a_clean_end_leaves_nothing_and_the_next_start_reports_nothing(tmp_path, caplog):
    logs = tmp_path / "logs"
    completed = _run(_CHILD, logs, "clean")
    assert completed.returncode == 0, completed.stderr
    assert list(logs.iterdir()) == []
    with caplog.at_level(logging.ERROR, logger="lime_apt"):
        assert _crash_log.take_previous(logs) is None
    assert "closed unexpectedly" not in caplog.text
    assert _crash_log.status_message(_crash_log.CrashLog(None, None)) is None


def test_an_end_from_outside_is_reported_without_a_stack(tmp_path, caplog):
    logs = tmp_path / "logs"
    assert _run(_CHILD, logs, "killed").returncode == 3
    with caplog.at_level(logging.ERROR, logger="lime_apt"):
        previous = _crash_log.take_previous(logs)
    assert previous is not None and not previous.has_stack
    assert "without a fatal error report" in caplog.text


def test_a_second_lime_never_truncates_the_crash_log_of_the_first(tmp_path):
    logs = tmp_path / "logs"
    completed = _run(_CHILD, logs, "second")
    assert completed.returncode == 0, completed.stderr
    assert re.fullmatch(r"crash-\d+\.log", completed.stdout.strip()), completed.stdout
    assert list(logs.iterdir()) == []  # both deleted at the clean end


def test_the_crash_log_of_a_lime_that_runs_now_is_left_alone(tmp_path):
    """Windows refuses to rename a file held open; Linux does not, so a running LIME holds a lock on
    its crash log (issue #129: a second LIME took the first one's)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    held = logs / _crash_log.CRASH_LOG_NAME
    with open(held, "w", encoding="utf-8") as running:
        assert _crash_log.lock(running)
        running.write("LIME running now\n")
        running.flush()
        assert _crash_log.take_previous(logs) is None
        assert held.read_text(encoding="utf-8") == "LIME running now\n"
    assert _crash_log.take_previous(logs) is not None, "once its LIME has ended, it is a crash log left over"


def test_main_writes_the_crash_log_and_reports_it_at_the_next_start(tmp_path):
    pytest.importorskip("PySide6")
    logs = tmp_path / "logs"
    crashed = _run(_MAIN_CHILD, logs, "crash")
    assert crashed.returncode != 0
    text = (logs / _crash_log.CRASH_LOG_NAME).read_text(encoding="utf-8")
    assert "Fatal Python error" in text or "Windows fatal exception" in text
    assert "run_self_test" in text or "<lambda>" in text  # the stack reaches into the code that crashed
    lines = text.splitlines()
    assert lines[0].startswith("LIME ") and lines[1].startswith("LIME ") and "(" in lines[1]  # version, then commit

    passed = _run(_MAIN_CHILD, logs, "ok")
    assert passed.returncode == 0, passed.stderr
    log = (logs / "lime-apt.log").read_text(encoding="utf-8")
    assert "LIME closed unexpectedly last time, with a fatal error report" in log
    # the session's head (`_diagnostics`): no need to ask the user for the commit or the system
    assert ", commit " in log and "Python " in log and "PySide6 " in log and "logical processors" in log
    assert "commit limit " in log and "screens: " in log
    assert (logs / _crash_log.LAST_CRASH_LOG_NAME).read_text(encoding="utf-8") == text
    assert not (logs / _crash_log.CRASH_LOG_NAME).exists()  # the clean run's own is gone
