"""A start that fails because Windows blocked a compiled library (issue #97).

Smart App Control blocks a native library now and then (fast_histogram's `_histogram_core` on
2026-11-09: "DLL load failed while importing _histogram_core: Eine Anwendungssteuerungsrichtlinie
hat diese Datei blockiert."). The installed program has no console, so such a start must end in
a dialog that says what happened, that starting again often helps and where the log is, with the
module and file in the log. Every other import error stays as it was.

The block is faked: `ImportError`/`OSError` objects as Python raises them, and, in a child process
running `main()`, a meta path finder that refuses NumPy's core extension the way Windows does.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

BLOCKED_PYD = r"C:\LIME\_internal\fast_histogram\_histogram_core.pyd"


def _policy_text() -> str:
    format_error = getattr(ctypes, "FormatError", None)
    return format_error(4551) if format_error else "An Application Control policy has blocked this file."


def _blocked_import() -> ImportError:
    """As Python raises it for an extension module Windows refused to load."""
    return ImportError(
        f"DLL load failed while importing _histogram_core: {_policy_text()}",
        name="fast_histogram._histogram_core",
        path=BLOCKED_PYD,
    )


@pytest.fixture
def dialogs(monkeypatch):
    """Every `QMessageBox.critical` call as `(title, text)`, none shown."""
    from PySide6.QtWidgets import QMessageBox

    calls = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, title, text, *a, **k: calls.append((title, text)))
    return calls


def test_a_blocked_extension_import_is_recognised():
    from lime_apt.app._startup_errors import blocked_by_policy

    exc = _blocked_import()
    assert blocked_by_policy(exc) is exc


def test_the_english_message_is_recognised_on_any_system_language():
    from lime_apt.app._startup_errors import blocked_by_policy

    exc = ImportError("DLL load failed while importing _x: An Application Control policy has blocked this file.")
    assert blocked_by_policy(exc) is exc


@pytest.mark.skipif(sys.platform != "win32", reason="OSError.winerror exists on Windows only")
def test_an_oserror_with_winerror_4551_is_recognised():
    """As `ctypes` raises it for a library it may not load, whatever the message says."""
    from lime_apt.app._startup_errors import blocked_by_policy

    exc = OSError(22, "whatever text", r"C:\x\lib.dll", 4551)
    assert exc.winerror == 4551
    assert blocked_by_policy(exc) is exc


def test_a_block_wrapped_in_another_import_error_is_found_in_the_chain():
    """NumPy re-raises its C-extension's `ImportError` inside one of its own (`from exc`)."""
    from lime_apt.app._startup_errors import blocked_by_policy

    inner = _blocked_import()
    try:
        try:
            raise inner
        except ImportError as exc:
            # NumPy's own message quotes the original one: the inner error is still the one found
            raise ImportError(f"Importing the numpy C-extensions failed. Original error was: {exc}") from exc
    except ImportError as outer:
        assert blocked_by_policy(outer) is inner


@pytest.mark.parametrize(
    "exc",
    [
        ModuleNotFoundError("No module named 'fast_histogram'", name="fast_histogram"),
        ImportError("DLL load failed while importing _x: The specified module could not be found."),
        OSError(2, "No such file"),
    ],
)
def test_other_import_errors_are_not_taken_for_a_block(exc):
    from lime_apt.app._startup_errors import blocked_by_policy

    assert blocked_by_policy(exc) is None


def test_a_blocked_import_shows_a_dialog_and_logs_module_and_file(dialogs, tmp_path, caplog):
    from lime_apt.app._startup_errors import DIALOG_TITLE, import_or_report

    log_path = tmp_path / "logs" / "lime-apt.log"

    def load():
        raise _blocked_import()

    with caplog.at_level(logging.CRITICAL, logger="lime_apt"):
        assert import_or_report(load, log_path) is None
    assert len(dialogs) == 1
    title, text = dialogs[0]
    assert title == DIALOG_TITLE
    assert "Application Control policy" in text and "Smart App Control" in text
    assert "starting LIME again" in text
    assert str(log_path) in text
    assert "fast_histogram._histogram_core" in text and BLOCKED_PYD in text
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "fast_histogram._histogram_core" in logged and BLOCKED_PYD in logged
    assert any(r.exc_info for r in caplog.records)  # the traceback goes to the log


def test_any_other_import_error_is_raised_unchanged_without_a_dialog(dialogs, tmp_path):
    from lime_apt.app._startup_errors import import_or_report

    missing = ModuleNotFoundError("No module named 'fast_histogram'", name="fast_histogram")

    def load():
        raise missing

    with pytest.raises(ModuleNotFoundError) as raised:
        import_or_report(load, tmp_path / "lime-apt.log")
    assert raised.value is missing
    assert dialogs == []


def test_a_successful_load_returns_its_result(dialogs, tmp_path):
    from lime_apt.app._startup_errors import import_or_report

    assert import_or_report(lambda: 42, tmp_path / "lime-apt.log") == 42
    assert dialogs == []


def test_main_flags_match_the_self_test():
    """`main` names the flags itself so that it imports `self_test` only behind the guard."""
    from lime_apt.app import main, self_test

    assert (main.SELF_TEST_FLAG, main.ALLOW_NO_GL_FLAG) == (self_test.SELF_TEST_FLAG, self_test.ALLOW_NO_GL_FLAG)


# Run in the child: redirect the log folder (argv[1]), refuse NumPy's core extension as Windows
# does (argv[2] "block") or with a plain missing-module error ("missing"), print every dialog
# instead of showing it, then `main()`.
_CHILD = r"""
import ctypes
import importlib.abc
import sys
from pathlib import Path
from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from lime_apt.app import _log_file

_log_file.log_directory = lambda: Path(sys.argv[1])
BLOCKED = "numpy._core._multiarray_umath"
FAKE_PATH = r"C:\LIME\_internal\numpy\_core\_multiarray_umath.pyd"


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != BLOCKED:
            return None
        if sys.argv[2] == "missing":
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        text = ctypes.FormatError(4551) if hasattr(ctypes, "FormatError") else (
            "An Application Control policy has blocked this file.")
        raise ImportError(f"DLL load failed while importing _multiarray_umath: {text}", name=fullname, path=FAKE_PATH)


sys.meta_path.insert(0, Refuse())
QMessageBox.critical = staticmethod(lambda _parent, title, text, *a, **k: print("DIALOG|" + title + "|" + text))

from lime_apt.app.main import main

main(["lime-apt-gui"])
"""


def _run_child(tmp_path, mode):
    logs = tmp_path / "logs"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD, str(logs), mode],
        capture_output=True, text=True, timeout=120, env=env, check=False,
    )  # fmt: skip
    log = "\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.glob("lime-apt.log*")))
    return completed, log


def test_main_reports_a_blocked_library_in_a_dialog_and_exits(tmp_path):
    """The real start path: the window's imports run after the log is set up, and the block
    of a compiled library pulled in by them ends in the dialog, not in a traceback."""
    completed, log = _run_child(tmp_path, "block")
    detail = f"exit {completed.returncode}\n{completed.stdout}\n--- stderr ---\n{completed.stderr}\n--- log ---\n{log}"
    assert completed.returncode == 1, detail
    dialogs = [line for line in completed.stdout.splitlines() if line.startswith("DIALOG|")]
    assert len(dialogs) == 1, detail
    assert "numpy._core._multiarray_umath" in completed.stdout, detail
    assert str(tmp_path / "logs" / "lime-apt.log") in completed.stdout, detail
    assert "numpy._core._multiarray_umath" in log and "_multiarray_umath.pyd" in log, detail


def test_main_lets_any_other_import_error_through(tmp_path):
    completed, _log = _run_child(tmp_path, "missing")
    assert completed.returncode != 0
    assert "DIALOG|" not in completed.stdout
    assert "ModuleNotFoundError" in completed.stderr or "ImportError" in completed.stderr, completed.stderr


# --- PySide6 itself blocked: a Windows message box before any Qt import --------------------------

_CHILD_NO_QT = r"""
import importlib.abc
import sys
from pathlib import Path
from pathlib import Path

from lime_apt.app import _startup_errors

LOG = Path(sys.argv[1]) / "lime-apt.log"
FAKE_PATH = r"C:\LIME\_internal\PySide6\QtCore.pyd"
_startup_errors.fallback_log_path = lambda: LOG
TEXT = (
    __import__("ctypes").FormatError(4551) if hasattr(__import__("ctypes"), "FormatError")
    else "An Application Control policy has blocked this file."
)
BLOCKED = ImportError(f"DLL load failed while importing QtCore: {TEXT}", name="PySide6.QtCore", path=FAKE_PATH)


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PySide6.QtCore":
            raise BLOCKED
        return None


sys.meta_path.insert(0, Refuse())


def native(title, text):
    expected = _startup_errors.blocked_message(BLOCKED, LOG)
    print("NATIVE|" + title + "|" + ("SAME" if text == expected else "DIFFERENT:" + text))
    print("QT_LOADED|" + str(any(m.startswith("PySide6.Qt") for m in sys.modules)))


_startup_errors.show_native_message = native

from lime_apt.app.main import main

main(["lime-apt-gui"])
"""


def test_a_blocked_qt_shows_a_windows_message_box_with_the_dialogs_content(tmp_path):
    """Qt itself refused (PySide6.QtCore): no Qt dialog is possible, so `main()` shows the same
    title and text through the native message box and writes the log without Qt."""
    from lime_apt.app._startup_errors import DIALOG_TITLE

    logs = tmp_path / "logs"
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD_NO_QT, str(logs)], capture_output=True, text=True, timeout=120, check=False
    )
    detail = f"exit {completed.returncode}\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
    assert completed.returncode == 1, detail
    assert f"NATIVE|{DIALOG_TITLE}|SAME" in completed.stdout.splitlines(), detail
    assert "QT_LOADED|False" in completed.stdout.splitlines(), detail
    log = (logs / "lime-apt.log").read_text(encoding="utf-8")
    assert "CRITICAL" in log and "PySide6.QtCore" in log and r"PySide6\QtCore.pyd" in log, log


@pytest.mark.skipif(sys.platform != "win32", reason="MessageBoxW exists on Windows only")
def test_the_native_message_is_a_message_box_with_error_icon(monkeypatch):
    from lime_apt.app import _startup_errors

    calls = []
    monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *args: calls.append(args) or 1)
    _startup_errors.show_native_message("Title", "Text")
    assert calls == [(None, "Text", "Title", 0x10 | 0x10000)]


def test_the_module_for_the_message_imports_no_qt():
    code = "import sys, lime_apt.app._startup_errors, lime_apt.app.main; print(any(m.startswith('PySide6') for m in sys.modules))"
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert completed.stdout.strip() == "False", completed.stdout + completed.stderr


def test_the_log_path_without_qt_is_the_one_qt_gives():
    """`fallback_log_path` names Qt's `AppLocalDataLocation` file without Qt; checked in a child
    with the app's names set, as `main()` sets them (this process's QSettings stay untouched)."""
    code = (
        "from PySide6.QtCore import QCoreApplication\n"
        "from lime_apt.app import _log_file, _settings_common, _startup_errors as s\n"
        "app = QCoreApplication([])\n"
        "app.setOrganizationName(_settings_common.ORGANIZATION)\n"
        "app.setApplicationName(_settings_common.APPLICATION)\n"
        "assert (s.ORGANIZATION, s.APPLICATION) == (_settings_common.ORGANIZATION, _settings_common.APPLICATION)\n"
        "assert s.LOG_FILE_NAME == _log_file.LOG_FILE_NAME\n"
        "print(_log_file.log_directory() / _log_file.LOG_FILE_NAME)\n"
        "print(s.fallback_log_path())\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    qt_path, fallback = completed.stdout.splitlines()
    assert Path(qt_path) == Path(fallback)
