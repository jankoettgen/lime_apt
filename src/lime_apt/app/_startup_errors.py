"""A start that fails because Windows blocked one of LIME's compiled files (issue #97).

Smart App Control and other Application Control policies (Windows Defender Application
Control) block a native library now and then, on one start and not on the next. Python then
reports it as an `ImportError` ("DLL load failed while importing _histogram_core: An
Application Control policy has blocked this file.") or, for a library loaded through `ctypes`,
as an `OSError` with `winerror` 4551. The installed program has no console, so without a
dialog the user would see nothing at all.

`import_or_report(load, log_path)` runs `load` (the imports of the window and everything behind
it); when it fails because of such a block, it logs the module and file, shows a dialog saying
what happened, that starting again often helps and where the log is, and returns `None`. Every
other exception is raised unchanged.

PySide6 itself can be blocked too. This module therefore imports no Qt at module level, and
`main()` imports Qt through `import_or_report` as well, with `show=show_native_message` (a
Windows `MessageBoxW` through `ctypes`, the same title and text) and the log written without Qt
to `fallback_log_path()`, the file `_log_file.configure_logging` would use.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

log = logging.getLogger(__name__)

# ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION: "An Application Control policy has blocked this file."
POLICY_BLOCKED_WINERROR = 4551
# Python's `ImportError` for an extension module carries only the system's message text, in
# the language of Windows; English as a fallback where `ctypes.FormatError` does not exist.
_ENGLISH_MESSAGE = "An Application Control policy has blocked this file"

DIALOG_TITLE = "LIME could not start"

# As `_settings_common.ORGANIZATION`/`APPLICATION` and `_log_file.LOG_FILE_NAME`, which import Qt;
# a test checks they agree.
ORGANIZATION = "lime-apt"
APPLICATION = "lime-apt"
LOG_FILE_NAME = "lime-apt.log"

# MessageBoxW flags: an OK button, the error icon, in front of other windows.
MB_OK = 0x0
MB_ICONERROR = 0x10
MB_SETFOREGROUND = 0x10000

T = TypeVar("T")


def _policy_messages() -> tuple[str, ...]:
    messages = [_ENGLISH_MESSAGE]
    format_error = getattr(ctypes, "FormatError", None)  # Windows only
    if format_error is not None:
        try:
            local = format_error(POLICY_BLOCKED_WINERROR).strip().rstrip(".")
        except Exception:  # noqa: BLE001 - only a fallback for the message text
            local = ""
        if local:
            messages.append(local)
    return tuple(messages)


def blocked_by_policy(exc: BaseException) -> ImportError | OSError | None:
    """The exception in `exc`'s chain (`__cause__`, `__context__`) that reports a file blocked by
    an Application Control policy, or `None`. Packages such as NumPy re-raise the original
    `ImportError` inside one of their own, quoting its message, so the whole chain is searched and
    the innermost match is returned: the one that names the blocked module and file."""
    messages = _policy_messages()
    seen: set[int] = set()
    found = None
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        by_code = isinstance(current, OSError) and getattr(current, "winerror", None) == POLICY_BLOCKED_WINERROR
        by_text = isinstance(current, (ImportError, OSError)) and any(m in str(current) for m in messages)
        if by_code or by_text:
            found = current
        current = current.__cause__ or current.__context__
    return found


def blocked_file(blocked: ImportError | OSError) -> tuple[str, str]:
    """`(module, path)` of a blocked import, `"unknown"` where the exception does not say."""
    if isinstance(blocked, ImportError):
        return blocked.name or "unknown", blocked.path or "unknown"
    return "unknown", str(blocked.filename or "unknown")


def blocked_message(blocked: ImportError | OSError, log_path: Path | str) -> str:
    """The text of the dialog."""
    module, path = blocked_file(blocked)
    return (
        "Windows blocked one of LIME's program files while LIME was starting, so LIME has to "
        "close. The block comes from an Application Control policy such as Smart App Control, "
        "not from LIME or from your data.\n\n"
        "Such a block is often temporary: starting LIME again usually works.\n\n"
        f"Blocked module: {module}\n"
        f"File: {path}\n\n"
        f"Details are in the log file:\n{log_path}"
    )


def show_qt_dialog(title: str, text: str) -> None:
    """The message as a Qt dialog (Qt is loaded and a `QApplication` exists)."""
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.critical(None, title, text)


def show_native_message(title: str, text: str) -> None:
    """The message without Qt: a Windows message box, elsewhere the error stream (if any)."""
    windll = getattr(ctypes, "windll", None)
    if windll is not None:
        windll.user32.MessageBoxW(None, text, title, MB_OK | MB_ICONERROR | MB_SETFOREGROUND)
    elif sys.stderr is not None:
        print(f"{title}\n\n{text}", file=sys.stderr)


def fallback_log_path() -> Path:
    r"""The log file `_log_file.configure_logging` writes (Qt's `AppLocalDataLocation`), found
    without Qt: on Windows `%LOCALAPPDATA%\lime-apt\lime-apt\logs\lime-apt.log`."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / ORGANIZATION / APPLICATION / "logs" / LOG_FILE_NAME


def log_without_qt(log_path: Path) -> None:
    """Send the log to `log_path` (appended) when `_log_file.configure_logging`, which needs Qt,
    cannot run. Its first line names the LIME version and commit (`lime_apt.build_info`, no Qt):
    `_diagnostics.log_session_head`, which does that in a normal start, needs Qt as well."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError:
        return  # the message still says where the log would be
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    from lime_apt import build_info

    # Written by the handler itself: at INFO, below the root logger's level (WARNING) in this start.
    head = log.makeRecord(
        log.name, logging.INFO, __file__, 0, "LIME %s, commit %s: start without Qt",
        (build_info.lime_version(), build_info.lime_commit()), None,
    )  # fmt: skip
    handler.handle(head)
    logging.getLogger().addHandler(handler)


def report_blocked(
    exc: BaseException,
    blocked: ImportError | OSError,
    log_path: Path | str,
    show: Callable[[str, str], None] | None = None,
) -> None:
    """Log the block (module, file, traceback) and show the message (`show`, default the Qt dialog)."""
    module, path = blocked_file(blocked)
    log.critical(
        "Start failed: an Application Control policy blocked module %s, file %s",
        module,
        path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    (show or show_qt_dialog)(DIALOG_TITLE, blocked_message(blocked, log_path))


def import_or_report(
    load: Callable[[], T],
    log_path: Path | str,
    show: Callable[[str, str], None] | None = None,
    before_report: Callable[[], None] | None = None,
) -> T | None:
    """`load()`; `None` after the message if it failed because a policy blocked a file.

    `show(title, text)` shows the message (default: the Qt dialog); `before_report()`, if given,
    runs first, e.g. to set up a log without Qt."""
    try:
        return load()
    except (ImportError, OSError) as exc:
        blocked = blocked_by_policy(exc)
        if blocked is None:
            raise
        if before_report is not None:
            before_report()
        report_blocked(exc, blocked, log_path, show)
        return None
