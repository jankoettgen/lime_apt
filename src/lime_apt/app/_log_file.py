"""LIME's log file: where warnings (e.g. a remembered setting that no longer applies,
`_view_settings`) and unhandled exceptions end up, for a user without a console.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md). `main()` calls
`configure_logging()` once: a rotating file `lime-apt.log` in the app's own data folder
(`QStandardPaths.AppLocalDataLocation`, on Windows `%LOCALAPPDATA%\\lime-apt\\lime-apt\\logs`), at
most `MAX_BYTES` per file and `BACKUP_COUNT` older generations beside it, plus the console where
there is one. `sys.excepthook` writes every unhandled exception to the log before handing it on
-- also one raised in a Qt slot, which PySide reports through it.

Tests never write to the real log: `tests/conftest.py` redirects `log_directory()` to the test's
own `tmp_path`, as it does with QSettings; the tests do not call `main()` anyway.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths

LOG_FILE_NAME = "lime-apt.log"
# Five files of 5 MB at most (the current one and four older): a session of several days with its
# trace (`_diagnostics`) fits, many sessions do, and the disk does not fill up.
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 4
LEVEL_VARIABLE = "LIME_LOG_LEVEL"  # e.g. DEBUG: the tab bar then logs its widths (issue #92)
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

log = logging.getLogger("lime_apt")


def log_directory() -> Path:
    """The folder of the log files (created on first use by `configure_logging`)."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    return Path(base) / "logs"


class _LimeHandler(logging.handlers.RotatingFileHandler):
    """The file handler `configure_logging` installs; a second call replaces it."""


def configure_logging(level: int = logging.INFO) -> Path:
    """Log to a rotating file in `log_directory()` (and the console, if any), and send unhandled
    exceptions there too. Returns the path of the current log file. The environment variable
    `LIME_LOG_LEVEL` (a level name such as DEBUG) overrides `level`."""
    named = logging.getLevelName(os.environ.get(LEVEL_VARIABLE, "").upper())
    if isinstance(named, int):
        level = named
    directory = log_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOG_FILE_NAME
    root = logging.getLogger()
    for handler in [h for h in root.handlers if isinstance(h, _LimeHandler)]:
        root.removeHandler(handler)
        handler.close()
    handler = _LimeHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(handler)
    if sys.stderr is not None and not any(type(h) is logging.StreamHandler for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(console)
    root.setLevel(level)
    install_excepthook()
    log.info("LIME started; log file %s", path)
    return path


def install_excepthook() -> None:
    """Log every unhandled exception (with its traceback), then hand it to the previous hook."""
    previous = sys.excepthook
    if getattr(previous, "_lime_logs", False):
        return

    def hook(kind, value, traceback):
        if not issubclass(kind, KeyboardInterrupt):
            log.critical("Unhandled exception", exc_info=(kind, value, traceback))
        previous(kind, value, traceback)

    hook._lime_logs = True
    sys.excepthook = hook
