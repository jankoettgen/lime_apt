"""The LIME window icon, shared by the QApplication and the main window."""

from __future__ import annotations

from importlib import resources

from PySide6.QtGui import QIcon


def load_app_icon() -> QIcon:
    """Load the logo as a QIcon.

    Resolved via `importlib.resources` against the installed `lime_apt.app`
    package rather than a path relative to the working directory, so it is
    also found when the app is installed outside a checkout of this repo.
    """
    logo = resources.files("lime_apt.app") / "resources" / "logo.png"
    with resources.as_file(logo) as path:
        return QIcon(str(path))
