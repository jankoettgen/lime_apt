"""Non-blocking failure reporting for background computations (see "Code conventions" in CONTRIBUTING.md: any computation over more than a fraction of a second runs on a `QThread`, never the
GUI thread).

Every such worker reports failure through a `failed = Signal(str)`, previously handled by each
view's own `_on_failed` opening a blocking `QMessageBox.critical`. That blocks the whole Qt event
loop until someone dismisses it — fine interactively, but a worker can fail with nobody present to
click "OK" (a headless test run, or simply a tab that isn't the one currently visible), which hangs
the entire application, not just that one view. Confirmed root cause of a real hang: see
`tests/test_app.py`'s
`test_main_window_loading_a_dataset_with_no_multi_hit_events_does_not_raise_or_block`, whose
docstring traces a 521-second stall to exactly this in `PairCorrelationView._on_failed`.

`ErrorBanner` replaces the dialog with an inline notice drawn where the view's own results would
otherwise appear, plus a status-bar entry — both non-blocking. Several views can fail
independently and at the same time (e.g. every per-dataset view starts its own worker from
`set_dataset`): each view owns its own banner, so one view's failure is never lost behind
another's, and the status bar just shows whichever failed most recently rather than queuing a
dialog per failure.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QMainWindow, QWidget

from lime_apt.app._layout_metrics import PADDING, PanelBackground

_STATUS_BAR_TIMEOUT_MS = 10_000


class ErrorBanner(QLabel):
    """Inline, non-blocking error notice. Hidden until `show_error` is called."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(f"QLabel {{ color: #fecaca; padding: {PADDING}px; }}")
        self._background = PanelBackground(self, QColor("#7f1d1d"))
        self.setVisible(False)

    def show_error(self, title: str, message: str) -> None:
        """Show `title: message` in the banner and, if this widget sits inside a `QMainWindow`, its status bar.

        `self.window()` is the widget's own placeholder top-level widget
        (not a `QMainWindow`) when this banner isn't embedded in one yet —
        e.g. a view constructed standalone in a test, before `main_window.py`
        adds it to a tab. The `isinstance` check keeps that case from
        raising `AttributeError` on `.statusBar()`.
        """
        self.setText(f"{title}: {message}")
        self.setVisible(True)
        window = self.window()
        if isinstance(window, QMainWindow):
            window.statusBar().showMessage(f"{title}: {message}", _STATUS_BAR_TIMEOUT_MS)

    def clear(self) -> None:
        self.setText("")
        self.setVisible(False)
