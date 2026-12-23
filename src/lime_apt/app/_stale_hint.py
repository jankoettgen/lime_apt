"""Notice for a view whose controls already show a new setting while its image is still the old one.

The Saxey and pair correlation views keep their controls usable while a result is computed
(`_result_cache.CachedRunMixin`). Until the result arrives, the controls show the new setting
but the plot still shows the previous one. That is said in the main window's status bar, next to
the loading animation, by a `StaleHintBar`, in the same place and wording for both views, for as
long as the shown image does not belong to the chosen setting; it is gone once the result is
shown, and never there for a setting answered from the cache.

The two halves are separate so a view works, and is tested, without a main window:

- `StaleResultHint` is the view's side: a plain `QObject` holding the state (active or not, the
  text, whether Cancel can still be clicked) and announcing every change with `changed`. The
  view's `CachedRunMixin` keeps it up to date; nothing in a view touches the status bar.
- `StaleHintBar` is the main window's side: the widget in the status bar, showing the state of
  the view that is currently visible (current tab of the current dataset), whichever view that
  is. A view without a `StaleResultHint` shows nothing.

Its "Cancel" button stops the computation that is running (between two blocks of pairs): the
view then shows the previous result again, with the controls set back to it, or starts the
setting chosen in the meantime. It acts on the view whose state the bar shows.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from lime_apt.app._layout_metrics import PanelBackground
from lime_apt.app._plot_common import on_theme_changed, theme_color

COMPUTING_TEXT = "Computing…"
COMPUTING_PREVIOUS_TEXT = "Computing… showing previous result"
CANCELLING_TEXT = "Canceling…"


class StaleResultHint(QObject):
    """State of the notice of one view. Inactive until `show_computing` is called."""

    changed = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self._cancelling = False
        self._text = ""

    @property
    def active(self) -> bool:
        return self._active

    @property
    def cancel_enabled(self) -> bool:
        return not self._cancelling

    def text(self) -> str:
        return self._text

    def show_computing(self, has_previous_result: bool) -> None:
        """Activate the notice; `has_previous_result` is whether an image is still displayed."""
        text = self._text
        if not self._cancelling:
            text = COMPUTING_PREVIOUS_TEXT if has_previous_result else COMPUTING_TEXT
        self._update(True, text, self._cancelling)

    def clear(self) -> None:
        self._update(False, "", False)

    def request_cancel(self) -> None:
        """Cancel was clicked. Until the computation has stopped (it does so at its next block)
        the click is taken."""
        if not self._active or self._cancelling:
            return
        self._update(True, CANCELLING_TEXT, True)
        self.cancel_requested.emit()

    def _update(self, active: bool, text: str, cancelling: bool) -> None:
        if (active, text, cancelling) == (self._active, self._text, self._cancelling):
            return
        self._active, self._text, self._cancelling = active, text, cancelling
        self.changed.emit()


class _ElidedLabel(QLabel):
    """A label that gives way when the status bar is narrow: it asks for its full text, but may
    shrink to almost nothing, drawing the text cut short with "…" (the full text is the tooltip)."""

    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        size.setWidth(self.fontMetrics().horizontalAdvance("…") + 2)
        return size

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        painter.setFont(self.font())
        rect = QRect(0, 0, self.width(), self.height())
        elided = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        painter.drawText(rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), elided)


class StaleHintBar(QFrame):
    """The notice in the main window's status bar: an orange rounded pill with the text and the
    Cancel button, exactly `height` px high (the loading animation's), as wide as its text."""

    def __init__(self, height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("staleHintBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._background = PanelBackground(self, None)  # the pill; its color comes with the theme
        self.setFixedHeight(height)
        self._state: StaleResultHint | None = None
        self._label = _ElidedLabel()
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.setFixedHeight(height - 6)
        self._cancel_button.setToolTip(
            "Stop the running computation. Nothing of it is kept; the result shown stays, and the "
            "controls go back to its settings -- unless another setting was chosen meanwhile, "
            "which then starts at once."
        )
        self._cancel_button.clicked.connect(self._on_cancel_clicked)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 3, 0)
        layout.setSpacing(6)
        layout.addWidget(self._label)  # no stretch: the button follows the text directly
        layout.addWidget(self._cancel_button)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        # A bound method, not a lambda: Qt then knows the receiver and drops the connection with
        # it; a lambda holding `self` kept this widget's Python wrapper alive for good (issue #42).
        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self.setVisible(False)

    def text(self) -> str:
        return self._label.text()

    @property
    def cancel_enabled(self) -> bool:
        return self._cancel_button.isEnabled()

    def content_width(self) -> int:
        """Width of the text, the button and the margins: the most the bar ever takes."""
        return self.layout().sizeHint().width()

    def click_cancel(self) -> None:
        self._cancel_button.click()

    def show_state(self, state: StaleResultHint | None) -> bool:
        """Show `state` (nothing for None or an inactive one). Returns whether there is
        something to show."""
        self._state = state
        active = state is not None and state.active
        if active:
            self._label.setText(state.text())
            self._label.setToolTip(state.text())
            self._cancel_button.setEnabled(state.cancel_enabled)
            self.layout().activate()
            self.setMaximumWidth(self.content_width())  # as wide as its content, never wider
            self.updateGeometry()
        return active

    def _on_cancel_clicked(self) -> None:
        if self._state is not None:
            self._state.request_cancel()

    def _apply_theme(self, *_args) -> None:
        self._background.set_colors(QColor(*theme_color("hint_background")[:3]))
        r, g, b_ = theme_color("hint_text")[:3]
        text = f"rgb({r}, {g}, {b_})"
        self.setStyleSheet(
            "QFrame#staleHintBar { background: transparent; }"
            f"QFrame#staleHintBar QLabel {{ color: {text}; font-weight: bold; background: transparent; }}"
            f"QFrame#staleHintBar QPushButton {{ color: {text}; background: transparent; "
            f"border: 1px solid {text}; border-radius: 3px; padding: 0 8px; }}"
            f"QFrame#staleHintBar QPushButton:hover {{ background: rgba({r}, {g}, {b_}, 60); }}"
            f"QFrame#staleHintBar QPushButton:disabled {{ color: rgba({r}, {g}, {b_}, 110); "
            f"border-color: rgba({r}, {g}, {b_}, 110); }}"
        )
