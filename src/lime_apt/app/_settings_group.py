"""Collapsible groups of settings, the same component in the Field, Interface and 3D PME views
(issue #113).

Those views have many settings, most of them rarely changed. A `SettingsPanel` keeps the few that
are changed most often in one compact row (the *main row*) and puts the others into
`SettingsGroup`s, closed by default:

- Every group has a **header** in a strip below the main row: an arrow, the group's title and a
  short summary of its current values ("Region: off", "Proxigram: Local PME, 0.50 nm bins, ±20 nm").
  A value that differs from its default is **highlighted** -- bold, in a color that reads on the
  header (at least 4.5:1 -- the brand green in the light and the dark scheme, a shade of it that
  does where it does not); in a Windows contrast theme the text color, whose colors the system
  prescribes. Bold is the cue as well, so it does not depend on the color alone. A summary too long for its header drops the unchanged values first ("…"), so a
  changed value is never the one that is hidden (with none changed it is cut at its end like any
  text); the tooltip has the whole summary.
- Clicking the header, or Space/Enter with the keyboard focus on it, opens the group: its controls
  appear in a card below the strip, laid out like the main row (`wrap_controls_row`), wrapping at a
  narrow width. The controls of a closed group are hidden, not removed: they exist, keep their
  values and signals, and are remembered like any other.
- **Open or closed is remembered** per group and view (`settings_group_key`), in a key of its own,
  not among the analysis settings of `_view_settings`: "Reset to defaults" does not close the groups,
  and a stored analysis setting does not depend on it.

A group's summary is a function of the view (`summary() -> list[Part]`), which knows the defaults;
`watch` connects the controls whose change should refresh it. No analysis here (see "Code conventions" in CONTRIBUTING.md).

The cards of `CollapsibleExplanation` (`_explanation_common`) give the look: the same blended
background and border, the same chevron.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, Signal, SignalInstance
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyleOptionFocusRect,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app._brand import contrast_ratio
from lime_apt.app._explanation_common import _blend, _ChevronIndicator
from lime_apt.app._gl_volume_common import FlowLayout, wrap_controls_row
from lime_apt.app._layout_metrics import GAP, PADDING, paint_panel, set_padding, stack
from lime_apt.app._palette import high_contrast_active
from lime_apt.app._settings_common import make_settings, settings_group_key

# The most a header asks for in width (a longer summary is shortened, see module docstring), so a
# strip of headers wraps at a narrow window instead of one header filling it ...
MAX_HEADER_WIDTH = 400
# ... except that its changed values always get the room they need, up to this much.
MAX_CHANGED_WIDTH = 640
# The contrast a highlighted value is to have against its header (WCAG AA for text).
MIN_CONTRAST = 4.5

HIGHLIGHT_TIP = (
    "Highlighted: differs from the default. Settings are remembered between sessions; "
    "Reset to defaults clears them."
)

_PAD_X = PADDING
_PAD_Y = 3
_SPACING = 6
_ELLIPSIS = "…"


@dataclass(frozen=True)
class Part:
    """One value of a group's summary: its text, and whether it differs from the default."""

    text: str
    changed: bool = False  # differs from the default and acts now: highlighted
    detail: str = ""  # more than the header has room for, in its tooltip (the bounds of a region)
    dimmed: bool = False  # differs from the default but does nothing in the present state: shown muted


def differs(view_settings, key: str) -> bool:
    """Whether the remembered setting `key` of a view (`ViewSettings`) is not at its default."""
    return view_settings.value(key) != view_settings.default(key)


def setting_part(view_settings, keys: str | Sequence[str], text: str, *, active: bool = True) -> Part | None:
    """The summary part for the remembered settings `keys` (one key or several), changed if any of them
    differs from its default. An *inactive* one -- a setting that has no effect in the view's present
    state (the pixel size of a detector map) -- is only returned if it differs, and then *dimmed*, not
    highlighted: a chosen value is never hidden, but only one that acts now is flagged. A default one
    that does nothing is left out. Else `None`; `parts` drops those."""
    keys = [keys] if isinstance(keys, str) else list(keys)
    changed = any(differs(view_settings, key) for key in keys)
    if active:
        return Part(text, changed)
    return Part(text, dimmed=True) if changed else None


def parts(*items: Part | None) -> list[Part]:
    """The parts of a summary: `items` without the `None`s of `setting_part`."""
    return [item for item in items if item is not None]


def plural(count: int, noun: str) -> str:
    """"1 section", "20 sections"."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _rgb(color: QColor) -> tuple[int, int, int]:
    return (color.red(), color.green(), color.blue())


def readable_color(preferred: QColor, background: QColor, text: QColor) -> QColor:
    """`preferred` if it has `MIN_CONTRAST` against `background`; else darker or lighter towards
    `text` until it has; else `text` itself (a contrast theme, whose colors are prescribed)."""
    color = QColor(preferred)
    for _ in range(8):
        if contrast_ratio(_rgb(color), _rgb(background)) >= MIN_CONTRAST:
            return color
        color = _blend(color, text, 0.2)
    return QColor(text)


class _SummaryText(QWidget):
    """The header's text: the title in bold, then the summary's values, a changed one bold in the
    highlight color. Drawn by hand to shorten it the way the module docstring says, which a
    `QLabel`'s rich text cannot."""

    def __init__(self, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._title = title
        self._parts: list[Part] = []
        self._highlight = QColor(Qt.GlobalColor.black)
        self._dim = QColor(Qt.GlobalColor.gray)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def set_parts(self, parts: Sequence[Part]) -> None:
        self._parts = list(parts)
        self.updateGeometry()
        self.update()

    def set_highlight(self, color: QColor, dim: QColor | None = None) -> None:
        self._highlight = color
        if dim is not None:
            self._dim = dim
        self.update()

    def _bold(self) -> QFont:
        font = QFont(self.font())
        font.setBold(True)
        return font

    def _runs(self, parts: Sequence[Part], *, dropped: bool = False) -> list[tuple[str, bool, str]]:
        """The text as runs of (text, bold, kind), kind "plain", "highlight" or "dim": the title, then the values."""
        runs = [(f"{self._title}: ", True, "plain")]
        for index, part in enumerate(parts):
            if index:
                runs.append((", ", False, "plain"))
            kind = "highlight" if part.changed else "dim" if part.dimmed else "plain"
            runs.append((part.text, part.changed, kind))
        if dropped:
            runs.append((f", {_ELLIPSIS}" if parts else _ELLIPSIS, False, "plain"))
        return runs

    def _width(self, runs: Sequence[tuple[str, bool, str]]) -> int:
        plain, bold = QFontMetrics(self.font()), QFontMetrics(self._bold())
        return sum((bold if is_bold else plain).horizontalAdvance(text) for text, is_bold, _hl in runs)

    def shown(self, width: int) -> tuple[list[Part], bool]:
        """The values shown in `width` pixels, and whether some were dropped: all of them if they
        fit, else the changed ones (then "…"). What does not fit even so is cut at the end by
        `paintEvent`."""
        if self._width(self._runs(self._parts)) <= width:
            return list(self._parts), False
        changed = [part for part in self._parts if part.changed]
        if not changed:
            return list(self._parts), False  # nothing to protect: cut at the end like any text
        return changed, len(changed) < len(self._parts)

    def sizeHint(self) -> QSize:
        metrics = QFontMetrics(self.font())
        return QSize(self._width(self._runs(self._parts)) + 2, metrics.height())

    def wanted_width(self, limit: int, changed_limit: int) -> int:
        """The width the text asks for: all of it up to `limit`; a longer one only as much as its changed
        values need (`shown` drops the rest), at least `limit` and at most `changed_limit`."""
        full = self.sizeHint().width()
        if full <= limit:
            return full
        changed = [part for part in self._parts if part.changed]
        if not changed:
            return limit
        return max(limit, min(self._width(self._runs(changed, dropped=len(changed) < len(self._parts))) + 2, changed_limit))

    def minimumSizeHint(self) -> QSize:
        bold = QFontMetrics(self._bold())
        return QSize(bold.horizontalAdvance(f"{self._title}: ") + 2, bold.height())

    def paintEvent(self, event) -> None:
        parts, dropped = self.shown(self.width())
        runs = self._runs(parts, dropped=dropped)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        text_color = self.palette().color(QPalette.ColorRole.WindowText)
        x = 0
        colors = {"plain": text_color, "highlight": self._highlight, "dim": self._dim}
        for text, is_bold, kind in runs:
            font = self._bold() if is_bold else self.font()
            painter.setFont(font)
            painter.setPen(colors[kind])
            metrics = QFontMetrics(font)
            room = self.width() - x
            if room <= 0:
                break
            shown = metrics.elidedText(text, Qt.TextElideMode.ElideRight, room) if metrics.horizontalAdvance(text) > room else text
            painter.drawText(x, 0, room, self.height(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, shown)
            x += metrics.horizontalAdvance(text)
        painter.end()


class _GroupHeader(QFrame):
    """Arrow, title and summary in a rounded card: a click, or Space/Enter with the focus on it,
    toggles. The text is a child widget that lets mouse events through to here."""

    clicked = Signal()

    def __init__(self, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._title = title
        self._expanded = False
        self._changed = False
        self._hovering = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        # Wide as its text asks (`sizeHint`), at least as wide as the title: a strip of headers wraps.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._chevron = _ChevronIndicator(self)
        self._text = _SummaryText(title, self)
        for child in (self._chevron, self._text):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(_PAD_X, _PAD_Y, _PAD_X, _PAD_Y)
        layout.setSpacing(_SPACING)
        layout.addWidget(self._chevron)
        layout.addWidget(self._text, 1)
        self._apply_colors()

    # -- state ----------------------------------------------------------------

    def set_state(self, *, expanded: bool, parts: Sequence[Part]) -> None:
        self._expanded = expanded
        self._changed = any(part.changed for part in parts)
        self._chevron.set_expanded(expanded)
        self._text.set_parts(parts)
        self._apply_colors()
        self.updateGeometry()

    def _extra_width(self) -> int:
        return 2 * _PAD_X + _SPACING + self._chevron.width()

    def minimumSizeHint(self) -> QSize:
        return QSize(self._text.minimumSizeHint().width() + self._extra_width(), self.sizeHint().height())

    def sizeHint(self) -> QSize:
        extra = self._extra_width()
        width = self._text.wanted_width(MAX_HEADER_WIDTH - extra, MAX_CHANGED_WIDTH - extra) + extra
        return QSize(width, self._text.sizeHint().height() + 2 * _PAD_Y + 2)

    # -- colors ---------------------------------------------------------------

    def highlight_color(self) -> QColor:
        """The color of a changed value, which reads on this header's background."""
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        if high_contrast_active():  # the system prescribes the colors: the text's, bold marks the value
            return QColor(text)
        background = self._background(window, text)
        return readable_color(palette.color(QPalette.ColorRole.Highlight), background, text)

    def dim_color(self) -> QColor:
        """The color of a value that differs from its default but acts on nothing now: the text's, toned
        down towards the background until just above `MIN_CONTRAST` (the text color itself in a contrast
        theme, whose colors the system prescribes), so it reads in both schemes."""
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        if high_contrast_active():
            return QColor(text)
        background = self._background(window, text)
        color = QColor(text)
        for share in (0.45, 0.35, 0.25, 0.15, 0.0):
            candidate = _blend(text, background, share)
            if contrast_ratio(_rgb(candidate), _rgb(background)) >= MIN_CONTRAST:
                color = candidate
                break
        return color

    def _background(self, window: QColor, text: QColor) -> QColor:
        if self._expanded:
            return _blend(window, text, 0.10)
        return _blend(window, QColor(255, 255, 255), 0.09 if self._hovering else 0.05)

    def _apply_colors(self) -> None:
        palette = self.palette()
        muted = _blend(palette.color(QPalette.ColorRole.WindowText), palette.color(QPalette.ColorRole.Window), 0.35)
        self._chevron.set_color(muted)
        self._text.set_highlight(self.highlight_color(), self.dim_color())
        self.update()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self._apply_colors()

    def paintEvent(self, event) -> None:
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        painter = QPainter(self)
        border = _blend(window, text, 0.18)
        width = 1.0
        if self._changed:  # a group holding a changed value shows it on its border as well
            border, width = self.highlight_color(), 1.5
        # The border's middle 1 px inside the edge, as a pen along that line drew it before; a ring of
        # `width`, so the outline has the corners of `radius()` (a pen's would be `width / 2` larger).
        inset = 1 - width / 2
        outline = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        paint_panel(painter, outline, self._background(window, text), border, width)
        painter.end()
        if self.hasFocus():
            option = QStyleOptionFocusRect()
            option.initFrom(self)
            option.rect = self.rect().adjusted(2, 2, -2, -2)
            option.backgroundColor = window
            focus_painter = QPainter(self)
            self.style().drawPrimitive(QStyle.PrimitiveElement.PE_FrameFocusRect, option, focus_painter, self)
            focus_painter.end()

    # -- input ----------------------------------------------------------------

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovering = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovering = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right and not self._expanded:
            self.clicked.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Left and self._expanded:
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class SettingsGroup(QObject):
    """One collapsible group: its `header` (in the panel's strip) and its `body` (a card below it,
    shown while the group is open). Made by `SettingsPanel.add_group`."""

    expanded_changed = Signal(bool)
    panel_updated = Signal()  # availability changed: the panel shows or hides its strip

    def __init__(
        self,
        panel: SettingsPanel,
        key: str,
        title: str,
        summary: Callable[[], Sequence[Part]],
        rows: Sequence[QHBoxLayout],
        help_text: str,
    ) -> None:
        super().__init__(panel)
        self.key = key
        self.title = title
        self._summary = summary
        self._available = True
        self._state_key = settings_group_key(panel.view_name, key)
        self._expanded = bool(make_settings().value(self._state_key, False, type=bool))
        self._parts: list[Part] = []
        self._help = help_text

        self.header = _GroupHeader(title, panel.strip)
        self.header.clicked.connect(self._on_clicked)
        self.body = QFrame(panel)
        self.body.setObjectName("settingsGroupBody")
        self.body.setFrameShape(QFrame.Shape.StyledPanel)
        body_layout = QVBoxLayout(self.body)
        set_padding(body_layout)
        body_layout.setSpacing(4)
        caption = QLabel(title, self.body)
        font = caption.font()
        font.setBold(True)
        caption.setFont(font)
        body_layout.addWidget(caption)
        body_layout.addWidget(wrap_controls_row(*rows))
        self.refresh()

    # -- summary --------------------------------------------------------------

    def watch(self, *sources: QWidget | SignalInstance) -> None:
        """Refresh the summary whenever one of these changes: a control (the signal of its kind) or
        a signal."""
        for source in sources:
            if isinstance(source, QAbstractButton):
                source.toggled.connect(self.refresh)
            elif isinstance(source, QAbstractSpinBox | QAbstractSlider):
                source.valueChanged.connect(self.refresh)
            elif isinstance(source, QComboBox):
                source.currentIndexChanged.connect(self.refresh)
            elif isinstance(source, QWidget):
                raise TypeError(f"cannot watch a {type(source).__name__}")
            else:
                source.connect(self.refresh)  # a bound method of this QObject (see "Code conventions" in CONTRIBUTING.md)

    def refresh(self, *_args) -> None:
        """Show the current summary: from the view's function, every time."""
        self._parts = list(self._summary())
        self.header.set_state(expanded=self._expanded, parts=self._parts)
        text = self.summary_text()
        self.header.setAccessibleName(self.title)
        self.header.setAccessibleDescription(f"{text}; {'open' if self._expanded else 'closed'}")
        changed = [part.text for part in self._parts if part.changed]
        lines = [text]
        if changed:
            lines.append("Differs from the default: " + ", ".join(changed) + ".")
        dimmed = [part.text for part in self._parts if part.dimmed]
        if dimmed:
            lines.append("Differs from the default but has no effect in the present state (shown muted): " + ", ".join(dimmed) + ".")
        lines.extend(part.detail for part in self._parts if part.detail)
        lines.append(self._help)
        lines.append(HIGHLIGHT_TIP)
        lines.append("Click, or press Space, to show or hide the settings of this group.")
        self.header.setToolTip("\n".join(line for line in lines if line))

    def parts(self) -> list[Part]:
        return list(self._parts)

    def summary_text(self) -> str:
        """The whole summary as plain text, "Title: value, value"."""
        return f"{self.title}: " + ", ".join(part.text for part in self._parts)

    def dimmed_parts(self) -> list[str]:
        """The values that differ from the default but act on nothing now (shown muted)."""
        return [part.text for part in self._parts if part.dimmed]

    def changed_parts(self) -> list[str]:
        return [part.text for part in self._parts if part.changed]

    def shown_text(self) -> str:
        """The summary as the header shows it now (shortened if it is too long for the header)."""
        parts, dropped = self.header._text.shown(self.header._text.width())
        shown = ", ".join(part.text for part in parts)
        return f"{self.title}: {shown}" + ((", " if parts else "") + _ELLIPSIS if dropped else "")

    # -- open and closed ------------------------------------------------------

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool, *, remember: bool = True) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        if remember:
            make_settings().setValue(self._state_key, expanded)
        self._update_visibility()
        self.refresh()
        self.expanded_changed.emit(expanded)

    def _on_clicked(self) -> None:
        self.set_expanded(not self._expanded)

    def is_available(self) -> bool:
        return self._available

    def set_available(self, available: bool) -> None:
        """Whether the group exists in the view's present state (the isosurface mode's group in
        the plane mode does not): an unavailable one shows neither header nor body, and keeps its
        state."""
        self._available = available
        self._update_visibility()
        self.panel_updated.emit()

    def _update_visibility(self) -> None:
        self.header.setVisible(self._available)
        self.body.setVisible(self._available and self._expanded)


class SettingsPanel(QWidget):
    """The main row and, below it, the strip of group headers and the open groups' cards.

    Add it where the view's control rows were: `set_main_row(row)` with the controls most often
    changed (a populated `QHBoxLayout`, taken apart like `wrap_controls_row` does), then one
    `add_group` per group. Controls of a group are in the rows given to `add_group`.
    """

    def __init__(self, view_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view_name = view_name
        self._groups: list[SettingsGroup] = []
        self._main: QWidget | None = None
        self.strip = QWidget(self)
        self._strip_layout = FlowLayout(self.strip, h_spacing=GAP, v_spacing=GAP)
        self._layout = QVBoxLayout(self)
        stack(self._layout)
        self._layout.addWidget(self.strip)
        self.strip.setVisible(False)

    def set_main_row(self, *rows: QHBoxLayout) -> None:
        """The controls always shown (`rows` as for `wrap_controls_row`)."""
        if self._main is not None:
            raise RuntimeError("the main row is set once")
        self._main = wrap_controls_row(*rows)
        self._layout.insertWidget(0, self._main)

    def add_group(
        self,
        key: str,
        title: str,
        summary: Callable[[], Sequence[Part]],
        rows: Sequence[QHBoxLayout],
        *,
        help_text: str = "",
        watch: Iterable[QWidget | SignalInstance] = (),
    ) -> SettingsGroup:
        """A group `title`, remembered under `key`, whose controls are in `rows`; `summary()` gives
        its values (`Part`s), `watch` the controls and signals whose change refreshes them, and
        `help_text` goes into the header's tooltip."""
        group = SettingsGroup(self, key, title, summary, rows, help_text)
        group.watch(*watch)
        group.panel_updated.connect(self._update_strip)
        self._groups.append(group)
        self._strip_layout.addWidget(group.header)
        self._layout.addWidget(group.body)
        group._update_visibility()
        self._update_strip()
        return group

    def groups(self) -> list[SettingsGroup]:
        return list(self._groups)

    def group(self, key: str) -> SettingsGroup:
        return next(group for group in self._groups if group.key == key)

    def main_widget(self) -> QWidget | None:
        return self._main

    def follow(self, view_settings) -> None:
        """Refresh every summary whenever the view's remembered settings have been restored or reset
        (`ViewSettings.applied`)."""
        view_settings.applied.connect(self.refresh)

    def refresh(self, *_args) -> None:
        for group in self._groups:
            group.refresh()

    def _update_strip(self) -> None:
        self.strip.setVisible(any(group.is_available() for group in self._groups))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()  # a value set with its signals blocked is shown now at the latest
