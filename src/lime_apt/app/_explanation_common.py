"""`CollapsibleExplanation`, the "info card" explanatory-text widget every view's `_explanation_label`
uses (issue: some of those texts had grown to several sentences — nine lines in
`interface_view.py`'s case — permanently eating vertical space every view needed).

A `QFrame` card, slightly lighter than the window background, with a muted info glyph, a
one-line header and a chevron. Every view passes two texts: a short `summary` (one sentence,
ideally under 100 characters) and, optionally, the full `details`. Collapsed (the default) the
header shows the summary, elided with an ellipsis if the card is too narrow for it. Expanded, the
header shows the whole summary word-wrapped (never elided), and below a thin divider the full
details, left-aligned and indented flush with the header text, word-wrapped at 1.4x line height.
A blank line in the details starts a new paragraph, set off by a little extra space.
The details are capped at `_BODY_WIDTH_FRACTION` of the card width, at most `_MAX_BODY_WIDTH`, so
a line doesn't run the full width of an ultra-wide monitor.

Expanded, the details are at most `BODY_LINES` text lines tall, measured in the details' own line
height (the font's height at 140 %), not in pixels, so it follows the font size. A longer text scrolls
vertically inside the card, the scroll bar at the card's right edge; a line that is too long is
wrapped, never scrolled sideways. A shorter text makes the card exactly as tall as it needs to be, with
no empty space below it. In a window too short for that, the details give way: they may shrink to
`MIN_BODY_LINES` lines (and scroll) before the card, and with it the window's minimum size, asks for
more. Collapsed, the card is as it always was. The heights are set by `_fit_body`, from the label's
height for the width the details have, whenever the text or the card's width changes.
"""

from __future__ import annotations

import html
import re
import weakref

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app._brand import brand_green
from lime_apt.app._code_references import CODE_REFERENCES, CodeReference
from lime_apt.app._layout_metrics import PADDING, PanelBackground, set_padding
from lime_apt.app._settings_common import (
    EXPLANATION_EXPANDED,
    make_settings,
    store_generation,
)
from lime_apt.app._user_guide import guide_link, open_guide_link

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_PARAGRAPH_SPACING_PX = 8
# The details' line height as a factor of the font's height: the 140 % of `_details_html`.
_LINE_HEIGHT_FACTOR = 1.4
# Expanded, the details are at most this many text lines tall; a longer text scrolls (module docstring).
BODY_LINES = 9
# ... but gives way down to this many lines in a window too short for more (module docstring).
MIN_BODY_LINES = 2

# Lazily loaded from QSettings on first use, then kept in sync with every
# toggle so later instances don't each re-read QSettings themselves. Of the
# store it was read from (`_expanded_generation`): read again from another one.
_expanded: bool | None = None
_expanded_generation: int | None = None
_instances: list[weakref.ReferenceType[CollapsibleExplanation]] = []


def _load_expanded() -> bool:
    global _expanded, _expanded_generation
    if _expanded is None or _expanded_generation != store_generation():
        _expanded = bool(make_settings().value(EXPLANATION_EXPANDED, False, type=bool))
        _expanded_generation = store_generation()
    return _expanded


def _broadcast_expanded(expanded: bool, *, origin: CollapsibleExplanation) -> None:
    """Persist `expanded` and apply it to every other live instance (not `origin`, already up to date)."""
    global _expanded, _expanded_generation
    _expanded = expanded
    _expanded_generation = store_generation()
    make_settings().setValue(EXPLANATION_EXPANDED, expanded)
    live = []
    for ref in _instances:
        instance = ref()
        if instance is None:
            continue
        live.append(ref)
        if instance is not origin:
            instance._apply_state(expanded)
    _instances[:] = live


def _details_html(details: str) -> str:
    """Rich text for the details: one `<p>` per blank-line-separated paragraph, 1.4x line height,
    a little space between paragraphs (none after the last)."""
    paragraphs = [" ".join(p.split()) for p in _PARAGRAPH_BREAK.split(details) if p.strip()]
    blocks = []
    for index, paragraph in enumerate(paragraphs):
        bottom = _PARAGRAPH_SPACING_PX if index < len(paragraphs) - 1 else 0
        blocks.append(
            f'<p style="line-height:{round(_LINE_HEIGHT_FACTOR * 100)}%; margin-top:0; margin-bottom:{bottom}px">'
            f"{html.escape(paragraph)}</p>"
        )
    return "".join(blocks)


def _blend(a: QColor, b: QColor, t: float) -> QColor:
    """Linear interpolation from `a` to `b` (`t=0` gives `a`, `t=1` gives `b`)."""
    return QColor(
        round(a.red() + (b.red() - a.red()) * t),
        round(a.green() + (b.green() - a.green()) * t),
        round(a.blue() + (b.blue() - a.blue()) * t),
    )


def _rgb_css(color: QColor) -> str:
    return f"rgb({color.red()}, {color.green()}, {color.blue()})"


class _InfoIcon(QWidget):
    """A small circled-i glyph, drawn with `QPainter` rather than relying on a font's rendering
    of the U+24D8 character (inconsistent glyph coverage/weight across fonts and platforms)."""

    _SIZE = 14

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(self._SIZE, self._SIZE)
        self._color = QColor(Qt.GlobalColor.gray)

    def set_color(self, color: QColor) -> None:
        self._color = color
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(self._SIZE / 2, self._SIZE / 2)
        radius = self._SIZE / 2 - 1.2

        pen = QPen(self._color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius, radius)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(QPointF(center.x(), center.y() - radius * 0.45), 1.0, 1.0)

        stem_pen = QPen(self._color)
        stem_pen.setWidthF(1.4)
        stem_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(stem_pen)
        painter.drawLine(
            QPointF(center.x(), center.y() - radius * 0.05),
            QPointF(center.x(), center.y() + radius * 0.55),
        )
        painter.end()


class _ChevronIndicator(QWidget):
    """A thin line-drawn chevron, `>` collapsed and rotated 90° to point down expanded --
    plain text ('>'/'v') was the previous design's choice and is deliberately not reused here:
    the request behind this redesign specifically asked for a drawn line, not a letter."""

    _SIZE = 10

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(self._SIZE, self._SIZE)
        self._color = QColor(Qt.GlobalColor.gray)
        self._expanded = False

    def set_color(self, color: QColor) -> None:
        self._color = color
        self.update()

    def set_expanded(self, expanded: bool) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self._color)
        pen.setWidthF(1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.translate(self._SIZE / 2, self._SIZE / 2)
        if self._expanded:
            painter.rotate(90)
        half = self._SIZE * 0.22
        painter.drawLine(QPointF(-half * 0.7, -half), QPointF(half * 0.7, 0))
        painter.drawLine(QPointF(half * 0.7, 0), QPointF(-half * 0.7, half))
        painter.end()


class _ElidableLabel(QLabel):
    """A `QLabel` whose `minimumSizeHint` never forces extra width.

    A plain `QLabel`'s `minimumSizeHint` is its `sizeHint` — wide enough for
    its *current* text in full — which would make `CollapsibleExplanation`
    force exactly the wide layout collapsing it is meant to avoid, since the
    text set on it is only ever as short as whatever fits (`_update_display`
    re-elides on every resize); it never needs more room than the layout
    already gives it.
    """

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())


class _BodyScroll(QScrollArea):
    """The scroll area of the expanded details, with a preferred and largest height (the text's, at
    most `BODY_LINES` lines) and a smaller smallest one (`MIN_BODY_LINES` lines): a layout short of
    room shrinks it before anything else asks for a taller window."""

    def __init__(self) -> None:
        super().__init__()
        self._minimum_height = 1

    def set_heights(self, preferred: int, minimum: int) -> None:
        self._minimum_height = max(min(minimum, preferred), 1)
        self.setMaximumHeight(preferred)
        self.updateGeometry()

    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width(), self.maximumHeight())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self._minimum_height)


class _HeaderRow(QWidget):
    """Icon, header text and chevron. Emits `clicked` on a left click landing anywhere in the
    row -- including on the icon or the label, neither of which handles mouse events itself, so
    an unhandled press on them bubbles up to here (confirmed empirically: Qt *does* propagate an
    ignored mouse press to the parent widget, unlike what an earlier version of this file assumed
    -- see the git history of this module for the toggle it silently canceled out before that
    was corrected)."""

    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class CollapsibleExplanation(QFrame):
    """An "info card": icon, header (the summary, elided collapsed and word-wrapped expanded), a
    chevron if there are details, and -- expanded -- a divider plus the details below.

    `set_text` replaces both texts, for the views whose explanation changes with a selection
    (e.g. `multiplicity_view.py`'s `_update_explanation`).

    `set_code_reference` adds, as the last paragraphs of the details, where the tab's numbers are
    computed and their reference implementation (issue #36), and a link to the tab's chapter of the
    user guide in the brand green (issue #118), which opens the guide in the browser. Both are kept
    apart from the details, so `set_text` does not remove them.
    """

    _MAX_BODY_WIDTH = 1400
    _BODY_WIDTH_FRACTION = 0.75
    _ICON_SIZE = _InfoIcon._SIZE
    _HEADER_SPACING = 8

    def __init__(self, summary: str = "", details: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._background = PanelBackground(self, None)  # the card; its colors come with `_apply_colors`
        # Maximum, not Preferred: a layout with room to spare must not make the card taller than its
        # content. The details sit in a scroll area of a fixed height (`_fit_body`) in a container that
        # takes whatever height it is given, so a card stretched by its view showed the text in the
        # middle of empty bands above and below it (3D PME view, co-evaporation, pulse statistics, ...).
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

        self._summary = ""
        self._details = ""
        self._code_reference = ""
        self._guide: CodeReference | None = None
        self._link_color = QColor()
        self._expanded = False
        self._card_bg = QColor()
        self._card_bg_hover = QColor()
        self._border = QColor()

        self._icon = _InfoIcon()
        self._chevron = _ChevronIndicator()

        self._header_label = _ElidableLabel()
        self._header_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._header_row = _HeaderRow()
        header_layout = QHBoxLayout(self._header_row)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(self._HEADER_SPACING)
        header_layout.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(self._header_label, 1)
        header_layout.addWidget(self._chevron, 0, Qt.AlignmentFlag.AlignVCenter)
        self._header_row.clicked.connect(self._on_header_clicked)

        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        self._divider.setFixedHeight(1)

        self._body_label = QLabel()
        self._body_label.setWordWrap(True)
        self._body_label.setTextFormat(Qt.TextFormat.RichText)
        self._body_label.setMaximumWidth(self._MAX_BODY_WIDTH)
        self._body_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByMouse | Qt.TextInteractionFlag.LinksAccessibleByKeyboard
        )
        self._body_label.linkActivated.connect(self._on_link_activated)
        # The details scroll vertically when they are longer than `BODY_LINES` lines, and are wrapped,
        # never scrolled, sideways. The label has the width limit (`_update_display`); the scroll area
        # spans the card, so its scroll bar sits at the card's right edge, not in the middle of the text.
        self._body_scroll = _BodyScroll()
        self._body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._body_scroll.setWidgetResizable(True)
        self._body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._body_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }"
        )
        self._body_scroll.setWidget(self._body_label)

        # A real QWidget container, not a bare addLayout(body_row): a QWidgetItem (from
        # addWidget) correctly delegates hasHeightForWidth()/heightForWidth() to its child
        # widget's own layout, which a raw nested QHBoxLayout added via addLayout() does not
        # reliably do once its content changes after the fact (confirmed empirically -- without
        # this, a multi-line expanded body silently clipped to one line's height, dropping every
        # sentence past the first with no error or warning).
        #
        # The trailing stretch takes whatever width the capped body label leaves over, so the
        # label stays left-aligned under the header text instead of centered in its cell.
        self._body_container = QWidget()
        body_row = QHBoxLayout(self._body_container)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        body_row.addSpacing(self._ICON_SIZE + self._HEADER_SPACING)
        body_row.addWidget(self._body_scroll, 1)
        body_row.addStretch(0)

        layout = QVBoxLayout(self)
        set_padding(layout)
        layout.setSpacing(6)
        layout.addWidget(self._header_row)
        layout.addWidget(self._divider)
        layout.addWidget(self._body_container)

        self._apply_colors()
        _instances.append(weakref.ref(self))
        self.set_text(summary, details)
        self._apply_state(_load_expanded())

    # -- public API ---------------------------------------------------

    def set_text(self, summary: str, details: str = "") -> None:
        """Replace the summary and details, e.g. from a view's own `_update_explanation`."""
        self._summary = summary
        self._details = details.strip()
        self._update_display()

    def set_code_reference(self, tab: str) -> None:
        """Show the "Computed in: ...; reference: ..." line of the tab titled `tab`
        (`_code_references.py`) and the link to its chapter of the user guide below the details."""
        self.set_reference(CODE_REFERENCES[tab])

    def set_reference(self, reference: CodeReference) -> None:
        """`set_code_reference` for a reference that is not a tab's (a section of a tab)."""
        self._code_reference = reference.line()
        self._guide = reference
        self._update_display()

    def code_reference(self) -> str:
        """The line set by `set_code_reference`, "" if none."""
        return self._code_reference

    def guide_anchor(self) -> str:
        """The anchor of the user guide the card links to, "" if none."""
        return self._guide.guide if self._guide else ""

    def _on_link_activated(self, link: str) -> None:
        open_guide_link(link)

    def _guide_html(self) -> str:
        if self._guide is None:
            return ""
        color = self._link_color.name()
        return (
            f'<p style="line-height:{round(_LINE_HEIGHT_FACTOR * 100)}%; margin-top:{_PARAGRAPH_SPACING_PX}px; margin-bottom:0">'
            f'<a href="{guide_link(self._guide.guide)}" style="color:{color}; text-decoration:none">'
            f"{html.escape(self._guide.guide_text())}</a></p>"
        )

    def is_expanded(self) -> bool:
        return self._expanded

    def max_body_height(self) -> int:
        """The most the expanded details are tall: `BODY_LINES` lines of their line height."""
        return round(BODY_LINES * _LINE_HEIGHT_FACTOR * self._body_label.fontMetrics().height())

    def min_body_height(self) -> int:
        """The least the expanded details shrink to in a short window: `MIN_BODY_LINES` lines."""
        return round(MIN_BODY_LINES * _LINE_HEIGHT_FACTOR * self._body_label.fontMetrics().height())

    def has_details(self) -> bool:
        """Whether there are details to reveal -- i.e. a chevron and click behavior at all."""
        return bool(self._details or self._code_reference)

    # -- theming --------------------------------------------------------

    def _apply_colors(self) -> None:
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        window_text = palette.color(QPalette.ColorRole.WindowText)
        white = QColor(255, 255, 255)

        self._card_bg = _blend(window, white, 0.05)
        self._card_bg_hover = _blend(window, white, 0.09)
        self._border = _blend(window, window_text, 0.18)
        muted = _blend(window_text, window, 0.35)
        self._link_color = QColor(*brand_green(window.lightness() > 127))

        self._icon.set_color(muted)
        self._chevron.set_color(muted)
        self._header_label.setStyleSheet(f"color: {_rgb_css(muted)};")
        self._divider.setStyleSheet(f"background-color: {_rgb_css(self._border)}; border: none;")
        self._set_card_style(hovering=False)

    def _set_card_style(self, *, hovering: bool) -> None:
        bg = self._card_bg_hover if hovering else self._card_bg
        # The card is painted (`PanelBackground`); the style sheet keeps its 1 px border, transparent,
        # so the content stays where the border leaves it.
        self.setStyleSheet("CollapsibleExplanation { border: 1px solid transparent; }")
        self._background.set_colors(bg, self._border)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        if self.has_details():
            self._set_card_style(hovering=True)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._set_card_style(hovering=False)

    # -- state/display ----------------------------------------------------

    def _on_header_clicked(self) -> None:
        if not self.has_details():
            return
        expanded = not self._expanded
        self._apply_state(expanded)
        _broadcast_expanded(expanded, origin=self)

    def _apply_state(self, expanded: bool) -> None:
        self._expanded = expanded
        self._update_display()

    def _update_display(self) -> None:
        has_details = self.has_details()
        self._chevron.setVisible(has_details)
        self._header_row.setCursor(
            Qt.CursorShape.PointingHandCursor if has_details else Qt.CursorShape.ArrowCursor
        )
        self._body_label.setMaximumWidth(
            min(round(self.width() * self._BODY_WIDTH_FRACTION), self._MAX_BODY_WIDTH)
        )

        expanded = has_details and self._expanded
        self._chevron.set_expanded(expanded)
        if not has_details:
            self._set_card_style(hovering=False)

        if expanded or not has_details:
            # Never elided: with no details there is nowhere else the rest of the summary could
            # be read, and expanded the full summary is the header by definition.
            self._header_label.setWordWrap(True)
            self._header_label.setText(self._summary)
        else:
            metrics = self._header_label.fontMetrics()
            available = max(self._header_label.width(), 0)
            self._header_label.setWordWrap(False)
            # One line, whatever the summary holds: a line break in it (a summary made of several
            # paragraphs) would put the ellipsis in a line of its own, so the breaks become spaces.
            one_line = " ".join(self._summary.split())
            self._header_label.setText(metrics.elidedText(one_line, Qt.TextElideMode.ElideRight, available))

        self._divider.setVisible(expanded)
        self._body_container.setVisible(expanded)
        if expanded:
            # A paragraph of its own (`_details_html` starts one at a blank line).
            body = "\n\n".join(text for text in (self._details, self._code_reference) if text)
            self._body_label.setText(_details_html(body) + self._guide_html())
            self._fit_body()
        self.updateGeometry()

    def _fit_body(self) -> None:
        """Make the details as tall as their text, at most `max_body_height()` and, in a window short
        of room, down to `min_body_height()`: from the label's height for the width it has. The
        width is worked out from the card's, since the area may not have been laid out yet. When
        the text is taller than the limit, the area is the limit tall and a scroll bar appears (the
        text then wraps a little narrower if it filled the width, which only makes it scroll a
        little further)."""
        room = self.width() - 2 * PADDING - self._ICON_SIZE - self._HEADER_SPACING
        width = max(min(room, self._body_label.maximumWidth()), 1)
        needed = self._body_label.heightForWidth(width)
        self._body_scroll.set_heights(max(min(needed, self.max_body_height()), 1), self.min_body_height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_display()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_display()
