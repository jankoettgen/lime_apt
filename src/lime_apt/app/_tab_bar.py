"""`GroupedTabBar`: the tab bar of a dataset's views (issue #92).

- **Tiles: the icon above the name, in three levels.** Each tab is a tile like those of a ribbon
  bar: the icon on top, the title below it in one line, both centered; the tile is as wide as the
  wider of the two plus a margin, and the tiles stay at the left, they are not stretched. Where
  there is room (`large_width()`): a 24 px icon, the name in the bar's own font and a wider margin.
  If that does not fit: a 20 px icon, the name at 0.85 times the font (`full_width()`). If that does
  not fit either, *all* tabs show only the icon (no scrolling, no single title cut off), and the
  larger levels return when the bar is wide enough again. The level is chosen from the width alone
  (the widths of the levels against the bar's), so it cannot flap. The title stays the tab's text
  (`tabText`), only the drawing leaves it out. The bar's minimum width is that of the icons alone,
  its size hint that of the large tiles. The height is the same in every level (that of the large
  one), so nothing jumps when the window is resized.
- **Margins above and below the tiles** (`set_tile_margins`, issue #134): the bar is the tile's height
  plus a margin above and below it, and the tile is drawn between them. The main window sets them
  from what the style draws, so the current tile is level with "Meta analysis" beside it and ends
  `GAP` above the tab page's frame (2 px each until it does). The tiles are drawn here, not by the style: the
  current tile on a faint fill of the brand green (`_brand`) with a line of it under the tile, a
  tile under the mouse on a fainter one; whatever accent color Windows has does not come into it.
- **Groups.** `set_group_starts` names the tabs that begin a new group: they get a gap before them
  and a thin line in it. The gap belongs to the tab's hit area but not to its drawn rectangle.
- **Icons** are SVGs (`_tab_icons.py`) drawn in the text color of the bar's palette, for the current,
  the other and a disabled tab, at the pixel density of the screen. They are built again when the
  palette, the style or the pixel density changes.
- No animation.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPalette
from PySide6.QtWidgets import QStyle, QStyleOptionTab, QTabBar, QWidget

from lime_apt.app import _palette, _tab_icons
from lime_apt.app._brand import brand_green
from lime_apt.app._layout_metrics import paint_panel

log = logging.getLogger(__name__)


class Level(NamedTuple):
    """How the tiles are drawn: the icon's size, the name's font as a multiple of the bar's (0: no
    name) and the margin on each side of the wider of icon and name."""

    name: str
    icon: int
    scale: float
    padding: int


LARGE = Level("large", 24, 1.0, 10)
MEDIUM = Level("medium", 20, 0.85, 6)
ICONS = Level("icons", 20, 0.0, 8)
ICON_SIZE = 20  # logical pixels of the bar's own icon size (the smaller tile level's)
_GAP = 14  # logical pixels between two groups
_PAD_TOP = 3  # inside the drawn tile, above the content of the tallest tile
_PAD_BOTTOM = 3  # below it
_MARGIN = 2  # above and below the drawn tile, until `set_tile_margins`
_ICON_NAME_GAP = 2
CURRENT_ALPHA = 48  # of 255: the fill of the current tile
HOVER_ALPHA = 24  # ... and of a tile under the mouse
NAME_MIN_POINTS = 7.5  # a scaled name is not smaller than this (or than the bar's own font, if that is smaller)


class GroupedTabBar(QTabBar):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self._group_starts: frozenset[int] = frozenset()
        self._level = LARGE
        self._icon_key: tuple | None = None
        self._margins = (_MARGIN, _MARGIN)

    # --- groups ------------------------------------------------------------------------------

    def set_group_starts(self, starts) -> None:
        """The positions of the tabs that begin a new group (not the first tab)."""
        self._group_starts = frozenset(starts)
        self._relayout()

    def group_starts(self) -> list[int]:
        return sorted(self._group_starts)

    def _gap(self, index: int) -> int:
        return _GAP if index in self._group_starts else 0

    # --- icons ---------------------------------------------------------------------------------

    def set_tab_icon_stem(self, index: int, stem: str) -> None:
        """Give the tab its icon (`icons/tabs/<stem>.svg`), drawn in the colors of the bar."""
        self.setTabData(index, stem)
        self.refresh_icons(force=True)

    def _colors(self) -> tuple[QColor, QColor, QColor]:
        palette = self.palette()
        text = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText)
        disabled = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
        return text, text, disabled

    def refresh_icons(self, force: bool = False) -> None:
        """Build the icons again if the colors or the pixel density changed (or `force`)."""
        ratio = self.devicePixelRatioF()
        colors = self._colors()
        key = (ratio, tuple(c.rgba() for c in colors), self.count())
        if key == self._icon_key and not force:
            return
        self._icon_key = key
        for index in range(self.count()):
            stem = self.tabData(index)
            if not stem:
                continue
            try:
                icon = _tab_icons.tab_icon(stem, *colors, ICON_SIZE, ratio, extra_sizes=(LARGE.icon,))
            except (OSError, ValueError) as exc:  # a missing file is the self-test's to report
                log.warning("tab icon %s: %s", stem, exc)
                continue
            self.setTabIcon(index, icon)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        kinds = {QEvent.Type.PaletteChange, QEvent.Type.StyleChange, QEvent.Type.ThemeChange}
        ratio_change = getattr(QEvent.Type, "DevicePixelRatioChange", None)
        if ratio_change is not None:
            kinds.add(ratio_change)
        if event.type() in kinds:
            self.refresh_icons()
            self.update()  # the current tile's color follows the palette
        if event.type() == QEvent.Type.FontChange:
            self._relayout()  # the tiles' widths and height follow the font

    def showEvent(self, event) -> None:
        self.refresh_icons()  # the screen it appears on may have another pixel density
        super().showEvent(event)
        self._log_state("shown")

    # --- sizes -------------------------------------------------------------------------------

    def icons_only(self) -> bool:
        return self._level is ICONS

    def level(self) -> Level:
        """The level the tiles are drawn in now."""
        return self._level

    def tile_padding(self, level: Level | None = None) -> int:
        return (level or self._level).padding

    def name_font(self, level: Level | None = None) -> QFont:
        """The font of the names at `level` (the current one by default): the scale times the bar's,
        at least `NAME_MIN_POINTS`."""
        scale = (level or self._level).scale or MEDIUM.scale
        font = QFont(self.font())
        if scale == 1.0:
            return font
        if font.pointSizeF() > 0:
            base = font.pointSizeF()
            font.setPointSizeF(max(base * scale, min(base, NAME_MIN_POINTS)))
        elif font.pixelSize() > 0:
            font.setPixelSize(max(round(font.pixelSize() * scale), 10))
        return font

    def _name_metrics(self, level: Level | None = None) -> QFontMetrics:
        return QFontMetrics(self.name_font(level))

    def tile_height(self) -> int:
        """The height of every drawn tile: that of the large level, so that it does not change with the
        level."""
        return _PAD_TOP + LARGE.icon + _ICON_NAME_GAP + self._name_metrics(LARGE).height() + _PAD_BOTTOM

    def set_tile_margins(self, top: int, bottom: int) -> None:
        """The room above and below the drawn tiles; the bar is as high as a tile and the two."""
        margins = (max(top, 0), max(bottom, 0))
        if margins != self._margins:
            self._margins = margins
            self._relayout()

    def tile_margins(self) -> tuple[int, int]:
        return self._margins

    def _tile_height(self) -> int:
        """The height of the bar and of every tab's rectangle: a tile and its margins."""
        return self._margins[0] + self.tile_height() + self._margins[1]

    def _tile_width(self, index: int, level: Level) -> int:
        """The width of tile `index` at `level`: the wider of icon and name, plus the margin."""
        name = self._name_metrics(level).horizontalAdvance(self.tabText(index)) if level.scale else 0
        return max(level.icon, name) + 2 * level.padding

    def width_at(self, level: Level) -> int:
        """The width all tiles need at `level`, the gaps between the groups included."""
        return sum(self._tile_width(i, level) + self._gap(i) for i in range(self.count()))

    def tabSizeHint(self, index: int) -> QSize:
        return QSize(self._tile_width(index, self._level) + self._gap(index), self._tile_height())

    def large_width(self) -> int:
        """The width the large tiles need."""
        return self.width_at(LARGE)

    def full_width(self) -> int:
        """The width the tiles of the smaller level with names need: below it only the icons show."""
        return self.width_at(MEDIUM)

    def icons_only_width(self) -> int:
        return self.width_at(ICONS)

    def sizeHint(self) -> QSize:
        return QSize(self.large_width(), self._tile_height())

    def minimumSizeHint(self) -> QSize:
        return QSize(self.icons_only_width(), self._tile_height())

    def _relayout(self) -> None:
        # QTabBar asks `tabSizeHint` again when its layout is marked dirty; setting the icon size does that.
        self.setIconSize(self.iconSize())
        self.updateGeometry()

    def _log_state(self, event: str) -> None:
        if log.isEnabledFor(logging.DEBUG):
            log.debug(
                "tab bar %s: large_width=%d full_width=%d bar_width=%d ratio=%s tabs=%d level=%s",
                event, self.large_width(), self.full_width(), self.width(), self.devicePixelRatioF(),
                self.count(), self._level.name,
            )  # fmt: skip

    def _level_for(self, width: int) -> Level:
        if self.large_width() <= width:
            return LARGE
        return MEDIUM if self.full_width() <= width else ICONS

    def _update_level(self) -> None:
        level = self._level_for(self.width())
        if level is not self._level:
            self._level = level
            self._relayout()
        self._log_state("level")

    def resizeEvent(self, event) -> None:
        self._update_level()
        super().resizeEvent(event)
        self._log_state("resized")

    # --- drawing -----------------------------------------------------------------------------

    def _tab_option(self, index: int) -> QStyleOptionTab:
        option = QStyleOptionTab()
        self.initStyleOption(option, index)
        option.rect = self.content_rect(index)
        if self._level is ICONS:
            option.text = ""
        return option

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(self.name_font())
        for index in range(self.count()):
            self._paint_tile(painter, index)
        painter.setPen(self.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.Mid))
        for x in self.separator_positions():
            rect = self.tile_rect(0)
            painter.drawLine(x, rect.top() + 3, x, rect.bottom() - 3)

    def accent_color(self) -> QColor:
        """The color of the current tile: the brand green, the darker one on a light bar; in a contrast
        theme the highlight color of the system's palette (issue #93)."""
        if _palette.high_contrast_active():
            return self.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight)
        light = self.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.Window).lightness() > 127
        return QColor(*brand_green(light))

    def _paint_tile(self, painter: QPainter, index: int) -> None:
        option = self._tab_option(index)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        group = QPalette.ColorGroup.Active if enabled else QPalette.ColorGroup.Disabled
        palette = self.palette()
        tile = QRectF(self.tile_rect(index))
        fill = self.accent_color()
        painter.setPen(Qt.PenStyle.NoPen)
        if index == self.currentIndex():
            fill.setAlpha(CURRENT_ALPHA)
            paint_panel(painter, tile, fill)  # the corners of every area (`radius`)
            fill.setAlpha(255)
            painter.setBrush(fill)
            painter.drawRoundedRect(QRectF(tile.left() + 8, tile.bottom() - 2, tile.width() - 16, 2), 1, 1)
        elif enabled and option.state & QStyle.StateFlag.State_MouseOver:
            fill.setAlpha(HOVER_ALPHA)
            paint_panel(painter, tile, fill)
        icon_rect, name_rect = self.tile_parts(index)
        mode = QIcon.Mode.Normal if enabled else QIcon.Mode.Disabled
        option.icon.paint(painter, icon_rect, Qt.AlignmentFlag.AlignCenter, mode, QIcon.State.Off)
        if option.text:
            painter.setPen(palette.color(group, QPalette.ColorRole.WindowText))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine | Qt.TextFlag.TextDontClip
            painter.drawText(name_rect, int(flags.value), option.text)

    def tile_parts(self, index: int) -> tuple[QRect, QRect]:
        """The rectangles of the icon and of the name inside tile `index`, the two together centered
        vertically in the tile (the name's is null where only the icons are shown)."""
        tile = self.tile_rect(index)
        level = self._level
        size = QSize(level.icon, level.icon)
        names = level is not ICONS
        text_height = self._name_metrics().height() if names else 0
        content = size.height() + (_ICON_NAME_GAP + text_height if names else 0)
        top = tile.top() + (tile.height() - content) // 2
        icon = QRect(QPoint(tile.left() + (tile.width() - size.width()) // 2, top), size)
        if not names:
            return icon, QRect()
        return icon, QRect(tile.left(), icon.bottom() + 1 + _ICON_NAME_GAP, tile.width(), text_height)

    def separator_positions(self) -> list[int]:
        """The x of the line before each group after the first."""
        return [self.tabRect(i).left() + _GAP // 2 for i in sorted(self._group_starts) if 0 < i < self.count()]

    def tile_rect(self, index: int) -> QRect:
        """The drawn tile of tab `index`: its content rectangle less 1 px at the sides and the margins
        above and below."""
        rect = self.content_rect(index)
        return QRect(rect.left() + 1, rect.top() + self._margins[0], rect.width() - 2, self.tile_height())

    def content_rect(self, index: int) -> QRect:
        """The rectangle drawn for tab `index`: its hit area without the gap before it."""
        rect = QRect(self.tabRect(index))
        rect.setLeft(rect.left() + self._gap(index))
        return rect
