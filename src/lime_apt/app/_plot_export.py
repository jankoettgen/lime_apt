"""Export of one plot to PNG, SVG or PDF, with the parameters it was made from (issue #27).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md): this module renders what a view
already shows.

**Registration.** A view announces each of its plots once, with `register_plot` (a pyqtgraph
plot) or `register_gl_plot` (a 3D view): a title, the plot, and the view itself, which must
implement `plot_parameters() -> dict` -- the settings of the view that determine the plot
(bins, event selection, filters, ...), as plain JSON-serializable values. Registration adds
"Export plot..." to the plot's right-click menu (replacing pyqtgraph's own "Export...", so there
is one way to export) and a small export button in the plot's top right corner. Both open
`_plot_export_dialog.PlotExportDialog` for that plot.

**Rendering: the plot on screen, restyled for the export and set back (Weg A).** The export is
not redrawn from the data: the plot item on screen is restyled -- theme, line widths, fonts,
size --, rendered, and set back, all in one synchronous call (`render_plot`) inside
`try`/`finally`, without the event loop running in between, so nothing of the export ever
reaches the screen and the original is the same afterwards even if rendering fails. Every
change is recorded with its inverse (`_Changes`) and undone in reverse order.

**Font** (issue #61): text in an export is set in the font of the settings, Calibri by default --
axes, ticks, legends, color bars, category axes and the overlays of the 3D views, all set back
afterwards like the rest; the screen keeps the system font. Where the font is not installed the
export takes Calibri, and without Calibri Carlito, which ships with LIME and has Calibri's metrics
(`_fonts.export_font_family`); the font used is recorded under [Export]. An SVG names the font
with its fallbacks (`font-family="Calibri, Carlito, sans-serif"`), PDF embeds it.

Units: the plot is laid out in points (1 scene unit = 1 pt; a plot 120 mm wide is 340 units
wide) and the painter maps that onto the device. Fonts are set as pixel sizes in scene units, so
a font of 9 units is 9 pt on paper at any DPI. pyqtgraph's pens are cosmetic (their width is in
device pixels, whatever the transform), so a line width in pt is converted to device pixels with
the device's resolution. Every data line -- a curve (the curve of a `PlotDataItem`, i.e. whatever a view
draws with `plot()`), a bar outline, an error bar -- is exactly `line_width_pt` wide, whatever its
width on screen: series drawn 1 and 2 px wide on screen (observed and corrected multiplicity) are
equally wide in print (`_data_pen`). Everything else keeps its proportion to the screen:
`width_px = width_on_screen * line_width_pt * device_dpi / 72` for grid, frame, guide lines, axes and
lines that are not data (a bare `PlotCurveItem`: the succession matrix's grid, frame and marker,
the field map's hatching). Symbols drawn in pixels (scatter markers) are scaled the same way, through
pyqtgraph's own export mode (`resolutionScale`): a 7 px marker is 7 pt at a line width of 1 pt.
Bars have mitered (sharp) corners in an export.

All devices are painted at the logical DPI of a `QPicture` (96): pyqtgraph's axes (and bar
graphs) draw through a cached `QPicture`, and Qt rescales a picture's fonts and coordinates when
it is played onto a device of another logical DPI -- painting onto a 300 dpi image put the axis
lines a factor of ~3 off and the tick labels three times too large (spike, issue #27). The
chosen DPI therefore only sets the PNG's pixel count (and its stored resolution); SVG and PDF are
vector files, painted at 96 device units per inch.

A plot's axes size themselves to their tick labels only while painting (pyqtgraph measures the
labels in `generateDrawSpecs`), so after restyling the plot is painted once into a scratch image
and its layout re-run, until the geometry no longer changes (`_settle`); only then is it
rendered.

**Legend** (issue #130): the setting "Legend" off leaves out every legend of the plot item
(`pg.LegendItem`) and a legend a view sets as the export's title (`caption`); the ranges stay as
shown. A view that places its legend itself in an export (`after_layout`) registers `save_layout`
too, so that the screen gets its own placement back. A plot without a legend is exported as before.
Every other legend in a plot area is placed by the export (issue #153, `_keep_legends_clear`): whole
inside the area and clear of the data, in a free corner, its text smaller if need be; where it fits
nowhere, the export's warning says so.

**Square plot areas** (`register_plot(..., square=True)`: Saxey, field map, the co-evaporation
and succession matrices): the page has the width and height set, like a 3D figure; the ViewBox is
the largest square that fits with the axes, names and color bar around it, and the figure is
centered on the page (`_square_in_frame`, issue #83). The names of a category axis that stick out
beyond the plot item count as part of the figure, and the whole page is rendered, so none is cut
off. The area the figure occupies is recorded like a 3D figure's. An aspect-locked ViewBox (the
co-evaporation matrix) keeps the range asked for, not the wider one the screen's aspect made of
it (`_freeze_range`). With `aspect_locked` as well (the maps of a projection, issues #72, #76:
1 nm across is 1 nm up) the ViewBox is not square but has the aspect of that range, as large as
the page allows; for a range as wide as high the same layout as a square one, to the bit.

Maps (image items) end up as embedded rasters in SVG and PDF, losslessly (Qt's PDF engine would
otherwise embed them as JPEG); axes, lines and text stay vectors.
Qt writes cosmetic pens to SVG as `vector-effect="non-scaling-stroke"`, whose width is in screen
units and is ignored by some programs; `_bake_non_scaling_strokes` rewrites them as ordinary
strokes of the same width.

**Metadata** (`plot_metadata`): LIME version and commit, the version of the export formats
(`EXPORT_FORMAT`, issue #139), date, view and plot, dataset (name,
size, modification time, ion count -- no hash), range file (name, SHA-256), the view's
`plot_parameters()`, the shown axis ranges and color scale, and the export settings. Embedded as
an iTXt chunk in PNG, a `<metadata>` element in SVG and the document information (Subject) in
PDF, and, if "Write metadata file" is ticked (off by default, issue #138), written next to the
file as `<name>.txt` (`format_parameters_text`); [Export] says which (`metadata file = on/off`).

**3D views** (`register_gl_plot`): the GL view's framebuffer (`grabFramebuffer`, the on-screen
rendering at its resolution), cut to its content, with the axis cross drawn on it at the export's
line width, the overlays the view puts on it (axis labels, scale bar) and its color bar beside it
at the export's font size (`_GLLayout`); PNG and PDF only, the GL image a raster in both. The page
has the width and height set; the figure is fitted into it without distortion and centered, and
the area it occupies is recorded (`Rendered.occupied_mm`, "occupied ... [mm]" under [Export]).

**Ticks** point outward, toward their labels, on every axis, and the axis lines join in a closed
corner -- on screen and in an export alike (`_plot_common.style_axis`, issue #78; pyqtgraph draws
the ticks into the plot, where they reach into bars, step curves and maps, and cover a color
bar's colors). The export tells that drawing its line width (`tick_style`) and sets it back
afterwards; an axis never styled on screen gets it for the export only. In an export all ticks
are opaque in the axis color, a labeled tick is a full one and an unlabeled (minor) one half as
long; pyqtgraph fades and shortens each finer level whether labeled or not.
"""

from __future__ import annotations

import json
import math
import re
import weakref
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QLineF,
    QMarginsF,
    QObject,
    QPointF,
    QRectF,
    QSize,
    QSizeF,
    Qt,
    QThread,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPainterPath,
    QPdfWriter,
    QPen,
    QPicture,
)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import (
    QAbstractGraphicsShapeItem,
    QApplication,
    QFileDialog,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsWidget,
    QMenu,
    QMessageBox,
    QStyle,
    QToolButton,
    QWidget,
)

from lime_apt import build_info
from lime_apt.app import _diagnostics, _plot_common
from lime_apt.app._color_levels_common import ColorLevelsControl
from lime_apt.app._fonts import DEFAULT_EXPORT_FONT, export_font_family, svg_font_family
from lime_apt.app._plot_data import DATA_ACTION_TEXT
from lime_apt.app._settings_common import make_settings
from lime_apt.app._shown_result import REFUSAL_TEXTS, export_refusal

PNG = "png"
SVG = "svg"
PDF = "pdf"
FORMATS = (PNG, SVG, PDF)
FORMAT_NAMES = {PNG: "PNG image (.png)", SVG: "SVG vector graphic (.svg)", PDF: "PDF document (.pdf)"}

LIGHT_STYLE = "light"  # light background, whatever the app's theme
SCREEN_STYLE = "screen"  # the app's current theme
STYLES = (LIGHT_STYLE, SCREEN_STYLE)

MM_PER_INCH = 25.4
PT_PER_INCH = 72.0

# The keyword of the PNG iTXt chunk holding the parameters text.
PNG_KEYWORD = "LIME plot parameters"

_SETTINGS_GROUP = "plot_export"
_LAST_DIR_KEY = "plot_export/last_dir"

EXPORT_ACTION_TEXT = "Export plot…"


# --- settings ---------------------------------------------------------------------------------


@dataclass
class ExportSettings:
    """What the export dialog sets. Remembered between exports (`load`, `save`), for all plots
    alike, except the height of a plot with a square plot area: `square_height_mm` is the height
    set for those, 0 while it follows the width (a square frame, the default; issue #83), so a
    frame set for a spectrum does not change the matrices' and the other way round."""

    width_mm: float = 120.0
    height_mm: float = 90.0
    square_height_mm: float = 0.0
    dpi: int = 300
    line_width_pt: float = 1.0
    font_size_pt: int = 9
    font_family: str = DEFAULT_EXPORT_FONT
    fmt: str = PNG
    style: str = LIGHT_STYLE
    # `<name>.txt` beside the picture (issue #138: off by default; the metadata are embedded in
    # the picture either way). Its own key: every export before #138 stored the old default, `true`,
    # under `write_parameters_file`, which is not a choice and is not taken over.
    write_metadata_file: bool = False
    legend: bool = True

    @classmethod
    def load(cls) -> ExportSettings:
        """The settings of the last export (QSettings), defaults where nothing or nonsense is stored."""
        settings = make_settings()
        defaults = cls()
        values = {}
        for f in fields(cls):
            default = getattr(defaults, f.name)
            stored = settings.value(f"{_SETTINGS_GROUP}/{f.name}", None)
            try:
                if stored is None:
                    value = default
                elif isinstance(default, bool):
                    value = stored if isinstance(stored, bool) else str(stored).lower() in ("true", "1")
                else:
                    value = type(default)(stored)
            except (TypeError, ValueError):
                value = default
            values[f.name] = value
        loaded = cls(**values)
        if loaded.fmt not in FORMATS:
            loaded.fmt = defaults.fmt
        if loaded.style not in STYLES:
            loaded.style = defaults.style
        if not loaded.font_family.strip():
            loaded.font_family = defaults.font_family
        if not loaded.square_height_mm > 0:
            loaded.square_height_mm = defaults.square_height_mm
        return loaded

    def save(self) -> None:
        settings = make_settings()
        for name, value in asdict(self).items():
            settings.setValue(f"{_SETTINGS_GROUP}/{name}", value)
        settings.remove(f"{_SETTINGS_GROUP}/{_OLD_METADATA_FILE_KEY}")


# The key of the metadata file's check box before issue #138 (saved `true` by every export).
_OLD_METADATA_FILE_KEY = "write_parameters_file"


def last_export_dir() -> str:
    return str(make_settings().value(_LAST_DIR_KEY, "") or "")


def remember_export_dir(directory: str) -> None:
    make_settings().setValue(_LAST_DIR_KEY, directory)


# --- registration ------------------------------------------------------------------------------


class GLAxisLine(NamedTuple):
    """One axis of a 3D view's axis cross, in pixels of the GL view, for the export
    (`register_gl_plot`'s `axis_lines`): `label` is the overlay widget naming the axis."""

    label: QWidget
    start: QPointF
    end: QPointF
    color: QColor


class GLScaleBar(NamedTuple):
    """A 3D view's scale bar, for the export (`register_gl_plot`'s `scale_bar`): `length` in
    pixels of the GL view (what `text`, e.g. "20 nm", spans at the current camera). The export
    places it itself, under the sample (see `_GLLayout`)."""

    length: float
    text: str


class ExportablePlot(QObject):
    """One registered plot. A child of the plot's widget, so it goes with it.

    `item` is the pyqtgraph item that is exported (a `PlotItem`, with whatever its layout holds,
    e.g. an embedded color bar). For a 3D plot, `gl_view` is the GL view and `item` its color bar
    (or None). `square`: the exported plot area (the ViewBox) is kept square, as large as the page
    allows, and the figure centered on it (`_square_in_frame`); with `aspect_locked` (a bool, or a
    callable asked at each export) it keeps the aspect of its range instead (`view_box_aspect`).
    `hidden_items` returns further items to leave out of the export (hover
    markers and the like); movable color bar handles, zoom bands and pyqtgraph's auto-range
    button are always left out. `data` returns the table of the data export
    (`_plot_data.DataTable`) where the view builds it itself, or None to have it read off the plot's
    items as usual (`_plot_data.plot_data`; the proxigram's several quantities, issue #148).
    """

    def __init__(
        self,
        owner: QWidget,
        widget: QWidget,
        title: str,
        item,
        *,
        square: bool = False,
        hidden_items: Callable[[], list] | None = None,
        gl_view=None,
        overlays: Callable[[], list[QWidget]] | None = None,
        parameters: Callable[[], dict] | None = None,
        restyle: Callable[[], None] | None = None,
        caption: Callable[[], str] | None = None,
        after_layout: Callable[[], bool] | None = None,
        axis_lines: Callable[[], list[GLAxisLine]] | None = None,
        scale_bar: Callable[[], GLScaleBar | None] | None = None,
        line_width: Callable[[float | None], None] | None = None,
        aspect_locked: bool | Callable[[], bool] = False,
        save_layout: Callable[[], Callable[[], None]] | None = None,
        warning: Callable[[], str] | None = None,
        result_holder: QObject | None = None,
        data: Callable[[], object] | None = None,
    ) -> None:
        super().__init__(widget)
        self.data = data
        # Whose result the plot shows, if not the owner's (a panel with a computation of its own).
        self._result_holder = weakref.ref(result_holder) if result_holder is not None else None
        self._save_layout = save_layout
        self._warning = warning
        self._aspect_locked = aspect_locked
        self._axis_lines = axis_lines
        self._scale_bar = scale_bar
        self._line_width = line_width
        self._owner = weakref.ref(owner)
        self._parameters = parameters
        self._restyle = restyle
        self._caption = caption
        self._after_layout = after_layout
        self.widget = widget
        self.title = title
        self.item = item
        self.square = square
        self.gl_view = gl_view
        self._hidden_items = hidden_items
        self._overlays = overlays
        self.button: QToolButton | None = None
        self.disabled_reason: str | None = None

    def disable(self, reason: str, host: QWidget | None = None) -> None:
        """Lock the export of this plot, with `reason` as the tooltip of its button and of the
        menu entry (a 3D image without OpenGL). `host`: the widget the button moves to if the
        plot's own widget is not shown."""
        self.disabled_reason = reason
        button = self.button
        if button is not None:
            if host is not None:
                button.setParent(host)
                button.show()
                host.installEventFilter(self)
            button.setEnabled(False)
            button.setToolTip(reason)
            self._place_button()

    @property
    def owner(self) -> QWidget | None:
        return self._owner()

    @property
    def is_gl(self) -> bool:
        return self.gl_view is not None

    @property
    def formats(self) -> tuple[str, ...]:
        return (PNG, PDF) if self.is_gl else FORMATS

    def view_title(self) -> str:
        owner = self.owner
        return getattr(owner, "EXPORT_VIEW_TITLE", type(owner).__name__) if owner is not None else ""

    def parameters(self) -> dict:
        """The settings that determine the plot: `parameters` if given at registration, else
        the owner's `plot_parameters()`."""
        if self._parameters is not None:
            return self._parameters()
        owner = self.owner
        return owner.plot_parameters() if owner is not None else {}

    def restyle(self) -> None:
        """Re-apply the current theme to the plot: `restyle` if given, else the owner's `_apply_theme`."""
        if self._restyle is not None:
            self._restyle()
            return
        apply_theme = getattr(self.owner, "_apply_theme", None)
        if apply_theme is not None:
            apply_theme()

    def hidden_items(self) -> list:
        return list(self._hidden_items()) if self._hidden_items is not None else []

    def aspect_locked(self) -> bool:
        locked = self._aspect_locked
        return bool(locked()) if callable(locked) else bool(locked)

    def view_box_aspect(self) -> float:
        """Width over height of the exported ViewBox of a square plot: 1, or with `aspect_locked`
        that of the range it shows (held for the export: the range asked for)."""
        if not self.aspect_locked():
            return 1.0
        (x0, x1), (y0, y1) = _plot_items_of(self.item)[0].getViewBox().state["targetRange"]
        width, height = abs(x1 - x0), abs(y1 - y0)
        return width / height if width > 0 and height > 0 else 1.0

    def after_layout(self) -> bool:
        """Called in an export once the plot is laid out at the export's size, fonts and line
        widths, to let the view adapt what depends on that size (a legend that must stay clear of
        the data: the range of the view). Returns whether it changed the plot; the layout is then
        settled again and this called once more. What it sets is undone with the rest of the
        export."""
        return bool(self._after_layout()) if self._after_layout is not None else False

    def save_layout(self) -> Callable[[], None] | None:
        """The call that sets back what `after_layout` changes beside the plot's sizes and ranges
        (the placement of a legend), taken before the export touches the plot; or None."""
        return self._save_layout() if self._save_layout is not None else None

    def warning(self) -> str:
        """What is wrong with the figure at the export's size, asked while it is laid out for it
        ("" if nothing is): the dialog shows it."""
        return self._warning() if self._warning is not None else ""

    def legends(self) -> list:
        """The legends shown in the exported item (`pg.LegendItem` with entries)."""
        if self.item is None or self.is_gl:
            return []
        return [i for i in _descendants(self.item) if isinstance(i, pg.LegendItem) and i.isVisible() and i.items]

    @property
    def has_legend(self) -> bool:
        """Whether the export's "Legend" setting has something to leave out."""
        return bool(self.legends()) or bool(self.caption())

    def caption(self) -> str:
        """Rich text set as the plot's title in the export only (e.g. a legend the view shows
        beside the plot, outside it), or ""."""
        return self._caption() if self._caption is not None else ""

    def overlays(self) -> list[QWidget]:
        return list(self._overlays()) if self._overlays is not None else []

    def scale_bar(self) -> GLScaleBar | None:
        return self._scale_bar() if self._scale_bar is not None else None

    @property
    def sets_line_width(self) -> bool:
        return self._line_width is not None

    def set_line_width(self, width_px: float | None) -> None:
        """Have the 3D view draw its lines `width_px` pixels of the view thick, or as on screen
        again with None (see `register_gl_plot`)."""
        if self._line_width is not None:
            self._line_width(width_px)

    def axis_lines(self) -> list[GLAxisLine]:
        return list(self._axis_lines()) if self._axis_lines is not None else []

    def contains(self, graphics_item) -> bool:
        """Whether `graphics_item` is this plot's item or inside it."""
        if self.item is None:
            return False
        node = graphics_item
        while node is not None:
            if node is self.item:
                return True
            node = node.parentItem()
        return False

    def busy_reason(self) -> str | None:
        """Why the plot cannot be exported right now (its parameters would not describe it), or None."""
        owner = self.owner
        if owner is None or not shiboken6.isValid(owner):
            return "The plot no longer exists."
        if not self.widget.isVisible():
            return "The plot is not shown."
        hint = getattr(owner, "stale_hint", None)
        if hint is not None and hint.active:
            return "The plot still shows the previous result while the new one is computed."
        if any(thread.isRunning() for thread in owner.findChildren(QThread)):
            return "The plot is being computed."
        # Only a result of the view's dataset, and not under the banner of a failed computation
        # (issue #137, `_shown_result`).
        holder = self._result_holder() if self._result_holder is not None else owner
        return export_refusal(owner, holder if holder is not None else owner)

    def refusal_message(self) -> str | None:
        """What the export dialogs say when `busy_reason` refuses: a result still coming is waited
        for ("Export once it is done."), a missing one is not."""
        reason = self.busy_reason()
        if reason is None or reason in REFUSAL_TEXTS:
            return reason
        return f"{reason} Export once it is done."

    def open_dialog(self) -> None:
        if self.disabled_reason is not None:
            return
        from lime_apt.app._plot_export_dialog import PlotExportDialog

        _diagnostics.step(f"dialog: export plot ({self.view_title()}: {self.title})")
        dialog = PlotExportDialog(self, self.widget.window())
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _on_export_requested(self, _checked: bool = False) -> None:
        self.open_dialog()

    @property
    def has_data(self) -> bool:
        """Whether "Export data…" is offered: for every 2D plot, not for a 3D image (issue #56)."""
        return not self.is_gl

    def open_data_export(self) -> None:
        """Ask for a file and write the plot's data as CSV (`_plot_data.export_data`)."""
        from lime_apt.app._plot_data import CSV, FILE_TYPES, export_data
        from lime_apt.app._plot_export_dialog import default_file_name

        parent = self.widget.window()
        message = self.refusal_message()
        if message is not None:
            QMessageBox.information(parent, "Export data", message)
            return
        directory = last_export_dir()
        name = f"{default_file_name(self)}.csv"
        start = str(Path(directory) / name) if directory else name
        # The standard CSV first (the default), then the one for Excel with a German locale.
        path, chosen = QFileDialog.getSaveFileName(parent, "Export data", start, ";;".join(FILE_TYPES.values()), FILE_TYPES[CSV])
        if not path:
            return
        kind = next((key for key, text in FILE_TYPES.items() if text == chosen), CSV)
        try:
            written = export_data(self, path, kind)
        except Exception as exc:  # noqa: BLE001 - shown to the user, not swallowed
            QMessageBox.warning(parent, "Export data", f"The data could not be exported: {exc}")
            _diagnostics.step(f"export of data failed ({self.view_title()}: {self.title}): {_diagnostics.failure_text(exc)}")
            return
        remember_export_dir(str(written.parent))
        _diagnostics.step(f"export: data of {self.view_title()}: {self.title} as {written.name}")

    def _on_data_export_requested(self, _checked: bool = False) -> None:
        self.open_data_export()

    def export_only_menu(self) -> QMenu:
        """The right-click menu of a plot whose own pyqtgraph menu is switched off: just
        "Export plot…" and "Export data…" (a child of the plot's widget, so it goes with it)."""
        menu = getattr(self, "_menu", None)
        if menu is None:
            menu = self._menu = QMenu(self.widget)
            action = menu.addAction(EXPORT_ACTION_TEXT)
            action.triggered.connect(self._on_export_requested)
            if self.has_data:
                data_action = menu.addAction(DATA_ACTION_TEXT)
                data_action.triggered.connect(self._on_data_export_requested)
        return menu

    def _raise_export_only_menu(self, event) -> None:
        self.export_only_menu().popup(event.screenPos().toPoint())

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize and self.button is not None and watched in (self.widget, self.button.parentWidget()):
            self._place_button()
        return False

    def _place_button(self) -> None:
        button = self.button
        margin = 2
        host = button.parentWidget() or self.widget
        button.move(host.width() - button.width() - margin, margin)
        button.raise_()


class _SceneExport(QObject):
    """The "Export plot…" and "Export data…" actions of a pyqtgraph scene, for every plot
    registered in it.

    pyqtgraph appends `scene.contextMenu` to the right-click menu of every item in the scene;
    replacing it with these actions replaces pyqtgraph's own "Export..." (its own export dialog).
    The plot exported is the one holding the item that was right-clicked. "Export data…" is left
    out where that is a 3D image (its color bar shares the scene with its profile): the scene's
    `getContextMenus` is replaced to say which actions apply to the item clicked.
    """

    def __init__(self, scene) -> None:
        super().__init__(scene)
        self._scene = scene
        self.entries: list[ExportablePlot] = []
        self.action = pg.QtGui.QAction(EXPORT_ACTION_TEXT, scene)
        self.action.triggered.connect(self._on_triggered)
        self.data_action = pg.QtGui.QAction(DATA_ACTION_TEXT, scene)
        self.data_action.triggered.connect(self._on_data_triggered)
        scene.contextMenu = [self.action, self.data_action]
        scene.getContextMenus = self.context_menus  # a bound method of this QObject

    def chosen(self) -> ExportablePlot | None:
        clicked = getattr(self._scene, "contextMenuItem", None)
        entries = [e for e in self.entries if shiboken6.isValid(e)]
        chosen = next((e for e in entries if clicked is not None and e.contains(clicked)), None)
        if chosen is None:
            # The click was outside every exported item (e.g. on a color bar beside a 3D view's
            # profile): the plot that item belongs to, if only one is registered, else the first.
            chosen = next((e for e in entries if e.is_gl), entries[0] if entries else None)
        return chosen

    def context_menus(self, event) -> list:
        """pyqtgraph's `GraphicsScene.getContextMenus`, with "Export data…" only where the item
        clicked belongs to a 2D plot."""
        self._scene.contextMenuItem = event.acceptedItem if event is not None else None
        chosen = self.chosen()
        reason = chosen.disabled_reason if chosen is not None else None
        self.action.setEnabled(reason is None)
        self.action.setToolTip(reason or "")
        return [self.action, self.data_action] if chosen is not None and chosen.has_data else [self.action]

    def _on_triggered(self, _checked: bool = False) -> None:
        chosen = self.chosen()
        if chosen is not None:
            chosen.open_dialog()

    def _on_data_triggered(self, _checked: bool = False) -> None:
        chosen = self.chosen()
        if chosen is not None and chosen.has_data:
            chosen.open_data_export()


def _scene_export(scene) -> _SceneExport:
    existing = getattr(scene, "_lime_scene_export", None)
    if existing is None or not shiboken6.isValid(existing):
        existing = _SceneExport(scene)
        scene._lime_scene_export = existing
    return existing


def _install_button(entry: ExportablePlot, host: QWidget) -> None:
    button = QToolButton(host)
    button.setIcon(host.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
    button.setAutoRaise(True)
    button.setFixedSize(QSize(22, 22))
    button.setCursor(Qt.CursorShape.ArrowCursor)
    if entry.has_data:
        # A menu with both: the figure, and the data it shows (issue #56).
        menu = QMenu(button)
        menu.addAction(EXPORT_ACTION_TEXT).triggered.connect(entry._on_export_requested)
        menu.addAction(DATA_ACTION_TEXT).triggered.connect(entry._on_data_export_requested)
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        button.setToolTip(
            f"Export this plot ({entry.title}) as PNG, SVG or PDF, or the data it shows as CSV, "
            "with its parameters. Also in the right-click menu."
        )
    else:
        button.setToolTip(f"Export this plot ({entry.title}) as PNG or PDF, with its parameters. Also in the right-click menu.")
        button.clicked.connect(entry._on_export_requested)
    entry.button = button
    host.installEventFilter(entry)
    entry._place_button()


def _enable_export_menu(view_box: pg.ViewBox, entry: ExportablePlot) -> None:
    """Give a ViewBox whose menu is switched off a menu with just the export action: pyqtgraph
    raises no menu at all there, so the scene's action would never show. Not pyqtgraph's menu
    with the parents' entries added (it would bring "Plot Options" -- log axes, grid -- to a plot
    that deliberately offers none), and the ViewBox still offers no entries to its children's
    menus."""
    if view_box.menuEnabled():
        return
    view_box.setMenuEnabled(True)
    view_box.raiseContextMenu = entry._raise_export_only_menu  # a bound method of the entry, not a lambda
    view_box.getContextMenus = _no_context_menus


def _no_context_menus(_event=None) -> list:
    return []


def _plot_items_of(item) -> list:
    """`item` itself if it is a PlotItem, else the PlotItems directly in its layout."""
    if isinstance(item, pg.PlotItem):
        return [item]
    return [child for child in item.childItems() if isinstance(child, pg.PlotItem)]


def shown_plot_items(item) -> list:
    """`_plot_items_of(item)` without the hidden ones of a layout: stacked plots of which only some
    are shown (the interface view's proxigram, issue #148). A PlotItem exported on its own is
    returned as it is."""
    if isinstance(item, pg.PlotItem):
        return [item]
    return [plot_item for plot_item in _plot_items_of(item) if plot_item.isVisible()]


def register_plot(
    owner: QWidget,
    widget: pg.GraphicsView,
    title: str,
    *,
    item=None,
    square: bool = False,
    hidden_items: Callable[[], list] | None = None,
    parameters: Callable[[], dict] | None = None,
    restyle: Callable[[], None] | None = None,
    caption: Callable[[], str] | None = None,
    after_layout: Callable[[], bool] | None = None,
    button: bool = True,
    aspect_locked: bool | Callable[[], bool] = False,
    save_layout: Callable[[], Callable[[], None]] | None = None,
    warning: Callable[[], str] | None = None,
    result_holder: QObject | None = None,
    data: Callable[[], object] | None = None,
) -> ExportablePlot:
    """Register a pyqtgraph plot of `owner` (a view with `plot_parameters()`) for export.

    `item` is what is exported, by default the widget's PlotItem. `parameters` and `restyle`
    replace the owner's `plot_parameters` and `_apply_theme` for a plot of a part of the view
    with settings and theme handling of its own. `caption` returns rich text shown as the plot's
    title in the export only (a legend the view puts outside the plot). `after_layout` adapts the
    plot to its size in an export. `aspect_locked` (with `square`): the plot area keeps the aspect
    of its range. `save_layout` returns the call that undoes what `after_layout` places, `warning`
    what is wrong with the figure at the export's size. `result_holder`: the part of the view
    whose result the plot shows, with its own banner, if not the view (`_shown_result`). `data`:
    the data export's table, built by the view (None from it: read off the items).
    See `ExportablePlot`.
    """
    if item is None:
        item = widget.getPlotItem()
    entry = ExportablePlot(
        owner, widget, title, item, square=square, hidden_items=hidden_items, parameters=parameters, restyle=restyle,
        caption=caption, after_layout=after_layout, aspect_locked=aspect_locked, save_layout=save_layout,
        warning=warning, result_holder=result_holder, data=data,
    )  # fmt: skip
    scene_export = _scene_export(widget.scene())
    scene_export.entries.append(entry)
    for plot_item in _plot_items_of(item):
        _enable_export_menu(plot_item.getViewBox(), entry)
        _plot_common.limit_plot_options(plot_item)  # only "Grid" of pyqtgraph's "Plot Options"
    if button:
        _install_button(entry, widget)
    _register(owner, entry)
    return entry


def register_gl_plot(
    owner: QWidget,
    gl_view,
    title: str,
    *,
    color_bar=None,
    overlays: Callable[[], list[QWidget]] | None = None,
    axis_lines: Callable[[], list[GLAxisLine]] | None = None,
    scale_bar: Callable[[], GLScaleBar | None] | None = None,
    line_width: Callable[[float | None], None] | None = None,
) -> ExportablePlot:
    """Register a 3D view of `owner` for export: the GL image, `overlays` (the widgets the view
    draws on top of it) and `color_bar` (a pyqtgraph item beside it) as one figure.
    `axis_lines` returns the axis cross as lines (they are in the GL image); the export places
    their labels (overlays too) beyond the axes' ends (see `_GLLayout`). `scale_bar` returns the
    scale bar while one is shown; the export draws it under the sample. `line_width(px)` has the
    view draw its lines (the axis rods) that many pixels of the view thick, `line_width(None)`
    as on screen again: the export sets the line width at its own scale and reads the image back."""
    entry = ExportablePlot(
        owner, gl_view, title, color_bar, gl_view=gl_view, overlays=overlays, axis_lines=axis_lines,
        scale_bar=scale_bar, line_width=line_width,
    )  # fmt: skip
    if color_bar is not None:
        _scene_export(color_bar.scene()).entries.append(entry)
    _install_button(entry, gl_view)
    _register(owner, entry)
    return entry


def _register(owner: QWidget, entry: ExportablePlot) -> None:
    plots = owner.__dict__.setdefault("_exportable_plots", [])
    plots.append(entry)


def exportable_plots(owner: QWidget) -> list[ExportablePlot]:
    """The plots `owner` registered, in registration order."""
    return [e for e in owner.__dict__.get("_exportable_plots", []) if shiboken6.isValid(e)]


# --- control values ----------------------------------------------------------------------------


# Item data of a combo box item whose text is a display form (`core/ion_names.py`: `Sb₂Te₃`): the
# plain spelling that export metadata keeps (`Sb2Te3`).
EXPORT_TEXT_ROLE = 0x0100 + 100  # Qt.ItemDataRole.UserRole + 100; no Qt import at module level here


def open_table_export(owner, title: str, columns, parameters: dict) -> Path | None:
    """Ask for a file and write a table shown in the view `owner` as CSV (`_plot_data.export_table`,
    the file dialog and the two kinds of the data export). `columns` is called once a file is
    chosen and returns the table (name -> one value per row). Returns the file written, or None.
    A table that holds no result of the view's dataset, or whose computation failed, is not
    exported: a message says so (issue #137, `_shown_result`)."""
    from lime_apt.app._plot_data import CSV, FILE_TYPES, export_table
    from lime_apt.app._plot_export_dialog import _safe_name

    parent = owner.window()
    refusal = export_refusal(owner)
    if refusal is not None:
        QMessageBox.information(parent, f"Export {title.lower()}", refusal)
        return None
    dataset = getattr(owner, "_dataset", None)
    stem = Path(dataset.name).stem if dataset is not None else "table"
    view_title = getattr(owner, "EXPORT_VIEW_TITLE", type(owner).__name__)
    name = _safe_name(f"{stem}_{view_title}_{title}") + ".csv"
    directory = last_export_dir()
    start = str(Path(directory) / name) if directory else name
    path, chosen = QFileDialog.getSaveFileName(parent, f"Export {title.lower()}", start, ";;".join(FILE_TYPES.values()), FILE_TYPES[CSV])
    if not path:
        return None
    kind = next((key for key, text in FILE_TYPES.items() if text == chosen), CSV)
    try:
        written = export_table(owner, title, columns(), parameters, path, kind)
    except Exception as exc:  # noqa: BLE001 - shown to the user, not swallowed
        QMessageBox.warning(parent, f"Export {title.lower()}", f"The table could not be exported: {exc}")
        _diagnostics.step(f"export of a table failed ({view_title}: {title}): {_diagnostics.failure_text(exc)}")
        return None
    remember_export_dir(str(written.parent))
    _diagnostics.step(f"export: table {view_title}: {title} as {written.name}")
    return written


def control_value(widget):
    """The value a control shows, as a plain value: a spin box's number (or its special text,
    e.g. "auto"), a combo box's text, a check box's state, a slider's position."""
    from PySide6.QtWidgets import (
        QAbstractSlider,
        QAbstractSpinBox,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QSpinBox,
    )

    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    if isinstance(widget, QComboBox):
        plain = widget.currentData(EXPORT_TEXT_ROLE)
        return plain if isinstance(plain, str) else widget.currentText()
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        if widget.specialValueText() and widget.value() == widget.minimum():
            return widget.specialValueText()
        value = widget.value()
        return round(value, widget.decimals()) if isinstance(widget, QDoubleSpinBox) else int(value)
    if isinstance(widget, QAbstractSlider):
        return int(widget.value())
    if isinstance(widget, QAbstractSpinBox):
        return widget.text()
    raise TypeError(f"no value for a {type(widget).__name__}")


def control_parameters(controls: list[tuple[str, QWidget]]) -> dict:
    """`{caption: control_value(widget)}`, the caption with the spin box's unit appended
    ("Bin width [Da]") where the control has a suffix."""
    out = {}
    for caption, widget in controls:
        suffix = widget.suffix().strip() if hasattr(widget, "suffix") else ""
        key = f"{caption} [{suffix}]" if suffix else caption
        out[key] = control_value(widget)
    return out


# --- metadata ----------------------------------------------------------------------------------


# Version and commit (`lime_apt.build_info`, without Qt: the log of a start that failed before Qt
# and the session file record them too).
lime_version = build_info.lime_version
lime_commit = build_info.lime_commit

# The version of the export formats (issue #139): `export format` under [LIME] of every export's
# metadata -- the picture's parameters (PNG, SVG, PDF, `.txt`), the data and table CSV and the PLY
# surface. Its column names, section names and keys are frozen in `tests/reference/export_schema/`.
# A new key or column leaves it as it is; a renamed or removed one, or one whose unit or meaning
# changes, raises it by 1, with an entry under "Export format" in CHANGELOG.md (user guide, appendix C).
#
# Format 2 (issue #148): `y range` (`y range 2`) of an ion's or element's concentration is the plot's, in
# at.% (it was a fraction); the values of `Proxigram quantity` and `y` name the ion or element.
EXPORT_FORMAT = 2


def _plain(value):
    """`value` as JSON-serializable plain data (numpy scalars and tuples included)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _round_range(lo: float, hi: float) -> list[float]:
    return [float(f"{lo:.6g}"), float(f"{hi:.6g}")]


def _plot_section(entry: ExportablePlot) -> dict:
    """Shown axis ranges (data units) and color scales of the exported item."""
    out: dict = {"view": entry.view_title(), "plot": entry.title}
    if entry.is_gl:
        opts = entry.gl_view.opts
        center = opts.get("center")
        out["camera"] = {
            "azimuth [deg]": round(float(opts.get("azimuth", 0.0)), 3),
            "elevation [deg]": round(float(opts.get("elevation", 0.0)), 3),
            "distance": round(float(opts.get("distance", 0.0)), 6),
            "center": [round(float(v), 6) for v in (center.x(), center.y(), center.z())] if center is not None else None,
        }
        out["3D image"] = "the on-screen rendering of the 3D view"
    if entry.item is None:
        return out
    # The shown plots (stacked ones of which some are hidden, issue #148): the first one's ranges as
    # before, the y range of every further one numbered from 2.
    plots = [plot_item for plot_item in shown_plot_items(entry.item) if not isinstance(plot_item, pg.ColorBarItem)]
    for n, plot_item in enumerate(plots):
        view_box = plot_item.getViewBox()
        (x0, x1), (y0, y1) = view_box.viewRange()
        log_x = bool(plot_item.ctrl.logXCheck.isChecked())
        log_y = bool(plot_item.ctrl.logYCheck.isChecked())
        if log_x:
            x0, x1 = 10.0**x0, 10.0**x1
        if log_y:
            y0, y1 = 10.0**y0, 10.0**y1
        if n:
            out[f"y range {n + 1}"] = _round_range(y0, y1)
            out[f"y-axis log {n + 1}"] = log_y
            continue
        out["x range"] = _round_range(x0, x1)
        out["y range"] = _round_range(y0, y1)
        out["x-axis log"] = log_x
        out["y-axis log"] = log_y
    bars = [i for i in [entry.item, *_descendants(entry.item)] if isinstance(i, pg.ColorBarItem)]
    owner = entry.owner
    controls = owner.findChildren(ColorLevelsControl) if owner is not None else []
    for n, bar in enumerate(bars):
        suffix = "" if len(bars) == 1 else f" {n + 1}"
        control = next((c for c in controls if c.color_bar() is bar), None)
        if control is not None:
            # In data units, through the control that knows the bar's units (log10 on a count scale).
            out.update({f"{key}{suffix}": value for key, value in control.describe().items()})
        else:
            lo, hi = bar.levels()
            out[f"color scale{suffix}"] = "linear"
            out[f"color range{suffix}"] = _round_range(lo, hi)
        color_map = bar.colorMap()
        if color_map is not None and getattr(color_map, "name", None):
            out[f"colormap{suffix}"] = color_map.name
    return out


def source_sections(owner) -> tuple[dict, dict, dict]:
    """The [LIME], [Dataset] and [Range file] sections of an export's metadata, for a view `owner`
    (its `_dataset`): shared by the plot export, the data export, the table export and the PLY
    surface. [LIME] holds the version of the export formats (`EXPORT_FORMAT`)."""
    dataset = getattr(owner, "_dataset", None)
    lime = {
        "version": lime_version(),
        "commit": lime_commit(),
        "export format": EXPORT_FORMAT,
        "exported": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    dataset_section: dict = {}
    range_section: dict = {}
    if dataset is not None:
        source = getattr(dataset, "source", None)
        dataset_section["name"] = source.epos_name if source is not None else dataset.name
        if source is not None:
            dataset_section["size [bytes]"] = source.epos_size
            dataset_section["modified"] = source.epos_modified
        dataset_section["ions"] = int(dataset.n_ions)
        disabled = sorted(getattr(dataset, "disabled_species", ()) or ())
        if disabled:
            dataset_section["deselected species"] = disabled
        if source is not None and source.rrng_name is not None:
            range_section = {"name": source.rrng_name, "SHA-256": source.rrng_sha256}
        elif getattr(dataset, "ranges", None) is not None:
            range_section = {"name": "(loaded without a file name)"}
        else:
            range_section = {"name": "none"}
    return lime, dataset_section, range_section


def plot_metadata(
    entry: ExportablePlot,
    settings: ExportSettings,
    size_mm: tuple[float, float] | None = None,
    occupied_mm: tuple[float, float] | None = None,
    gl_image_dpi: float | None = None,
    has_legend: bool | None = None,
) -> dict[str, dict]:
    """Everything recorded with an export, by section (see the module docstring). `size_mm` is
    the size the export came out at, by default the size of `settings`; `occupied_mm` the area a
    3D figure or a plot with a square plot area occupies in it, if given. `has_legend`: whether
    the plot on screen has a legend, asked before the export hid it; by default asked now."""
    lime, dataset_section, range_section = source_sections(entry.owner)
    parameters = entry.parameters()
    width_mm, height_mm = size_mm if size_mm is not None else (settings.width_mm, settings.height_mm)
    export = {
        "format": settings.fmt,
        "width [mm]": round(width_mm, 2),
        "height [mm]": round(height_mm, 2),
    }
    if occupied_mm is not None:
        export["occupied width [mm]"] = round(occupied_mm[0], 2)
        export["occupied height [mm]"] = round(occupied_mm[1], 2)
    export |= {
        "line width [pt]": settings.line_width_pt,
        "font size [pt]": settings.font_size_pt,
        "font": export_font_family(settings.font_family),
        "style": "light background" if settings.style == LIGHT_STYLE else "as on screen",
    }
    if settings.fmt == PNG or entry.is_gl:
        export["resolution [dpi]"] = settings.dpi
    if has_legend if has_legend is not None else entry.has_legend:
        export["legend"] = "on" if settings.legend else "off"
    export["metadata file"] = "on" if settings.write_metadata_file else "off"
    if gl_image_dpi is not None:
        # The GL image is the on-screen rendering, cut to the sample: its own resolution on the
        # page, whatever the resolution set (which is that of the rest of a PNG).
        export["3D image resolution [dpi]"] = round(gl_image_dpi)
    return _plain(
        {
            "LIME": lime,
            "Plot": _plot_section(entry),
            "Dataset": dataset_section,
            "Range file": range_section,
            "Parameters": parameters,
            "Export": export,
        }
    )


def _text_value(value) -> str:
    if isinstance(value, str):
        return value.replace("\\", "\\\\").replace("\n", "\\n")
    return json.dumps(value, ensure_ascii=False)


def format_parameters_text(meta: dict[str, dict]) -> str:
    """`meta` as `key = value` lines under `[section]` headings. Strings stand as they are (a
    newline as `\\n`), everything else as JSON (`true`, `0.1`, `[0, 500]`)."""
    lines = ["# LIME plot parameters"]
    for section, values in meta.items():
        lines.append("")
        lines.append(f"[{section}]")
        if not values:
            lines.append("# (none)")
        for key, value in values.items():
            lines.append(f"{key} = {_text_value(value)}")
    return "\n".join(lines) + "\n"


# --- rendering ---------------------------------------------------------------------------------


def _descendants(item) -> list:
    out = []
    for child in item.childItems():
        out.append(child)
        out.extend(_descendants(child))
    return out


class _Changes:
    """Changes made to the plot for an export, each with its inverse; `undo` runs the inverses in
    reverse order, all of them even if one fails (the first failure is raised afterwards)."""

    def __init__(self) -> None:
        self._undo: list[Callable[[], None]] = []

    def add(self, undo: Callable[[], None]) -> None:
        self._undo.append(undo)

    def undo(self) -> None:
        error = None
        while self._undo:
            step = self._undo.pop()
            try:
                step()
            except Exception as exc:  # noqa: BLE001 - every inverse runs, the first error is raised
                if error is None:
                    error = exc
        if error is not None:
            raise error


def _font(size_pt: float, family: str) -> QFont:
    font = QFont(QApplication.font())
    font.setFamilies([family])
    font.setPixelSize(max(1, round(size_pt)))
    return font


def _scaled_pen(pen, factor: float) -> QPen:
    pen = QPen(pg.mkPen(pen))
    width = pen.widthF() or 1.0  # width 0 is a 1 px cosmetic line
    pen.setWidthF(width * factor)
    return pen


def _data_pen(pen, width: float) -> QPen:
    """`pen` for a data line in an export: exactly `width` device pixels wide (the line width
    set), whatever its width on screen; color, style and dashes as they are."""
    pen = QPen(pg.mkPen(pen))
    pen.setWidthF(width)
    return pen


def _is_data_curve(item: pg.PlotCurveItem) -> bool:
    """A curve of a `PlotDataItem` (what `plot()` draws) is data; a bare `PlotCurveItem` added to
    a plot is a drawing aid (grid, frame, marker, hatching)."""
    return isinstance(item.parentItem(), pg.PlotDataItem)


def _bar_half_widths(error_bars: pg.ErrorBarItem) -> np.ndarray | None:
    """Half the width of the bar each error bar stands on (a `BarGraphItem` in the same view box
    with a bar centered at the same x), NaN where there is none; None without bars."""
    view_box = error_bars.getViewBox()
    x = error_bars.opts.get("x")
    if view_box is None or x is None:
        return None
    x = np.atleast_1d(np.asarray(x, dtype=float))
    half = np.full(x.shape, np.nan)
    found = False
    for bars in view_box.addedItems:
        if not isinstance(bars, pg.BarGraphItem):
            continue
        opts = bars.opts
        x0, x1, width, center = opts.get("x0"), opts.get("x1"), opts.get("width"), opts.get("x")
        if center is not None and width is not None:
            centers, widths = np.broadcast_arrays(np.asarray(center, dtype=float), np.asarray(width, dtype=float))
        elif x0 is not None and x1 is not None:
            x0, x1 = np.broadcast_arrays(np.asarray(x0, dtype=float), np.asarray(x1, dtype=float))
            centers, widths = (x0 + x1) / 2, x1 - x0
        elif x0 is not None and width is not None:
            x0, width = np.broadcast_arrays(np.asarray(x0, dtype=float), np.asarray(width, dtype=float))
            centers, widths = x0 + width / 2, width
        else:
            continue
        centers, widths = np.atleast_1d(centers).ravel(), np.abs(np.atleast_1d(widths).ravel())
        for i, xi in enumerate(x):
            match = np.flatnonzero(np.isclose(centers, xi, rtol=0, atol=1e-9))
            if match.size:
                found = True
                half[i] = np.nanmin([half[i], widths[match].min() / 2])
    return half if found else None


# The width of a scatter marker in an export, as a fraction of the font size (issue #69): about as
# wide as a digit, whatever the screen size of the marker and the line width. It is the width of the
# symbol's outline (the middle of its edge line); the edge, as thick as the export's line width, adds
# half of that on each side.
MARKER_WIDTH_PER_FONT = 0.7
_MARKER_LIMIT = _plot_common.MARKER_LIMIT_KEY


def limit_export_marker_width(item: pg.ScatterPlotItem, data_width: float) -> None:
    """The markers of `item` stand for a width on the x axis (a triangle over a bar): in an
    export they are at most `data_width` (x axis units) wide, edge included."""
    item.__dict__[_MARKER_LIMIT] = data_width


def _export_scatter_paint(item: pg.ScatterPlotItem, body_device_px: float, edge_device_px: float, scale: float, data_width: float):
    """`item.paint` for an export of markers limited to `data_width` on the x axis: the symbol
    is `body_device_px` wide, or as wide as the width is on the page, less its edge."""
    original = type(item).paint.__get__(item)

    def paint(painter, *args):
        transform = painter.transform()
        limit = data_width * math.hypot(transform.m11(), transform.m12()) - edge_device_px
        item.opts["size"] = max(min(body_device_px, limit), 1.0) / scale
        original(painter, *args)

    return paint


def _export_error_bar_paint(item: pg.ErrorBarItem, bar_half_widths: np.ndarray | None):
    """`item.paint` for an export: the error bars as pyqtgraph draws them, but with flat line ends
    (not the pen's square or round ones, which stick out beyond the beam), each beam at most half
    as wide as the bar it stands on, and no beam on an error bar shorter than the line is wide
    (it would be a blot, not a bar)."""

    def paint(painter, *_args):
        opts = item.opts
        if opts.get("x") is None or opts.get("y") is None:
            return
        x = np.atleast_1d(np.asarray(opts["x"], dtype=float))
        y = np.atleast_1d(np.asarray(opts["y"], dtype=float))
        pen = QPen(pg.mkPen(opts["pen"] if opts["pen"] is not None else pg.getConfigOption("foreground")))
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        transform = painter.transform()
        scale_x = math.hypot(transform.m11(), transform.m12())
        scale_y = math.hypot(transform.m21(), transform.m22())
        pen_width = (pen.widthF() or 1.0) * (1.0 if pen.isCosmetic() else max(scale_x, scale_y))
        beam = np.broadcast_to(np.asarray(opts["beam"] if opts["beam"] is not None else 0.0, dtype=float), x.shape)
        # the beams of vertical error bars lie across the bars (horizontal ones keep theirs)
        vertical_beam = beam
        if bar_half_widths is not None:
            vertical_beam = np.where(np.isfinite(bar_half_widths), np.minimum(beam, bar_half_widths), beam)

        def ends(center, extent, low_key, high_key):
            full, low, high = opts[extent], opts[low_key], opts[high_key]
            if full is not None:
                half = np.broadcast_to(np.asarray(full, dtype=float), center.shape) / 2
                return center - half, center + half, True, True
            if low is None and high is None:
                return None
            a = center - np.broadcast_to(np.asarray(low, dtype=float), center.shape) if low is not None else center
            b = center + np.broadcast_to(np.asarray(high, dtype=float), center.shape) if high is not None else center
            return a, b, low is not None, high is not None

        path = QPainterPath()
        vertical = ends(y, "height", "bottom", "top")
        if vertical is not None:
            y1, y2, has_low, has_high = vertical
            path.addPath(pg.arrayToQPath(np.repeat(x, 2), np.column_stack([y1, y2]).ravel(), connect="pairs"))
            shown = (vertical_beam > 0) & (np.abs(y2 - y1) * scale_y >= pen_width)
            for yy, has in ((y1, has_low), (y2, has_high)):
                if has and shown.any():
                    half = vertical_beam[shown] / 2
                    xs = np.column_stack([x[shown] - half, x[shown] + half]).ravel()
                    path.addPath(pg.arrayToQPath(xs, np.repeat(yy[shown], 2), connect="pairs"))
        horizontal = ends(x, "width", "left", "right")
        if horizontal is not None:
            x1, x2, has_low, has_high = horizontal
            path.addPath(pg.arrayToQPath(np.column_stack([x1, x2]).ravel(), np.repeat(y, 2), connect="pairs"))
            shown = (beam > 0) & (np.abs(x2 - x1) * scale_x >= pen_width)
            for xx, has in ((x1, has_low), (x2, has_high)):
                if has and shown.any():
                    ys = np.column_stack([y[shown] - beam[shown] / 2, y[shown] + beam[shown] / 2]).ravel()
                    path.addPath(pg.arrayToQPath(np.repeat(xx[shown], 2), ys, connect="pairs"))
        painter.setPen(pen)
        painter.drawPath(path)

    return paint


def _alpha_channel(image: QImage) -> np.ndarray:
    """The alpha channel of an image as a (height, width) array."""
    image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.bytesPerLine() * image.height())
    pixels = raw.reshape(image.height(), image.bytesPerLine())[:, : image.width() * 4]
    return pixels.reshape(image.height(), image.width(), 4)[:, :, 3]  # BGRA in memory (little-endian)


def _is_visible_pen(pen) -> bool:
    return pen is not None and QPen(pg.mkPen(pen)).style() != Qt.PenStyle.NoPen


class _Restyle:
    """Applies the export's theme, fonts and line widths to one exported item (and records the
    inverses in `changes`). `font_family` is the family actually used (`export_font_family`)."""

    def __init__(
        self, changes: _Changes, font_pt: float, font_family: str, pen_factor: float, resolution_scale: float,
        line_width_pt: float = 1.0, px_per_pt: float = 1.0,
    ) -> None:  # fmt: skip
        self.line_width_pt = line_width_pt
        self.px_per_pt = px_per_pt
        self.changes = changes
        self.font_pt = font_pt
        self.font_family = font_family
        self.pen_factor = pen_factor
        self.resolution_scale = resolution_scale

    def hide(self, item) -> None:
        if item is None or not item.isVisible():
            return
        item.setVisible(False)
        self.changes.add(lambda item=item: item.setVisible(True))

    def freeze(self, root) -> None:
        """Before anything else: keep every ViewBox of `root` at the range it shows, and record
        what is undone last -- the layout of the set-back plot (axes and ViewBoxes where they
        were), then the ViewBoxes' range state. Before the theme, which may redraw a plot and set
        its range anew (a view's `_apply_theme`); `hold_ranges` puts the frozen ranges back after it."""
        self._frozen = []
        for item in [root, *_descendants(root)]:
            if isinstance(item, pg.ViewBox):
                self._frozen.append((item, _freeze_range(item, self.changes)))
        # The geometry once more, after the styles are set back: set back before them, it is cut
        # to the size limits the export's fonts gave the item (a color bar 88 instead of 91 wide).
        geometry = QRectF(root.geometry())
        self.changes.add(lambda root=root, geometry=geometry: (root.setGeometry(geometry), _activate_layouts(root)))

    def hold_ranges(self) -> None:
        for view_box, ranges in getattr(self, "_frozen", []):
            if shiboken6.isValid(view_box):
                _hold_range(view_box, ranges)

    def apply(self, root, hidden: list) -> None:
        font = _font(self.font_pt, self.font_family)
        items = [root, *_descendants(root)]
        for item in hidden:
            self.hide(item)
        for item in items:
            if isinstance(item, pg.InfiniteLine) and item.movable and isinstance(_ancestor_of_type(item, pg.ColorBarItem), pg.ColorBarItem):
                self.hide(item)  # the color bar's handles
            elif isinstance(item, QGraphicsItem) and item is getattr(_ancestor_of_type(item, pg.ViewBox), "_rbScaleBox", None):
                self.hide(item)  # not `rbScaleBox`: that property creates the box if there is none
        for item in items:
            self._style(item, font)
        for item in items:
            if hasattr(item, "setExportMode"):
                item.setExportMode(True, {"antialias": True, "resolutionScale": self.resolution_scale})
                self.changes.add(lambda item=item: item.setExportMode(False))
            if isinstance(item, pg.LegendItem) and item.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations:
                # A legend keeps its size in device pixels; in an export it must scale with the plot.
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
                self.changes.add(lambda item=item: item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True))

    def _style(self, item, font: QFont) -> None:
        changes = self.changes
        factor = self.pen_factor
        if isinstance(item, pg.AxisItem):
            old_font = item.style["tickFont"]
            old_tick_length = item.style["tickLength"]
            old_tick_alpha = item.style["tickAlpha"]
            old_pen, old_text_pen = QPen(item.pen()), QPen(item.textPen())
            old_label_style = dict(item.labelStyle)
            old_label_font = QFont(item.label.font())
            # The room an axis keeps for its tick labels: pyqtgraph only grows it while painting
            # (and shrinks it only by more than 10 px), so without this the axis would keep the
            # export's size until the next paint, and the ViewBox beside it its export width.
            old_room = (item.textWidth, item.textHeight, item.minimumWidth(), item.maximumWidth(), item.minimumHeight(), item.maximumHeight())
            # A category axis decides the turn of its names while painting, too (issue #58).
            old_labels = item.label_layout() if isinstance(item, _plot_common.CategoryAxisItem) else None
            # The axis' drawing as on screen (`_plot_common.style_axis`), told the export's line width.
            old_specs = item.__dict__.get("generateDrawSpecs")
            old_tick_style = item.__dict__.get("tick_style")

            def restore(
                item=item,
                old_font=old_font,
                old_tick_length=old_tick_length,
                old_tick_alpha=old_tick_alpha,
                old_pen=old_pen,
                old_text_pen=old_text_pen,
                old_label_style=old_label_style,
                old_label_font=old_label_font,
                old_room=old_room,
                old_labels=old_labels,
                old_specs=old_specs,
                old_tick_style=old_tick_style,
            ):
                for key, value in (("generateDrawSpecs", old_specs), ("tick_style", old_tick_style)):
                    if value is None:
                        item.__dict__.pop(key, None)
                    else:
                        item.__dict__[key] = value
                item.setStyle(tickFont=old_font, tickLength=old_tick_length, tickAlpha=old_tick_alpha)
                item.setPen(old_pen)
                item.setTextPen(old_text_pen)
                item.labelStyle = old_label_style
                item.label.setFont(old_label_font)
                item._updateLabel()
                item.textWidth, item.textHeight = old_room[0], old_room[1]
                item.setMinimumWidth(old_room[2])
                item.setMaximumWidth(old_room[3])
                item.setMinimumHeight(old_room[4])
                item.setMaximumHeight(old_room[5])
                if old_labels is not None:
                    item.set_label_layout(old_labels)

            changes.add(restore)
            item.setPen(_scaled_pen(old_pen, factor))
            item.setTextPen(old_text_pen)
            # Ticks outward and a closed corner as on screen (`_plot_common.style_axis`, issue #78),
            # at the export's line width: the screen pen's width times the line width set, in pt.
            # Every tick opaque in the axis color (pyqtgraph fades each finer level), a labeled
            # tick a full one, an unlabeled one half as long.
            _plot_common.style_axis(item)
            item.tick_style = {"width": (old_pen.widthF() or 1.0) * self.line_width_pt, "export": True}
            item.setStyle(tickFont=font, tickLength=abs(old_tick_length) or _plot_common.TICK_LENGTH, tickAlpha=255)
            item.labelStyle = {**item.labelStyle, "font-size": f"{font.pixelSize()}px"}
            item.label.setFont(font)  # the family; the label's HTML sets only the size
            item._updateLabel()
        elif isinstance(item, _plot_common.LegendSample):
            # A legend symbol: the marker the width the plot's markers have, the box the font's size.
            item.set_export(
                self.font_pt, MARKER_WIDTH_PER_FONT * self.font_pt * self.px_per_pt,
                self.line_width_pt * self.px_per_pt, self.resolution_scale,
            )  # fmt: skip
            changes.add(item.clear_export)
        elif isinstance(item, pg.LabelItem):
            old_opts, text, old_font = dict(item.opts), item.text, QFont(item.item.font())
            changes.add(
                lambda item=item, old_opts=old_opts, text=text, old_font=old_font: (
                    setattr(item, "opts", old_opts), item.item.setFont(old_font), item.setText(text)
                )
            )
            item.item.setFont(font)  # the family; the label's HTML sets only the size
            item.setText(text, size=f"{font.pixelSize()}px")
        elif isinstance(item, pg.TextItem):
            old = QFont(item.textItem.font())
            changes.add(lambda item=item, old=old: item.setFont(old))
            item.setFont(font)
        elif isinstance(item, pg.PlotCurveItem):
            # A data curve gets the line width set, its shadow keeps its proportion to the curve.
            data = _is_data_curve(item)
            screen_width = QPen(pg.mkPen(item.opts.get("pen"))).widthF() or 1.0
            curve_factor = factor / screen_width if data else factor
            for key in ("pen", "shadowPen"):
                pen = item.opts.get(key)
                if _is_visible_pen(pen):
                    old = QPen(pg.mkPen(pen))
                    changes.add(lambda item=item, key=key, old=old: _set_curve_pen(item, key, old))
                    _set_curve_pen(item, key, _scaled_pen(old, curve_factor))
        elif isinstance(item, pg.ScatterPlotItem):
            # The marker is 0.7 x the font size wide on the page (edge not included), its edge as thick as the export's
            # line width, whatever the screen size and the line width (issue #69). pyqtgraph draws a
            # symbol `size x resolutionScale` device pixels wide, and its pen in device pixels.
            pen = item.opts.get("pen")
            has_edge = _is_visible_pen(pen)
            edge_device_px = self.line_width_pt * self.px_per_pt if has_edge else 0.0
            body_device_px = MARKER_WIDTH_PER_FONT * self.font_pt * self.px_per_pt  # the symbol, edge not included
            old_size = item.opts["size"]
            changes.add(lambda item=item, old=old_size: item.setSize(old))
            item.setSize(body_device_px / self.resolution_scale)
            if has_edge:
                old = QPen(pg.mkPen(pen))
                changes.add(lambda item=item, old=old: item.setPen(old))
                export_pen = QPen(old)
                export_pen.setWidthF(edge_device_px)
                export_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                item.setPen(export_pen)
            data_width = item.__dict__.get(_MARKER_LIMIT)
            if data_width is not None:
                item.paint = _export_scatter_paint(item, body_device_px, edge_device_px, self.resolution_scale, data_width)
                changes.add(lambda item=item: item.__dict__.pop("paint", None))
        elif isinstance(item, pg.ErrorBarItem):
            pen = item.opts.get("pen")
            old = pen
            changes.add(lambda item=item, old=old: (item.opts.__setitem__("pen", old), item.update()))
            item.opts["pen"] = _data_pen(pen if pen is not None else pg.getConfigOption("foreground"), factor)
            # Flat ends, beams no wider than half the bar they stand on, none on a bar shorter
            # than the line is wide (`_export_error_bar_paint`).
            item.paint = _export_error_bar_paint(item, _bar_half_widths(item))
            changes.add(lambda item=item: (item.__dict__.pop("paint", None), item.update()))
            item.update()
        elif isinstance(item, pg.BarGraphItem):
            if item.opts.get("pens") is None:
                pen = item.opts.get("pen")
                pen = pen if pen is not None else pg.getConfigOption("foreground")
                if _is_visible_pen(pen):
                    old = item.opts.get("pen")
                    changes.add(lambda item=item, old=old: item.setOpts(pen=old))
                    export_pen = _data_pen(pen, factor)
                    export_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)  # sharp corners, not beveled
                    item.setOpts(pen=export_pen)
        elif isinstance(item, pg.InfiniteLine):
            old = QPen(item.pen)
            changes.add(lambda item=item, old=old: item.setPen(old))
            item.setPen(_scaled_pen(old, factor))
        elif isinstance(item, pg.ViewBox):
            border = item.border
            if _is_visible_pen(border):
                old = QPen(border)
                changes.add(lambda item=item, old=old: item.setBorder(old))
                item.setBorder(_scaled_pen(old, factor))
        elif (
            isinstance(item, (QAbstractGraphicsShapeItem, QGraphicsLineItem))
            and item.isVisible()
            and not getattr(item, "export_pen_fixed", False)
        ):
            # `export_pen_fixed`: a pen that is a size in the text's own units, not a line (the halo
            # of a Saxey track number, issue #103), keeps its width.
            pen = item.pen()
            if pen.style() != Qt.PenStyle.NoPen:
                old = QPen(pen)
                changes.add(lambda item=item, old=old: item.setPen(old))
                item.setPen(_scaled_pen(old, factor))


def _freeze_range(view_box: pg.ViewBox, changes: _Changes) -> list:
    """Keep `view_box` at the range it shows now for the export (the current zoom is exported, not
    an automatic range worked out anew for the export's size), and set back its whole range state
    afterwards: target range, automatic-range flags and a pending automatic update."""
    state = view_box.state
    saved_target = [list(r) for r in state["targetRange"]]
    saved_auto = list(state["autoRange"])
    saved_pending = view_box._autoRangeNeedsUpdate

    def restore(view_box=view_box):
        view_box.state["autoRange"] = list(saved_auto)
        view_box.state["targetRange"] = [list(r) for r in saved_target]
        view_box.updateViewRange()
        view_box._autoRangeNeedsUpdate = saved_pending

    changes.add(restore)
    # A locked aspect widens the range asked for to the ViewBox's shape on screen; the export's
    # ViewBox has a shape of its own (a square one, `_square_in_frame`), so it keeps the range asked
    # for and widens it to its own shape (issue #83: the co-evaporation matrix with the screen's
    # empty columns beside it). Unlocked, the range shown is the range asked for.
    locked = view_box.state["aspectLocked"] is not False
    (x0, x1), (y0, y1) = saved_target if locked else view_box.viewRange()
    ranges = [[x0, x1], [y0, y1]]
    _hold_range(view_box, ranges)
    return ranges


def _hold_range(view_box: pg.ViewBox, ranges: list) -> None:
    view_box.state["autoRange"] = [False, False]
    view_box.state["targetRange"] = [list(r) for r in ranges]
    view_box.updateViewRange()
    view_box._autoRangeNeedsUpdate = False


def _set_curve_pen(item: pg.PlotCurveItem, key: str, pen: QPen) -> None:
    if key == "pen":
        item.setPen(pen)
    else:
        item.setShadowPen(pen)


def _ancestor_of_type(item, cls):
    node = item.parentItem()
    while node is not None:
        if isinstance(node, cls):
            return node
        node = node.parentItem()
    return None


def _hide_siblings(item, changes: _Changes) -> None:
    """Hide everything in the scene beside `item` (and its ancestors), so a render of its
    rectangle shows it alone -- e.g. a profile plot that grows over its color bar neighbor."""
    node = item
    while node is not None:
        parent = node.parentItem()
        siblings = parent.childItems() if parent is not None else [i for i in node.scene().items() if i.parentItem() is None]
        for sibling in siblings:
            if sibling is not node and sibling.isVisible():
                sibling.setVisible(False)
                changes.add(lambda sibling=sibling: sibling.setVisible(True))
        node = parent


def _set_caption(item, caption: str, changes: _Changes) -> None:
    """Show `caption` as the title of `item` (a PlotItem) for the export, and set back its title."""
    if not caption or not isinstance(item, pg.PlotItem):
        return
    label = item.titleLabel
    old_text, old_visible = label.text, label.isVisible()
    changes.add(lambda: item.setTitle(old_text if old_visible else None))
    item.setTitle(caption)


# -- a legend clear of the data (issue #153) -------------------------------------------------------

LEGEND_MISFIT_WARNING = (
    "The legend does not fit into the plot area without covering data at this size: make the figure "
    "larger or the font smaller, or leave the legend out."
)
# The legend's text relative to the export's font, tried in turn where it fits nowhere at full size;
# never below `_LEGEND_MIN_FONT_PT`.
_LEGEND_FONT_STEPS = (1.0, 0.85, 0.7)
_LEGEND_MIN_FONT_PT = 6.0
_LEGEND_MARGIN = 10.0  # from the plot area's edges, where the view set none


def _keep_legends_clear(entry: ExportablePlot, font_pt: float, changes: _Changes) -> str:
    """Place every legend in the exported plot area (`pg.LegendItem` anchored in a ViewBox) where it
    lies whole inside the area and covers no data, and return `LEGEND_MISFIT_WARNING` if one fits
    nowhere ("" otherwise). A view that places its legend itself (`save_layout`: Multiplicity, Meta
    analysis) is left to it.

    The legend keeps the corner and offset the view gave it if it is clear there. Otherwise the other
    corners at the same offset, the same row first; then the same with its text at 85 % and 70 % of
    the export's font (at least 6 pt). What fits nowhere goes back to where it was, and the export
    says so. Before, a legend kept its corner at every size: at 120 x 90 mm the Detector distances'
    covered the histograms, below 90 mm it reached past the plot area and was cut off."""
    if entry._save_layout is not None:
        return ""
    misfit = False
    for legend in entry.legends():
        view_box = legend.parentItem()
        if isinstance(view_box, pg.ViewBox) and not _place_legend(legend, view_box, font_pt, changes):
            misfit = True
    return LEGEND_MISFIT_WARNING if misfit else ""


def _place_legend(legend, view_box, font_pt: float, changes: _Changes) -> bool:
    old = legend.opts["offset"]
    ox, oy = old if old is not None else (_LEGEND_MARGIN, _LEGEND_MARGIN)
    mx, my = abs(ox) or _LEGEND_MARGIN, abs(oy) or _LEGEND_MARGIN
    sx, sy = (1 if ox > 0 else -1), (1 if oy > 0 else -1)
    corners = [(sx * mx, sy * my), (-sx * mx, sy * my), (sx * mx, -sy * my), (-sx * mx, -sy * my)]
    labels = [(label, label.text) for _sample, label in legend.items]
    changes.add(lambda: legend.setOffset(old))
    area = view_box.sceneBoundingRect()

    def set_font(px: float) -> None:
        for label, text in labels:  # the label's state before the export is set back by `_Restyle`
            label.setText(text, size=f"{px:g}px")
        legend.updateSize()

    for step in _LEGEND_FONT_STEPS:
        px = round(font_pt * step, 1)
        if step < 1:
            if px < _LEGEND_MIN_FONT_PT:
                break
            set_font(px)
        for offset in corners:
            legend.setOffset(offset)
            rect = legend.sceneBoundingRect()
            if area.adjusted(-0.5, -0.5, 0.5, 0.5).contains(rect) and not _covers_data(rect, view_box, legend):
                return True
    set_font(round(font_pt, 1))
    legend.setOffset(old)
    return False


def _covers_data(rect: QRectF, view_box, legend) -> bool:
    """Whether the scene rectangle `rect` covers something `view_box` draws as data: a curve (its
    segments, a histogram's steps, the area it fills down to its fill level), a point of a scatter,
    a bar, an error bar, a filled band or an image. Markers (`InfiniteLine`, regions) and texts do
    not count."""
    for item in view_box.addedItems:
        for leaf in (item, *_descendants(item)):
            if leaf is legend or not leaf.isVisible():
                continue
            transform = leaf.sceneTransform()
            if isinstance(leaf, pg.PlotCurveItem):
                hit = _curve_covered(leaf, transform, rect)
            elif isinstance(leaf, pg.ScatterPlotItem):
                hit = _scatter_covered(leaf, transform, rect)
            elif isinstance(leaf, (pg.BarGraphItem, pg.FillBetweenItem)):
                hit = transform.map(leaf.shape()).intersects(rect)
            elif isinstance(leaf, pg.ErrorBarItem):
                hit = leaf.path is not None and transform.map(leaf.path).intersects(rect)
            elif isinstance(leaf, pg.ImageItem):
                hit = leaf.image is not None and transform.mapRect(leaf.boundingRect()).intersects(rect)
            else:
                hit = False
            if hit:
                return True
    return False


def _to_scene(transform, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        transform.m11() * x + transform.m21() * y + transform.dx(),
        transform.m12() * x + transform.m22() * y + transform.dy(),
    )


def _curve_covered(curve, transform, rect: QRectF) -> bool:
    x, y = curve.xData, curve.yData
    if x is None or y is None or not len(y):
        return False
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == len(y) + 1:  # a histogram: steps over the bins
        x, y = np.repeat(x, 2)[1:-1], np.repeat(y, 2)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if not len(x):
        return False
    pen = 1.0  # half a line's width and a little, in the plot's units (points in an export)
    r = rect.adjusted(-pen, -pen, pen, pen)
    sx, sy = _to_scene(transform, x, y)
    if np.any((sx >= r.left()) & (sx <= r.right()) & (sy >= r.top()) & (sy <= r.bottom())):
        return True
    if len(sx) > 1 and _segments_cross(sx[:-1], sy[:-1], sx[1:], sy[1:], r):
        return True
    level = curve.opts.get("fillLevel")
    if level is not None and curve.opts.get("brush") is not None and len(sx) > 1:
        # the filled area between the curve and its fill level
        fx, fy = _to_scene(transform, x, np.full_like(x, float(level)))
        lo = np.minimum.reduce([sy[:-1], sy[1:], fy[:-1], fy[1:]])
        hi = np.maximum.reduce([sy[:-1], sy[1:], fy[:-1], fy[1:]])
        left = np.minimum.reduce([sx[:-1], sx[1:], fx[:-1], fx[1:]])
        right = np.maximum.reduce([sx[:-1], sx[1:], fx[:-1], fx[1:]])
        if np.any((right > r.left()) & (left < r.right()) & (hi > r.top()) & (lo < r.bottom())):
            return True
    return False


def _segments_cross(x0, y0, x1, y1, rect: QRectF) -> bool:
    """Whether any segment (x0, y0)-(x1, y1) passes through `rect` (Liang-Barsky clipping)."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = np.zeros_like(x0), np.ones_like(x0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, x0 - rect.left()), (dx, rect.right() - x0), (-dy, y0 - rect.top()), (dy, rect.bottom() - y0)):
            ratio = q / p
            t0 = np.where(p < 0, np.maximum(t0, ratio), t0)
            t1 = np.where(p > 0, np.minimum(t1, ratio), t1)
            t0 = np.where((p == 0) & (q < 0), 2.0, t0)  # parallel to this edge and outside it
    return bool(np.any(t0 <= t1))


def _scatter_covered(scatter, transform, rect: QRectF) -> bool:
    data = scatter.data
    if data is None or not len(data):
        return False
    shown = data["visible"] if "visible" in data.dtype.names else np.ones(len(data), dtype=bool)
    size = np.where(data["size"] < 0, scatter.opts.get("size", 7), data["size"])
    half = 0.5 * float(np.max(size[shown])) if shown.any() else 0.0
    r = rect.adjusted(-half, -half, half, half)
    sx, sy = _to_scene(transform, np.asarray(data["x"], dtype=float), np.asarray(data["y"], dtype=float))
    return bool(np.any(shown & (sx >= r.left()) & (sx <= r.right()) & (sy >= r.top()) & (sy <= r.bottom())))


def _layout_shape(root) -> list:
    return [c.geometry().getRect() for c in [root, *_descendants(root)] if isinstance(c, QGraphicsWidget)]


def _activate_layouts(root) -> None:
    for item in [root, *_descendants(root)]:
        layout = item.layout() if callable(getattr(item, "layout", None)) else getattr(item, "layout", None)
        if layout is not None and hasattr(layout, "activate"):
            layout.invalidate()
            layout.activate()


def _settle(root) -> None:
    """Paint `root` into a scratch image and re-run its layouts until its geometry is stable
    (axes size themselves to their tick labels only while painting)."""
    scratch = QImage(8, 8, QImage.Format.Format_ARGB32)
    for _ in range(6):
        before = _layout_shape(root)
        painter = QPainter(scratch)
        try:
            root.scene().render(painter, QRectF(0, 0, 8, 8), root.sceneBoundingRect())
        finally:
            painter.end()
        _activate_layouts(root)
        if _layout_shape(root) == before:
            return


def _set_size(item, size_pt: QSizeF, changes: _Changes) -> None:
    old = QRectF(item.geometry())
    changes.add(lambda item=item, old=old: (item.setGeometry(old), _activate_layouts(item)))
    item.setGeometry(QRectF(old.topLeft(), size_pt))
    _activate_layouts(item)
    _settle(item)


_MAX_LAYOUT_ADAPTATIONS = 4  # passes of `ExportablePlot.after_layout` until the layout is stable
_MIN_SQUARE_PT = 20.0  # the smallest side of a square plot area in an export


def _category_axes(item) -> list:
    return [axis for axis in _descendants(item) if isinstance(axis, _plot_common.CategoryAxisItem) and axis.isVisible()]


def _figure_rect(item) -> QRectF:
    """What `item` draws, in its own coordinates: the rectangle of what is painted within its own
    rectangle and the names of a category axis that stick out beyond it (a turned name at the
    first tick reaches left of the axis). Empty strips inside the layout -- a color bar's box
    reaches beyond its labels, pyqtgraph keeps room for wider ones -- are left out, so the figure
    fills the page and is centered as it looks. Found by rendering into a transparent image."""
    region = QRectF(QPointF(0, 0), item.geometry().size())
    for axis in _category_axes(item):
        for polygon in axis.label_polygons:
            region = region.united(item.mapRectFromItem(axis, polygon.boundingRect()))
    oversample = 2.0
    image = QImage(
        max(1, math.ceil(region.width() * oversample)), max(1, math.ceil(region.height() * oversample)), QImage.Format.Format_ARGB32_Premultiplied
    )
    _set_device_dpi(image, _picture_dpi())
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        item.scene().render(painter, QRectF(0, 0, image.width(), image.height()), item.mapRectToScene(region))
    finally:
        painter.end()
    alpha = _alpha_channel(image)
    columns = np.flatnonzero(alpha.max(axis=0) > 0)
    rows = np.flatnonzero(alpha.max(axis=1) > 0)
    if not columns.size:
        return region
    return QRectF(
        region.left() + columns[0] / oversample, region.top() + rows[0] / oversample,
        (columns[-1] + 1 - columns[0]) / oversample, (rows[-1] + 1 - rows[0]) / oversample,
    )  # fmt: skip


@dataclass
class _SquareFit:
    """A plot with a square plot area fitted into the page: `source` the scene rectangle that is
    rendered onto the whole page, `occupied` the figure's rectangle on the page (pt)."""

    source: QRectF
    occupied: QRectF
    too_small: bool
    minimum: QSizeF | None = None  # too small: the smallest page (pt) the figure fits into at this font


def _square_in_frame(item, width_pt: float, height_pt: float, changes: _Changes, aspect: float = 1.0) -> _SquareFit:
    """Lay `item` out with a square ViewBox, as large as the page of `width_pt` x `height_pt`
    allows with everything around it (axes, names, color bar), and center the figure on the page.
    `aspect` other than 1: a ViewBox `aspect` times as wide as high instead (`side` is then its
    height), e.g. a side view on equal scales.

    What surrounds the ViewBox depends on its size: names below a matrix turn by 45 or 90 degrees
    where they no longer fit side by side, and take more height then. The side is therefore found
    by iteration, each step with the largest surround seen so far, so it only ever shrinks and the
    figure ends up inside the page. Issue #83: the height used to follow from the width, and the
    co-evaporation matrix, whose ViewBox kept the screen's aspect, did not settle."""
    view_box = _plot_items_of(item)[0].getViewBox()
    _set_size(item, QSizeF(width_pt, height_pt), changes)

    def lay_out(side: float) -> None:
        size = QSizeF(
            item.geometry().width() - view_box.width() + side * aspect, item.geometry().height() - view_box.height() + side
        )
        item.setGeometry(QRectF(item.geometry().topLeft(), size))
        _activate_layouts(item)
        _settle(item)

    def fits(side: float) -> bool:
        return abs(view_box.width() - side * aspect) < 0.05 and abs(view_box.height() - side) < 0.05

    around_w = around_h = 0.0
    side = _MIN_SQUARE_PT
    figure = _figure_rect(item)
    for _ in range(12):
        around_w = max(around_w, figure.width() - view_box.width())
        around_h = max(around_h, figure.height() - view_box.height())
        side = max(_MIN_SQUARE_PT, min((width_pt - around_w) / aspect, height_pt - around_h))
        square = fits(side)
        if square and figure.width() <= width_pt + 0.05 and figure.height() <= height_pt + 0.05:
            break
        lay_out(side)
        figure = _figure_rect(item)
    # Too small also where the names of a category axis overlap: the page has less than a line of
    # text per name beside the matrix (the screen keeps the matrix larger than that).
    too_small = (
        side <= _MIN_SQUARE_PT or figure.width() > width_pt + 0.05 or figure.height() > height_pt + 0.05
        or any(axis.names_overlap() for axis in _category_axes(item))
    )  # fmt: skip
    minimum = None
    if too_small:
        # The smallest page at this font: the figure laid out with the side at which the names
        # are a line apart (or the smallest side allowed), then set back to the fitted layout.
        fitted = QRectF(item.geometry())
        needed = max([_MIN_SQUARE_PT] + [axis.length_for_names() * 1.005 for axis in _category_axes(item)])
        for _ in range(6):
            lay_out(needed)
            if fits(needed):
                break
        least = _figure_rect(item)
        minimum = QSizeF(least.width(), least.height())
        item.setGeometry(fitted)
        _activate_layouts(item)
        _settle(item)
        figure = _figure_rect(item)
    left = (width_pt - figure.width()) / 2
    top = (height_pt - figure.height()) / 2
    origin = QPointF(left - figure.left(), top - figure.top())  # the item's top left on the page
    source = item.mapRectToScene(QRectF(-origin.x(), -origin.y(), width_pt, height_pt))
    return _SquareFit(source, QRectF(left, top, figure.width(), figure.height()), too_small, minimum)


@dataclass
class _Theme:
    changes: _Changes
    entry: ExportablePlot
    style: str

    def apply(self) -> None:
        wanted = _plot_common.LIGHT if self.style == LIGHT_STYLE else _plot_common.get_theme()
        if wanted == _plot_common.get_theme():
            return
        previous = _plot_common.override_theme(wanted)
        restyle = self.entry.restyle

        def undo(previous=previous, restyle=restyle):
            _plot_common.restore_theme(previous)
            restyle()

        self.changes.add(undo)
        restyle()


def _picture_dpi() -> int:
    return QPicture().logicalDpiX()


def _set_device_dpi(image: QImage, dpi: float) -> None:
    dpm = round(dpi / 0.0254)
    image.setDotsPerMeterX(dpm)
    image.setDotsPerMeterY(dpm)


@dataclass
class Rendered:
    """A finished export in memory: the file's bytes and the size it came out at."""

    data: bytes
    fmt: str
    width_mm: float
    height_mm: float
    pixels: tuple[int, int] | None = None  # PNG only
    meta: dict | None = None  # `describe`'s result, taken while the plot was restyled
    occupied_mm: tuple[float, float] | None = None  # 3D and square plots: the area the figure fills on the page
    gl_image_dpi: float | None = None  # 3D only: pixels of the cut GL image per inch of its width on the page
    too_small: bool = False  # 3D and square plots: the figure does not fit into the page even at its smallest
    min_size_mm: tuple[float, float] | None = None  # too small, square plots: the smallest page that fits at this font
    warning: str = ""  # what the view finds wrong with the figure at this size (`ExportablePlot.warning`)


def render_plot(
    entry: ExportablePlot,
    settings: ExportSettings,
    *,
    measure_only: bool = False,
    title: str = "",
    description: str = "",
    describe: Callable[[float, float, tuple[float, float] | None, float | None], dict] | None = None,
) -> Rendered:
    """Render `entry` with `settings` (see the module docstring); the plot on screen is the same
    afterwards, also if this raises. `measure_only`: only work out the size.

    `describe(width_mm, height_mm, occupied_mm, gl_image_dpi)` is called while the plot is
    restyled for the export, once its size is known (`occupied_mm`: the area a 3D figure fills,
    `gl_image_dpi` the resolution of its GL image on the page, else None): what it
    records (the parameters) is then what is exported, e.g. a colormap that follows the theme, not
    what the screen shows again afterwards."""
    if settings.fmt not in entry.formats:
        raise ValueError(f"{entry.title} cannot be exported as {settings.fmt.upper()}")
    changes = _Changes()
    painter = None
    try:
        device_dpi = settings.dpi if settings.fmt == PNG else _picture_dpi()
        px_per_pt = device_dpi / PT_PER_INCH
        # Symbols drawn in pixels (scatter markers) are 0.7 x the font size wide, whatever their
        # size on screen (`_Restyle._style`); pyqtgraph multiplies their size by `resolution_scale`.
        restyle = _Restyle(
            changes, settings.font_size_pt, export_font_family(settings.font_family),
            settings.line_width_pt * px_per_pt, settings.line_width_pt * px_per_pt,
            settings.line_width_pt, px_per_pt,
        )  # fmt: skip
        restore_layout = entry.save_layout()
        if restore_layout is not None:
            changes.add(restore_layout)  # first in, so it runs last: sizes, fonts and ranges are back
        if entry.item is not None:
            restyle.freeze(entry.item)
        _Theme(changes, entry, settings.style).apply()
        restyle.hold_ranges()
        width_pt = settings.width_mm / MM_PER_INCH * PT_PER_INCH
        height_pt = settings.height_mm / MM_PER_INCH * PT_PER_INCH
        background = QColor(*_plot_common.theme_color("background"))

        occupied_mm = gl_image_dpi = min_size_mm = None
        too_small = False
        source = None
        if entry.is_gl:
            layout = _GLLayout(entry, restyle, changes, width_pt, height_pt, settings.line_width_pt)
            occupied_mm = (layout.occupied.width() / PT_PER_INCH * MM_PER_INCH, layout.occupied.height() / PT_PER_INCH * MM_PER_INCH)
            gl_image_dpi, too_small = layout.image_dpi, layout.too_small
        else:
            item = entry.item
            _hide_siblings(item, changes)
            if settings.legend:
                _set_caption(item, entry.caption(), changes)
            restyle.apply(item, entry.hidden_items() + ([] if settings.legend else entry.legends()))
            if entry.square:
                fit = _square_in_frame(item, width_pt, height_pt, changes, entry.view_box_aspect())
                # what depends on the size in pixels (the Saxey view's track labels) adapts here too
                for _ in range(_MAX_LAYOUT_ADAPTATIONS):
                    if not entry.after_layout():
                        break
                    _activate_layouts(item)
                    _settle(item)
                source, too_small = fit.source, fit.too_small
                occupied_mm = (fit.occupied.width() / PT_PER_INCH * MM_PER_INCH, fit.occupied.height() / PT_PER_INCH * MM_PER_INCH)
                if fit.minimum is not None:
                    min_size_mm = (fit.minimum.width() / PT_PER_INCH * MM_PER_INCH, fit.minimum.height() / PT_PER_INCH * MM_PER_INCH)
            else:
                page = QSizeF(width_pt, height_pt)
                _set_size(item, page, changes)
                for _ in range(_MAX_LAYOUT_ADAPTATIONS):
                    changed = entry.after_layout()
                    # What the view laid out before (a room with a fixed size) may have kept the item
                    # larger than the page, which would shrink the whole figure: the page's size again.
                    before = item.geometry().size()
                    item.setGeometry(QRectF(item.geometry().topLeft(), page))
                    if not changed and item.geometry().size() == before:
                        break
                    _activate_layouts(item)
                    _settle(item)
                source = item.sceneBoundingRect()

        warning = entry.warning()
        if not entry.is_gl and settings.legend:
            legend_warning = _keep_legends_clear(entry, settings.font_size_pt, changes)
            warning = " ".join(text for text in (warning, legend_warning) if text)
        width_mm = width_pt / PT_PER_INCH * MM_PER_INCH
        height_mm = height_pt / PT_PER_INCH * MM_PER_INCH
        meta = describe(width_mm, height_mm, occupied_mm, gl_image_dpi) if describe is not None else None
        if measure_only:
            return Rendered(
                b"", settings.fmt, width_mm, height_mm, meta=meta, occupied_mm=occupied_mm,
                gl_image_dpi=gl_image_dpi, too_small=too_small, min_size_mm=min_size_mm, warning=warning,
            )  # fmt: skip

        w_dev = width_pt * px_per_pt
        h_dev = height_pt * px_per_pt
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        pixels = None
        if settings.fmt == PNG:
            pixels = (max(1, round(w_dev)), max(1, round(h_dev)))
            device = QImage(*pixels, QImage.Format.Format_ARGB32)
            _set_device_dpi(device, _picture_dpi())
            device.fill(background)
            target = QRectF(0, 0, *pixels)
        elif settings.fmt == SVG:
            device = QSvgGenerator()
            device.setOutputDevice(buffer)
            device.setResolution(device_dpi)
            device.setSize(QSize(max(1, round(w_dev)), max(1, round(h_dev))))
            device.setViewBox(QRectF(0, 0, w_dev, h_dev))
            device.setTitle(title)
            device.setDescription(description)
            target = QRectF(0, 0, w_dev, h_dev)
        else:
            device = QPdfWriter(buffer)
            device.setResolution(device_dpi)
            page = QPageSize(QSizeF(width_mm, height_mm), QPageSize.Unit.Millimeter, "", QPageSize.SizeMatchPolicy.ExactMatch)
            device.setPageLayout(QPageLayout(page, QPageLayout.Orientation.Portrait, QMarginsF(0, 0, 0, 0)))
            device.setTitle(title)
            device.setCreator(f"LIME {lime_version()}")
            target = QRectF(0, 0, w_dev, h_dev)

        painter = QPainter(device)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        # Without it Qt's PDF engine embeds an image as JPEG whenever that is smaller: lossy, the
        # colors of a map -- the data it shows -- altered (seen on the field map: empty bins in
        # several grays). SVG embeds PNG either way.
        painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering, True)
        # The base font: an SVG names it on every group, also where no text is drawn.
        painter.setFont(_font(settings.font_size_pt, restyle.font_family))
        if settings.fmt != PNG:
            painter.fillRect(target, background)
        if entry.is_gl:
            layout.paint(painter, px_per_pt)
        else:
            entry.item.scene().render(painter, target, source)
        painter.end()
        painter = None

        if settings.fmt == PNG:
            _set_device_dpi(device, settings.dpi)
            device.save(buffer, "PNG")
        buffer.close()
        return Rendered(
            bytes(buffer.data()), settings.fmt, width_mm, height_mm, pixels, meta, occupied_mm, gl_image_dpi,
            too_small, min_size_mm, warning,
        )  # fmt: skip
    finally:
        if painter is not None and painter.isActive():
            painter.end()
        changes.undo()


def render_preview(entry: ExportablePlot, settings: ExportSettings, max_size: QSize) -> tuple[QImage, Rendered]:
    """A PNG rendering of `entry` as `settings` would export it, at a resolution that fits into
    `max_size` (same layout in pt, so the same picture at a lower DPI), and its size."""
    probe = ExportSettings(**{**asdict(settings), "fmt": PNG})
    size = render_plot(entry, probe, measure_only=True)
    width_in = size.width_mm / MM_PER_INCH
    height_in = size.height_mm / MM_PER_INCH
    dpi = max(10, int(min(max_size.width() / width_in, max_size.height() / height_in)))
    probe.dpi = dpi
    rendered = render_plot(entry, probe)
    image = QImage.fromData(rendered.data, "PNG")
    return image, size


# --- 3D views ----------------------------------------------------------------------------------


class _GLLayout:
    """A 3D view's figure: the GL image, cut to its content, with the axis cross and the overlays
    the view puts on it (labels, scale bar), and the color bar on the right, as high as the image.
    The figure is fitted into the page (width x height, pt) without distortion -- as wide as the
    page allows, narrower where the height binds -- and centered on it; `occupied` is the area it
    fills (pt, on the page).

    The axis cross is part of the GL image (rods in the scene, issue #67), so the sample hides it
    where it lies in front of it; the view draws the rods as thick as the export's line width at
    the export's scale (`ExportablePlot.set_line_width`), and the image is read back again with
    them. (The cross used to be drawn over the image, also over the sample.) Each axis label
    (`ExportablePlot.axis_lines` gives the axes' ends) stands beyond its axis's end, along the
    axis, and is moved further out while it would cover the sample (by at most a third of the
    view; if that is not enough it stays at the end); labels are placed after the cut is known,
    and the cut always takes them in. The image is cut to the bounding box of everything that is
    not background -- the volume, the axes, the labels, the scale bar -- plus a margin of half a
    line of text. The color bar is
    drawn at scale 1, at the width its labels need, so that its text has the export's font size
    like every other plot (it used to be squeezed into a fixed width: 9 pt came out at 6 pt).

    The scale bar (`ExportablePlot.scale_bar`) is not taken from the view either, where it sits in
    the bottom-left corner: it is placed under the sample, left-aligned with it, half a line
    below it, with its label above it, a quarter of a line of the font clear of the bar (issue
    #66). The cut takes in bar and label, and grows by as much on the opposite side as they add,
    so the sample stays where it is without the bar (the cut used to reach the view's corner,
    which pushed the sample out of the middle, and the label was drawn on the bar).
    """

    def __init__(
        self, entry: ExportablePlot, restyle: _Restyle, changes: _Changes, width_pt: float, height_pt: float, line_width_pt: float = 1.0
    ) -> None:
        self.entry = entry
        self.line_width_pt = line_width_pt
        self.scale_bar_spec = entry.scale_bar()
        self.scale_bar_stroke_pt = 2.0 * line_width_pt
        self.scale_bar = None  # (bar as a line on the page, label rectangle on the page), see `_place`
        self.font_pt = restyle.font_pt
        self.font_family = restyle.font_family
        self.pen_factor = restyle.pen_factor
        gl_view = entry.gl_view
        if gl_view.width() <= 0 or gl_view.height() <= 0 or not gl_view.isVisible():
            raise RuntimeError("The 3D view is not on screen; show it before exporting.")
        lines = entry.axis_lines()
        self.background = QColor(*_plot_common.theme_color("background"))
        self._read_back(gl_view)
        self.widget_size = (gl_view.width(), gl_view.height())
        self.ratio = self.image.width() / self.widget_size[0]  # image pixels per widget pixel
        labelled = [line.label for line in lines]
        self.overlays = [w for w in entry.overlays() if w.isVisible() and not any(w is label for label in labelled)]
        self.metrics = QFontMetricsF(_font(self.font_pt, self.font_family))
        self.color_bar = entry.item
        self.gap = 0.0 if self.color_bar is None else 4.0
        # Half a line of room above and below the bar: its end labels stand centered on its ends.
        self.pad = 0.0 if self.color_bar is None else 0.7 * self.font_pt
        bar_width = 0.0
        if self.color_bar is not None:
            _hide_siblings(self.color_bar, changes)
            restyle.apply(self.color_bar, [])
            bar_width = self._fit_bar(100.0, changes)
        # The image's width: the page's less the bar's, or the widest at which the figure is not
        # higher than the page. The height is far from proportional to the width (the labels
        # have a fixed size in pt: at a small scale they widen the cut, measured 1.4 against 2.9
        # times the width for one sample), so the widest fitting width is bisected.
        def lay_out(gl_width: float) -> tuple[float, float]:
            """Lay the figure out with an image `gl_width` pt wide; its width and height (pt).
            The bar's box reaches beyond its labels (pyqtgraph keeps room for wider ones); that
            empty strip (`trim`) is left out, so the figure is centered as it looks."""
            self._place(lines, gl_width)
            bar = 0.0
            self.trim = 0.0
            if self.color_bar is not None:
                bar = self.gap + self._fit_bar(self.gl_rect.height() - 2 * self.pad, changes)
                self.trim = self._bar_trailing_space()
            return gl_width + bar - self.trim, max(self.gl_rect.height(), self._bar_height())

        def fit() -> tuple[float, float]:
            """Lay the figure out as wide as the page allows, narrower where the height binds."""
            widest = max(20.0, width_pt - bar_width - self.gap)
            for _ in range(6):  # the bar's width (and its empty strip) follows its height
                figure_width, figure_height = lay_out(widest)
                if abs(figure_width - width_pt) <= 0.01 or (widest <= 20.0 and figure_width > width_pt):
                    break
                widest = max(20.0, widest + (width_pt - figure_width))
            if figure_height > height_pt and widest > 20.0:
                low, high = 20.0, widest
                while high - low > 0.05:
                    middle = (low + high) / 2
                    if lay_out(middle)[1] <= height_pt:
                        low = middle
                    else:
                        high = middle
                figure_width, figure_height = lay_out(low)
            return figure_width, figure_height

        figure_width, figure_height = fit()
        if lines and entry.sets_line_width:
            # The rods' thickness at the export's scale, then the image read back with them and the
            # figure laid out again (the scale moves a little with the image; twice more at most).
            applied = None
            for _ in range(3):
                wanted = self.line_width_pt / self.scale  # pixels of the view
                if applied is not None and abs(wanted - applied) <= 0.02 * applied:
                    break
                if applied is None:
                    changes.add(lambda entry=entry: entry.set_line_width(None))
                entry.set_line_width(wanted)
                applied = wanted
                self._read_back(gl_view)
                figure_width, figure_height = fit()
        self.too_small = figure_width > width_pt + 0.01 or figure_height > height_pt + 0.01
        self.width_pt, self.height_pt = width_pt, height_pt
        gl_height = self.gl_rect.height()
        self.occupied = QRectF((width_pt - figure_width) / 2, (height_pt - figure_height) / 2, figure_width, figure_height)
        self.gl_rect.moveTo(self.occupied.left(), self.occupied.top() + (figure_height - gl_height) / 2)
        if self.color_bar is not None:
            # The bar's rectangle and the room above and below it (its siblings are hidden),
            # drawn at its own size: scale 1, the export's font size.
            self.bar_source = self.color_bar.sceneBoundingRect().adjusted(0, -self.pad, -self.trim, self.pad)
            top = self.occupied.top() + (figure_height - self.bar_source.height()) / 2
            self.bar_rect = QRectF(self.gl_rect.right() + self.gap, top, self.bar_source.width(), self.bar_source.height())
        # pixels of the cut GL image per inch of the width it has on the page
        self.image_dpi = self.crop.width() * self.ratio / (self.gl_rect.width() / PT_PER_INCH)
        self.axis_lines = [(QLineF(self._to_page(line.start), self._to_page(line.end)), line.color) for line in lines]
        self.axis_labels = [(text, self._to_page_rect(box)) for text, box in self._labels]
        if self._scale_bar_boxes is not None:
            bar, text = self._scale_bar_boxes
            y = bar.center().y()
            self.scale_bar = (QLineF(self._to_page(QPointF(bar.left(), y)), self._to_page(QPointF(bar.right(), y))), self._to_page_rect(text))

    def _read_back(self, gl_view) -> None:
        """Read the GL image back (`image`) and find what in it is not background (`mask`)."""
        self.image = gl_view.grabFramebuffer()
        if self.image.isNull():
            raise RuntimeError("The 3D view could not be read back.")
        self.mask = _content_mask(self.image, self.background)

    def _bar_trailing_space(self) -> float:
        """The empty strip (pt) right of what the color bar draws, within its box: the bar is
        rendered once into a transparent image and its rightmost painted column found."""
        source = self.color_bar.sceneBoundingRect()
        oversample = 4.0
        image = QImage(
            max(1, math.ceil(source.width() * oversample)),
            max(1, math.ceil(source.height() * oversample)),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        _set_device_dpi(image, _picture_dpi())
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            self.color_bar.scene().render(painter, QRectF(0, 0, image.width(), image.height()), source)
        finally:
            painter.end()
        painted = np.flatnonzero(_alpha_channel(image).max(axis=0) > 0)
        if not painted.size:
            return 0.0
        content = (painted[-1] + 1) / oversample + 0.25 * self.font_pt  # a little room after the text
        return max(0.0, source.width() - content)

    def _bar_height(self) -> float:
        """The color bar's height with the room above and below it (pt), 0 without a bar."""
        return 0.0 if self.color_bar is None else self.color_bar.geometry().height() + 2 * self.pad

    def _fit_bar(self, height_pt: float, changes: _Changes) -> float:
        """Lay the color bar out at `height_pt` and as narrow as it goes (Qt keeps a widget at its
        minimum width, which the axis sets from its labels); returns its width."""
        _set_size(self.color_bar, QSizeF(1.0, max(20.0, height_pt)), changes)
        return self.color_bar.geometry().width()

    def _text_size(self, text: str) -> QSizeF:
        return self.metrics.boundingRect(text).size()

    def _place(self, lines: list[GLAxisLine], gl_width: float) -> None:
        """Work out the cut (`crop`, widget pixels), the scale (`scale`, pt per widget pixel) and
        the label boxes (`_labels`, widget pixels) for an image `gl_width` pt wide."""
        widget_rect = QRectF(0, 0, *self.widget_size)
        content = _mask_bounds(self.mask)
        if content is not None:
            r = self.ratio
            content = QRectF(content.x() / r, content.y() / r, content.width() / r, content.height() / r)
        base = content
        for line in lines:
            span = QRectF(line.start, line.end).normalized()
            base = span if base is None else base.united(span)
        if base is None or base.width() < 1 or base.height() < 1:
            base = widget_rect
        center = (content if content is not None else base).center()
        scale = gl_width / base.width()
        for _ in range(6):
            labels = [(line.label.text(), self._label_box(line, scale, center)) for line in lines]
            crop = QRectF(base)
            for _text, box in labels:
                crop = crop.united(box)
            for widget in self.overlays:
                crop = crop.united(self._overlay_box(widget, scale))
            margin = 0.5 * self.font_pt / scale
            crop.adjust(-margin, -margin, margin, margin)
            bar_boxes = self._scale_bar_place(content if content is not None else base, scale)
            if bar_boxes is not None:
                crop = _grown_symmetrically(crop, [box.adjusted(-margin, -margin, margin, margin) for box in bar_boxes])
            new_scale = gl_width / crop.width()
            converged = abs(new_scale - scale) <= 1e-4 * scale
            scale = new_scale
            if converged:
                break
        self.crop, self.scale, self._labels, self._scale_bar_boxes = crop, scale, labels, bar_boxes
        self.gl_rect = QRectF(0, 0, gl_width, crop.height() * scale)

    def _scale_bar_place(self, sample: QRectF, scale: float) -> tuple[QRectF, QRectF] | None:
        """The scale bar's stroke and its label (widget pixels) at `scale`: under `sample`,
        left-aligned with it; the label centered over the bar (left-aligned with it where wider).
        None without a scale bar."""
        spec = self.scale_bar_spec
        if spec is None or spec.length <= 0:
            return None
        text = self._text_size(spec.text)
        line_height = self.metrics.height()
        label_top = sample.bottom() + 0.5 * self.font_pt / scale
        label_bottom = label_top + line_height / scale
        stroke = self.scale_bar_stroke_pt / scale
        bar_top = label_bottom + 0.25 * line_height / scale
        bar = QRectF(sample.left(), bar_top, spec.length, stroke)
        text_width = text.width() / scale
        text_left = max(bar.left(), bar.center().x() - text_width / 2)
        return bar, QRectF(text_left, label_top, text_width, line_height / scale)

    def _label_box(self, line: GLAxisLine, scale: float, center: QPointF) -> QRectF:
        """The box of `line`'s label (widget pixels): beyond the axis's end along the axis, moved
        further out while it covers the sample."""
        size = self._text_size(line.label.text())
        w, h = size.width() / scale, size.height() / scale
        dx, dy = line.end.x() - line.start.x(), line.end.y() - line.start.y()
        length = math.hypot(dx, dy)
        if length < 1.0:  # the axis points at the camera: away from the sample's middle
            dx, dy = line.end.x() - center.x(), line.end.y() - center.y()
            length = math.hypot(dx, dy)
        if length < 1.0:
            dx, dy, length = 0.0, -1.0, 1.0
        dx, dy = dx / length, dy / length
        reach = 0.3 * self.font_pt / scale + abs(dx) * w / 2 + abs(dy) * h / 2
        first = QPointF(line.end.x() + dx * reach, line.end.y() + dy * reach)
        step = max(1.0, h / 4)
        limit = max(self.widget_size) / 3
        position, moved = QPointF(first), 0.0
        while self._covers_sample(_box_at(position, w, h)) and moved < limit:
            position = QPointF(position.x() + dx * step, position.y() + dy * step)
            moved += step
        if self._covers_sample(_box_at(position, w, h)):
            position = first
        return _box_at(position, w, h)

    def _covers_sample(self, box: QRectF) -> bool:
        """Whether more than 1 % of `box` (widget pixels) is not background in the GL image."""
        height, width = self.mask.shape
        x0, y0 = max(0, int(box.left() * self.ratio)), max(0, int(box.top() * self.ratio))
        x1 = min(width, math.ceil(box.right() * self.ratio))
        y1 = min(height, math.ceil(box.bottom() * self.ratio))
        if x1 <= x0 or y1 <= y0:
            return False
        return float(self.mask[y0:y1, x0:x1].sum()) > 0.01 * box.width() * box.height() * self.ratio * self.ratio

    def _overlay_box(self, widget: QWidget, scale: float) -> QRectF:
        geometry = QRectF(widget.geometry())
        text = _overlay_text(widget)
        if not text:
            return geometry
        size = self._text_size(text)
        return _box_at(geometry.center(), size.width() / scale, size.height() / scale)

    def _to_page(self, point: QPointF) -> QPointF:
        return QPointF(
            self.gl_rect.left() + (point.x() - self.crop.left()) * self.scale,
            self.gl_rect.top() + (point.y() - self.crop.top()) * self.scale,
        )

    def _to_page_rect(self, rect: QRectF) -> QRectF:
        return QRectF(self._to_page(rect.topLeft()), self._to_page(rect.bottomRight()))

    def page_to_image(self, rect: QRectF) -> QRectF:
        """`rect` on the page (pt) in pixels of `image`."""

        def image_point(point: QPointF) -> QPointF:
            x = (point.x() - self.gl_rect.left()) / self.scale + self.crop.left()
            y = (point.y() - self.gl_rect.top()) / self.scale + self.crop.top()
            return QPointF(x * self.ratio, y * self.ratio)

        return QRectF(image_point(rect.topLeft()), image_point(rect.bottomRight()))

    def paint(self, painter: QPainter, px_per_pt: float) -> None:
        painter.save()
        painter.scale(px_per_pt, px_per_pt)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        shown = self.crop.intersected(QRectF(0, 0, *self.widget_size))  # the cut can reach past the view
        if not shown.isEmpty():
            r = self.ratio
            source = QRectF(shown.x() * r, shown.y() * r, shown.width() * r, shown.height() * r)
            painter.drawImage(self._to_page_rect(shown), self.image, source)
        foreground = QColor(*_plot_common.theme_color("foreground"))
        painter.setFont(_font(self.font_pt, self.font_family))
        painter.setPen(foreground)
        for text, rect in self.axis_labels:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        for widget in self.overlays:
            text = _overlay_text(widget)
            if text:
                painter.setPen(foreground)
                painter.drawText(self._to_page_rect(self._overlay_box(widget, self.scale)), Qt.AlignmentFlag.AlignCenter, text)
            else:  # a line, e.g. the scale bar
                pen = QPen(foreground)
                pen.setCosmetic(True)
                pen.setWidthF(2.0 * self.pen_factor)
                painter.setPen(pen)
                geometry = QRectF(widget.geometry())
                y = geometry.center().y()
                painter.drawLine(self._to_page(QPointF(geometry.left(), y)), self._to_page(QPointF(geometry.right(), y)))
        if self.scale_bar is not None:
            line, text_rect = self.scale_bar
            pen = QPen(foreground)
            pen.setWidthF(self.scale_bar_stroke_pt)  # in pt: the painter is scaled to pt
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            painter.drawLine(line)
            painter.setPen(foreground)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.scale_bar_spec.text)
        painter.restore()
        if self.color_bar is not None:
            painter.save()
            painter.scale(px_per_pt, px_per_pt)
            self.color_bar.scene().render(painter, self.bar_rect, self.bar_source)
            painter.restore()


def _grown_symmetrically(rect: QRectF, boxes: list[QRectF]) -> QRectF:
    """`rect` united with `boxes`, and grown on each side by as much as the opposite side grew, so
    that its center stays where it was."""
    united = QRectF(rect)
    for box in boxes:
        united = united.united(box)
    dx = max(rect.left() - united.left(), united.right() - rect.right())
    dy = max(rect.top() - united.top(), united.bottom() - rect.bottom())
    return rect.adjusted(-dx, -dy, dx, dy)


def _overlay_text(widget: QWidget) -> str:
    return widget.text() if hasattr(widget, "text") and callable(widget.text) else ""


def _box_at(center: QPointF, width: float, height: float) -> QRectF:
    return QRectF(center.x() - width / 2, center.y() - height / 2, width, height)


def _content_mask(image: QImage, background: QColor) -> np.ndarray:
    """Where `image` is not `background` (more than 12 of 255 off in a channel), as a boolean
    array (rows, columns)."""
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height = rgb.width(), rgb.height()
    data = np.frombuffer(rgb.constBits(), dtype=np.uint8, count=rgb.sizeInBytes())
    pixels = data.reshape(height, rgb.bytesPerLine())[:, : 3 * width].reshape(height, width, 3)
    reference = np.array([background.red(), background.green(), background.blue()], dtype=np.int16)
    return np.abs(pixels.astype(np.int16) - reference).max(axis=2) > 12


def _mask_bounds(mask: np.ndarray) -> QRectF | None:
    """The bounding box of the True pixels of `mask` (pixels), or None."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return QRectF(float(cols[0]), float(rows[0]), float(cols[-1] - cols[0] + 1), float(rows[-1] - rows[0] + 1))


# --- writing -----------------------------------------------------------------------------------


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    import struct
    import zlib

    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png_with_text(data: bytes, keyword: str, text: str) -> bytes:
    """`data` (a PNG) with an uncompressed iTXt chunk `keyword` = `text` (UTF-8) after IHDR."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    ihdr_end = 8 + 4 + 4 + int.from_bytes(data[8:12], "big") + 4
    payload = keyword.encode("latin-1") + b"\x00" + b"\x00\x00" + b"\x00" + b"\x00" + text.encode("utf-8")
    return data[:ihdr_end] + _png_chunk(b"iTXt", payload) + data[ihdr_end:]


_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_matrix(transform: str | None):
    if not transform:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    m = re.fullmatch(r"\s*matrix\(([^)]*)\)\s*", transform)
    if m is None:
        return None
    values = [float(v) for v in _NUMBER.findall(m.group(1))]
    return tuple(values) if len(values) == 6 else None


def _multiply(m1, m2):
    """m1 · m2 for SVG matrices (a, b, c, d, e, f)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _invert(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    if det == 0 or not math.isfinite(det):
        return None
    return (d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det)


def _apply(m, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") if v != 0 else "0"


def _map_points(m, text: str) -> str:
    numbers = [float(v) for v in _NUMBER.findall(text)]
    pairs = [_apply(m, numbers[i], numbers[i + 1]) for i in range(0, len(numbers) - 1, 2)]
    return " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in pairs)


def _map_path(m, d: str) -> str | None:
    """Path data `d` with every point mapped by `m`; None for a command it cannot map (relative
    or arc commands -- Qt writes absolute M, L, C, Q and Z only)."""
    out = []
    for command, args in re.findall(r"([A-Za-z])([^A-Za-z]*)", d):
        if command in "Zz":
            out.append("Z")
            continue
        if command not in "MLCQ":
            return None
        numbers = [float(v) for v in _NUMBER.findall(args)]
        if len(numbers) % 2:
            return None
        points = [_apply(m, numbers[i], numbers[i + 1]) for i in range(0, len(numbers), 2)]
        out.append(command + " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in points))
    return " ".join(out)


def _bake(element: ET.Element, m) -> bool:
    tag = element.tag.split("}")[-1]
    if tag == "path":
        mapped = _map_path(m, element.get("d", ""))
        if mapped is None:
            return False
        element.set("d", mapped)
    elif tag in ("polyline", "polygon"):
        element.set("points", _map_points(m, element.get("points", "")))
    elif tag == "line":
        x1, y1 = _apply(m, float(element.get("x1", 0)), float(element.get("y1", 0)))
        x2, y2 = _apply(m, float(element.get("x2", 0)), float(element.get("y2", 0)))
        for key, value in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
            element.set(key, _fmt(value))
    elif tag == "rect":
        x, y = float(element.get("x", 0)), float(element.get("y", 0))
        w, h = float(element.get("width", 0)), float(element.get("height", 0))
        corners = [_apply(m, px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
        element.tag = f"{{{_SVG_NS}}}polygon"
        for key in ("x", "y", "width", "height", "rx", "ry"):
            element.attrib.pop(key, None)
        element.set("points", " ".join(f"{_fmt(px)},{_fmt(py)}" for px, py in corners))
    else:
        return False
    return True


def _bake_non_scaling_strokes(root: ET.Element) -> None:
    """Rewrite every element Qt drew with a cosmetic pen (`vector-effect="non-scaling-stroke"`)
    as an ordinary stroke: its points mapped by the transform of its groups, and the inverse of
    that transform set on the element, so its stroke width (inherited, in root units) applies
    untransformed -- the same picture, with a width every program reads the same way."""

    def walk(element: ET.Element, ctm) -> None:
        own = _parse_matrix(element.get("transform")) if element.tag.endswith("}g") else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if own is None:
            return  # a transform other than matrix(): leave this branch as it is
        current = _multiply(ctm, own)
        for child in list(element):
            if child.get("vector-effect") == "non-scaling-stroke" and child.get("transform") is None:
                inverse = _invert(current)
                if inverse is not None and _bake(child, current):
                    del child.attrib["vector-effect"]
                    if current != (1.0, 0.0, 0.0, 1.0, 0.0, 0.0):
                        child.set("transform", "matrix(" + ",".join(_fmt(v) if abs(v) >= 1e-4 else repr(v) for v in inverse) + ")")
            walk(child, current)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))


def finish_svg(data: bytes, text: str, title: str, width_mm: float, height_mm: float, font_family: str | None = None) -> bytes:
    """The SVG Qt wrote, with exact physical size, ordinary strokes (`_bake_non_scaling_strokes`)
    and the parameters text in `<metadata>`; text in `font_family` names its fallbacks too
    (`_fonts.svg_font_family`: Qt writes the one family alone)."""
    ET.register_namespace("", _SVG_NS)
    ET.register_namespace("xlink", _XLINK_NS)
    root = ET.fromstring(data)
    root.set("width", f"{width_mm:.3f}mm")
    root.set("height", f"{height_mm:.3f}mm")
    _bake_non_scaling_strokes(root)
    if font_family is not None:
        css = svg_font_family(font_family)
        for element in root.iter():
            if element.get("font-family", "").strip("'\" ") == font_family:
                element.set("font-family", css)
    for child in root:
        if child.tag == f"{{{_SVG_NS}}}title":
            child.text = title
        elif child.tag == f"{{{_SVG_NS}}}desc":
            child.text = f"Exported with LIME {lime_version()}"
    meta = ET.Element(f"{{{_SVG_NS}}}metadata", {"id": "lime-plot-parameters"})
    meta.text = text
    position = next((i + 1 for i, child in enumerate(root) if child.tag == f"{{{_SVG_NS}}}desc"), 0)
    root.insert(position, meta)
    return b'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + ET.tostring(root, encoding="utf-8")


def _pdf_text(value: str) -> bytes:
    return b"<FEFF" + value.encode("utf-16-be").hex().upper().encode("ascii") + b">"


def pdf_with_info(data: bytes, info: dict[str, str]) -> bytes:
    """`data` (a PDF with a classic xref table, as `QPdfWriter` writes it) with its document
    information replaced by `info`, appended as an incremental update (the original bytes stay
    as they are)."""
    end = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data)
    if end is None:
        raise ValueError("no startxref at the end of the PDF")
    previous_xref = int(end.group(1))
    trailer_start = data.rfind(b"trailer", 0, end.start())
    if trailer_start < 0:
        raise ValueError("no trailer in the PDF (cross-reference stream?)")
    trailer = data[trailer_start : end.start()]
    size = int(re.search(rb"/Size\s+(\d+)", trailer).group(1))
    root = re.search(rb"/Root\s+(\d+\s+\d+\s+R)", trailer).group(1)
    ident = re.search(rb"/ID\s*(\[[^\]]*\])", trailer)
    out = bytearray(data)
    if not out.endswith(b"\n"):
        out += b"\n"
    number = size
    offset = len(out)
    entries = b"".join(b"/" + key.encode("ascii") + b" " + _pdf_text(value) + b"\n" for key, value in info.items())
    out += b"%d 0 obj\n<<\n" % number + entries + b">>\nendobj\n"
    xref_offset = len(out)
    out += b"xref\n%d 1\n%010d 00000 n \n" % (number, offset)
    out += b"trailer\n<< /Size %d /Root %s /Info %d 0 R /Prev %d" % (size + 1, root, number, previous_xref)
    if ident is not None:
        out += b" /ID " + ident.group(1)
    out += b" >>\nstartxref\n%d\n%%%%EOF\n" % xref_offset
    return bytes(out)


def _pdf_date(moment: datetime) -> str:
    offset = moment.strftime("%z") or "+0000"
    return moment.strftime("D:%Y%m%d%H%M%S") + f"{offset[:3]}'{offset[3:]}'"


def export_plot(entry: ExportablePlot, path: str | Path, settings: ExportSettings) -> list[Path]:
    """Export `entry` to `path` (its extension is set to the format's) with the parameters
    embedded, and `<name>.txt` beside it if the settings say so. Returns the files written."""
    reason = entry.busy_reason()
    if reason is not None:
        raise RuntimeError(reason)
    path = Path(path).with_suffix(f".{settings.fmt}")
    title = f"{entry.view_title()}: {entry.title}"
    has_legend = entry.has_legend  # before the export hides it

    def describe(width_mm: float, height_mm: float, occupied_mm: tuple[float, float] | None, gl_image_dpi: float | None) -> dict:
        return plot_metadata(entry, settings, (width_mm, height_mm), occupied_mm, gl_image_dpi, has_legend)

    rendered = render_plot(entry, settings, title=title, describe=describe)
    text = format_parameters_text(rendered.meta)
    if settings.fmt == PNG:
        data = png_with_text(rendered.data, PNG_KEYWORD, text)
    elif settings.fmt == SVG:
        data = finish_svg(rendered.data, text, title, rendered.width_mm, rendered.height_mm, rendered.meta["Export"]["font"])
    else:
        now = datetime.now().astimezone()
        data = pdf_with_info(
            rendered.data,
            {
                "Title": title,
                "Subject": text,
                "Keywords": f"LIME; {entry.view_title()}; {entry.title}",
                "Creator": f"LIME {lime_version()} ({lime_commit()})",
                "Producer": f"Qt {pg.QtCore.qVersion()}",
                "CreationDate": _pdf_date(now),
            },
        )
    path.write_bytes(data)
    written = [path]
    if settings.write_metadata_file:
        text_path = path.with_suffix(".txt")
        text_path.write_text(text, encoding="utf-8", newline="\n")
        written.append(text_path)
    _diagnostics.step(f"export: plot {title} as {', '.join(p.name for p in written)}")
    return written
