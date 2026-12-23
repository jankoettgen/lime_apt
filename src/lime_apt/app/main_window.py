"""Main window: dataset list on the left, per-dataset analysis views on the right.

No analysis logic here; only calls into `io/`, `core/` and `analysis/` (via
`load_worker.LoadWorker` and the view widgets) and displays the results. See
"Code conventions" in CONTRIBUTING.md.

The left column is itself a vertical splitter: the dataset list on top, and
below it one `SpeciesSelectorView` (`species_selector_view.py`) that lets
species be excluded from every species-aware view (mass spectrum,
multiplicity, composition, co-evaporation, succession, Saxey correlation,
interface analysis) without touching the range file. Unlike every per-dataset view,
there is only ever one `SpeciesSelectorView` instance for the whole window,
not one per dataset: it always shows whichever dataset is currently selected in the
list, switched by `_on_dataset_selected` via `set_dataset` — deliberately
*not* one page per dataset in a `QStackedWidget`, which would revive the
minimum-size-is-the-max-over-every-page problem `_CurrentPageSizeMixin`
already works around elsewhere in this file (see "Code conventions" in CONTRIBUTING.md; a `QStackedWidget`/`QTabWidget` reports its `sizeHint`/
`minimumSizeHint` as the maximum over *every* page it holds, not just the
visible one, which can pin a splitter so it looks draggable but doesn't
actually move). A single widget that swaps its content in place has no
such "every page" set to take a maximum over.

Because one `SpeciesSelectorView` now serves every dataset,
`_on_species_selection_changed` cannot simply close over "this dataset's"
views the way `_on_dataset_loaded` used to when the selector lived inside
each dataset's own tab widget: it looks up the *currently selected* row's
species-aware views from `_species_aware_views` (kept aligned with
`_dataset_list`/`_datasets` by index) and refreshes only those.

Above the dataset list, the "Meta analysis" entry (`_MetaEntry`, issue #114) opens the page that
compares several measurements (`meta_analysis_view.MetaAnalysisView`): one instance for the window,
not a view of a dataset, so the right-hand side is a stack of two pages (`_right_area`): the
datasets' tabs (`_view_area`) and the meta analysis. Selecting the entry shows the meta analysis;
selecting a dataset (or loading one) shows its tabs again. The meta analysis keeps its state while
the tabs are shown.
"""

from __future__ import annotations

import gc
import logging
import math
import queue
import threading
from importlib import resources
from pathlib import Path
from typing import NamedTuple

import shiboken6
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QPainter,
    QPalette,
    QPixmap,
    QRegion,
    QShortcut,
    QTransform,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyleOptionTabWidgetFrame,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app import _diagnostics, _log_file, _user_guide
from lime_apt.app._about import AboutDialog
from lime_apt.app._busy import BusyThread, on_busy_count_changed
from lime_apt.app._code_references import CODE_REFERENCES
from lime_apt.app._file_filters import EPOS_FILES, RRNG_FILES
from lime_apt.app._gl_volume_common import GLVolumeScene
from lime_apt.app._layout_metrics import (
    GAP,
    OUTER_MARGIN,
    drawn_frame_insets,
    drawn_frame_parts,
    drawn_primitive_insets,
    paint_panel,
    paint_ratio,
    panel_splitter,
    radius,
    stack,
)
from lime_apt.app._palette import is_dark_scheme
from lime_apt.app._plot_common import (
    DARK,
    LIGHT,
    set_theme,
)
from lime_apt.app._plot_export import lime_version
from lime_apt.app._settings_common import (
    ACTIVE_TAB,
    ACTIVE_VIEW,
    LAST_EPOS_DIR,
    LAST_RRNG_DIR,
    LEFT_COLUMN_SPLIT,
    LEFT_COLUMN_WIDTH,
    WINDOW_GEOMETRY,
    WINDOW_MAXIMIZED,
    discard_splits_before_issue_149,
    make_settings,
    migrate_renamed_views,
    read_recent_files,
    updated_recent_files,
    view_display_splits_key,
    view_splitter_key,
    write_recent_files,
)
from lime_apt.app._splitter_common import (
    PLACEHOLDER_SIZE,
    is_user_split,
    restore_splitter_state,
    track_layout,
    was_laid_out,
)
from lime_apt.app._stale_hint import StaleHintBar
from lime_apt.app._tab_bar import GroupedTabBar
from lime_apt.app._tab_icons import TAB_ICONS, tab_icon
from lime_apt.app._view_tabs import (
    LEGACY_TITLES,
    TAB_BY_VIEW,
    VIEW_TABS,
    ViewTab,
    group_starts,
)
from lime_apt.app._widget_common import TruncationAwareListWidget
from lime_apt.app.coevaporation_view import CoevaporationView
from lime_apt.app.composition_view import CompositionView
from lime_apt.app.correlations_view import CorrelationsView
from lime_apt.app.detector_view import DeadTimeView, PairCorrelationView
from lime_apt.app.field_view import FieldView
from lime_apt.app.icon import load_app_icon
from lime_apt.app.interface_view import InterfaceView
from lime_apt.app.load_worker import Dataset, LoadWorker
from lime_apt.app.mass_spectrum_view import MassSpectrumView
from lime_apt.app.meta_analysis_view import MetaAnalysisView
from lime_apt.app.multiplicity_view import MultiplicityView
from lime_apt.app.pme_volume_view import PmeVolumeView
from lime_apt.app.pulse_statistics_view import PulseStatisticsView
from lime_apt.app.saxey_view import SaxeyView
from lime_apt.app.species_selector_view import SpeciesSelectorView
from lime_apt.app.succession_view import SuccessionView

# Initial width (px) of the dataset list pane in the main splitter — narrow
# by design (labels routinely run wider than this; see
# TruncationAwareListWidget/update_truncated_item_tooltips below for how a
# truncated one stays readable via its tooltip instead), so the pane does
# not dominate the window; the splitter is otherwise free to resize it.
DATASET_LIST_INITIAL_WIDTH = 155

# Initial height (px) of the dataset list within the left column's own
# vertical splitter (dataset list above, species selector below) — enough
# for a handful of rows without giving the species selector no room by
# default; the splitter is otherwise free to resize it.
DATASET_LIST_INITIAL_HEIGHT = 200

# Diameter (px) of the rotating loading indicator (_SpinnerWidget) in the
# status bar. Chosen for clear visibility, not to minimize its footprint:
# a `QStatusBar` reserves layout space for a permanent widget's own
# sizeHint even while that widget is hidden (confirmed directly), so a
# widget this size would make the status bar permanently ~15px taller if
# it stayed a permanent member of it the way the progress bar it replaces
# used to — see _on_busy_count_changed, which instead adds/removes it from
# the status bar as it is needed, keeping the status bar at its normal,
# unchanged height whenever nothing is loading or computing.
_SPINNER_DIAMETER = 28

# Narrowest left column (dataset list and species selector) a saved width may restore;
# anything narrower counts as dragged shut and the default width is kept.
_MIN_LEFT_COLUMN_WIDTH = 80

# How much of a restored window must lie on one connected screen for the
# saved position to be kept (see `window_is_reachable`); anything less is
# treated as off-screen, e.g. after a monitor was unplugged.
_MIN_VISIBLE_WIDTH = 100
_MIN_VISIBLE_HEIGHT = 50


def window_is_reachable(rect: QRect, screens: list[QRect]) -> bool:
    """Whether at least `_MIN_VISIBLE_WIDTH` x `_MIN_VISIBLE_HEIGHT` px of `rect` (or all of it,
    if it is smaller) lie on one of `screens` -- enough to see and grab the window."""
    need_width = min(rect.width(), _MIN_VISIBLE_WIDTH)
    need_height = min(rect.height(), _MIN_VISIBLE_HEIGHT)
    for screen in screens:
        overlap = rect.intersected(screen)
        if overlap.width() >= need_width and overlap.height() >= need_height:
            return True
    return False


def _screen_rects() -> tuple[list[QRect], QRect]:
    """The available area of every connected screen, and that of the primary one."""
    screens = [screen.availableGeometry() for screen in QGuiApplication.screens()]
    return screens, QGuiApplication.primaryScreen().availableGeometry()


def _area(rect: QRect) -> int:
    return max(0, rect.width()) * max(0, rect.height())


def fit_window_rect(rect: QRect, screens: list[QRect], primary: QRect, frame: QSize | None = None) -> QRect:
    """`rect` made to fit on a screen: a window not reachable on any of `screens` (see
    `window_is_reachable`) keeps its size but is centered on `primary`; then the size is cut to the
    screen the window mostly lies on, and a window that had to be cut is moved into that screen
    along the cut side. A window that fits stays where it is. `frame` is what the window's frame adds
    to its client rectangle (title bar and borders: width and height); `rect` is the client
    rectangle, so the room on the screen is the available area less the frame. Qt cannot set a
    geometry larger than the screen allows and warns about it at every start."""
    frame = frame or QSize(0, 0)
    if window_is_reachable(rect, screens):
        target = max(screens, key=lambda s: _area(rect.intersected(s)))
    else:
        target = primary
        rect = QRect(QPoint(0, 0), rect.size())
        rect.moveCenter(primary.center())
    # the client rectangle may lie within the available area less the frame (title bar on top)
    room = QRect(
        target.left() + frame.width() // 2,
        target.top() + frame.height(),
        max(1, target.width() - frame.width()),
        max(1, target.height() - frame.height()),
    )
    size = rect.size().boundedTo(room.size())
    fitted = QRect(rect.topLeft(), size)
    if size.width() < rect.width() or fitted.right() > room.right() or fitted.left() < room.left():
        fitted.moveLeft(max(room.left(), min(fitted.left(), room.right() + 1 - size.width())))
    if size.height() < rect.height() or fitted.bottom() > room.bottom() or fitted.top() < room.top():
        fitted.moveTop(max(room.top(), min(fitted.top(), room.bottom() + 1 - size.height())))
    return fitted


class _CurrentPageSizeMixin:
    """Makes `sizeHint`/`minimumSizeHint` reflect only the current page, not the widest one ever added.

    `QStackedWidget` (and `QTabWidget`, backed by one internally) computes
    both hints as the *maximum over every page it holds*, even pages that
    aren't currently visible — confirmed in isolation: a `QTabWidget`
    showing a 50px-wide tab still reports `minimumSizeHint() == 900px` wide
    with an unrelated 900px-wide tab elsewhere in the same widget. Here,
    that hit two places at once: `_view_area` (one page per loaded
    dataset) and each dataset's own per-view `QTabWidget` (one page per
    view). Together they pinned the main splitter's right side to whichever
    tab was widest across *every* loaded dataset and view — consuming the
    entire window and leaving the dataset-list/view splitter no slack to
    actually move (the resize cursor still appeared on hover, since that
    only depends on being over the handle, not on the drag being able to
    do anything). Delegating both hints to `currentWidget()` fixes it;
    `currentChanged` is wired to `updateGeometry()` so the layout re-queries
    the now page-specific hints whenever the visible page changes (a
    dataset selection, or a tab switch within one dataset's views) — Qt
    caches size hints and only re-reads them once a widget calls that
    itself.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.currentChanged.connect(self._on_current_page_changed)

    def _on_current_page_changed(self, _index: int) -> None:
        # A bound method, not a lambda capturing `self` on its own signal (see "Code conventions" in CONTRIBUTING.md).
        self.updateGeometry()

    def _hint_with_chrome(self, page: QSize, *, minimum: bool) -> QSize:
        """The hint of the whole widget from the current page's hint `page` (its minimum size hint
        where `minimum`). A stacked widget has no chrome: the page's hint is the widget's."""
        return page

    def sizeHint(self):
        current = self.currentWidget()
        if current is None:
            return super().sizeHint()
        return self._hint_with_chrome(current.sizeHint(), minimum=False)

    def minimumSizeHint(self):
        current = self.currentWidget()
        if current is None:
            return super().minimumSizeHint()
        return self._hint_with_chrome(current.minimumSizeHint(), minimum=True)


class _ViewStack(_CurrentPageSizeMixin, QStackedWidget):
    """`_view_area`: one page per loaded dataset — see `_CurrentPageSizeMixin`."""


class _DatasetTabs(_CurrentPageSizeMixin, QTabWidget):
    """Per-dataset view tabs (mass spectrum, multiplicity, ...) — see `_CurrentPageSizeMixin`.

    The hints are those of `QTabWidget` -- the tab bar and the frame around the page (30 px of height
    and 6 of width with the current style) -- but made from the current page alone, not the largest.
    Without that chrome (issue #54) the window's minimum size was the page's own, so at its smallest
    the page got 30 px less than it asks for: the field view's caveat line was cut off and its
    expanded explanation band was 13 px high, not two lines.

    The bar is a `GroupedTabBar` (issue #92): an icon and the title on each tab, or the icons alone
    where the titles do not fit; the tabs in three groups; no scrolling.

    The page's frame has the corners of every area (`_layout_metrics.radius`, issue #134): the style
    draws its straight edges, and its four corners are painted over in the colors and the border width
    the style draws it with (`drawn_frame_parts`). Windows 11 draws the frame's top corners square (a
    tab once sat on them) and its bottom ones smaller than a list's; Fusion its top left one square."""

    def __init__(self) -> None:
        super().__init__()
        self.setTabBar(GroupedTabBar())
        self.setUsesScrollButtons(False)
        self.tabBar().setExpanding(False)  # `setTabBar` made it expanding; the tabs take what they need
        self.tabBar().set_group_starts(group_starts())

    def add_view(self, view: QWidget, spec: ViewTab) -> int:
        """Add `view` as the tab `spec` describes: its title, icon and tooltip. Returns its position."""
        index = self.addTab(view, spec.title)
        self.setTabToolTip(index, spec.tooltip)
        self.tabBar().set_tab_icon_stem(index, TAB_ICONS[spec.view])
        return index

    def view_index(self, view_name: str) -> int:
        """The position of the tab whose view's class is called `view_name`, -1 if there is none."""
        for index in range(self.count()):
            if type(self.widget(index)).__name__ == view_name:
                return index
        return -1

    def paintEvent(self, event) -> None:
        # What `QTabWidget::paintEvent` does (the frame around the page; no document mode here), with
        # the frame's corners painted as every area's.
        option = QStyleOptionTabWidgetFrame()
        self.initStyleOption(option)
        pane = self.style().subElementRect(QStyle.SubElement.SE_TabWidgetTabPane, option, self)
        option.rect = pane
        painter = QPainter(self)
        ratio = paint_ratio(painter)
        sample = QStyleOptionTabWidgetFrame(option)
        parts = drawn_frame_parts(self, QStyle.PrimitiveElement.PE_FrameTabWidget, sample, ratio)
        side = math.ceil(max(parts.left, parts.top, parts.right, parts.bottom) + radius(ratio) + parts.width) + 1
        side = min(side, pane.width() // 2, pane.height() // 2)
        corners = [
            QRect(pane.left(), pane.top(), side, side),
            QRect(pane.right() + 1 - side, pane.top(), side, side),
            QRect(pane.right() + 1 - side, pane.bottom() + 1 - side, side, side),
            QRect(pane.left(), pane.bottom() + 1 - side, side, side),
        ]
        outline = QRectF(pane).adjusted(parts.left, parts.top, -parts.right, -parts.bottom)
        # The style's frame everywhere but inside the outline at the corners: there what lies outside
        # its border stays (Fusion's shadow below the page), and the corners are painted.
        drawn = QRegion(pane)
        for corner in corners:
            drawn -= QRegion(corner).intersected(QRegion(outline.toAlignedRect()))
        painter.setClipRegion(drawn)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_FrameTabWidget, option, painter, self)
        for corner in corners:
            painter.setClipRect(corner)
            paint_panel(painter, outline, parts.fill, parts.border, parts.width)
        painter.end()

    def drawn_frame(self) -> tuple[QRect, float, float]:
        """(the bar's rectangle, the top and the left edge of the page's frame as the style draws it), in
        the tab widget. Through the style, for the bar's size hint now, not from the laid out
        widgets: it holds for a tab widget that was never shown and right after the bar's height
        changed. The bar's height is the same at every level of its tiles and without any tab
        (`GroupedTabBar`), so a tab widget without tabs gives it too."""
        option = QStyleOptionTabWidgetFrame()
        self.initStyleOption(option)
        option.rect = QRect(0, 0, max(self.width(), option.tabBarSize.width(), 400), option.tabBarSize.height() + 200)
        style = self.style()
        bar = style.subElementRect(QStyle.SubElement.SE_TabWidgetTabBar, option, self)
        pane = style.subElementRect(QStyle.SubElement.SE_TabWidgetTabPane, option, self)
        option.rect = QRect(QPoint(0, 0), pane.size())
        left, top, _right, _bottom = drawn_primitive_insets(self, QStyle.PrimitiveElement.PE_FrameTabWidget, option)
        return bar, pane.top() + top, pane.left() + left

    def _hint_with_chrome(self, page: QSize, *, minimum: bool) -> QSize:
        # What `QTabWidget::sizeHint`/`minimumSizeHint` do, with `page` for the largest page's hint
        # (qtabwidget.cpp): the tab bar is added to the page's size along the bar's side, then the
        # style adds the frame (`CT_TabWidget`).
        option = QStyleOptionTabWidgetFrame()
        self.initStyleOption(option)
        option.state = QStyle.StateFlag.State_None
        size = QSize(page)
        bar = self.tabBar().minimumSizeHint() if minimum else self.tabBar().sizeHint()
        if self.usesScrollButtons():
            bar = QSize(min(bar.width(), size.width()), bar.height())
        if self.tabPosition() in (QTabWidget.TabPosition.North, QTabWidget.TabPosition.South):
            size = QSize(max(size.width(), bar.width()), size.height() + bar.height())
        else:
            size = QSize(size.width() + bar.width(), max(size.height(), bar.height()))
        return self.style().sizeFromContents(QStyle.ContentsType.CT_TabWidget, option, size, self)


class _SpinnerWidget(QWidget):
    """A small rotating loading indicator: `resources/limette.png`, spun continuously by a `QTimer`.

    The pixmap is loaded and scaled to `diameter` exactly once, at
    construction (`_pixmap`) — rotating a small, pre-scaled pixmap every
    frame is cheap; rescaling the full-resolution source image ~30 times a
    second would not be. `paintEvent` rotates it around its own center via
    a `QTransform` (translate to the widget's center, rotate, translate
    back by half the pixmap's own size so the rotation pivots on the
    image's center rather than its top-left corner).

    The timer is a child of `self` — this widget *is* the QObject it
    belongs to, unlike `_gl_volume_common.GLVolumeScene`'s own
    reprojection timer, which needs an explicit `parent=gl_view` because
    `GLVolumeScene` itself is a plain Python object, not a QObject (see
    "Code conventions" in CONTRIBUTING.md: without that parenting, such a timer
    keeps firing after the widget it references is gone, reaching into an
    already-destroyed C++ object on the next tick). Parenting the timer to
    `self` here means Qt destroys it together with this widget the normal
    way, with nothing extra to arrange. `showEvent`/`hideEvent`
    additionally stop the timer whenever the widget itself is not visible
    (`main_window.py`'s `_on_busy_count_changed` shows/hides it, driven by
    `_busy.py`'s shared count of running workers, across every view — not
    just the initial file load), so nothing repaints — or even ticks —
    while nothing is loading or computing.
    """

    _INTERVAL_MS = 33  # ~30 fps
    _DEGREES_PER_TICK = 6.0  # one full turn every 2s at 30fps

    def __init__(self, diameter: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        source = resources.files("lime_apt.app") / "resources" / "limette.png"
        with resources.as_file(source) as path:
            pixmap = QPixmap(str(path))
        self._pixmap = pixmap.scaled(
            diameter,
            diameter,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setFixedSize(diameter, diameter)

        self._angle = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(self._INTERVAL_MS)
        self._timer.timeout.connect(self._advance)

    def _advance(self) -> None:
        self._angle = (self._angle + self._DEGREES_PER_TICK) % 360.0
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        transform = QTransform()
        transform.translate(self.width() / 2, self.height() / 2)
        transform.rotate(self._angle)
        transform.translate(-self._pixmap.width() / 2, -self._pixmap.height() / 2)
        painter.setTransform(transform)
        painter.drawPixmap(0, 0, self._pixmap)


def _collect_garbage() -> None:
    """`gc.collect()`, here in the main thread; see `_collect_garbage_soon`."""
    gc.collect()


def _collect_garbage_soon(*_args) -> None:
    """Collect garbage in the main thread once the event loop gets back to it (issue #42).

    Connected to the `destroyed` signal of a dataset's tabs. Its views leave pyqtgraph's
    parentless context menus behind as cyclic garbage, which only the garbage collector frees,
    in whichever thread triggers the next collection; a worker of another dataset allocating
    Python objects was such a thread, and a Qt widget destroyed outside the GUI thread is
    undefined behavior (measured: 64 of 187 menus destroyed in a worker thread). Collecting here
    destroys them in the main thread. Module-level functions on purpose: the queued call must not
    hold a view, or the view it is meant to free would stay alive through it."""
    QTimer.singleShot(0, _collect_garbage)


def _path_is_file(path: str) -> bool:
    """`Path(path).is_file()`, never raising. Its own function so a test can make it block."""
    try:
        return Path(path).is_file()
    except OSError:
        return False


# Thread name for the recent-files existence checks, so a test can find and join them.
_RECENT_CHECK_THREAD_NAME = "lime-recent-file-check"

# How often the GUI thread collects finished checks while any are running.
_RECENT_CHECK_POLL_MS = 50


def _check_recent_file(epos: str, rrng: str, results: queue.SimpleQueue) -> None:
    """Body of one background check. Deliberately touches no Qt object at all -- it is handed
    only the plain-Python result queue, never the `_RecentFileChecker` -- so it cannot race
    with that object's deletion on the GUI thread (see `_RecentFileChecker`)."""
    epos_exists = _path_is_file(epos)
    rrng_exists = bool(rrng) and epos_exists and _path_is_file(rrng)
    results.put((epos, rrng, epos_exists, rrng_exists))


log = logging.getLogger(__name__)


class _RecentFileChecker(QObject):
    """Checks in the background whether recent files (and their range files) still exist.

    On Windows, the first existence check of a path on an unreachable network share blocks
    for a long time -- measured on this machine: 2.7 s for a UNC path whose server name does
    not resolve, 21 s for one on an IP address that does not answer (what a lab server behind
    a disconnected VPN looks like); repeated checks of the same path are then cached by
    Windows and return at once. Done on the GUI thread, once per entry, that froze the window
    every time "Recent files" opened. Each entry is checked on its own thread instead, so one
    hanging server does not hold up the others.

    Plain daemon `threading.Thread`s, not `QThread`s: a check can hang for longer than it
    takes to close the window, and a `QThread` destroyed while still running aborts the
    process, while a daemon thread neither blocks exit nor needs to be waited for.

    The check threads never touch this object or any other Qt object: each puts its result
    into a plain `queue.SimpleQueue`, and `_poll` -- a `QTimer` owned by this object, so on
    the GUI thread and gone together with it -- collects them from there and emits `checked`.
    An earlier version emitted `checked` from the check thread itself and caught the
    `RuntimeError` a deleted object raises; that covered a check returning *after* the window
    was gone, but not one returning *while* it was being deleted, with the GUI thread
    destroying the C++ object as the check thread used it -- a race no exception handler can
    catch. Now a check that returns after the window closed just leaves its result in a queue
    nobody reads any more.
    """

    checked = Signal(str, str, bool, bool)  # epos, rrng, epos exists, rrng exists

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._in_flight: set[tuple[str, str]] = set()  # only touched on the GUI thread
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._poll = QTimer(self)
        self._poll.setInterval(_RECENT_CHECK_POLL_MS)
        self._poll.timeout.connect(self._collect_results)

    def is_checking(self, epos: str, rrng: str) -> bool:
        return (epos, rrng) in self._in_flight

    def start(self, epos: str, rrng: str) -> None:
        """Check `(epos, rrng)` unless a check of it is already running."""
        if (epos, rrng) in self._in_flight:
            return
        self._in_flight.add((epos, rrng))
        threading.Thread(
            target=_check_recent_file,
            args=(epos, rrng, self._results),
            name=_RECENT_CHECK_THREAD_NAME,
            daemon=True,
        ).start()
        self._poll.start()

    def _collect_results(self) -> None:
        while True:
            try:
                epos, rrng, epos_exists, rrng_exists = self._results.get_nowait()
            except queue.Empty:
                break
            self._in_flight.discard((epos, rrng))
            self.checked.emit(epos, rrng, epos_exists, rrng_exists)
        if not self._in_flight:
            self._poll.stop()


META_ENTRY_TEXT = "Meta analysis"
META_ENTRY_TOOLTIP = (
    "Meta analysis — compare several measurements of a series in one place: mean values (PME, PMI, "
    "field, composition, mean fragment size) and local values per pixel against each other or against "
    "metadata such as the laser pulse energy, with fits. Loads its own files, independent of the "
    "datasets below."
)
META_ICON_SIZE = 20  # as the tab icons (`_tab_bar.ICON_SIZE`)


class CornerGeometry(NamedTuple):
    """The sizes that make the gaps in the window's top left corner a cross (`corner_geometry`)."""

    tile_margins: tuple[int, int]  # above and below the tiles of every tab bar
    meta_height: int  # of "Meta analysis"
    column_spacing: int  # between "Meta analysis" and the dataset list
    handle_width: int  # of the splitter between the left column and the tabs


def corner_geometry(meta: QListWidget, dataset_list: QListWidget, tabs: _DatasetTabs) -> CornerGeometry:
    """Four areas meet in the window's top left corner: "Meta analysis", the tile of the current tab,
    the dataset list and the frame of the tab page. Their *drawn* edges line up -- "Meta analysis" as
    high as the tile and level with it, the dataset list level with the frame -- and the gaps between
    them are `GAP` across and down, a cross (issue #134).

    Measured, not a figure per style: where the style draws a list's frame inside the widget
    (Windows 11: 1 px, Fusion: 0) and where it draws the page's frame against the bar (Windows 11
    right below it, Fusion 2 px over it). The margins above and below the tiles place the tile; the
    layout spacing below "Meta analysis" and the splitter's handle are `GAP` less the frames' insets
    beside them. The left column and `tabs` start at the same top."""
    _meta_left, meta_top, _meta_right, meta_bottom = drawn_frame_insets(meta)
    _list_left, list_top, list_right, _list_bottom = drawn_frame_insets(dataset_list)
    bar, frame_top, frame_left = tabs.drawn_frame()
    below = frame_top - (bar.top() + bar.height())  # the frame's top below the bar's bottom (< 0: over it)
    tile = tabs.tabBar().tile_height()
    return CornerGeometry(
        tile_margins=(round(meta_top - bar.top()), round(GAP - below)),
        meta_height=round(meta_top + tile + meta_bottom),
        column_spacing=max(round(GAP - meta_bottom - list_top), 0),
        handle_width=max(round(GAP - list_right - frame_left), 1),
    )


class _MetaEntry(QListWidget):
    """The "Meta analysis" entry above the dataset list (issue #114): a list of one row, so it looks
    and selects like the datasets below it, with its icon drawn like a tab icon (`_tab_icons`) in the
    color of the row's text, selected or not (`colors`); drawn again when the palette, the style or
    the pixel density changes.

    It is as high as the tile of the current tab beside it (`corner_geometry`, issue #134). It holds
    a hidden `_DatasetTabs` (`tabs_probe`) to measure the tab bar and its frame on: there is none
    without a dataset or while the meta analysis is shown, and the probe has the font and the style
    of the real ones. `measures_changed` says when the font, the style or the pixel density changed.
    The row fills the entry, so all of it can be clicked and the text stands in its middle."""

    measures_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setIconSize(QSize(META_ICON_SIZE, META_ICON_SIZE))
        item = QListWidgetItem(META_ENTRY_TEXT)
        item.setToolTip(META_ENTRY_TOOLTIP)
        self.addItem(item)
        self._icon_key = None
        self.refresh_icon()
        self._tabs_probe = _DatasetTabs()
        self._tabs_probe.setParent(self)
        self._tabs_probe.hide()
        # Its bar's font or style may change after this entry's own (the order of the events is Qt's).
        self._tabs_probe.tabBar().installEventFilter(self)
        self.set_height(0)

    def tabs_probe(self) -> _DatasetTabs:
        return self._tabs_probe

    def set_height(self, height: int) -> None:
        """`height`, or the row's natural height if that is more; the row fills the entry."""
        item = self.item(0)
        item.setSizeHint(QSize())  # the row's natural height, not the one it was stretched to
        natural = max(self.sizeHintForRow(0), META_ICON_SIZE + 4) + 2 * self.frameWidth()
        height = max(natural, height)
        item.setSizeHint(QSize(0, height - 2 * self.frameWidth()))
        self.setFixedHeight(height)

    def eventFilter(self, watched, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.measures_changed.emit()
        return super().eventFilter(watched, event)

    def colors(self) -> tuple[QColor, QColor, QColor]:
        """(normal, selected, disabled): the colors the style draws the row's text in. The windows11
        style marks a selected row with a light background and an accent bar and keeps the text
        color (an icon in `HighlightedText` was nearly invisible there in the dark scheme); other
        styles fill the row with `Highlight` and draw its text in `HighlightedText`."""
        palette = self.palette()
        text = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Text)
        keeps_text = "windows11" in self.style().name().lower()
        selected = text if keeps_text else palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText)
        return text, selected, palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)

    def refresh_icon(self) -> None:
        colors = self.colors()
        ratio = self.devicePixelRatioF()
        key = (ratio, *(c.rgba() for c in colors))
        if key == self._icon_key:
            return
        self._icon_key = key
        try:
            self.item(0).setIcon(tab_icon(TAB_ICONS["MetaAnalysisView"], *colors, META_ICON_SIZE, ratio))
        except (OSError, ValueError) as exc:  # a missing file is the self-test's to report
            log.warning("meta analysis icon: %s", exc)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        kinds = {QEvent.Type.PaletteChange, QEvent.Type.StyleChange, QEvent.Type.ThemeChange}
        ratio_change = getattr(QEvent.Type, "DevicePixelRatioChange", None)
        if ratio_change is not None:
            kinds.add(ratio_change)
        if event.type() in kinds:
            self.refresh_icon()
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) or event.type() == ratio_change:
            self.measures_changed.emit()

    def showEvent(self, event) -> None:
        self.refresh_icon()
        super().showEvent(event)
        self.measures_changed.emit()  # the screen it appears on may have another pixel density


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"LIME {lime_version()}")  # the version of the exports' metadata (#59)
        self.setWindowIcon(load_app_icon())
        _screens, primary = _screen_rects()
        self.resize(QSize(1100, 700).boundedTo(primary.size() - self._frame_size()))

        self._datasets: list[Dataset] = []
        self._crash_tooltip = False  # the status bar's tooltip holds the last steps of a crashed run
        self._crash_message = ""
        # Aligned by index with self._datasets/_dataset_list rows: the
        # species-aware view instances for that dataset, so
        # _on_species_selection_changed can refresh just the currently
        # selected dataset's views (see module docstring).
        self._species_aware_views: list[tuple] = []
        self._worker: LoadWorker | None = None
        # The paths of the load in progress, recorded in the recent-files
        # list only once it succeeds (_on_dataset_loaded), so a file that
        # fails to load never lands there.
        self._pending_load: tuple[Path, Path | None] | None = None
        # Recent-files existence, checked off the GUI thread (_RecentFileChecker):
        # (epos, rrng) -> (epos exists, rrng exists); absent while unknown.
        self._recent_state: dict[tuple[str, str], tuple[bool, bool]] = {}
        self._recent_actions: dict[tuple[str, str], object] = {}
        self._recent_remove_action = None
        self._recent_checker = _RecentFileChecker(self)
        self._recent_checker.checked.connect(self._on_recent_file_checked)

        self._dataset_list = TruncationAwareListWidget()
        self._dataset_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._dataset_list.customContextMenuRequested.connect(self._on_dataset_list_context_menu)
        # WidgetShortcut context: only fires while the list itself has
        # focus, so Delete elsewhere in the window (e.g. editing a spin box
        # in some view) is unaffected.
        remove_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self._dataset_list)
        remove_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        remove_shortcut.activated.connect(self._remove_current_dataset)

        self._species_selector_view = SpeciesSelectorView()
        self._species_selector_view.selection_changed.connect(self._on_species_selection_changed)

        # "Meta analysis" above the dataset list (issue #114): its page in `_right_area`.
        self._meta_entry = _MetaEntry()
        self._meta_entry.itemPressed.connect(self._show_meta_analysis)
        # The selection, not the current row: a list that gets the focus without a current row makes
        # its first row current, unselected, and the entry is the first widget of the focus chain.
        self._meta_entry.itemSelectionChanged.connect(self._on_meta_entry_selection)
        self._meta_view = MetaAnalysisView()
        self._dataset_list.itemPressed.connect(self._show_dataset_tabs)
        # The left column (issue #134): every panel and button on the same left and right edge,
        # `GAP` between them, top and bottom those of the tab area beside it.
        dataset_column = QWidget()
        column_layout = stack(QVBoxLayout(dataset_column))
        column_layout.addWidget(self._meta_entry)
        column_layout.addWidget(self._dataset_list, 1)
        self._column_layout = column_layout

        left_splitter = panel_splitter(QSplitter(Qt.Orientation.Vertical))
        left_splitter.addWidget(dataset_column)
        left_splitter.addWidget(self._species_selector_view)
        left_splitter.setStretchFactor(0, 0)
        left_splitter.setStretchFactor(1, 1)
        left_splitter.setSizes([DATASET_LIST_INITIAL_HEIGHT, 1_000_000])
        self._left_splitter = left_splitter
        track_layout(left_splitter)

        self._view_area = _ViewStack()  # one page per dataset, aligned with _dataset_list rows
        # The right-hand side: the datasets' tabs, or the meta analysis (issue #114).
        self._right_area = _ViewStack()
        self._right_area.addWidget(self._view_area)
        self._right_area.addWidget(self._meta_view)
        self._dataset_list.currentRowChanged.connect(self._on_dataset_selected)
        # The window is OpenGL-capable from the start. The 3D views are QOpenGLWidgets; when the
        # first one arrived in the shown window (the first dataset's tabs), Qt switched the window
        # to an OpenGL surface by destroying and re-creating it, and the window vanished for about
        # half a second. A hidden QOpenGLWidget child, present before the window is shown, makes
        # Qt create the window with that surface; hidden, it never creates a GL context.
        self._gl_surface = QOpenGLWidget(self)
        self._gl_surface.hide()

        splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        splitter.addWidget(left_splitter)
        splitter.addWidget(self._right_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        # A second value far past any plausible window width, so it always
        # resolves to "everything else" regardless of the actual size at
        # the time this runs (QSplitter.setSizes normalizes proportionally
        # to whatever space is actually available) — the idiomatic way to
        # say "give the rest to the other pane" without hardcoding a total.
        splitter.setSizes([DATASET_LIST_INITIAL_WIDTH, 1_000_000])
        self._main_splitter = splitter
        track_layout(splitter)
        # `OUTER_MARGIN` between the window's edges (and the menu and status bar) and the content.
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(OUTER_MARGIN, OUTER_MARGIN, OUTER_MARGIN, OUTER_MARGIN)
        central_layout.addWidget(splitter)
        self.setCentralWidget(central)
        # The gaps between "Meta analysis", the current tab's tile, the dataset list and the tab page.
        self._corner = self._fit_corner()
        self._meta_entry.measures_changed.connect(self._fit_corner)

        file_menu = self.menuBar().addMenu("&File")
        self._open_action = file_menu.addAction("&Open dataset...")
        self._open_action.triggered.connect(self._open_dataset)
        # Rebuilt each time it opens, so a file deleted or restored since
        # the last look is shown (grayed out or not) as it is right now.
        self._recent_menu = file_menu.addMenu("&Recent files")
        self._recent_menu.setToolTipsVisible(True)
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        self._rebuild_recent_menu()

        view_menu = self.menuBar().addMenu("&View")
        self._light_theme_action = view_menu.addAction("&Light plot background")
        self._light_theme_action.setCheckable(True)
        self._light_theme_action.setToolTip(
            "Switch every plot (in every open view, and any dataset loaded from now on) "
            "between a dark and a light background. The plots follow the light or dark mode of Windows "
            "by default, also when it is switched while LIME runs; this entry overrides it until the "
            "mode changes the next time. Exporting a plot (right-click on it, \"Export plot…\") "
            "has its own choice of background."
        )
        self._light_theme_action.toggled.connect(self._on_theme_toggled)

        help_menu = self.menuBar().addMenu("&Help")
        help_menu.setToolTipsVisible(True)
        # The user guide (issue #118): the menu opens it at the beginning, F1 at the chapter of the
        # tab shown (the shortcut is the window's, so it works wherever the focus is).
        self._guide_action = help_menu.addAction("&User guide")
        self._guide_action.setToolTip(
            "Open the user guide in your web browser (it needs no internet connection): one chapter "
            "per tab, with every setting and the method behind it. F1 opens the chapter of the tab "
            "you are looking at."
        )
        self._guide_action.triggered.connect(self._open_user_guide)
        self._chapter_action = QAction("User guide: chapter of this tab", self)
        self._chapter_action.setShortcut(QKeySequence.StandardKey.HelpContents)
        self._chapter_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self._chapter_action.triggered.connect(self._open_user_guide_chapter)
        self.addAction(self._chapter_action)
        help_menu.addSeparator()
        self._open_log_action = help_menu.addAction("Open &log folder")
        self._open_log_action.setToolTip(
            "Open the folder with LIME's log files in the file manager. The log records warnings "
            "(e.g. a remembered setting that no longer applies) and errors with their details; "
            "attach it to a bug report."
        )
        self._open_log_action.triggered.connect(self._open_log_folder)
        self._report_action = help_menu.addAction("Save &diagnostic report…")
        self._report_action.setToolTip(
            "Save a ZIP file for a bug report: LIME's log files, the crash log of a run that ended "
            "unexpectedly, the versions, the system and its memory, and the last steps of this session. "
            "No data files and no range files; the log does name the files loaded."
        )
        self._report_action.triggered.connect(self._save_diagnostic_report)
        self._about_action = help_menu.addAction("&About LIME")
        self._about_action.setToolTip(
            "Show LIME's version and commit, the versions of Python and the libraries it runs with, "
            "and where its log file is, with a button to copy them for a bug report."
        )
        self._about_action.triggered.connect(self._show_about)

        # Not added to the status bar here — see _on_busy_count_changed for
        # why it is added/removed dynamically instead of just shown/hidden.
        # Owned by the window from the start (hidden, so it is not drawn at its top-left): created
        # without a parent, a spinner never added to the status bar outlived the window as a
        # parentless top-level widget (issue #42). Added, the status bar takes it over, and
        # `removeWidget` leaves it with the status bar.
        self._spinner = _SpinnerWidget(_SPINNER_DIAMETER, self)
        self._spinner.hide()

        # The "Computing... showing previous result" notice of the visible view, left of the
        # spinner and as high as it; added to/removed from the status bar like the spinner
        # (see _refresh_stale_bar).
        self._stale_bar = StaleHintBar(_SPINNER_DIAMETER, self)  # owned like the spinner, hidden
        self._stale_bar_shown = False
        # Keeps the status bar as high as it is with the spinner in it, always: the spinner and the
        # notice then appear and disappear without the bar, and the plots above it, changing size.
        # An invisible permanent widget of the spinner's height -- the bar's height follows its
        # widgets by the style's own rules, so no pixel figure is needed here.
        self._height_reserve = QWidget()
        self._height_reserve.setFixedSize(1, _SPINNER_DIAMETER)
        self.statusBar().addPermanentWidget(self._height_reserve)
        # The Windows styles draw a separator line to the right of every status bar item,
        # permanent widgets included: one after the notice, one after the invisible reserve, one
        # after the spinner. None of them is wanted between those three.
        self.statusBar().setStyleSheet("QStatusBar::item { border: none; }")
        self.statusBar().installEventFilter(self)
        self.statusBar().messageChanged.connect(self._on_status_message_changed)

        self.statusBar().showMessage("Ready")

        on_busy_count_changed(self._on_busy_count_changed)

        # The memory in the log: on every load, and every 30 s when it changed (`_diagnostics`).
        _diagnostics.set_cache_counter(self.cache_bytes)
        self._memory_watch = _diagnostics.MemoryWatch(self)
        self._memory_watch.start()

        self._restore_window_state()
        # The focus starts in the dataset list, not on "Meta analysis", the first widget of the focus
        # chain (issue #128); Qt gives it to the list when the window is shown.
        self._dataset_list.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_busy_count_changed(self, count: int) -> None:
        """Show the loading spinner exactly while at least one `BusyThread` (`_busy.py`) is running.

        `count` already covers every worker of every kind, in every
        currently open dataset, plus `_start_load`'s own `LoadWorker` (a
        `BusyThread` too, like every other worker in `app/`) — so this one
        subscription is the *entire* mechanism; neither `_start_load` nor
        `_on_load_finished` need to touch the spinner directly any more.

        Added to/removed from the status bar with `addPermanentWidget`/
        `removeWidget`, not merely shown/hidden: confirmed directly that a
        `QStatusBar` reserves layout space for a permanent widget's own
        `sizeHint` even while that widget is explicitly hidden. `_spinner`
        is deliberately sized to be clearly visible (`_SPINNER_DIAMETER`)
        rather than to match the status bar's own idle height the way the
        progress bar it replaces used to — kept out of the status bar
        entirely while idle is what keeps that from making the status bar
        permanently taller merely for an animation that is rarely visible.
        """
        active = count > 0
        if active and self._spinner.isHidden():
            self.statusBar().addPermanentWidget(self._spinner)
            self._spinner.show()
        elif not active and not self._spinner.isHidden():
            self._spinner.hide()
            self.statusBar().removeWidget(self._spinner)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.statusBar() and event.type() == QEvent.Type.Resize:
            self._fit_stale_bar()
        return super().eventFilter(watched, event)

    def _on_status_message_changed(self, _message: str) -> None:
        # A bound method, not a lambda capturing `self` on its own status bar's signal (see "Code conventions" in CONTRIBUTING.md).
        self._fit_stale_bar()
        if self._crash_tooltip and _message != self._crash_message:
            self._crash_tooltip = False
            self.statusBar().setToolTip("")

    def show_previous_crash(self, message: str, steps: str | None) -> None:
        """The status bar says that the previous run did not end normally, with its last steps in
        its tooltip, until the next message replaces it (`main()`, `_crash_log.status_message`)."""
        self._crash_message = message
        self.statusBar().showMessage(message)
        if steps:
            self.statusBar().setToolTip(steps)
            self._crash_tooltip = True

    def cache_bytes(self) -> int:
        """Bytes of the result caches and shared pairs of every loaded dataset (for the memory lines)."""
        total = 0
        for dataset in self._datasets:
            results = getattr(dataset, "results", None)
            total += int(getattr(results, "nbytes", 0) or 0)
            pairs = getattr(dataset, "pairs", None)
            if pairs is not None:
                total += sum(int(a.nbytes) for a in pairs)
        return total

    def _fit_stale_bar(self) -> None:
        """Let the notice take no more than its content, and no more than leaves the status
        message (left) its room: when it gets tight the notice's text is cut short first, the
        message is never pushed out. The message gets its own text width, at most a third of the bar."""
        if not self._stale_bar_shown:
            return
        status_bar = self.statusBar()
        message = status_bar.currentMessage()
        message_width = status_bar.fontMetrics().horizontalAdvance(message) + 16 if message else 0
        message_width = min(message_width, status_bar.width() // 3)
        taken = self._spinner.width() + self._height_reserve.width() + 40  # + size grip, spacing
        available = status_bar.width() - message_width - taken
        bar = self._stale_bar
        bar.setMaximumWidth(max(bar.minimumSizeHint().width(), min(bar.content_width(), available)))

    def _refresh_stale_bar(self, *_args) -> None:
        """Show, in the status bar, the notice of the view that is visible now (current tab of the
        current dataset); nothing if that view has none or it is not active. A view that is
        computing while hidden shows itself only through the spinner.

        Inserted before the spinner (`insertPermanentWidget` at 0) so it sits directly to its
        left whichever of the two came first, and removed rather than hidden for the reason
        given at `_on_busy_count_changed`."""
        view = self._current_view()
        show = self._stale_bar.show_state(getattr(view, "stale_hint", None))
        if show and not self._stale_bar_shown:
            self.statusBar().insertPermanentWidget(0, self._stale_bar)
            self._stale_bar.show()
            self._stale_bar_shown = True
        elif not show and self._stale_bar_shown:
            self._stale_bar.hide()
            self.statusBar().removeWidget(self._stale_bar)
            self._stale_bar_shown = False
        if self._stale_bar_shown:
            self._fit_stale_bar()

    def _open_dataset(self) -> None:
        settings = make_settings()
        epos_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open .epos file",
            str(settings.value(LAST_EPOS_DIR, "") or ""),
            EPOS_FILES,
        )
        if not epos_path:
            return
        _diagnostics.step(f"dialog: open dataset, chose {Path(epos_path).name}")
        settings.setValue(LAST_EPOS_DIR, str(Path(epos_path).parent))

        self._start_load(Path(epos_path), self._ask_rrng_path())

    def _ask_rrng_path(self) -> Path | None:
        """Ask for the optional range file, starting in the folder the last one came from."""
        settings = make_settings()
        rrng_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open .rrng range file (optional, Cancel to skip)",
            str(settings.value(LAST_RRNG_DIR, "") or ""),
            RRNG_FILES,
        )
        if not rrng_path:
            return None
        settings.setValue(LAST_RRNG_DIR, str(Path(rrng_path).parent))
        return Path(rrng_path)

    def _on_recent_action_triggered(self, _checked: bool = False) -> None:
        """A recent-files entry was chosen: open it. The entry is found by the action that sent the
        signal (`_recent_actions` maps each entry to its action)."""
        action = self.sender()
        for (epos, rrng), entry_action in self._recent_actions.items():
            if entry_action is action:
                self._open_recent(epos, rrng)
                return

    def _open_recent(self, epos: str, rrng: str) -> None:
        """Reopen a recent .epos file, with the range file it was last loaded with if that still
        exists; otherwise ask for one, as when opening a file normally.

        Uses the background check's result (`_RecentFileChecker`) rather than checking here:
        on an unreachable network path that would freeze the window. While the check is still
        running, or if it found the file missing, only a status bar message is shown.
        """
        name = Path(epos).name
        state = self._recent_state.get((epos, rrng))
        if state is None:
            self.statusBar().showMessage(
                f"Still checking whether {name} is reachable -- try again in a moment.", 5000
            )
            return
        epos_exists, rrng_exists = state
        if not epos_exists:
            self.statusBar().showMessage(f"{name} was not found (missing or unreachable).", 5000)
            return
        self._start_load(Path(epos), Path(rrng) if rrng_exists else self._ask_rrng_path())

    def _rebuild_recent_menu(self) -> None:
        """Fill "Recent files" from the stored list: one entry per .epos file, plus "Remove missing
        entries". Shown at once, with no file system access here; each entry's existence is
        (re)checked in the background and a missing one grayed out once that check returns
        (`_on_recent_file_checked`)."""
        menu = self._recent_menu
        menu.clear()
        self._recent_actions = {}
        self._recent_remove_action = None
        entries = read_recent_files(make_settings())
        if not entries:
            menu.addAction("No recent files").setEnabled(False)
            return

        for epos, rrng in entries:
            action = menu.addAction("")
            action.setToolTip(f"{epos}\nRange file: {rrng}" if rrng else epos)
            # One bound method for every entry, which finds the entry by its action
            # (`_on_recent_action_triggered`), not a lambda per entry capturing `self` (see "Code conventions" in CONTRIBUTING.md).
            action.triggered.connect(self._on_recent_action_triggered)
            self._recent_actions[(epos, rrng)] = action
            self._update_recent_action(epos, rrng)

        menu.addSeparator()
        self._recent_remove_action = menu.addAction("Remove missing entries")
        self._recent_remove_action.triggered.connect(self._remove_missing_recent_files)
        self._update_recent_remove_action()

        for epos, rrng in entries:
            self._recent_checker.start(epos, rrng)

    def _update_recent_action(self, epos: str, rrng: str) -> None:
        action = self._recent_actions.get((epos, rrng))
        if action is None:
            return
        name = Path(epos).name.replace("&", "&&")  # a lone "&" would mark a mnemonic
        state = self._recent_state.get((epos, rrng))
        missing = state is not None and not state[0]
        action.setText(f"{name} (missing)" if missing else name)
        action.setEnabled(not missing)

    def _update_recent_remove_action(self) -> None:
        if self._recent_remove_action is not None:
            self._recent_remove_action.setEnabled(
                any(not self._recent_state.get(key, (True, True))[0] for key in self._recent_actions)
            )

    def _on_recent_file_checked(
        self, epos: str, rrng: str, epos_exists: bool, rrng_exists: bool
    ) -> None:
        self._recent_state[(epos, rrng)] = (epos_exists, rrng_exists)
        self._update_recent_action(epos, rrng)
        self._update_recent_remove_action()

    def _remove_missing_recent_files(self) -> None:
        """Drop the entries the background check found missing; unchecked ones stay."""
        settings = make_settings()
        entries = read_recent_files(settings)
        kept = [entry for entry in entries if self._recent_state.get(entry, (True, True))[0]]
        write_recent_files(settings, kept)
        self._rebuild_recent_menu()

    def _record_recent_file(self, epos_path: Path, rrng_path: Path | None) -> None:
        settings = make_settings()
        entries = updated_recent_files(
            read_recent_files(settings), str(epos_path), str(rrng_path) if rrng_path else ""
        )
        write_recent_files(settings, entries)
        self._rebuild_recent_menu()

    def _start_load(self, epos_path: Path, rrng_path: Path | None) -> None:
        _diagnostics.step(
            f"loading {epos_path.name}" + (f" with {rrng_path.name}" if rrng_path is not None else ", no range file")
            + f"; {len(self._datasets)} dataset(s) loaded"
        )
        self._pending_load = (epos_path, rrng_path)
        self._open_action.setEnabled(False)
        self._recent_menu.setEnabled(False)
        self.statusBar().showMessage(f"Loading {epos_path.name}...")

        self._worker = LoadWorker(epos_path, rrng_path, self)
        self._worker.status.connect(self.statusBar().showMessage)
        self._worker.finished_dataset.connect(self._on_dataset_loaded)
        self._worker.failed.connect(self._on_load_failed)
        self._worker.finished.connect(self._on_load_finished)
        self._worker.start()

    def _on_load_finished(self) -> None:
        self._open_action.setEnabled(True)
        self._recent_menu.setEnabled(True)

    def _on_dataset_loaded(self, dataset: Dataset) -> None:
        if self._pending_load is not None:
            self._record_recent_file(*self._pending_load)
            self._pending_load = None
        self._datasets.append(dataset)
        self._dataset_list.addItem(QListWidgetItem(dataset.label()))
        self._dataset_list.update_item_tooltips()

        tabs = _DatasetTabs()
        tabs.tabBar().set_tile_margins(*self._corner.tile_margins)
        views: dict[str, QWidget] = {}  # by class name; added to the tabs in the order of `VIEW_TABS`
        mass_spectrum_view = MassSpectrumView()
        mass_spectrum_view.set_dataset(dataset)
        views[type(mass_spectrum_view).__name__] = mass_spectrum_view

        multiplicity_view = MultiplicityView()
        multiplicity_view.set_dataset(dataset)
        views[type(multiplicity_view).__name__] = multiplicity_view

        pulse_statistics_view = PulseStatisticsView()
        pulse_statistics_view.set_dataset(dataset)
        views[type(pulse_statistics_view).__name__] = pulse_statistics_view

        composition_view = CompositionView()
        composition_view.set_dataset(dataset)
        views[type(composition_view).__name__] = composition_view

        coevaporation_view = CoevaporationView()
        coevaporation_view.set_dataset(dataset)
        views[type(coevaporation_view).__name__] = coevaporation_view

        succession_view = SuccessionView()
        succession_view.set_dataset(dataset)
        views[type(succession_view).__name__] = succession_view

        field_view = FieldView()
        field_view.set_dataset(dataset)
        views[type(field_view).__name__] = field_view

        saxey_view = SaxeyView()
        saxey_view.set_dataset(dataset)
        # The multiplicity tile's large number comes from "Decay channels" (issue #98) ...
        saxey_view.decay_result_ready.connect(multiplicity_view.refresh_assigned_channels)
        # ... and the tile counts "Decay channels" itself when they are not counted yet: the Saxey
        # view then shows that result (follow-up study to #95).
        multiplicity_view.decay_result_ready.connect(saxey_view.refresh_decay_from_cache)
        views[type(saxey_view).__name__] = saxey_view

        interface_view = InterfaceView()
        interface_view.set_dataset(dataset)
        views[type(interface_view).__name__] = interface_view

        correlations_view = CorrelationsView()
        correlations_view.set_dataset(dataset)
        views[type(correlations_view).__name__] = correlations_view

        pme_volume_view = PmeVolumeView()
        pme_volume_view.set_dataset(dataset)
        views[type(pme_volume_view).__name__] = pme_volume_view

        # Every species-aware view reads dataset.effective_ranges, not
        # dataset.ranges directly (see load_worker.Dataset). Tracked here,
        # aligned by index with self._datasets, so
        # _on_species_selection_changed can refresh exactly these nine for
        # whichever dataset is currently selected — see module docstring.
        self._species_aware_views.append((
            mass_spectrum_view,
            multiplicity_view,
            composition_view,
            coevaporation_view,
            succession_view,
            field_view,
            saxey_view,
            interface_view,
            pme_volume_view,
        ))

        dead_time_view = DeadTimeView()
        dead_time_view.set_dataset(dataset)
        views[type(dead_time_view).__name__] = dead_time_view

        pair_correlation_view = PairCorrelationView()
        pair_correlation_view.set_dataset(dataset)
        views[type(pair_correlation_view).__name__] = pair_correlation_view

        for spec in VIEW_TABS:
            tabs.add_view(views[spec.view], spec)
        self._restore_view_layout(tabs)
        for i in range(tabs.count()):
            hint = getattr(tabs.widget(i), "stale_hint", None)
            if hint is not None:
                hint.changed.connect(self._refresh_stale_bar)
        tabs.currentChanged.connect(self._refresh_stale_bar)
        self._view_area.addWidget(tabs)
        self._dataset_list.setCurrentRow(self._dataset_list.count() - 1)

        self.statusBar().showMessage(f"Loaded {dataset.name}", 5000)
        self._trace_loaded(dataset)
        tabs.currentChanged.connect(self._trace_tab)

    def _trace_loaded(self, dataset: Dataset) -> None:
        mapped, own = _diagnostics.dataset_memory(dataset)
        _diagnostics.step(
            f"dataset loaded: {dataset.name}, {dataset.n_ions} ions, {dataset.n_events} events, "
            f"{_diagnostics.gib(mapped)} mapped from the file + {_diagnostics.gib(own)} in memory, "
            f"{_diagnostics.network_text(dataset)}; {len(self._datasets)} dataset(s) loaded"
        )
        self._memory_watch.check("dataset loaded")

    def _trace_tab(self, index: int) -> None:
        tabs = self.sender()
        if not isinstance(tabs, QTabWidget) or index < 0:
            return
        row = self._view_area.indexOf(tabs)
        name = self._datasets[row].name if 0 <= row < len(self._datasets) else "?"
        _diagnostics.step(f"tab shown: {tabs.tabText(index)} ({name})")

    def _show_about(self) -> None:
        """Help -> About LIME: one dialog at a time, not modal (it deletes itself when closed)."""
        dialog = getattr(self, "_about_dialog", None)
        if dialog is not None and shiboken6.isValid(dialog):
            dialog.raise_()
            dialog.activateWindow()
            return
        self._about_dialog = AboutDialog(self)
        self._about_dialog.show()
        _diagnostics.step("dialog: About LIME")

    def _open_user_guide(self) -> None:
        """Help -> User guide: the guide at its beginning."""
        self._open_guide_at(None)

    def _open_user_guide_chapter(self) -> None:
        """F1: the guide at the chapter of the tab shown (of the meta analysis page while it is shown),
        at its beginning while no dataset is loaded."""
        view = self._current_view()
        anchor = None
        if view is self._meta_view:
            anchor = CODE_REFERENCES[META_ENTRY_TEXT].guide
        elif view is not None and type(view).__name__ in TAB_BY_VIEW:
            anchor = CODE_REFERENCES[TAB_BY_VIEW[type(view).__name__].name].guide
        self._open_guide_at(anchor)

    def _open_guide_at(self, anchor: str | None) -> None:
        _diagnostics.step(f"user guide opened at {anchor or 'its beginning'}")
        if not _user_guide.open_guide(anchor):
            self.statusBar().showMessage("Could not open the user guide; the log file says why (Help → Open log folder).", 10_000)

    def _open_log_folder(self) -> None:
        directory = _log_file.log_directory()  # through the module: tests redirect it
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))
        _diagnostics.step("log folder opened")

    def _save_diagnostic_report(self) -> None:
        """Help -> Save diagnostic report…: a ZIP of the log files, the crash logs and the system
        (`_diagnostics.write_diagnostic_report`), where the user chooses."""
        from datetime import datetime

        from PySide6.QtCore import QStandardPaths
        from PySide6.QtWidgets import QMessageBox

        _diagnostics.step("dialog: save diagnostic report")
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        name = f"lime-diagnostic-report-{datetime.now().astimezone().strftime('%Y-%m-%d_%H%M%S')}.zip"
        path, _ = QFileDialog.getSaveFileName(self, "Save diagnostic report", str(Path(folder) / name), "ZIP files (*.zip)")
        if not path:
            return
        try:
            written = _diagnostics.write_diagnostic_report(Path(path), _log_file.log_directory())
        except OSError as exc:
            QMessageBox.warning(self, "Save diagnostic report", f"The report could not be saved: {exc}")
            return
        self.statusBar().showMessage(f"Diagnostic report saved: {written}", 10_000)

    def _frame_size(self) -> QSize:
        """What the window's frame (title bar, borders) adds to its client rectangle. Known once the
        native window exists, which `winId()` makes happen without showing it."""
        self.winId()
        return self.frameSize() - self.size()

    def _restore_window_state(self) -> None:
        """Restore window geometry, maximized state, the left column's width and its split
        between dataset list and species selector from the last session. A saved position no longer on any connected screen (e.g. a monitor since
        unplugged, see `window_is_reachable`) is replaced by the saved size centered on the
        primary screen; a size larger than the screen is cut to it (`fit_window_rect`)."""
        settings = make_settings()
        rect = settings.value(WINDOW_GEOMETRY)
        if isinstance(rect, QRect) and rect.isValid():
            screens, primary = _screen_rects()
            self.setGeometry(fit_window_rect(rect, screens, primary, self._frame_size()))
        if settings.value(WINDOW_MAXIMIZED, False, type=bool):
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        # Implausible values (a column dragged shut, or a never-laid-out placeholder) are
        # discarded and the default split kept, see _splitter_common.
        width = settings.value(LEFT_COLUMN_WIDTH, 0, type=int)
        if _MIN_LEFT_COLUMN_WIDTH <= width < PLACEHOLDER_SIZE:
            self._main_splitter.setSizes([width, 1_000_000])
        restore_splitter_state(self._left_splitter, settings.value(LEFT_COLUMN_SPLIT))

    def _fit_corner(self) -> CornerGeometry:
        """Make the gaps in the top left corner a cross (`corner_geometry`): the margins of every tab
        bar's tiles, the height of "Meta analysis", the spacing below it and the main splitter's
        handle. Again whenever the font, the style or the pixel density changes."""
        probe = self._meta_entry.tabs_probe()
        geometry = corner_geometry(self._meta_entry, self._dataset_list, probe)
        self._corner = geometry
        for tabs in (probe, *(self._view_area.widget(i) for i in range(self._view_area.count()))):
            if isinstance(tabs, _DatasetTabs):
                tabs.tabBar().set_tile_margins(*geometry.tile_margins)
        self._meta_entry.set_height(geometry.meta_height)
        self._column_layout.setSpacing(geometry.column_spacing)
        self._main_splitter.setHandleWidth(geometry.handle_width)
        return geometry

    def _restore_view_layout(self, tabs: QTabWidget) -> None:
        """Apply the saved view splitter positions and active tab to a new dataset's tabs."""
        migrate_renamed_views()
        settings = make_settings()
        discard_splits_before_issue_149(settings)
        for i in range(tabs.count()):
            view = tabs.widget(i)
            for index, splitter in enumerate(view.findChildren(QSplitter)):
                track_layout(splitter)
                # A state with a too-narrow pane or placeholder sizes is discarded; the view
                # keeps its default split (see _splitter_common).
                restore_splitter_state(
                    splitter, settings.value(view_splitter_key(type(view).__name__, index))
                )
            if hasattr(view, "restore_display_splits"):  # a split per display (3D PME: 3D, 2D)
                view.restore_display_splits(settings.value(view_display_splits_key(type(view).__name__), ""))
        index = tabs.view_index(self._saved_active_view(settings))
        if index >= 0:
            tabs.setCurrentIndex(index)

    @staticmethod
    def _saved_active_view(settings) -> str:
        """The class name of the view that was open last. Remembered by class, not by position or
        title (issue #92): a tab may move or be renamed. Before that, the title was stored
        (`ACTIVE_TAB`), which is read as long as no class name has been stored."""
        name = settings.value(ACTIVE_VIEW, "")
        if name:
            return str(name)
        return LEGACY_TITLES.get(str(settings.value(ACTIVE_TAB, "")), "")

    def _save_window_state(self) -> None:
        """Save what `_restore_window_state`/`_restore_view_layout` restore. The view layout
        comes from the currently selected dataset's tabs; with no dataset open, the previously
        saved view layout is left as it was. A splitter is only saved once it has been laid out
        (`was_laid_out`); one whose tab was never shown keeps its earlier saved state instead of
        overwriting it with placeholder sizes."""
        settings = make_settings()
        settings.setValue(
            WINDOW_GEOMETRY, self.normalGeometry() if self.isMaximized() else self.geometry()
        )
        settings.setValue(WINDOW_MAXIMIZED, self.isMaximized())
        if was_laid_out(self._main_splitter):
            settings.setValue(LEFT_COLUMN_WIDTH, self._main_splitter.sizes()[0])
        if was_laid_out(self._left_splitter):
            settings.setValue(LEFT_COLUMN_SPLIT, self._left_splitter.saveState())

        tabs = self._view_area.currentWidget()
        if tabs is None:
            return
        settings.setValue(ACTIVE_VIEW, type(tabs.currentWidget()).__name__)
        settings.remove(ACTIVE_TAB)  # the title it was stored by before issue #92
        for i in range(tabs.count()):
            view = tabs.widget(i)
            for index, splitter in enumerate(view.findChildren(QSplitter)):
                # only a split the user chose (a divider dragged, a saved state restored): the program's
                # own is sized again at the next start (issue #149)
                if was_laid_out(splitter) and is_user_split(splitter):
                    settings.setValue(view_splitter_key(type(view).__name__, index), splitter.saveState())
            splits = view.display_splits() if hasattr(view, "display_splits") else None
            if splits:
                settings.setValue(view_display_splits_key(type(view).__name__), splits)

    def closeEvent(self, event) -> None:
        _diagnostics.step(f"window closed; {len(self._datasets)} dataset(s) loaded")
        self._memory_watch.stop()
        self._save_window_state()
        for extra in self.findChildren(QWidget, "about_extras_window"):  # a window opened from the About dialog
            extra.close()
        # The process ends, and the views go with the interpreter, when no event loop runs any
        # more: stop every dataset's workers and timers first, as closing one dataset does, so no
        # worker is still computing (and collecting garbage) then (issue #42).
        for index in range(self._view_area.count()):
            tabs = self._view_area.widget(index)
            self._stop_dataset_workers(tabs)
            self._stop_dataset_timers(tabs)
        self._meta_view.stop()
        super().closeEvent(event)

    def meta_analysis_shown(self) -> bool:
        return self._right_area.currentWidget() is self._meta_view

    def _show_meta_analysis(self, *_args) -> None:
        """Show the meta analysis page (issue #114); the dataset list keeps its current row."""
        if not self.meta_analysis_shown():
            _diagnostics.step("meta analysis shown")
        self._right_area.setCurrentWidget(self._meta_view)
        self._meta_entry.item(0).setSelected(True)
        self._dataset_list.clearSelection()
        self._refresh_stale_bar()

    def _on_meta_entry_selection(self) -> None:
        if self._meta_entry.item(0).isSelected() and not self.meta_analysis_shown():
            self._show_meta_analysis()

    def _show_dataset_tabs(self, *_args) -> None:
        """Show the tabs of the current dataset again (a dataset was selected, pressed or loaded)."""
        self._right_area.setCurrentWidget(self._view_area)
        self._meta_entry.clearSelection()
        self._meta_entry.setCurrentRow(-1)
        item = self._dataset_list.currentItem()
        if item is not None:
            item.setSelected(True)
        self._refresh_stale_bar()

    def _on_dataset_selected(self, row: int) -> None:
        if self.meta_analysis_shown() and 0 <= row < len(self._datasets):
            self._show_dataset_tabs()
        if 0 <= row < self._view_area.count():
            self._view_area.setCurrentIndex(row)
        if 0 <= row < len(self._datasets):
            self._species_selector_view.set_dataset(self._datasets[row])
            _diagnostics.step(f"dataset shown: {self._datasets[row].name}")
        else:
            # No dataset selected — the list is empty (e.g. the last
            # dataset was just removed, see _remove_dataset). Without this,
            # the selector would keep showing the removed dataset's species.
            self._species_selector_view.set_dataset(None)
        self._refresh_stale_bar()

    def _on_dataset_list_context_menu(self, pos: QPoint) -> None:
        item = self._dataset_list.itemAt(pos)
        if item is not None:
            self._dataset_list.setCurrentItem(item)
        if self._dataset_list.currentRow() < 0:
            return

        menu = QMenu(self._dataset_list)
        remove_action = menu.addAction("Remove dataset")
        remove_action.triggered.connect(self._remove_current_dataset)
        menu.exec(self._dataset_list.mapToGlobal(pos))

    def _remove_current_dataset(self) -> None:
        self._remove_dataset(self._dataset_list.currentRow())

    def _remove_dataset(self, row: int) -> None:
        """Discard the dataset at `row`: its list entry, view-area page, and the two lists kept aligned with it by index.

        `_stop_dataset_workers` runs first and blocks: it asks a worker that
        can stop between blocks (`CancellableBusyThread`: the Saxey and pair
        correlation computations) to do so, and the other per-dataset
        views' `QThread` workers run one bounded `numpy` computation start
        to finish. Waiting for whichever one is currently running is the
        only way to guarantee it is safe to delete the `QThread` object —
        Qt aborts if a running one is destroyed instead. `_view_area`,
        `_datasets` and `_species_aware_views` are all brought in sync with
        the removal *before* `self._dataset_list.takeItem(row)`, so that if
        it does end up re-syncing the selection (see below), it indexes
        into all three at their already-correct, post-removal length.

        `currentRowChanged` is disconnected around `takeItem` itself and
        `_on_dataset_selected` is instead called explicitly afterwards, from
        `self._dataset_list.currentRow()` rather than trusting whatever row
        the signal would have carried: confirmed directly that removing the
        *current* row out of more than two reports the row its new current
        item held *before* the removal, not its actual row afterwards (e.g.
        removing row 1 of ['a','b','c'] while 'b' is current reports the
        new current row as 2, when 'c' — the new current item — is actually
        now at row 1). Guarded against by `_on_dataset_selected` itself
        (`0 <= row < len(...)`) for a moment, but the stale-argument case
        also passes that guard's failure branch and would wrongly clear the
        species selector, hence resyncing from `currentRow()` explicitly
        rather than the signal's argument.
        """
        if not (0 <= row < len(self._datasets)):
            return

        tabs = self._view_area.widget(row)
        self._stop_dataset_workers(tabs)
        self._stop_dataset_timers(tabs)

        dataset = self._datasets[row]
        results = getattr(dataset, "results", None)
        if results is not None:
            results.clear()  # the cached results go with the dataset, not with the last reference
            shared = getattr(dataset, "shared", None)
            if shared is not None:
                shared.forget()
        self._view_area.removeWidget(tabs)
        del self._datasets[row]
        del self._species_aware_views[row]
        tabs.destroyed.connect(_collect_garbage_soon)  # their garbage goes in the main thread
        tabs.deleteLater()

        self._dataset_list.currentRowChanged.disconnect(self._on_dataset_selected)
        try:
            self._dataset_list.takeItem(row)
        finally:
            self._dataset_list.currentRowChanged.connect(self._on_dataset_selected)
        self._on_dataset_selected(self._dataset_list.currentRow())

        self.statusBar().showMessage(f"Removed {dataset.name}", 5000)
        _diagnostics.step(f"dataset removed: {dataset.name}; {len(self._datasets)} dataset(s) loaded")
        self._memory_watch.check("dataset removed")

    def _stop_dataset_workers(self, tabs: QTabWidget) -> None:
        """Block signals on and wait for every `QThread` worker owned by `tabs`'s views.

        Generic over every per-dataset view rather than naming each view's
        own worker attribute (`_worker`, and `_bounds_worker` on
        `PmeVolumeView`/`InterfaceView`): every one of them is a plain
        instance attribute holding either `None` or a `BusyThread`
        (`_busy.py` — every worker in `app/` is one), so scanning
        `vars(view)` finds them all without main_window.py needing to know
        each view's internals. Signals are blocked before waiting so a
        worker that finishes mid-wait cannot still deliver a result/failure
        signal into a view that is about to be deleted.

        `force_finish()` is called on a worker found still running *before*
        its signals are blocked: `BusyThread` otherwise only decrements the
        shared busy count from its own `finished` signal, which the
        `blockSignals(True)` right after this would silently swallow —
        permanently leaking one count, and with it the loading spinner,
        for a view (and its dataset) removed while a computation of its
        own was still in flight.
        """
        for index in range(tabs.count()):
            view = tabs.widget(index)
            for attr in vars(view).values():
                if isinstance(attr, BusyThread):
                    if attr.isRunning():
                        # A worker that can stop between blocks does, so the wait below is a
                        # moment, not the rest of a computation whose result nobody can use.
                        request_cancel = getattr(attr, "request_cancel", None)
                        if request_cancel is not None:
                            request_cancel()
                        attr.force_finish()
                    attr.blockSignals(True)
                    if attr.isRunning():
                        attr.wait()

    def _stop_dataset_timers(self, tabs: QTabWidget) -> None:
        """Stop every `GLVolumeScene`'s axis-label/scale-bar reprojection timer owned by `tabs`'s views.

        Mirrors `_stop_dataset_workers`, generically over `vars(view)`
        again — `PmeVolumeView`/`InterfaceView` each keep one `GLVolumeScene`
        (`_gl_volume_common.py`) for their 3D scene's axis cross, labels and
        scale bar. Its own `QTimer` is now parented to its `GLViewWidget`
        and therefore destroyed together with it (see `GLVolumeScene`'s
        `__init__`), which already prevents the crash this used to cause —
        the timer ticking after `deleteLater()` had removed the widgets it
        reprojects onto, reaching into an already-destroyed C++ object
        ("Internal C++ object ... already deleted"). Calling `stop()` here
        immediately, rather than relying on that parenting alone, closes
        the gap between `tabs.deleteLater()` being posted (below) and
        actually processed, during which the widgets are still alive and
        the timer could otherwise still tick once or twice more for no
        purpose.
        """
        for index in range(tabs.count()):
            view = tabs.widget(index)
            for attr in vars(view).values():
                if isinstance(attr, GLVolumeScene):
                    attr.stop()

    def _on_species_selection_changed(self) -> None:
        """Refresh the currently selected dataset's species-aware views after a (de)selection.

        `self._species_selector_view` is shared across every dataset (see
        module docstring), so unlike a per-dataset callback this must look
        up which dataset it is currently showing — always the one selected
        in `self._dataset_list`, by construction of `_on_dataset_selected`
        — rather than closing over one dataset's views directly.
        """
        row = self._dataset_list.currentRow()
        if 0 <= row < len(self._species_aware_views):
            for view in self._species_aware_views[row]:
                view.refresh_species_selection()

    def _on_load_failed(self, message: str) -> None:
        """Report a failed load in the status bar, without opening a dialog.

        A load has no view yet to show an inline banner in (the dataset's
        views are only built by `_on_dataset_loaded`), so the status bar is
        the one place for it. Deliberately given no timeout, unlike
        `_on_dataset_loaded`'s "Loaded ..." message: nothing else would
        record that the file did not load, so it stays until the next
        status message (e.g. the next `_start_load`) replaces it. A blocking
        `QMessageBox` here would stall the event loop the same way the
        views' old `_on_failed` dialogs did (see `_error_common.py`).
        """
        self._pending_load = None
        self.statusBar().showMessage(f"Failed to load dataset: {message}")
        _diagnostics.step(f"loading failed: {_diagnostics.failure_text(message)}")

    def _on_theme_toggled(self, checked: bool) -> None:
        set_theme(LIGHT if checked else DARK)

    def follow_color_scheme(self) -> None:
        """Let the plot theme follow the application's color scheme, i.e. that of Windows (issue #128):
        light plots in light mode, dark ones in dark mode, now and at every change of the scheme while
        the program runs. "View → Light plot background" overrides it until the scheme changes again.

        Called by `main()`, not by `__init__`: the tests build many windows and expect the plot theme
        they set themselves, whatever the scheme of the machine they run on."""
        hints = QApplication.instance().styleHints()
        hints.colorSchemeChanged.connect(self._on_color_scheme_changed)  # a bound method (see "Code conventions" in CONTRIBUTING.md)
        self._on_color_scheme_changed()

    def _on_color_scheme_changed(self, _scheme=None) -> None:
        light = not is_dark_scheme(QApplication.instance())
        if self._light_theme_action.isChecked() == light:
            set_theme(LIGHT if light else DARK)  # the entry already shows it; the theme may not yet
        else:
            self._light_theme_action.setChecked(light)  # sets the theme through `_on_theme_toggled`

    def _current_view(self):
        """The visible view widget in the currently selected dataset's tabs, or `None` if no dataset is
        loaded; the meta analysis page while it is shown."""
        if self.meta_analysis_shown():
            return self._meta_view
        tabs = self._view_area.currentWidget()
        return tabs.currentWidget() if isinstance(tabs, QTabWidget) else None
