"""Panels share edges and gaps: the main window's left column, the tab area and every tab (issue #134).

Before, the dataset list was wider than the species selection list (the species selection had the
style's 9 px margins, the dataset list none), "Select all"/"Remove all" were narrower than the list,
the left column ended 9 px above the tab area, and the gaps between panels were 2, 4, 5 or 6 px.
`_layout_metrics` now holds one set of numbers for all of them.

Measured on the shown main window with a dataset, at its minimum size, 1400 x 900 and 1920 x 1080,
under the Windows 11 and the Fusion style, light and dark. Exact to the pixel.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

pytest.importorskip("PySide6")

from gui_helpers import show_at
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QBoxLayout,
    QLabel,
    QSplitter,
    QStyleFactory,
    QVBoxLayout,
    QWidget,
)
from test_app import _close_widget, _pump_events
from test_palette import _scheme, system  # noqa: F401  (`system`: a fixture)
from test_succession_view import RRNG, _write_epos

from lime_apt.app import _busy
from lime_apt.app._layout_metrics import (
    GAP,
    OUTER_MARGIN,
    PADDING,
    PanelBackground,
)

SIZES = [None, (1400, 900), (1920, 1080)]  # None: the window's minimum size
SCHEMES = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}


@pytest.fixture(params=["windows11", "fusion"])
def style(request):
    app = QApplication.instance() or QApplication([])
    styles = QStyleFactory.keys()  # a list of names, not a dict
    if request.param not in (name.lower() for name in styles):
        pytest.skip(f"no {request.param} style here")
    before = app.style().name()
    app.setStyle(request.param)
    try:
        yield request.param
    finally:
        app.setStyle(before)


@pytest.fixture(params=list(SCHEMES))
def scheme(request, system):  # noqa: F811
    _scheme(SCHEMES[request.param])
    system.install()  # the brand palette and, light under Windows 11, the button style sheet, as in the app
    return request.param


def _settle(app, window, timeout: float = 20.0) -> None:
    """Until no worker runs and the window's layout has stopped changing for several passes (a
    `FlowLayout` and a square plot settle over more than one)."""
    import time

    def snapshot():
        return tuple(
            (w.x(), w.y(), w.width(), w.height()) for w in window.findChildren(QWidget) if w.isVisible()
        )

    deadline = time.monotonic() + timeout
    last, quiet = None, 0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
        now = snapshot()
        quiet = quiet + 1 if now == last and _busy._count == 0 else 0
        last = now
        if quiet >= 8:
            return
    raise AssertionError("the layout did not settle")


def _window(tmp_path):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    _write_epos(tmp_path / "m.epos", n_events=3000)
    (tmp_path / "m.rrng").write_text(RRNG)
    window = MainWindow()
    try:
        window._on_dataset_loaded(
            Dataset(name="m", epos=read_epos(tmp_path / "m.epos"), ranges=read_rrng(tmp_path / "m.rrng"))
        )
        _pump_events(app, seconds=0.5)
    except BaseException:
        _close_widget(window)
        raise
    return app, window


def _show(app, window, size) -> str:
    if size is None:
        hint = window.minimumSizeHint()
        size = (hint.width(), hint.height())
    show_at(window, *size)
    _settle(app, window)
    return f"{window.width()} x {window.height()}"


def _rect(widget: QWidget, ref: QWidget) -> QRect:
    return QRect(widget.mapTo(ref, QPoint(0, 0)), widget.size())


def _edges(rect: QRect) -> tuple[int, int]:
    return rect.left(), rect.right()


# -- the left column ------------------------------------------------------------------------------


def _left_column_problems(window) -> list[str]:
    selector = window._species_selector_view
    select, remove = selector._select_all_button, selector._remove_all_button
    central = window.centralWidget()
    tabs = _rect(window._right_area, central)
    area = central.rect()
    panels = {
        "Meta analysis": window._meta_entry,
        "dataset list": window._dataset_list,
        "Species selection heading": selector._heading_label,
        "species list": selector._list,
    }
    rects = {name: _rect(w, central) for name, w in panels.items()}
    left, right = rects["Meta analysis"].left(), rects["Meta analysis"].right()
    problems = [
        f"{name}: x {r.left()}..{r.right()}, the column x {left}..{right}"
        for name, r in rects.items()
        if _edges(r) != (left, right)
    ]
    a, b = _rect(select, central), _rect(remove, central)
    if a.width() != b.width():
        problems.append(f"buttons {a.width()} and {b.width()} px wide")
    if a.top() == b.top():  # side by side: together as wide as the column
        if (a.left(), b.right()) != (left, right):
            problems.append(f"buttons side by side x {a.left()}..{b.right()}, the column x {left}..{right}")
        if b.left() - a.right() - 1 not in (GAP, GAP + 1):  # an odd remainder goes into the gap
            problems.append(f"gap between the buttons {b.left() - a.right() - 1}")
    else:  # stacked: each as wide as the column
        for name, r in (("Select all", a), ("Remove all", b)):
            if _edges(r) != (left, right):
                problems.append(f"{name} x {r.left()}..{r.right()}, the column x {left}..{right}")
    # top and bottom as the tab area's
    top, bottom = rects["Meta analysis"].top(), rects["species list"].bottom()
    if (top, bottom) != (tabs.top(), tabs.bottom()):
        problems.append(f"the column y {top}..{bottom}, the tab area y {tabs.top()}..{tabs.bottom()}")
    # gaps, top to bottom, and to the tab area
    buttons_bottom = max(a.bottom(), b.bottom())
    stacked = [
        ("Meta analysis", rects["Meta analysis"]),
        ("dataset list", rects["dataset list"]),
        ("Species selection heading", rects["Species selection heading"]),
        ("buttons", QRect(a.topLeft(), QPoint(b.right(), buttons_bottom)) if a.top() == b.top() else a),
    ]
    if a.top() != b.top():
        stacked.append(("Remove all", b))
    stacked.append(("species list", rects["species list"]))
    # Below "Meta analysis" and beside the column the *drawn* gap is `GAP` (`test_the_corner_is_a_cross_
    # of_equal_gaps`): the widgets' gap is `GAP` less the insets the style draws the frames at.
    corner = window._corner
    for (name_a, ra), (name_b, rb) in pairwise(stacked):
        wanted = corner.column_spacing if name_a == "Meta analysis" else GAP
        if rb.top() - ra.bottom() - 1 != wanted:
            problems.append(f"gap {name_a} -> {name_b}: {rb.top() - ra.bottom() - 1}, not {wanted}")
    if tabs.left() - right - 1 != corner.handle_width:
        problems.append(f"gap left column -> tab area: {tabs.left() - right - 1}, not {corner.handle_width}")
    margins = (left - area.left(), top - area.top(), area.right() - tabs.right(), area.bottom() - tabs.bottom())
    if margins != (OUTER_MARGIN,) * 4:
        problems.append(f"outer margins (left, top, right, bottom) {margins}")
    return problems


def test_the_left_column_shares_the_edges_and_gaps_of_the_tab_area(tmp_path, style, scheme):
    """Every panel and button of the left column on the same left and right edge; "Select all" and
    "Remove all" equally wide, stacked each as wide as the column, side by side half of it; the
    column's top and bottom those of the tab area; `GAP` between neighbouring panels and
    `OUTER_MARGIN` around the content."""
    app, window = _window(tmp_path)
    try:
        problems = []
        for size in SIZES:
            shown = _show(app, window, size)
            problems += [f"{shown}: {p}" for p in _left_column_problems(window)]
        assert not problems, f"{style}, {scheme}:\n" + "\n".join(problems)
    finally:
        _close_widget(window)


def test_the_buttons_go_side_by_side_in_a_wide_column(tmp_path, style, scheme):
    """Dragged wide, the column puts the two buttons side by side, each half as wide; the edges
    and gaps hold there too. The column's minimum width stays that of before (the buttons are
    narrower): on the old state (e380b79) the heading "Species selection" and the style's layout
    margins on both sides of the species selection, 95 + 9 + 9 = 113 px under both styles on
    Windows. Computed from the fonts and the style here: under Linux the bold heading alone is wider
    (the column's minimum 118 px in the Linux workflow, issue #146)."""
    from PySide6.QtWidgets import QStyle

    app, window = _window(tmp_path)
    try:
        show_at(window, 1400, 900)
        window._main_splitter.setSizes([400, 1_000_000])
        _settle(app, window)
        selector = window._species_selector_view
        a, b = selector._select_all_button, selector._remove_all_button
        assert a.y() == b.y(), "side by side in a column 400 px wide"
        assert _left_column_problems(window) == []
        metric = selector.style().pixelMetric
        before = (
            selector._heading_label.minimumSizeHint().width()
            + metric(QStyle.PixelMetric.PM_LayoutLeftMargin)
            + metric(QStyle.PixelMetric.PM_LayoutRightMargin)
        )
        assert window._left_splitter.minimumSizeHint().width() <= before, before
    finally:
        _close_widget(window)


# -- the tabs -----------------------------------------------------------------------------------


def _is_transparent(widget: QWidget) -> bool:
    """A container without margins: its items are the page's panels, checked like them."""
    layout = widget.layout()
    if layout is None or isinstance(widget, QSplitter):
        return False
    margins = layout.contentsMargins()
    return (margins.left(), margins.top(), margins.right(), margins.bottom()) == (0, 0, 0, 0)


def _stack_problems(layout, owner: QWidget, page: QWidget, where: str) -> list[str]:
    """In a vertical stack (`QVBoxLayout`): every item on the stack's left and right edge (unless
    it is aligned to one side on purpose), `GAP` between neighbours. Descends into containers
    without margins and into nested layouts and splitters."""
    problems = []
    items = [
        layout.itemAt(i)
        for i in range(layout.count())
        if not layout.itemAt(i).isEmpty() and layout.itemAt(i).spacerItem() is None
    ]
    if isinstance(layout, QVBoxLayout):
        area = layout.contentsRect()
        for item in items:
            g = item.geometry()
            name = _item_name(item)
            aligned = item.alignment() & Qt.AlignmentFlag.AlignHorizontal_Mask
            if not aligned and _edges(g) != _edges(area):
                problems.append(f"{where}/{name}: x {g.left()}..{g.right()}, its stack x {area.left()}..{area.right()}")
        for prev, item in pairwise(items):
            gap = item.geometry().top() - prev.geometry().bottom() - 1
            if gap != GAP:
                problems.append(f"{where}: gap {_item_name(prev)} -> {_item_name(item)}: {gap}")
    for item in items:
        if item.layout() is not None and isinstance(item.layout(), QBoxLayout):
            problems += _stack_problems(item.layout(), owner, page, where)
        elif item.widget() is not None:
            problems += _widget_problems(item.widget(), page, f"{where}/{_item_name(item)}")
    return problems


def _widget_problems(widget: QWidget, page: QWidget, where: str) -> list[str]:
    if isinstance(widget, QSplitter):
        problems = [] if widget.handleWidth() == GAP else [f"{where}: splitter handle {widget.handleWidth()}"]
        for i in range(widget.count()):
            child = widget.widget(i)
            if child.isVisible():
                problems += _widget_problems(child, page, f"{where}/{type(child).__name__}")
        return problems
    if _is_transparent(widget) and isinstance(widget.layout(), QBoxLayout):
        return _stack_problems(widget.layout(), widget, page, where)
    return []


def _item_name(item) -> str:
    if item.widget() is not None:
        w = item.widget()
        return type(w).__name__ + (f"#{w.objectName()}" if w.objectName() else "")
    return type(item.layout()).__name__ if item.layout() is not None else type(item).__name__


def _panel_problems(page: QWidget) -> list[str]:
    """The panels LIME draws itself: `PADDING` inside, corners painted (`PanelBackground`), none from a
    style sheet (whose radius is whole pixels; `test_every_area_has_the_same_corners` measures them)."""
    problems = []
    for w in page.findChildren(QWidget):
        if not w.isVisible() or isinstance(w, QAbstractButton):
            continue
        name = type(w).__name__ + (f"#{w.objectName()}" if w.objectName() else "")
        sheet = w.styleSheet()
        painted = any(isinstance(child, PanelBackground) for child in w.children())
        if "border-radius" in sheet:
            problems.append(f"{name}: corners from a style sheet ({sheet!r}), not painted (`PanelBackground`)")
        if isinstance(w, QLabel) and "padding" in sheet and f"padding: {PADDING}px" not in sheet:
            problems.append(f"{name}: padding other than {PADDING} px ({sheet!r})")
        is_panel = name in ("CollapsibleExplanation", "ValueTile", "QFrame#settingsGroupBody") or (
            painted and w.layout() is not None
        )
        if is_panel:
            m = w.layout().contentsMargins()
            if (m.left(), m.top(), m.right(), m.bottom()) != (PADDING,) * 4:
                problems.append(f"{name}: padding {m.left()},{m.top()},{m.right()},{m.bottom()}")
    return problems


def _strip_problems(view) -> list[str]:
    """The headers of the settings groups: `GAP` beside and below each other."""
    problems = []
    for panel in [w for w in view.findChildren(QWidget) if type(w).__name__ == "SettingsPanel"]:
        headers = [g.header for g in panel.groups() if g.header.isVisible()]
        for a, b in pairwise(headers):
            if a.y() == b.y() and b.x() - (a.x() + a.width()) != GAP:
                problems.append(f"headers {a._title!r} -> {b._title!r}: {b.x() - (a.x() + a.width())} apart")
            if b.y() > a.y() and b.y() - (a.y() + a.height()) != GAP:
                problems.append(f"header lines {a._title!r} -> {b._title!r}: {b.y() - (a.y() + a.height())} apart")
    return problems


def _tab_problems(view) -> list[str]:
    layout = view.layout()
    m = layout.contentsMargins()
    problems = []
    if (m.left(), m.top(), m.right(), m.bottom()) != (PADDING,) * 4:
        problems.append(f"page padding {m.left()},{m.top()},{m.right()},{m.bottom()}")
    problems += _stack_problems(layout, view, view, type(view).__name__)
    problems += _panel_problems(view)
    problems += _strip_problems(view)
    return problems


def test_every_tab_aligns_its_panels_to_the_same_edges_and_gaps(tmp_path, style, scheme):
    """In every tab, with every settings group open: the page's padding `PADDING`; the panels of
    each vertical stack (settings, group cards, explanation, plots, tables) on the same left and
    right edge, `GAP` apart, splitter handles `GAP` wide; the cards' padding `PADDING` and corners
    `RADIUS`; the group headers `GAP` apart."""
    app, window = _window(tmp_path)
    try:
        tabs = window._view_area.currentWidget()
        problems = []
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            view = tabs.currentWidget()
            for group in getattr(view, "settings_groups", list)():
                group.set_expanded(True, remember=False)
            for size in SIZES:
                shown = _show(app, window, size)
                problems += [f"{tabs.tabText(index)} {shown}: {p}" for p in _tab_problems(view)]
        # the meta analysis, in the same place as the tabs
        window._meta_entry.item(0).setSelected(True)
        assert window.meta_analysis_shown()
        for size in SIZES:
            shown = _show(app, window, size)
            problems += [f"Meta analysis {shown}: {p}" for p in _tab_problems(window._meta_view)]
            problems += [f"Meta analysis {shown}: {p}" for p in _left_column_problems(window)]
        assert not problems, f"{style}, {scheme}:\n" + "\n".join(problems)
    finally:
        _close_widget(window)


# -- the cross of gaps in the top left corner ----------------------------------------------------
#
# Four areas meet there: "Meta analysis" (top left), the tile of the current tab (top right), the
# dataset list (bottom left) and the frame of the tab page (bottom right). Their edges are measured
# on the drawn pixels of the window, not on the widgets: the Windows 11 style draws a list's frame
# 1 px inside the widget, the tab page's frame not, and the tab bar draws its tiles itself.


def _background(img, window) -> int:
    """The color of the window's background: the outer margin left of the left column."""
    central = window.centralWidget()
    point = central.mapTo(window, QPoint(OUTER_MARGIN // 2, central.height() // 2))
    r = img.devicePixelRatio()
    return img.pixel(int(point.x() * r), int(point.y() * r))


def _runs(pixels, background) -> list[tuple[bool, int, int]]:
    """(drawn, start, end) of the runs of drawn and background pixels; `end` exclusive."""
    runs = []
    for index, pixel in enumerate(pixels):
        drawn = pixel != background
        if runs and runs[-1][0] == drawn:
            runs[-1] = (drawn, runs[-1][1], index + 1)
        else:
            runs.append((drawn, index, index + 1))
    return runs


def _spans(pixels, background, min_gap: int) -> list[tuple[int, int]]:
    """The drawn stretches (start, end exclusive) along a line of pixels, split only by background
    runs at least `min_gap` long (a background-colored pixel in text inside an area does not split it)."""
    spans: list[list[int]] = []
    open_span = False
    for drawn, start, end in _runs(pixels, background):
        if not drawn and end - start >= min_gap:
            open_span = False  # a long background run ends the current span
        elif open_span:
            spans[-1][1] = end
        elif drawn:
            spans.append([start, end])
            open_span = True
    return [(a, b) for a, b in spans]


def _corner(window) -> dict[str, float] | str:
    """The drawn edges in the top left corner, in logical pixels of the window (a device pixel is
    1 / ratio): top and bottom of "Meta analysis" and of the current tile, top of the dataset list
    and of the tab page's frame, right edge of the dataset list and left edge of the frame. Bottoms
    and right edges exclusive."""
    img = window.grab().toImage()
    r = img.devicePixelRatio()
    bg = _background(img, window)
    tabs = window._view_area.currentWidget()
    bar = tabs.tabBar()
    meta, lst = window._meta_entry, window._dataset_list
    page = tabs.currentWidget()
    min_gap = max(2, int(GAP * r) // 2)

    def column(x: float, y0: float, y1: float):
        xs = int(x * r)
        return [img.pixel(xs, y) for y in range(int(y0 * r), int(y1 * r))], y0

    def row(y: float, x0: float, x1: float):
        ys = int(y * r)
        return [img.pixel(x, ys) for x in range(int(x0 * r), int(x1 * r))], x0

    top = meta.mapTo(window, QPoint(0, 0)).y() - OUTER_MARGIN + 1
    bottom = page.mapTo(window, QPoint(0, 0)).y() + 4
    # the left: a column through "Meta analysis" and the dataset list
    x_left = meta.mapTo(window, QPoint(meta.width() // 2, 0)).x()
    pixels, y0 = column(x_left, top, bottom + 10)
    left = _spans(pixels, bg, min_gap)
    # the right: a column through the current tile, past its rounded corner
    tile = bar.content_rect(bar.currentIndex())
    x_right = bar.mapTo(window, QPoint(tile.left() + 8, 0)).x()
    pixels, _ = column(x_right, top, bottom + 10)
    right = _spans(pixels, bg, 1)  # inside the tile nothing has the background's color
    # across: a row through the dataset list and the tab page
    y_row = max(lst.mapTo(window, QPoint(0, 0)).y(), page.mapTo(window, QPoint(0, 0)).y()) + 12
    x0 = lst.mapTo(window, QPoint(lst.width() // 2, 0)).x()
    pixels, _ = row(y_row, x0, page.mapTo(window, QPoint(0, 0)).x() + 10)
    across = _spans(pixels, bg, min_gap)
    if len(left) < 2 or len(right) < 2 or len(across) < 2:
        return f"no gap found between the areas (drawn spans, device pixels): left {left}, right {right}, across {across}"
    return {
        "meta top": y0 + left[0][0] / r,
        "meta bottom": y0 + left[0][1] / r,
        "list top": y0 + left[1][0] / r,
        "tile top": y0 + right[0][0] / r,
        "tile bottom": y0 + right[0][1] / r,
        "frame top": y0 + right[1][0] / r,
        "list right": x0 + across[0][1] / r,
        "frame left": x0 + across[1][0] / r,
    }


def _cross_tolerance(window) -> float:
    """0 at a whole pixel ratio (100, 200 %), one device pixel at a fractional one (125, 150 %, issue
    #151). Widgets lie on whole logical pixels, and at a fractional ratio a logical pixel is not a whole
    number of device pixels: `GAP`, 6 px, is 7.5 device pixels at 125 %, and at 150 % every odd logical
    edge falls in the middle of a device pixel. Which of the two the drawn edge then takes is up to how
    it is drawn (a style's frame, the tile the tab bar fills itself), so edges and gaps can agree only to
    a device pixel there; measured on Windows: 94 against 94.8 and gaps of 5.6 / 6.4 at 125 %, a bottom
    edge 87.33 against 88 at 150 %, never more. A gap one logical pixel too wide can hide in that (shown
    by mutation: under Fusion at 125 % it passed, under Windows 11 it failed); the runs at 100 % (CI)
    and 200 % stay exact and find it."""
    r = window.devicePixelRatioF()
    return 0.0 if r == int(r) else 1 / r + 1e-9


def _cross_problems(window) -> list[str]:
    e = _corner(window)
    if isinstance(e, str):
        return [e]
    tolerance = _cross_tolerance(window)
    problems = []
    for a, b in (("meta top", "tile top"), ("meta bottom", "tile bottom"), ("list top", "frame top")):
        if abs(e[a] - e[b]) > tolerance:
            problems.append(f"{a} {e[a]:g} != {b} {e[b]:g}")
    for name, gap in (
        ("Meta analysis -> dataset list", e["list top"] - e["meta bottom"]),
        ("tile -> tab frame", e["frame top"] - e["tile bottom"]),
        ("dataset list -> tab frame", e["frame left"] - e["list right"]),
    ):
        if abs(gap - GAP) > tolerance:
            problems.append(f"gap {name} {gap:g}, not {GAP}")
    return problems


def test_the_corner_is_a_cross_of_equal_gaps(tmp_path, style, scheme):
    """Drawn pixels: "Meta analysis" as high as the current tile and level with it, the dataset list
    level with the tab page's frame, and the gaps between the four `GAP` wide, across and down. With
    the first tab and with one further right (Field), at the window's minimum size (only the icons
    on the tabs), 1400 x 900 and 1920 x 1080. Exact to the device pixel at 100 and 200 %, within one
    device pixel at a fractional pixel ratio (`_cross_tolerance`)."""
    app, window = _window(tmp_path)
    try:
        tabs = window._view_area.currentWidget()
        problems = []
        for index in (0, tabs.view_index("FieldView")):
            tabs.setCurrentIndex(index)
            for size in SIZES:
                shown = _show(app, window, size)
                level = tabs.tabBar().level().name
                problems += [f"{tabs.tabText(index)} {shown} ({level}): {p}" for p in _cross_problems(window)]
        assert not problems, f"{style}, {scheme}:\n" + "\n".join(problems)
    finally:
        _close_widget(window)


def test_the_meta_analysis_entry_has_its_height_without_a_dataset(tmp_path, style, scheme):
    """Without a dataset there is no tab bar to measure; "Meta analysis" is as high as with one, so the
    dataset list does not move when the first dataset arrives, and the cross holds with it."""
    from lime_apt.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    empty = MainWindow()
    try:
        show_at(empty, 1400, 900)
        _settle(app, empty)
        without = (empty._meta_entry.height(), empty._dataset_list.y())
    finally:
        _close_widget(empty)
    app, window = _window(tmp_path)
    try:
        _show(app, window, (1400, 900))
        assert (window._meta_entry.height(), window._dataset_list.y()) == without
        assert _cross_problems(window) == []
    finally:
        _close_widget(window)


# -- corners (issue #134, follow-up) ---------------------------------------------------------------
# The drawn radius of each corner of every area in the main window and its tabs. Before, the tab
# page's frame had square top corners under Windows 11 while the lists beside it were rounded (4 px),
# and the panels LIME draws itself had 6 px in every style, also under Fusion, whose lists are square.

_RATIO = 2  # the pixel ratio the corners are measured at, whatever the screen's
_CORNER = 16  # how far the square measured at a corner reaches along its edges (and at most to the middle)
_NOISE = 3  # a color distance (summed over red, green, blue) up to which a pixel counts as the background


def _rendered(window):
    """The shown window, drawn at `_RATIO` (not grabbed: the screen may have another ratio)."""
    from PySide6.QtGui import QImage

    image = QImage(window.width() * _RATIO, window.height() * _RATIO, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(_RATIO)
    image.fill(Qt.GlobalColor.transparent)
    window.render(image)
    return image


def _distance(a: int, b: int) -> int:
    return sum(abs(((a >> shift) & 0xFF) - ((b >> shift) & 0xFF)) for shift in (0, 8, 16))


def _corner_radii(img, rect: QRect) -> list[float] | str:
    """The drawn radius of the four corners (top left, top right, bottom right, bottom left) of the
    area whose widget (or own rectangle) is `rect`, in logical pixels of the window.

    Per corner, from a point 2 px outside it (in the gap around the area: the window's background
    or the panel the area lies on, whose color `bg` is taken there): how much of each pixel the
    area covers, `c` = its color distance from `bg` over that of the area's outline (the first pixel
    of the middle row that differs from `bg`: the border, or the fill where there is none), at most
    1. The outline, not the strongest color: Windows 11 draws a page frame's straight edges with a
    faint line (#f0f0f0 on #f3f3f3) and its arcs darker, and measured against the white fill inside,
    its arcs counted as covered and its straight edges not. The outside of the corner is filled from that point over the pixels covered
    less than half, in a square 16 px wide (`_CORNER`; at most to the area's middle); its area `A` is the sum of `1 - c`
    over them and the pixels bordering them (the antialiased outline counts with the part it leaves
    uncovered), less the strips along the two straight edges (their widths from the middle row and
    column, summed the same way). A quarter circle of radius `R` leaves `(1 - pi / 4) R^2` uncovered
    in its corner, so `R = sqrt(A / (1 - pi / 4))`. Summing coverage, not counting pixels, makes the
    result independent of the pixel ratio (a corner cut off by half a pixel's bevel gives 0.76 at any
    ratio).

    The four corners of every area must agree within one device pixel."""
    r = img.devicePixelRatio()
    left, top = round((rect.left() - 2) * r), round((rect.top() - 2) * r)
    right, bottom = round((rect.right() + 1 + 2) * r) - 1, round((rect.bottom() + 1 + 2) * r) - 1
    n = min(right - left, bottom - top, round(2 * _CORNER * r)) // 2  # the corner and some of its edges
    radii = []
    for x0, y0, sx, sy in ((left, top, 1, 1), (right, top, -1, 1), (right, bottom, -1, -1), (left, bottom, 1, -1)):
        radius = _corner_radius(img, x0, y0, sx, sy, n)
        if radius is None:
            return f"nothing drawn at the corner at {x0 / r:g}, {y0 / r:g}"
        radii.append(radius / r)
    return radii


def _corner_radius(img, x0: int, y0: int, sx: int, sy: int, n: int) -> float | None:
    """`_corner_radii` for the corner seen from the pixel `x0, y0`, inward along `sx, sy`, over an
    `n` x `n` square; in device pixels. None where nothing is drawn."""
    bg = img.pixel(x0, y0)
    row = [_distance(img.pixel(x0 + sx * i, y0 + sy * n), bg) for i in range(n)]
    edge = next((value for value in row if value > _NOISE), None)  # the outermost drawn pixel: the outline
    if edge is None:
        return None

    def cover(i: int, j: int) -> float:
        return min(_distance(img.pixel(x0 + sx * i, y0 + sy * j), bg) / edge, 1.0)

    def strip(values) -> float:  # the uncovered width up to and including the first pixel covered at least half
        total = 0.0
        for value in values:
            total += 1.0 - value
            if value >= 0.5:
                return total
        return total

    width_x = strip([cover(i, n) for i in range(n)])
    width_y = strip([cover(n, j) for j in range(n)])
    seen, stack, area = set(), [(0, 0)], 0.0
    while stack:
        i, j = stack.pop()
        if (i, j) in seen or not (0 <= i < n and 0 <= j < n):
            continue
        seen.add((i, j))
        c = cover(i, j)
        area += 1.0 - c
        if c < 0.5:
            stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    corner = area - (width_x * n + width_y * n - width_x * width_y)
    return (max(corner, 0.0) / (1 - math.pi / 4)) ** 0.5


def _pane(tabs) -> QRect:
    """The rectangle of the tab page's frame in the tab widget, as the style places it."""
    from PySide6.QtWidgets import QStyle, QStyleOptionTabWidgetFrame

    option = QStyleOptionTabWidgetFrame()
    tabs.initStyleOption(option)
    return tabs.style().subElementRect(QStyle.SubElement.SE_TabWidgetTabPane, option, tabs)


def _areas(window) -> list[tuple[str, QRect]]:
    """(name, rectangle in the window) of the areas whose corners are compared, in the Field tab
    with its first settings group open."""
    from PySide6.QtWidgets import QFrame

    tabs = window._view_area.currentWidget()
    bar = tabs.tabBar()
    view = tabs.currentWidget()
    tile = bar.tile_rect(bar.currentIndex())
    pane = _pane(tabs)
    card = next(c for c in view.findChildren(QFrame) if type(c).__name__ == "CollapsibleExplanation" and c.isVisible())
    header = next(h for h in view.findChildren(QFrame) if type(h).__name__ == "_GroupHeader" and h.isVisible())
    body = next(b for b in view.findChildren(QFrame) if b.objectName() == "settingsGroupBody" and b.isVisible())
    return [
        ("Meta analysis", _rect(window._meta_entry, window)),
        ("dataset list", _rect(window._dataset_list, window)),
        ("current tile", QRect(bar.mapTo(window, tile.topLeft()), tile.size())),
        ("tab page frame", QRect(tabs.mapTo(window, pane.topLeft()), pane.size())),
        ("explanation card", _rect(card, window)),
        ("settings group header", _rect(header, window)),
        ("settings group body", _rect(body, window)),
    ]


def test_every_area_has_the_same_corners(tmp_path, style, scheme):
    """The drawn radius of all four corners of "Meta analysis", the dataset list, the current tile,
    the tab page's frame, an explanation card and a settings group (its header and its open body)
    is the same, measured on the window drawn at pixel ratio 2 (`_corner_radii`): the corners of the
    style's lists, which the panels LIME draws itself take over (`_layout_metrics.radius`).

    Within one device pixel (half a logical pixel at ratio 2): an outline drawn with a pen of one
    device pixel along a rounded path lies half a pixel further out than a filled area of the same
    radius, and the half-covered pixels of an antialiased arc place the crossing to about a quarter of a
    pixel; a radius that differs by a whole logical pixel (a 4 px corner beside a 5 px one) is two device
    pixels off and fails."""
    app, window = _window(tmp_path)
    try:
        tabs = window._view_area.currentWidget()
        tabs.setCurrentIndex(tabs.view_index("FieldView"))
        view = tabs.currentWidget()
        view.settings_groups()[0].set_expanded(True, remember=False)
        _show(app, window, (1400, 900))
        img = _rendered(window)
        measured = {name: _corner_radii(img, rect) for name, rect in _areas(window)}
        problems = [f"{name}: {radii}" for name, radii in measured.items() if isinstance(radii, str)]
        assert not problems, f"{style}, {scheme}:\n" + "\n".join(problems)
        values = [value for radii in measured.values() for value in radii]
        table = "\n".join(f"{name}: " + ", ".join(f"{v:.2f}" for v in radii) for name, radii in measured.items())
        assert max(values) - min(values) <= 1 / _RATIO, f"{style}, {scheme}: corners differ\n{table}"
    finally:
        _close_widget(window)
