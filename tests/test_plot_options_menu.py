"""pyqtgraph's right-click submenu "Plot Options" raises nothing in any view (crash report of 2026-11-25).

pyqtgraph keeps every item that implements "plotData" -- `ScatterPlotItem`, `BarGraphItem`,
`PlotCurveItem`, not only `PlotDataItem` -- in its list of curves, and its "Plot Options" handlers call
`setAlpha`, `setFftMode`, `setDownsampling`, `setClipToView` on every one of them: methods only
`PlotDataItem` has. Every change in "Alpha", "Transforms" (FFT) or "Downsample" of a plot with
markers or bars raised `AttributeError` (seen in a colleague's log, 149 times in one session).
Its log axes, downsampling and averaging also work against what the views draw themselves (error
bars in log10 coordinates, step-mode histograms that downsampling breaks, own log check boxes).

Every view registers its plots for export (`_plot_export.register_plot`), which now leaves only
"Grid" in "Plot Options" (`_plot_common.limit_plot_options`); a color bar offers no "Plot Options".
The tests open every view on data, find every PlotItem whose menu the user can reach, and change
every control of every entry that is visible, as a user would; an exception in a slot is recorded
through `sys.excepthook`.
"""

from __future__ import annotations

import sys

import pytest
from test_app import _close_widget
from test_meta_analysis_view import _view_with, files  # noqa: F401 - the fixture
from test_plot_data_format import _built
from test_plot_export_views import VIEWS, _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _plot_items(root):
    """Every PlotItem (and so every color bar, a PlotItem too) in the graphics views under `root`."""
    import pyqtgraph as pg

    found = []
    for view in root.findChildren(pg.GraphicsView):
        for item in view.scene().items():
            if isinstance(item, pg.PlotItem) and item not in found:
                found.append(item)
    return found


def _reachable_plot_options(plot_item):
    """The "Plot Options" menu a right click on `plot_item` shows, or None: the PlotItem offers it
    (menu enabled) and its ViewBox raises pyqtgraph's own menu, to which the parents add theirs."""
    view_box = plot_item.getViewBox()
    if not plot_item.menuEnabled() or not view_box.menuEnabled():
        return None
    if "raiseContextMenu" in view_box.__dict__ or "getContextMenus" in view_box.__dict__:
        return None  # the export's own menu (`_plot_export._enable_export_menu`): no Plot Options
    return plot_item.ctrlMenu


def _exercise(menu) -> list[str]:
    """Change every control of every visible entry of `menu` and set it back; the entries' names."""
    from PySide6.QtWidgets import (
        QAbstractButton,
        QAbstractSlider,
        QAbstractSpinBox,
        QGroupBox,
        QWidgetAction,
    )

    used = []
    for action in menu.actions():
        if not action.isVisible() or action.menu() is None:
            continue
        used.append(action.text())
        for inner in action.menu().actions():
            if not isinstance(inner, QWidgetAction):
                continue
            group = inner.defaultWidget()
            boxes = [group] if isinstance(group, QGroupBox) and group.isCheckable() else []
            boxes += [b for b in group.findChildren(QGroupBox) if b.isCheckable()]
            buttons = [b for b in group.findChildren(QAbstractButton) if b.isCheckable()]
            for box in boxes:
                box.setChecked(not box.isChecked())  # on first: the controls inside act
            for button in buttons:
                button.click()
                button.click()
            for slider in group.findChildren(QAbstractSlider):
                value = slider.value()
                slider.setValue(slider.maximum() if value != slider.maximum() else slider.minimum())
                slider.setValue(value)
            for spin in group.findChildren(QAbstractSpinBox):
                spin.stepUp()
                spin.stepDown()
            for box in boxes:
                box.setChecked(not box.isChecked())
    return used


@pytest.fixture
def excepthook(monkeypatch):
    """The exceptions raised in Qt slots during the test (PySide6 hands them to sys.excepthook)."""
    raised: list[str] = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, value, tb: raised.append(f"{kind.__name__}: {value}"))
    return raised


def _check(root, app, excepthook) -> None:
    offered = {}
    for plot_item in _plot_items(root):
        menu = _reachable_plot_options(plot_item)
        if menu is None:
            continue
        offered[type(plot_item).__name__] = _exercise(menu)
        app.processEvents()
    assert not excepthook, f"Plot Options raised: {sorted(set(excepthook))}"
    for kind, entries in offered.items():
        assert entries in ([], ["Grid"]), f"{kind} offers {entries}"


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_no_entry_of_plot_options_raises_in_any_view(tmp_path, module, name, excepthook):
    app = _app()
    view = _built(module, name, _dataset(tmp_path))
    try:
        if name == "SaxeyView":  # the bar chart of "Decay channels"
            view._tracks_checkbox.setChecked(True)
            view._decay_panel._header.setChecked(True)
            _pump_until_idle(app)
        _check(view, app, excepthook)
    finally:
        _close_widget(view)


def test_no_entry_of_plot_options_raises_in_the_meta_analysis_with_its_markers(files, excepthook):  # noqa: F811
    app, view = _view_with(files)
    try:
        view.show()
        app.processEvents()
        _check(view, app, excepthook)
    finally:
        _close_widget(view)
