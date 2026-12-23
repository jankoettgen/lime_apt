"""No widget becomes a window of its own, and the main window is not re-created, while views are
built and a dataset is loaded (release 0.12.0).

A widget without a parent that is made visible is shown as a top-level window. The fields of
`ColorLevelsControl` were made visible in its constructor, before the view put them into a control
row: 24 such windows flashed up while a dataset was loaded. And the first 3D view (a QOpenGLWidget)
arriving in the shown main window made Qt destroy and re-create the window with an OpenGL surface:
the whole window vanished for about half a second. An application-wide event filter records every
Show event of a widget that is a window; the failure names class and text of each.
"""

import importlib

import numpy as np
import pytest
from synthetic import make_epos_file
from test_app import _close_widget

pytest.importorskip("PySide6")

RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=2
Range1=10.0000 80.0000 Vol:0.01661 Al:1 Color:FF0000
Range2=100.0000 180.0000 Vol:0.01094 Ni:1 Color:00FF00
"""

VIEWS = [
    ("mass_spectrum_view", "MassSpectrumView"),
    ("multiplicity_view", "MultiplicityView"),
    ("pulse_statistics_view", "PulseStatisticsView"),
    ("composition_view", "CompositionView"),
    ("coevaporation_view", "CoevaporationView"),
    ("succession_view", "SuccessionView"),
    ("field_view", "FieldView"),
    ("saxey_view", "SaxeyView"),
    ("interface_view", "InterfaceView"),
    ("correlations_view", "CorrelationsView"),
    ("pme_volume_view", "PmeVolumeView"),
    ("detector_view", "DeadTimeView"),
    ("detector_view", "PairCorrelationView"),
    ("species_selector_view", "SpeciesSelectorView"),
]


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dataset(tmp_path):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    make_epos_file(tmp_path / "d.epos", rng.choice([1, 2, 3], size=3000, p=[0.6, 0.3, 0.1]), seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    return Dataset(name="d", epos=read_epos(tmp_path / "d.epos"), ranges=read_rrng(tmp_path / "d.rrng"))


class _WindowWatch:
    """Records every widget shown as a window while installed, as `Class 'text'`."""

    def __init__(self):
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QWidget

        shown = self.shown = []

        class _Filter(QObject):
            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
                    text = obj.text() if hasattr(obj, "text") else obj.windowTitle()
                    shown.append(f"{type(obj).__name__} {text!r}")
                return False

        self._filter = _Filter()

    def __enter__(self):
        _app().installEventFilter(self._filter)
        return self

    def __exit__(self, *exc):
        _app().removeEventFilter(self._filter)


def _pump_until_idle(app, seconds=30.0):
    import time

    from lime_apt.app import _busy

    deadline = time.monotonic() + seconds
    quiet = 0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
        quiet = quiet + 1 if _busy._count == 0 else 0
        if quiet >= 10:
            return
    raise AssertionError("background work did not finish")


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_building_a_view_and_giving_it_a_dataset_shows_no_window(tmp_path, module, name):
    app = _app()
    dataset = _dataset(tmp_path)
    view = None
    try:
        with _WindowWatch() as watch:
            view = getattr(importlib.import_module("lime_apt.app." + module), name)()
            view.set_dataset(dataset)
            _pump_until_idle(app)
        assert watch.shown == [], f"{name} showed windows of their own: {watch.shown}"
    finally:
        _close_widget(view)


def test_loading_a_dataset_into_the_main_window_shows_no_other_window(tmp_path):
    """The window itself is not shown; every tab gets the show event it would get,
    so every view computes."""
    from PySide6.QtGui import QShowEvent
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    app = _app()
    dataset = _dataset(tmp_path)
    window = None
    try:
        with _WindowWatch() as watch:
            window = MainWindow()
            window._on_dataset_loaded(dataset)
            tabs = window._view_area.currentWidget()
            for i in range(tabs.count()):
                tabs.setCurrentIndex(i)
                QApplication.sendEvent(tabs.widget(i), QShowEvent())
                _pump_until_idle(app)
        assert watch.shown == [], f"windows of their own while loading: {watch.shown}"
    finally:
        _close_widget(window)


@pytest.mark.parametrize("owner", ["view", "none"])
def test_color_level_fields_show_as_before_for_each_scale_and_after_a_switch(owner):
    """Which fields are visible is unchanged: min/max for a count scale, ± for a symmetric one,
    also after switching back and forth, and none while the fields are hidden. With a view as
    owner the fields are its children from the start; without one they get their visibility
    when they are put into a row -- never as windows of their own."""
    from PySide6.QtWidgets import QHBoxLayout, QWidget

    from lime_apt.app._color_levels_common import (
        LOG_COUNTS,
        SYMMETRIC,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    _app()
    host = QWidget()
    try:
        with _WindowWatch() as watch:
            bar = RangeColorBarItem()
            control = ColorLevelsControl(bar, host if owner == "view" else None)
            control.set_scale(SYMMETRIC)
            row = QHBoxLayout(host)
            control.add_to(row)
        host.show()

        def visible():
            return {
                "count": [w.isVisibleTo(host) for w in (control.min_label, control.min_spin, control.max_label, control.max_spin)],
                "symmetric": [w.isVisibleTo(host) for w in (control.half_width_label, control.half_width_spin)],
            }

        assert visible() == {"count": [False] * 4, "symmetric": [True] * 2}
        control.set_scale(LOG_COUNTS)
        assert visible() == {"count": [True] * 4, "symmetric": [False] * 2}
        control.set_scale(SYMMETRIC)
        assert visible() == {"count": [False] * 4, "symmetric": [True] * 2}
        control.set_fields_visible(False)
        assert visible() == {"count": [False] * 4, "symmetric": [False] * 2}
        control.set_fields_visible(True)
        assert visible() == {"count": [False] * 4, "symmetric": [True] * 2}
        assert watch.shown == [], watch.shown
        assert all(w.parentWidget() is host for w in (control.min_label, control.half_width_spin))
    finally:
        _close_widget(host)


def test_the_main_window_is_opengl_capable_from_the_start_and_not_recreated_by_the_3d_views(tmp_path):
    """The native window is created with an OpenGL surface (`winId()` creates it without showing
    it), so the first 3D view of the first dataset does not make Qt re-create it: same native
    window before and after."""
    from PySide6.QtGui import QSurface

    from lime_apt.app.main_window import MainWindow

    app = _app()
    window = MainWindow()
    try:
        native = window.winId()
        assert window.windowHandle().surfaceType() == QSurface.SurfaceType.OpenGLSurface
        window._on_dataset_loaded(_dataset(tmp_path))
        _pump_until_idle(app)
        assert window.winId() == native, "the native window was re-created"
        assert window.windowHandle().surfaceType() == QSurface.SurfaceType.OpenGLSurface
    finally:
        _close_widget(window)
