"""Views compute when shown, not when their dataset is loaded (issue #51, `ComputeWhenShownMixin`).

Counted are the workers a view starts (every computation of a view is a `BusyThread` parented to
it): loading a dataset into a view on a tab that is not shown starts none, the first showing
starts its computation, leaving and coming back starts none more, and a change while hidden waits
for the next showing. In the main window, the views of the tab visible when the dataset arrives
compute at once; that is the tab saved in the settings, if any.
"""

import time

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

# The views that wait for their first showing: each took more than about 2 s or 500 MiB to compute
# at load on a dataset of 65 million ions or, for those that need a range file, on one of 122
# million ions with ranges (issue #51).
DEFERRED_VIEWS = [
    ("lime_apt.app.composition_view", "CompositionView"),
    ("lime_apt.app.coevaporation_view", "CoevaporationView"),
    ("lime_apt.app.multiplicity_view", "MultiplicityView"),
    ("lime_apt.app.saxey_view", "SaxeyView"),
    ("lime_apt.app.interface_view", "InterfaceView"),
    ("lime_apt.app.pme_volume_view", "PmeVolumeView"),
    ("lime_apt.app.detector_view", "DeadTimeView"),
    ("lime_apt.app.detector_view", "PairCorrelationView"),
    ("lime_apt.app.succession_view", "SuccessionView"),
    ("lime_apt.app.field_view", "FieldView"),
]


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dataset(tmp_path):
    import numpy as np

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    epos_path, rrng_path = tmp_path / "d.epos", tmp_path / "d.rrng"
    make_epos_file(epos_path, rng.choice([1, 2, 3], size=3000, p=[0.6, 0.3, 0.1]), seed=0)
    rrng_path.write_text(RRNG)
    return Dataset(name="d", epos=read_epos(epos_path), ranges=read_rrng(rrng_path))


def _count_starts(monkeypatch):
    """Every `BusyThread` started, with the widget it belongs to (its parent)."""
    from lime_apt.app import _busy

    started = []
    start = _busy.BusyThread.start

    def counting_start(self, *args, **kwargs):
        started.append((type(self).__name__, self.parent()))
        start(self, *args, **kwargs)

    monkeypatch.setattr(_busy.BusyThread, "start", counting_start)
    return started


def _of(started, view):
    return [name for name, parent in started if parent is view]


def _pump_until_idle(app, seconds=30.0):
    from lime_apt.app import _busy

    deadline = time.monotonic() + seconds
    quiet = 0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
        quiet = quiet + 1 if _busy._count == 0 else 0
        if quiet >= 10:
            return
    raise AssertionError("background work did not finish")


def _view(module, name):
    import importlib

    return getattr(importlib.import_module(module), name)()


def _tabs_with(view):
    """A bare tab widget, shown, on a first page; `view` is the second, not shown."""
    from PySide6.QtWidgets import QTabWidget, QWidget

    tabs = QTabWidget()
    tabs.addTab(QWidget(), "first")
    tabs.addTab(view, "view")
    tabs.resize(900, 700)
    tabs.show()
    return tabs


@pytest.mark.parametrize(("module", "name"), DEFERRED_VIEWS, ids=[n for _, n in DEFERRED_VIEWS])
def test_a_view_computes_at_its_first_showing_not_when_its_dataset_is_loaded(tmp_path, monkeypatch, module, name):
    app = _app()
    dataset = _dataset(tmp_path)
    started = _count_starts(monkeypatch)
    view = _view(module, name)
    tabs = _tabs_with(view)
    try:
        assert not view.isVisible()
        view.set_dataset(dataset)
        _pump_until_idle(app)
        assert _of(started, view) == [], "computed while not shown"
        assert view._has_deferred_computation()

        tabs.setCurrentIndex(1)  # the first showing
        _pump_until_idle(app)
        first = _of(started, view)
        assert first, "nothing computed at the first showing"
        assert not view._has_deferred_computation()

        for index in (0, 1, 0, 1):  # leaving and coming back
            tabs.setCurrentIndex(index)
            _pump_until_idle(app)
        assert _of(started, view) == first, "computed again on coming back"
    finally:
        _close_widget(tabs)


@pytest.mark.parametrize(
    ("module", "name"),
    [v for v in DEFERRED_VIEWS if v[1] in ("MultiplicityView", "SuccessionView")],
    ids=["MultiplicityView", "SuccessionView"],
)
def test_a_species_change_while_hidden_is_computed_once_at_the_next_showing(tmp_path, monkeypatch, module, name):
    """The species-aware views are told about a changed species selection while another tab is
    shown: nothing is computed then, once at the next showing, however many changes came."""
    app = _app()
    dataset = _dataset(tmp_path)
    started = _count_starts(monkeypatch)
    view = _view(module, name)
    tabs = _tabs_with(view)
    try:
        view.set_dataset(dataset)
        tabs.setCurrentIndex(1)
        _pump_until_idle(app)
        before = len(_of(started, view))

        tabs.setCurrentIndex(0)
        for disabled in ({"Al"}, {"Ni"}, {"Al"}):
            dataset.disabled_species = disabled
            view.refresh_species_selection()
        _pump_until_idle(app)
        assert len(_of(started, view)) == before and view._has_deferred_computation()

        tabs.setCurrentIndex(1)
        _pump_until_idle(app)
        assert len(_of(started, view)) == before + 1
    finally:
        _close_widget(tabs)


def test_loading_into_the_main_window_computes_only_the_tab_on_show_and_the_cheap_views(tmp_path, monkeypatch):
    """The window is not shown (the whole main window is not shown in tests), so no view of the new dataset is; the views that
    wait for a showing start nothing, the others compute as before. Showing the current tab --
    here by a show event sent by hand -- starts its computation, and only its."""
    from PySide6.QtGui import QShowEvent
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    app = _app()
    dataset = _dataset(tmp_path)
    started = _count_starts(monkeypatch)
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        _pump_until_idle(app)
        tabs = window._view_area.currentWidget()
        deferred_names = {name for _, name in DEFERRED_VIEWS}
        for index in range(tabs.count()):
            view = tabs.widget(index)
            if type(view).__name__ in deferred_names:
                assert _of(started, view) == [], type(view).__name__
        mass_spectrum = tabs.widget(0)
        assert _of(started, mass_spectrum), "the mass spectrum computes at load, as before"

        multiplicity = next(tabs.widget(i) for i in range(tabs.count()) if type(tabs.widget(i)).__name__ == "MultiplicityView")
        tabs.setCurrentWidget(multiplicity)
        QApplication.sendEvent(multiplicity, QShowEvent())
        _pump_until_idle(app)
        assert _of(started, multiplicity) == ["MultiplicityWorker"]
        others = [
            tabs.widget(i) for i in range(tabs.count())
            if type(tabs.widget(i)).__name__ in deferred_names and tabs.widget(i) is not multiplicity
        ]
        assert all(_of(started, v) == [] for v in others)
    finally:
        _close_widget(window)


def test_the_saved_active_tab_is_the_one_that_computes_when_the_dataset_arrives(tmp_path):
    """With an active tab saved in the settings, the new dataset's tabs open on it: that view is
    the one shown when the window is, so it is the one that computes (and the first page, not
    shown, waits like every other deferred view)."""
    from lime_apt.app._settings_common import ACTIVE_VIEW, make_settings
    from lime_apt.app.main_window import MainWindow

    app = _app()
    make_settings().setValue(ACTIVE_VIEW, "DeadTimeView")
    dataset = _dataset(tmp_path)
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        _pump_until_idle(app)
        tabs = window._view_area.currentWidget()
        assert type(tabs.currentWidget()).__name__ == "DeadTimeView"
        current = tabs.currentWidget()
        assert current._has_deferred_computation()  # waits only for the window to be shown
    finally:
        _close_widget(window)
