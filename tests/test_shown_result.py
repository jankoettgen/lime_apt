"""Issue #137: a result is shown and exported only together with the dataset it was computed on.

A view given another dataset showed the previous dataset's result until the new one arrived, and a
failed computation left the result before it on display, under the error banner: "Export data…"
and "Export plot…" then wrote it with the new dataset's name. In the Interface tab the cylinder's
interface markers were computed from the previous dataset's field on the new dataset's cylinder.

Every tab of `VIEW_TABS`, built on its own and shown (it computes only while shown, issue #51), is
given dataset A, then B:

- without a failure: right after `set_dataset` no plot and no table shows anything of A and no
  export is allowed; once B is computed, the exported data are those of a clean computation on B;
- with every worker of the app failing: the banner is shown, the plots are empty, every export is
  refused with a message, and Copy gives nothing of A.

The interface markers are checked with the cylinder ROI, and the guard itself (`_shown_result`) with
a dataset changed behind a view's back, as a future tab that forgot to clear its display would.

A and B are the self-test's synthetic dataset (`self_test.write_synthetic_dataset`, interface at
z = 30 nm) and the same of another seed with z halved (interface at 15 nm). Every view gets
datasets of its own: a dataset caches results (`Dataset.results`), and a result of B cached by one
view would be shown by the next without a computation that could fail.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import pkgutil

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from test_app import _close_widget
from test_plot_export_views import _app, _pump_until_idle


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """The .epos and .rrng files of A and B."""
    from lime_apt.app.self_test import write_synthetic_dataset
    from lime_apt.io.epos import EPOS_DTYPE

    root = tmp_path_factory.mktemp("issue137")
    (root / "a").mkdir()
    (root / "b").mkdir()
    a = write_synthetic_dataset(root / "a")
    b = write_synthetic_dataset(root / "b", seed=1)
    records = np.fromfile(b[0], dtype=EPOS_DTYPE)
    records["z"] *= 0.5
    records.tofile(b[0])
    return {"a.epos": a, "b.epos": b}


def _dataset(files, name):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos, rrng = files[name]
    return Dataset(name=name, epos=read_epos(epos), ranges=read_rrng(rrng))


def _view_class(name):
    import lime_apt.app as app_package

    for info in pkgutil.iter_modules(app_package.__path__):
        if info.name.endswith("_view"):
            module = importlib.import_module(f"lime_apt.app.{info.name}")
            if hasattr(module, name):
                return getattr(module, name)
    raise LookupError(name)


def _tab_views() -> list[str]:
    from lime_apt.app._view_tabs import VIEW_TABS

    return [tab.view for tab in VIEW_TABS]


# The tabs that kept the previous result on display (the inventory before 0.23, section 6).
EIGHT = {
    "MassSpectrumView", "MultiplicityView", "PulseStatisticsView", "DeadTimeView", "CorrelationsView",
    "CoevaporationView", "PmeVolumeView", "InterfaceView",
}  # fmt: skip


def _shown_view(name):
    _app()
    view = _view_class(name)()
    view.resize(1400, 1000)
    view.show()
    return view


def _close(view) -> None:
    """Let the view's computations end, then delete it (a view closed while its
    worker still delivers leaves the shared busy count raised, and every later test fails with
    "background work did not finish" instead of its own assertion). A test that fails right
    after `set_dataset` -- on the state before issue #137 -- comes here with a computation
    running."""
    try:
        _pump_until_idle(_app())
    finally:
        _close_widget(view)


def _digest(entry) -> str:
    """The data "Export data…" would write for a 2D plot, as a short checksum; "no data" if there
    are none (`plot_data` raises), "empty" for a table without rows."""
    from lime_apt.app._plot_data import plot_data

    try:
        table = plot_data(entry)
    except Exception:  # noqa: BLE001 - an empty plot has nothing to read back
        return "no data"
    if table.n_rows == 0:
        return "empty"
    digest = hashlib.sha1()
    for block in table.blocks:
        for key in sorted(block.columns):
            digest.update(key.encode())
            digest.update(np.ascontiguousarray(np.asarray(block.columns[key], dtype=object).astype(str)).tobytes())
    return f"{table.n_rows}:{digest.hexdigest()[:12]}"


def _plots(view) -> dict[str, str]:
    """Every shown 2D plot's data checksum, by title."""
    from lime_apt.app._plot_export import exportable_plots

    return {e.title: _digest(e) for e in exportable_plots(view) if e.has_data and e.widget.isVisible()}


def _tables(view) -> dict[str, str]:
    """The text Copy whole table gives, of every table with Copy (issue #118), by its place."""
    from PySide6.QtWidgets import QAbstractItemView

    from lime_apt.app._table_copy import table_text

    found = {}
    for index, table in enumerate(view.findChildren(QAbstractItemView)):
        if getattr(table, "_lime_table_copy", None) is not None:
            found[f"{index}:{table.objectName() or type(table).__name__}"] = table_text(table, whole=True)
    return found


def _header_only(text: str) -> bool:
    return len(text.strip("\n").split("\n")) <= 1


def _shows_a(now: dict, a: dict, b: dict, empty) -> list[str]:
    """What still shows A's content: the same as for A, where A's differs from B's and is not empty."""
    return [key for key, value in now.items() if value == a.get(key) and a.get(key) != b.get(key) and not empty(value)]


def _clean(files, name) -> tuple[dict, dict, dict]:
    """A view of `name` computed on B alone: its plots, tables and export refusals."""
    from lime_apt.app._plot_export import exportable_plots

    view = _shown_view(name)
    try:
        view.set_dataset(_dataset(files, "b.epos"))
        _pump_until_idle(_app())
        refused = {e.title: e.busy_reason() for e in exportable_plots(view)}
        return _plots(view), _tables(view), refused
    finally:
        _close(view)


def _no_data(value: str) -> bool:
    return value in ("no data", "empty")


@pytest.mark.parametrize("name", _tab_views())
def test_after_a_switch_nothing_of_the_previous_dataset_is_shown_or_exported(files, name):
    """A -> B without a failure: directly after `set_dataset` no plot and no table holds A's
    content and every export is refused; once B is computed, every plot exports what a clean
    computation on B exports, bit for bit, and is exportable where that one is."""
    from lime_apt.app._plot_export import exportable_plots

    clean_plots, clean_tables, clean_refused = _clean(files, name)
    view = _shown_view(name)
    try:
        view.set_dataset(_dataset(files, "a.epos"))
        _pump_until_idle(_app())
        a_plots, a_tables = _plots(view), _tables(view)
        view.set_dataset(_dataset(files, "b.epos"))
        # before any event is processed: the computation for B has at most started
        assert not _shows_a(_plots(view), a_plots, clean_plots, _no_data), f"{name}: a plot shows A's data"
        assert not _shows_a(_tables(view), a_tables, clean_tables, _header_only), f"{name}: a table holds A's rows"
        allowed = [e.title for e in exportable_plots(view) if e.busy_reason() is None]
        assert not allowed, f"{name}: export allowed before B is computed: {allowed}"
        _pump_until_idle(_app())
        assert _plots(view) == clean_plots, name
        assert _tables(view) == clean_tables, name
        assert {e.title: e.busy_reason() for e in exportable_plots(view)} == clean_refused, name
    finally:
        _close(view)


def _failing_run(self):
    self.failed.emit("simulated failure (issue #137)")


def _make_every_worker_fail(monkeypatch) -> None:
    """Every worker of the app (a `QThread` subclass with a `failed` signal and a `run` of its
    own) emits `failed` instead of computing."""
    from PySide6.QtCore import QThread

    import lime_apt.app as app_package

    for info in pkgutil.iter_modules(app_package.__path__):
        module = importlib.import_module(f"lime_apt.app.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(cls, QThread) and cls.__module__ == module.__name__
                and hasattr(cls, "failed") and "run" in cls.__dict__
            ):  # fmt: skip
                monkeypatch.setattr(cls, "run", _failing_run)


@pytest.mark.parametrize("name", _tab_views())
def test_after_a_failed_computation_there_is_nothing_to_show_or_export(files, name, monkeypatch):
    """A computed, then B with every computation failing: the banner is shown, no plot shows data,
    every export is refused with a message saying there is no result, and Copy gives nothing of A."""
    from lime_apt.app._plot_export import exportable_plots

    clean_plots, clean_tables, _ = _clean(files, name)
    view = _shown_view(name)
    try:
        view.set_dataset(_dataset(files, "a.epos"))
        _pump_until_idle(_app())
        a_plots, a_tables = _plots(view), _tables(view)
        _make_every_worker_fail(monkeypatch)
        view.set_dataset(_dataset(files, "b.epos"))
        _pump_until_idle(_app())
        assert not view._error_banner.isHidden(), f"{name}: no banner"
        with_data = {title: value for title, value in _plots(view).items() if not _no_data(value)}
        assert not with_data, f"{name}: plots still show data: {with_data}"
        assert not _shows_a(_tables(view), a_tables, clean_tables, _header_only), f"{name}: Copy gives A's rows"
        assert not _shows_a(_plots(view), a_plots, clean_plots, _no_data)
        entries = exportable_plots(view)
        allowed = [e.title for e in entries if e.busy_reason() is None]
        assert not allowed, f"{name}: export allowed after the failure: {allowed}"

        from lime_apt.app._shown_result import FAILED_TEXT, REFUSAL_TEXTS

        for entry in entries:
            if entry.widget.isVisible() and entry._result_holder is None:
                assert entry.busy_reason() == FAILED_TEXT, (name, entry.title)
                assert entry.refusal_message() == FAILED_TEXT  # not "… Export once it is done."
            elif entry.widget.isVisible():
                assert entry.busy_reason() in REFUSAL_TEXTS, (name, entry.title)
    finally:
        _close(view)


# -- the interface markers ------------------------------------------------------------------------


def _cylinder_view():
    from lime_apt.app import interface_view as iv

    view = _shown_view("InterfaceView")
    view._profile_combo.setCurrentIndex(view._profile_combo.findData(iv._PROFILE_CYLINDER))
    view._show_markers_checkbox.setChecked(True)
    return view


def _settle(view) -> None:
    import time

    app = _app()
    _pump_until_idle(app)
    deadline = time.monotonic() + 30
    while view._cylinder_timer.isActive() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    _pump_until_idle(app)


def _markers_of(files, name) -> list[float]:
    view = _cylinder_view()
    try:
        view.set_dataset(_dataset(files, name))
        _settle(view)
        return view.interface_markers().round(3).tolist()
    finally:
        _close(view)


def test_the_interface_markers_never_come_from_the_previous_datasets_field(files, monkeypatch):
    """Cylinder ROI, markers on. B's field crosses the cylinder's axis, A's does not (with the
    cylinder placed for each). After B -> A no marker of B's field stands, neither right after the
    switch nor once A's bounds have placed the cylinder (where the old state computed B's field on
    A's cylinder); after A's computation the markers are A's (none), after A -> B again B's. A failed
    computation leaves no marker and nothing to export."""
    from lime_apt.app import interface_view as iv
    from lime_apt.app._plot_export import exportable_plots

    clean_a, clean_b = _markers_of(files, "a.epos"), _markers_of(files, "b.epos")
    assert clean_b and not clean_a, (clean_a, clean_b)  # the premise of the test
    view = _cylinder_view()
    try:
        view.set_dataset(_dataset(files, "b.epos"))
        _settle(view)
        assert view.interface_markers().round(3).tolist() == clean_b

        seen = []
        original_on_bounds = view._on_bounds

        def spy_on_bounds(bounds):
            original_on_bounds(bounds)
            seen.append(view.interface_markers().tolist())

        view._on_bounds = spy_on_bounds  # an instance attribute: the bounds worker connects to it
        view.set_dataset(_dataset(files, "a.epos"))
        assert view.interface_markers().size == 0, "B's markers right after the switch"
        _settle(view)
        del view._on_bounds
        assert seen == [[]], f"markers from B's field on A's cylinder: {seen}"
        assert view.interface_markers().round(3).tolist() == clean_a

        view.set_dataset(_dataset(files, "b.epos"))
        _settle(view)
        assert view.interface_markers().round(3).tolist() == clean_b

        monkeypatch.setattr(iv.InterfaceWorker, "run", _failing_run)
        monkeypatch.setattr(iv.CylinderProfileWorker, "run", _failing_run)
        view.set_dataset(_dataset(files, "a.epos"))
        _settle(view)
        assert not view._error_banner.isHidden()
        assert view.interface_markers().size == 0 and view._last_result is None
        assert "Interface crossings [nm]" not in view.plot_parameters()
        assert all(entry.busy_reason() is not None for entry in exportable_plots(view))
    finally:
        _close(view)


# -- the guard ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EIGHT))
def test_a_result_of_another_dataset_is_not_exported_even_if_a_tab_forgets_to_clear_it(files, name):
    """The guard does not rely on the tab clearing its display: with the view's dataset replaced
    behind its back (no `set_dataset`, so nothing is cleared and nothing recomputed), the result on
    display is one of another dataset, and every export of it is refused -- plots, and the table
    export (`_plot_data.export_table`)."""
    from lime_apt.app._plot_data import export_table
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app._shown_result import NO_RESULT_TEXT, export_refusal

    view = _shown_view(name)
    try:
        view.set_dataset(_dataset(files, "a.epos"))
        _pump_until_idle(_app())
        entries = [e for e in exportable_plots(view) if e.widget.isVisible() and e._result_holder is None]
        assert entries and all(e.busy_reason() is None for e in entries), name
        assert export_refusal(view) is None
        view._dataset = _dataset(files, "b.epos")  # what a tab that forgot to clear would show: A's result
        for entry in entries:
            assert entry.busy_reason() == NO_RESULT_TEXT, (name, entry.title)
            assert entry.refusal_message() == NO_RESULT_TEXT
        assert export_refusal(view) == NO_RESULT_TEXT
        with pytest.raises(RuntimeError, match="no result"):
            export_table(view, "t", {"x": np.zeros(1)}, {}, "unused.csv")
    finally:
        _close(view)


def test_the_guard_on_a_bare_view():
    """`export_refusal` on its own: a view of a dataset may export a result of that very dataset
    (by identity, not by name), nothing under a shown banner, nothing before a result; a view
    without a dataset attribute (the meta analysis) is not checked; a worker carries the dataset of
    the view that started it."""
    from PySide6.QtWidgets import QWidget

    from lime_apt.app._busy import BusyThread
    from lime_apt.app._error_common import ErrorBanner
    from lime_apt.app._shown_result import (
        FAILED_TEXT,
        NO_RESULT_TEXT,
        export_refusal,
        result_cleared,
        result_shown,
        shown_dataset,
    )

    _app()

    class Stand:  # a dataset as views use it: compared by identity
        def __init__(self, name):
            self.name = name

    a, a_again = Stand("same.epos"), Stand("same.epos")
    view = QWidget()
    try:
        assert export_refusal(view) is None  # no `_dataset`: not a view of a dataset
        view._dataset = a
        view._error_banner = ErrorBanner(view)
        assert export_refusal(view) == NO_RESULT_TEXT
        result_shown(view)
        assert shown_dataset(view) is a and export_refusal(view) is None
        view._dataset = a_again
        assert export_refusal(view) == NO_RESULT_TEXT  # same name, another dataset
        result_shown(view, a_again)
        assert export_refusal(view) is None
        view._error_banner.show_error("Failed", "simulated")
        assert export_refusal(view) == FAILED_TEXT
        view._error_banner.clear()
        result_cleared(view)
        assert export_refusal(view) == NO_RESULT_TEXT

        class Quick(BusyThread):
            def run(self) -> None:
                pass

        worker = Quick(view)
        worker.start()
        assert worker.wait(10_000)
        _pump_until_idle(_app())
        assert worker.computed_on is a_again
        orphan = Quick()
        orphan.start()
        assert orphan.wait(10_000)
        _pump_until_idle(_app())
        assert orphan.computed_on is None
        del orphan
    finally:
        _close(view)
