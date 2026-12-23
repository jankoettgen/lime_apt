"""Smaller per-ion types for `event` and `mult` (follow-up of issue #68).

`read_epos` derives `event` (the event index of every ion) and `mult` (its event's multiplicity)
from `ipp`. They were int64 and big-endian uint32 (the type of `ipp`), 12 bytes per ion; now
`event` is int32 and `mult` uint8 (uint16 for an event of more than 255 ions), 5 bytes per ion --
0.8 GiB less on 122 million ions -- whenever the values fit, checked on loading; otherwise each
keeps its old type.

Nothing shown may change by a bit: every view computes on a dataset read with the new types and
on the same file with the old ones (`_old_types`), every result its workers emit is recorded
(the payload of `finished_result`), and the two are compared value by value and type by type,
NaN equal to NaN -- with the default settings and after each method setting is changed once.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import re

import numpy as np
import pytest
from synthetic import make_epos_file

from lime_apt.io import epos as epos_module
from lime_apt.io.epos import EPOS_DTYPE, read_epos

# The distinct multiplicities of the multiplicity statistics (`_distinct_values_and_counts`) keep the
# type of `mult`: the same numbers, now uint8 instead of big-endian uint32. They label the bars and
# table rows and are only compared, indexed and converted to float or int (multiplicity view, split
# events panel, efficiency correction), so nothing shown changes.
TYPE_ONLY_FIELDS = {"multiplicities"}


def _write(path, multiplicities, seed=0):
    make_epos_file(path, multiplicities, seed=seed)
    return path


def _old_types(data):
    """The `EposData` as `read_epos` returned it before: `mult` in `ipp`'s type, `event` int64."""
    return dataclasses.replace(
        data, mult=data.mult.astype(data.ipp.dtype), event=data.event.astype(np.int64)
    )


# --- types chosen on loading ----------------------------------------------------------------------


def test_small_types_when_the_values_fit(tmp_path):
    rng = np.random.default_rng(0)
    multiplicities = rng.choice([1, 2, 3, 255], size=5000, p=[0.6, 0.3, 0.0999, 0.0001])
    multiplicities[17] = 255
    data = read_epos(_write(tmp_path / "a.epos", multiplicities))
    assert data.mult.dtype == np.uint8 and data.event.dtype == np.int32
    assert np.array_equal(data.mult, np.repeat(multiplicities, multiplicities))
    assert np.array_equal(data.event, np.repeat(np.arange(multiplicities.size), multiplicities))


def test_uint16_for_an_event_of_more_than_255_ions(tmp_path):
    multiplicities = np.array([1, 2, 256, 1, 3])
    data = read_epos(_write(tmp_path / "b.epos", multiplicities))
    assert data.mult.dtype == np.uint16 and data.event.dtype == np.int32
    assert np.array_equal(data.mult, np.repeat(multiplicities, multiplicities))


def test_the_old_type_for_an_event_of_more_than_65535_ions(tmp_path):
    multiplicities = np.array([2, 65536, 1])
    data = read_epos(_write(tmp_path / "c.epos", multiplicities))
    assert data.mult.dtype == EPOS_DTYPE["ipp"]  # big-endian uint32, as before
    assert np.array_equal(data.mult, np.repeat(multiplicities, multiplicities))


@pytest.mark.parametrize(
    "n_events, expected",
    [(0, np.int32), (1, np.int32), (2**31 - 2, np.int32), (2**31 - 1, np.int64), (2**31, np.int64)],
)
def test_event_type_by_the_number_of_events(n_events, expected):
    """Event indices run 0 .. n_events - 1: int32 while the largest index plus one still fits
    (fewer than 2**31 - 1 events), int64 beyond."""
    assert epos_module._event_dtype(n_events) == expected


@pytest.mark.parametrize(
    "largest, expected",
    [(0, np.uint8), (1, np.uint8), (255, np.uint8), (256, np.uint16), (65535, np.uint16), (65536, None)],
)
def test_mult_type_by_the_largest_multiplicity(largest, expected):
    got = epos_module._mult_dtype(largest)
    assert got == expected if expected is not None else got is None


# --- every view's results the same with the old and the new types --------------------------------


def _record_results(monkeypatch):
    """Every result a worker emits from now on: (worker class name, deep copy of the payload)."""
    from lime_apt.app import _busy

    recorded = []
    start = _busy.BusyThread.start

    def recording_start(self, *args, **kwargs):
        signal = getattr(self, "finished_result", None)
        if signal is not None:
            name = type(self).__name__

            def record(*payload, _name=name):
                with contextlib.suppress(Exception):  # an uncopyable payload is kept as it is
                    payload = copy.deepcopy(payload)
                recorded.append((_name, payload))

            signal.connect(record)
        start(self, *args, **kwargs)

    monkeypatch.setattr(_busy.BusyThread, "start", recording_start)
    return recorded


def _same(a, b, path="result", type_only=None):
    """Raise AssertionError naming the first difference of value or type. An unsigned integer
    array with the same values in another unsigned type is noted in `type_only` (a list) instead,
    when one is given."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), path
        assert a.shape == b.shape, f"{path}: shape {a.shape} vs {b.shape}"
        equal_nan = a.dtype.kind in "fc"
        assert np.array_equal(a, b, equal_nan=equal_nan), f"{path}: values differ"
        if a.dtype != b.dtype and type_only is not None and a.dtype.kind == b.dtype.kind == "u":
            type_only.append(f"{path}: {a.dtype} vs {b.dtype}")
            return
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} vs {b.dtype}"
        return
    assert type(a) is type(b), f"{path}: type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, np.generic):
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} vs {b.dtype}"
        assert a == b or (np.isnan(a) and np.isnan(b)), f"{path}: {a} vs {b}"
    elif isinstance(a, float):
        assert a == b or (np.isnan(a) and np.isnan(b)), f"{path}: {a} vs {b}"
    elif dataclasses.is_dataclass(a):
        for field in dataclasses.fields(a):
            _same(getattr(a, field.name), getattr(b, field.name), f"{path}.{field.name}", type_only)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), f"{path}: keys {sorted(map(str, a))} vs {sorted(map(str, b))}"
        for key in a:
            _same(a[key], b[key], f"{path}[{key!r}]", type_only)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} vs {len(b)}"
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{path}[{k}]", type_only)
    elif hasattr(a, "__dict__") and not callable(a):
        _same(vars(a), vars(b), path, type_only)
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


_TICK_LENGTH_PX = 1000.0

# Lines of an export's header that follow the window and not the data: the time stamp and the
# ranges the plot shows ("# x range = [...]"). The view range is the data's plus a padding that is
# a share of the widget's size, and with a locked aspect (the PME map) it is widened to the shape
# of the plot on screen; a window a few pixels wider moved the bounds in the 5th digit (the
# profile's -7.09978 against -7.16166 at 1400 against 1380 px). The data rows, the other header
# lines and the ticks (taken at a fixed length) stay in the comparison.
_GEOMETRY_LINE = re.compile(r"^#.*(exported|[xy] range)")


def _shown(view) -> dict:
    """What the view shows and exports: the export parameters (`plot_parameters`), the CSV of every
    registered 2D plot ("Export data…", without its time stamp) and the tick labels of every axis of
    a registered plot (numbered or named), as text.

    The ticks are taken for an axis `_TICK_LENGTH_PX` long, not as long as it is on screen: the
    spacing pyqtgraph picks depends on the range, which the data decide, and on the length, which
    the window decides. One of the two views once had a coarser spacing (50 instead of 20 on a
    range of 1 to 200, which takes an axis shorter than 940 px instead of 1221) with the same data
    (issue #87)."""
    import pyqtgraph as pg

    from lime_apt.app._plot_data import format_csv, plot_data
    from lime_apt.app._plot_export import exportable_plots

    out = {"parameters": json_ready(view.plot_parameters()) if hasattr(view, "plot_parameters") else None}
    for k, entry in enumerate(exportable_plots(view)):
        if entry.gl_view is None:
            try:
                text = format_csv(entry, plot_data(entry))
            except Exception as exc:  # noqa: BLE001 - an export that fails must fail the same way
                text = f"export failed: {type(exc).__name__}: {exc}"
            out[f"csv {k} {entry.title}"] = "\n".join(line for line in text.splitlines() if not _GEOMETRY_LINE.match(line))
        if isinstance(entry.item, pg.PlotItem):
            for side in ("bottom", "left", "right", "top"):
                axis = entry.item.getAxis(side)
                if axis is None or not axis.isVisible():
                    continue
                lo, hi = axis.range
                levels = axis.tickValues(lo, hi, _TICK_LENGTH_PX)
                scale = axis.autoSIPrefixScale * axis.scale
                out[f"ticks {k} {side}"] = [
                    (repr(spacing), [repr(v) for v in values], list(axis.tickStrings(values, scale, spacing)))
                    for spacing, values in levels
                ] + [str(getattr(axis, "_tickLevels", None)), axis.labelString()]
    return out


def json_ready(value):
    """`plot_parameters()` as plain values for comparison (it is JSON by contract)."""
    import json

    return json.loads(json.dumps(value, default=str))


def _pump_until_settled(app, view, seconds=60.0):
    """`_pump_until_idle`, and until no single-shot timer of `view` is pending either, both at once.

    A debounced computation starts only when its timer fires: a field of the interface view's
    cylinder restarts a 300 ms timer (`CYLINDER_DEBOUNCE_MS`), and `_pump_until_idle` returns after
    about 0.1 s without a running worker. Whether the profile was computed before the next setting
    changed depended on how fast the event loop ran: on CI one run of the pair computed one profile
    more than the other (issue #146), and `_shown` could see the profile of the cylinder before.
    Repeating timers (a 3D view's) are not waited for."""
    import time

    from PySide6.QtCore import QTimer
    from test_plot_export_views import _pump_until_idle

    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        _pump_until_idle(app, remaining)
        pending = [t for t in view.findChildren(QTimer) if t.isActive() and t.isSingleShot()]
        if not pending:
            return
        while any(t.isActive() for t in pending) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
    raise AssertionError("background work or a pending timer of the view did not finish")


def _results_of(view_module, view_name, dataset, change_settings, idle_seconds=60.0):
    """What the view shows (`_shown`) while it computes on `dataset`: with the defaults, and after
    each registered method setting is changed once (as a user would), each time once the view is
    at rest (`_pump_until_settled`). The worker results are recorded by `_record_results`."""
    from test_app import _close_widget
    from test_plot_export_views import _app
    from test_view_settings import _change_like_a_user

    from lime_apt.app._settings_common import make_settings

    app = _app()
    make_settings().clear()  # both runs start from the defaults, not from what the other changed
    view = getattr(importlib.import_module(f"lime_apt.app.{view_module}"), view_name)()
    try:
        view.resize(1400, 1000)
        view.show()
        if hasattr(view, "set_dataset"):
            view.set_dataset(dataset)
        _pump_until_settled(app, view, idle_seconds)
        shown = [("defaults", _shown(view))]
        settings = getattr(view, "_view_settings", None)
        if change_settings and settings is not None:
            for key in settings.names():
                control = settings.controls(key)[0]
                if not control.isEnabled():
                    continue
                try:
                    _change_like_a_user(control)
                except (AssertionError, TypeError):
                    continue
                _pump_until_settled(app, view, idle_seconds)
                shown.append((key, _shown(view)))
        return shown
    finally:
        _close_widget(view)


# Events of these sizes beside small ones: m * (m - 1) leaves uint8 from m = 23 on, m**2 from 16,
# and 256 needs uint16 for `mult`.
LARGE_EVENTS = {"uint8": [22, 23, 50, 255], "uint16": [22, 23, 50, 255, 256]}


def _dataset_pair(tmp_path, large=None):
    """The same file twice, read with the new types and given the old ones. `large`: a key of
    `LARGE_EVENTS`, whose events are put among the small ones (a few times each)."""
    from test_plot_export_views import RRNG

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    multiplicities = rng.choice([1, 2, 3, 4, 9], size=4000, p=[0.55, 0.3, 0.1, 0.04, 0.01])
    if large is not None:
        positions = rng.choice(multiplicities.size, size=3 * len(LARGE_EVENTS[large]), replace=False)
        multiplicities[positions] = np.repeat(LARGE_EVENTS[large], 3)
    path = _write(tmp_path / "d.epos", multiplicities)
    (tmp_path / "d.rrng").write_text(RRNG)
    new = read_epos(path)
    old = _old_types(read_epos(path))
    assert old.mult.dtype != new.mult.dtype and old.event.dtype != new.event.dtype
    assert new.mult.dtype == {None: np.uint8, "uint8": np.uint8, "uint16": np.uint16}[large]

    def dataset(data):
        return Dataset(
            name="d.epos", epos=data, ranges=read_rrng(tmp_path / "d.rrng"),
            source=describe_source(path, tmp_path / "d.rrng"),
        )  # fmt: skip

    return dataset(new), dataset(old)


def _view_params():
    from test_plot_export_views import VIEWS

    return VIEWS


@pytest.mark.parametrize("large", [None, "uint8", "uint16"])
@pytest.mark.parametrize("module, name", _view_params(), ids=[v[1] for v in _view_params()])
def test_every_view_shows_the_same_with_the_old_and_the_new_types(tmp_path, monkeypatch, module, name, large):
    """Worker results, exported data, export parameters and axis labels; with events of up to 9
    ions, and with events of 22, 23, 50 and 255 ions (uint8) or also 256 (uint16) among them."""
    pytest.importorskip("PySide6")
    new_dataset, old_dataset = _dataset_pair(tmp_path, large)
    recorded = _record_results(monkeypatch)
    shown_new = _results_of(module, name, new_dataset, change_settings=True)
    with_new = list(recorded)
    recorded.clear()
    shown_old = _results_of(module, name, old_dataset, change_settings=True)
    with_old = list(recorded)
    assert [n for n, _ in with_new] == [n for n, _ in with_old]
    type_only = []
    for k, ((worker, a), (_, b)) in enumerate(zip(with_new, with_old, strict=True)):
        _same(a, b, f"{worker} result {k}", type_only)
    unexpected = [t for t in type_only if t.split(":")[0].rsplit(".", 1)[-1] not in TYPE_ONLY_FIELDS]
    assert not unexpected, unexpected
    assert [key for key, _ in shown_new] == [key for key, _ in shown_old]
    for (key, a), (_, b) in zip(shown_new, shown_old, strict=True):
        _same(a, b, f"{name} shown after {key}")


@pytest.mark.parametrize("mode", ["histogram", "pme_profile"])
def test_the_correlation_histogram_over_the_multiplicity_is_the_same(tmp_path, mode):
    """Every field against the multiplicity (the field that is `mult`), and the multiplicity
    against every field, through the worker's own `run`; the view's harness above changes each
    setting once only."""
    pytest.importorskip("PySide6")
    from test_plot_export_views import _app

    from lime_apt.analysis.correlation import epos_correlation_fields
    from lime_apt.app.correlations_view import CorrelationsWorker

    _app()
    new_dataset, old_dataset = _dataset_pair(tmp_path)
    names = list(epos_correlation_fields(new_dataset.epos))
    pairs = [("multiplicity", other) for other in names] + [(other, "multiplicity") for other in names]
    for field_a, field_b in pairs:
        results = []
        for dataset in (new_dataset, old_dataset):
            worker = CorrelationsWorker(dataset.epos, mode, field_a, field_b, 37, 41)
            got = []
            worker.finished_result.connect(lambda *payload, got=got: got.append(payload))
            worker.failed.connect(lambda message, got=got: got.append(("failed", message)))
            worker.run()  # on this thread: the signal is delivered at once
            results.append(got)
        assert len(results[0]) == 1 and results[0][0][0] != "failed", results[0]
        _same(results[0], results[1], f"{mode} {field_a} x {field_b}")


def test_what_a_view_shows_does_not_depend_on_the_window_size(tmp_path):
    """The comparison above must not hang on the window: the same data in windows of different
    sizes gives the same `_shown` (the profile's header line with the shown range moved with the
    width before it was left out of it)."""
    pytest.importorskip("PySide6")
    from test_app import _close_widget
    from test_plot_export_views import _app, _pump_until_idle

    from lime_apt.app._settings_common import make_settings
    from lime_apt.app.pme_volume_view import PmeVolumeView

    app = _app()
    dataset, _ = _dataset_pair(tmp_path, "uint8")
    make_settings().clear()
    view = PmeVolumeView()
    try:
        view.resize(1400, 1000)
        view.show()
        view.set_dataset(dataset)
        _pump_until_idle(app, 60.0)
        reference = _shown(view)
        for size in ((1380, 990), (1000, 1000), (1500, 900)):
            view.resize(*size)
            _pump_until_idle(app, 10.0)
            _same(_shown(view), reference, f"shown at {size}")
    finally:
        _close_widget(view)
