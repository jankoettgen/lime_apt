"""The proxigram's quantities in the interface view (issue #148): the local PME, ions and elements at
once, in two stacked plots, in every profile (plane, isosurface, cylinder); the data export of one
and of several; the old setting of a single "Proxigram quantity".

The data are synthetic: two layers of PME 0.4 and 0.8 with a flat boundary oblique to every axis
(`test_interface_cylinder._two_layers`), with ranged molecular ions in known shares on either side:
FeO and Fe on the side of the higher PME, O2 and Fe on the other. The curves themselves are the
analysis' (`tests/test_proxigram_quantities.py`); here the view shows, exports and remembers them.
"""

from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from test_app import _close_widget
from test_interface_cylinder import BOUNDARY, NORMAL, _two_layers
from test_interface_isosurface import _app, _wait

SPECIES = ["FeO", "Fe", "O2"]
MASS = np.array([72.0, 56.0, 32.0])


def _ranges():
    from lime_apt.io.rrng import RrngData

    return RrngData(
        species_names=list(SPECIES),
        species_colors=[None, None, None],
        species_composition=[(("Fe", 1), ("O", 1)), (("Fe", 1),), (("O", 2),)],
        n_atoms=np.array([2, 1, 2]),
        # ascending by mass, as `RrngData` requires (`assign_species` searches them)
        range_lower=MASS[::-1] - 0.5,
        range_upper=MASS[::-1] + 0.5,
        range_species=np.array([2, 1, 0]),
        overlaps=[],
    )


@pytest.fixture(scope="module")
def layers():
    data = _two_layers()
    rng = np.random.default_rng(11)
    upper = (np.column_stack([data.x, data.y, data.z]) - BOUNDARY) @ NORMAL > 0
    other = rng.random(data.x.size) < 0.5
    # the higher-PME side: FeO or Fe; the other: O2 or Fe, half each
    data.species = np.where(other, 1, np.where(upper, 0, 2))
    return data


@pytest.fixture
def dataset(tmp_path, layers):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import EPOS_DTYPE, read_epos

    path = tmp_path / "layers.epos"
    make_epos_file(path, np.bincount(layers.event), seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"] = layers.x, layers.y, layers.z
    records["m_n"] = MASS[layers.species]
    records.tofile(path)
    return Dataset(name="layers", epos=read_epos(path), ranges=_ranges())


def _idle(view):
    return (
        view._running_method is None and view._last_result is not None
        and not view._cylinder_timer.isActive() and view._last_proxigram_result is not None
    )  # fmt: skip


def _view(dataset, *, profile="proxigram", mode="plane"):
    from gui_helpers import show_at

    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    view = InterfaceView()
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(10)
    view._sigma_spin.setValue(2.0)
    view._iso_sigma_spin.setValue(2.0)
    view._threshold_spin.setValue(0.6)
    view._proxigram_min_ions_spin.setValue(10)
    view._proxigram_max_distance_spin.setValue(8.0)
    view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))
    assert view._profile_combo.findData(profile) >= 0 and view._mode_combo.findData(mode) >= 0
    view._profile_combo.setCurrentIndex(view._profile_combo.findData(profile))
    show_at(view, 1400, 1000)
    view.set_dataset(dataset)
    _wait(app, lambda: _idle(view), what="the first computation")
    return view


def _choose(view, selection):
    """Set the proxigram's quantities and wait for their proxigram."""
    app = _app()
    view._quantity_button.set_selection(selection)
    wanted = len(view._proxigram_quantities())
    _wait(app, lambda: _idle(view) and len(view._last_proxigram_result.shown) == wanted, what="the proxigram")
    return view._last_proxigram_result


def _y_ranges(text):
    """The `y range`, `y range 2` of the [Plot] section of an export, as pairs."""
    out = {}
    for line in text.splitlines():
        if line.startswith("# y range"):
            key, value = line.removeprefix("# ").split(" = ")
            out[key] = json.loads(value)
    return out


def _export(view, tmp_path, name):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    entry = next(e for e in exportable_plots(view) if e.title == "Proxigram")
    text = export_data(entry, tmp_path / f"{name}.csv").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    return text, rows[0], rows[1:]


ALL = {"pme": True, "ions": ["FeO"], "elements": ["Fe", "O"]}


@pytest.mark.parametrize(("mode", "profile"), [("plane", "proxigram"), ("isosurface", "proxigram"), ("plane", "cylinder")])
def test_several_quantities_give_the_curves_of_each_alone(dataset, mode, profile):
    """In every profile, the curves of the local PME, an ion and two elements chosen together are
    bit for bit those of each chosen alone."""
    view = _view(dataset, mode=mode, profile=profile)
    try:
        together = _choose(view, ALL)
        assert [q.label for q in together.shown] == ["Local PME", "FeO (ion)", "Fe (element)", "O (element)"]
        assert all(int(curve.n_ions.sum()) > 1000 for curve in together.curves)  # ranged ions in every curve
        alone = {}
        for selection in (
            {"pme": True, "ions": [], "elements": []}, {"pme": False, "ions": ["FeO"], "elements": []},
            {"pme": False, "ions": [], "elements": ["Fe"]}, {"pme": False, "ions": [], "elements": ["O"]},
        ):  # fmt: skip
            curves = _choose(view, selection)
            alone[curves.shown[0].label] = curves.first
        for quantity, curve in zip(together.shown, together.curves, strict=True):
            for name in ("edges", "fraction", "n_ions", "fraction_err"):
                np.testing.assert_array_equal(getattr(curve, name), getattr(alone[quantity.label], name), err_msg=name)
    finally:
        _close_widget(view)


def test_the_plots_are_stacked_with_a_legend_and_each_shown_only_with_its_quantities(dataset):
    view = _view(dataset)
    try:
        assert view._proxigram_plot.isVisible() and not view._concentration_plot.isVisible()
        _choose(view, ALL)
        assert view._proxigram_plot.isVisible() and view._concentration_plot.isVisible()
        labels = [label.text for _sample, label in view._concentration_legend.items]
        assert labels == ["FeO (ion)", "Fe (element)", "O (element)"]
        assert view._concentration_plot.getAxis("left").labelUnits == "at.%"
        # drawn in at.%: the FeO curve's points are its fractions times 100
        curve = view._concentration_curves[0][0]
        result = view._last_proxigram_result.curve_of("ion", "FeO")
        from lime_apt.app._proxigram_quantities import shown_bins

        shown = shown_bins(result, view._proxigram_min_ions_spin.value())
        np.testing.assert_allclose(curve.yData, 100.0 * result.fraction[shown])
        # the Fe atoms: 2/3 on the FeO side (FeO + Fe in equal numbers), 1/3 on the O2 side
        fe = view._last_proxigram_result.curve_of("element", "Fe")
        centers = (fe.edges[:-1] + fe.edges[1:]) / 2
        inside = shown_bins(fe, 10)
        assert np.all(np.abs(fe.fraction[inside & (centers > 3)] - 2 / 3) < 5 * fe.fraction_err[inside & (centers > 3)])
        assert np.all(np.abs(fe.fraction[inside & (centers < -3)] - 1 / 3) < 5 * fe.fraction_err[inside & (centers < -3)])

        _choose(view, {"pme": False, "ions": ["FeO"], "elements": []})
        assert not view._proxigram_plot.isVisible() and view._concentration_plot.isVisible()
        assert view._concentration_plot.getAxis("left").labelText == "FeO concentration"

        view._quantity_button.set_selection({"pme": False, "ions": [], "elements": []})
        _wait(_app(), lambda: view._running_method is None, what="nothing to compute")
        assert "No proxigram quantity chosen" in view._proxigram_plot.titleLabel.text
    finally:
        _close_widget(view)


def test_the_export_of_one_quantity_is_as_before_and_of_several_has_a_column_pair_each(dataset, tmp_path):
    from lime_apt.app._proxigram_quantities import shown_bins

    view = _view(dataset)
    try:
        curves = _choose(view, {"pme": False, "ions": ["FeO"], "elements": []})
        text, header, rows = _export(view, tmp_path, "one")
        assert header == ["x [nm]", "FeO concentration fraction", "error"]
        shown = shown_bins(curves.first, 10)
        assert [float(r[1]) for r in rows] == curves.first.fraction[shown].tolist()  # a fraction, not at.%
        assert [float(r[2]) for r in rows] == curves.first.fraction_err[shown].tolist()
        assert "# Proxigram quantity = FeO concentration\n" in text
        assert "# export format = 2\n" in text
        # `y range` of a concentration is the plot's, in at.% (the data columns stay fractions)
        ranges = _y_ranges(text)
        assert list(ranges) == ["y range"]
        top = max(curves.first.fraction[shown]) * 100
        assert top < ranges["y range"][1] <= 100 * 1.5 and ranges["y range"][1] > 1.5 * max(curves.first.fraction[shown])

        curves = _choose(view, ALL)
        text, header, rows = _export(view, tmp_path, "all")
        assert header == [
            "x [nm]", "PME fraction", "error", "FeO concentration fraction", "FeO concentration fraction error",
            "Fe atomic fraction", "Fe atomic fraction error", "O atomic fraction", "O atomic fraction error",
        ]  # fmt: skip
        shown = np.logical_or.reduce([shown_bins(c, 10) for c in curves.curves])
        centers = (curves.edges[:-1] + curves.edges[1:]) / 2
        assert [float(r[0]) for r in rows] == centers[shown].tolist()
        for k, curve in enumerate(curves.curves):
            own = shown_bins(curve, 10)[shown]
            values = [r[1 + 2 * k] for r in rows]
            assert all((v == "") == (not o) for v, o in zip(values, own, strict=True))
            assert [float(v) for v in values if v] == curve.fraction[shown][own].tolist()
        assert "PME fraction; FeO concentration fraction" in text
        ranges = _y_ranges(text)
        assert list(ranges) == ["y range", "y range 2"]
        assert ranges["y range"][1] <= 1.5  # the PME plot: a fraction
        assert ranges["y range 2"][1] > 10  # the concentrations plot: at.%
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    ("old", "selection"),
    [
        ("concentration", {"pme": False, "ions": ["FeO"], "elements": []}),
        ("pme", {"pme": True, "ions": [], "elements": []}),
    ],
)
def test_the_old_proxigram_quantity_setting_becomes_the_selection(dataset, old, selection):
    """A "Proxigram quantity" remembered before: "Concentration" is the target species' ion (the
    first species of the range file, as the target species starts), "Local PME" the default."""
    from lime_apt.app._settings_common import make_settings, view_settings_group
    from lime_apt.app.interface_view import InterfaceView

    _app()
    group = view_settings_group("InterfaceView")
    settings = make_settings()
    settings.setValue(f"{group}/proxigram_quantity", json.dumps(old))
    settings.sync()
    view = InterfaceView()
    try:
        view.set_dataset(dataset)  # not shown: no computation, the species are known
        assert view._quantity_button.selection() == selection
        settings = make_settings()
        assert settings.value(f"{group}/proxigram_quantity") is None
        stored = settings.value(f"{group}/proxigram_quantities")
        assert (json.loads(stored) if stored is not None else {"pme": True, "ions": [], "elements": []}) == selection
    finally:
        _close_widget(view)


def test_a_stored_selection_is_restored_by_name(dataset):
    from lime_apt.app._settings_common import make_settings, view_settings_group
    from lime_apt.app.interface_view import InterfaceView

    _app()
    group = view_settings_group("InterfaceView")
    settings = make_settings()
    settings.setValue(f"{group}/proxigram_quantities", json.dumps({"pme": True, "ions": ["O2", "Te"], "elements": ["O"]}))
    settings.sync()
    view = InterfaceView()
    try:
        view.set_dataset(dataset)
        # "Te" is not in this range file: kept, not shown
        assert [q.label for q in view._proxigram_quantities()] == ["Local PME", "O₂ (ion)", "O (element)"]
        assert view._quantity_button.selection()["ions"] == ["O2", "Te"]
    finally:
        _close_widget(view)


def test_the_quantity_menu_stays_open_while_its_boxes_are_clicked():
    """Several quantities are chosen in a row: a click on a check box toggles it and the menu stays
    open; the menu is a plain `QMenu` (the leftover guard names a LIME widget class among the
    top-level windows, and the menu is one)."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QMenu

    from lime_apt.app._proxigram_quantities import QuantityButton

    _app()
    button = QuantityButton()
    try:
        button.set_choices(["FeO", "Fe"], ["Fe", "O"])
        menu = button.menu()
        assert type(menu) is QMenu
        action = button.actions_by_key()["ion:FeO"]
        changes = []
        button.changed.connect(lambda: changes.append(button.selection()))
        menu.setActiveAction(action)
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease, QPointF(1, 1), QPointF(1, 1),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )  # fmt: skip
        assert button._keep_open.eventFilter(menu, release) is True  # taken: the menu does not close
        assert action.isChecked() and changes and changes[-1]["ions"] == ["FeO"]
        menu.setActiveAction(None)
        assert button._keep_open.eventFilter(menu, release) is False  # no box under the mouse: as before
    finally:
        _close_widget(button)
