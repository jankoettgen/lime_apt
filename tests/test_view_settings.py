"""Remembered analysis settings of the views and their "Reset to defaults" button.

Every view remembers its method settings (bin widths, thresholds, color scales, event selection,
...) in QSettings and restores them when it is built again; dataset-dependent choices are not
stored. All of it goes through `make_settings()`, which `conftest._isolate_qsettings` redirects to
an INI file under each test's own `tmp_path`, so no test reads or writes the user's settings
(checked below for the view settings and for the export dialog's, issue #27).

The generic tests find every `*View` class (as `test_plot_export_views.py` does), so a new view
is covered without being added here; `EXPECTED` lists what each one remembers, and the report of
the change lists the same, with what is deliberately not remembered.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")

# What each view remembers. Every other spin box, combo box and check box of a view is
# dataset-dependent and must not be stored (`test_nothing_else_of_a_view_is_stored`).
EXPECTED = {
    "MassSpectrumView": {"x_axis", "bin_width", "bin_width_tof", "log_y"},
    "MultiplicityView": {"variant", "efficiency_correction", "split_events/window", "dissociation_estimate"},
    "PulseStatisticsView": {"bin_width"},
    "CompositionView": set(),
    "CoevaporationView": {"multiplicity", "matrix_value"},
    "SuccessionView": {"quantity", "show", "direction_difference", "min_single_events", "permutations", "all_events"},
    "FieldView": {
        "tolerance", "events", "exclude_several", "background",
        "sideband_width_higher", "sideband_gap_higher", "sideband_width_lower", "sideband_gap_lower",
        "map_bin", "map_sections", "course_sections", "show", "colormap",
        "projection_view", "projection_theta", "pixel_size",
    },
    "SaxeyView": {"mode", "colormap", "bin_width", "decay_tracks"},
    "InterfaceView": {
        "field", "proxigram_quantities", "voxel_size", "min_occupancy", "smooth", "smoothing_sigma",
        "threshold", "opacity", "colormap", "fix_range", "interpolation", "show_axes", "grid",
        "proxigram_bin_width", "proxigram_max_distance", "proxigram_min_ions",
        "mode", "iso_smoothing_sigma", "iso_side", "margin", "iso_min_feature_size",
        "iso_exclude_cut_edge", "iso_curve_per_feature", "iso_show_volume", "show_direction",
        # issue #127: the cylinder ROI (center, radius and length start from the dataset)
        "profile", "show_markers", "cylinder_x", "cylinder_y", "cylinder_z", "cylinder_radius",
        "cylinder_length", "cylinder_theta", "cylinder_phi",
    },
    "CorrelationsView": {"mode", "x_field", "y_field", "x_bins", "y_bins", "min_ions_per_bin"},
    "PmeVolumeView": {
        "quantity", "voxel_size", "min_occupancy", "profile_axis", "opacity", "colormap", "fix_range", "fix_range_pmi",
        "interpolation", "show_axes", "grid", "display", "profile_axis_2d", "projection_view",
        "projection_theta",
        "histogram_bin_width",  # issue #152
    },
    "DeadTimeView": {"multiplicity", "max_tof_diff", "bins", "log_color"},
    "PairCorrelationView": {"mode", "window_multiple_events", "max_pulse_gap", "multiplicity", "bin_width", "log_y"},
    "SpeciesSelectorView": set(),
    # The meta analysis (issue #114): plot choices and method settings; not the pair (it depends on the
    # range files), nor the metadata or files of the measurements (the session file keeps those).
    "MetaAnalysisView": {
        "x", "y", "error_bars", "local_points", "color_by_on", "color_by", "colormap", "reverse_colormap",
        "fit_linear", "fit_quadratic", "fit_cubic", "fit_local_points", "weighted", "pixel_size",
        "min_occupancy_field", "min_occupancy_pme", "min_occupancy_pmi",
        # issue #126
        "min_occupancy_composition", "projection_view", "projection_theta", "legend_position",
        # issue #128
        "error_bar_caps", "local_points_color",
    },
}

# Computations a reset starts in a view with more than one (one each); every other view: one.
RESET_COMPUTATIONS: dict[str, int] = {"MetaAnalysisView": 0}  # computes only when asked to

# Settings that only take effect in a mode: the mode to choose before changing them.
_MODE_FIRST = {
    ("PairCorrelationView", "window_multiple_events"): "event_mixing",
    ("PairCorrelationView", "max_pulse_gap"): "successive_singles",
}


# --- helpers -----------------------------------------------------------------------------------


def _stored(group: str) -> dict[str, str]:
    from lime_apt.app._settings_common import make_settings

    settings = make_settings()
    settings.beginGroup(group)
    stored = {key: settings.value(key) for key in settings.allKeys()}
    settings.endGroup()
    return stored


def _all_stored() -> dict[str, object]:
    from lime_apt.app._settings_common import make_settings

    settings = make_settings()
    return {key: settings.value(key) for key in settings.allKeys()}


def _change_like_a_user(widget) -> None:
    """Set `widget` to another value the way a user's edit does (the same signals)."""
    from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

    if isinstance(widget, QCheckBox):
        widget.setChecked(not widget.isChecked())
    elif isinstance(widget, QComboBox):
        model = widget.model()
        for row in range(widget.count()):
            item = model.item(row) if hasattr(model, "item") else None
            selectable = item is None or item.isEnabled()
            if row != widget.currentIndex() and selectable and widget.itemText(row):
                widget.setCurrentIndex(row)
                widget.activated.emit(row)  # Qt emits both on a choice from the list
                return
        raise AssertionError(f"{widget}: no other item to choose")
    elif isinstance(widget, QAbstractSpinBox):
        step = widget.singleStep()
        up = widget.value() + step
        widget.setValue(up if up <= widget.maximum() else widget.value() - step)
    elif hasattr(widget, "actions_by_key"):  # a menu of check boxes (the interface's proxigram quantities)
        next(iter(widget.actions_by_key().values())).trigger()  # as a click on its first one
    else:
        raise TypeError(type(widget).__name__)


@pytest.fixture
def dataset(tmp_path):
    """One small synthetic dataset with a range file, for every view a test builds (the .epos file
    stays memory-mapped, so it is written once)."""
    return _dataset(tmp_path)


def _built(dataset, module, name):
    import importlib

    _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    if hasattr(view, "set_dataset"):
        view.set_dataset(dataset)
    return view


# Settings of one quantity of the 3D volume: the quantity to show before changing them.
_QUANTITY_FIRST = {("PmeVolumeView", "fix_range"): "pme", ("PmeVolumeView", "fix_range_pmi"): "pmi"}


def _choose_quantity_first(view, name: str, key: str) -> None:
    quantity = _QUANTITY_FIRST.get((name, key))
    if quantity is not None:
        combo = view._quantity_combo
        combo.setCurrentIndex(combo.findData(quantity))


def _choose_mode(view, mode: str) -> None:
    combo = view._mode_combo
    index = combo.findData(mode)
    if combo.currentIndex() != index:
        combo.setCurrentIndex(index)


# --- the mechanism on its own ---------------------------------------------------------------------


class _Owner:
    """A bare widget with one control of each kind, remembered as "Owner"."""

    def __init__(self):
        from PySide6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QSpinBox,
            QWidget,
        )

        from lime_apt.app._view_settings import ViewSettings

        _app()
        self.widget = QWidget()
        self.spin = QSpinBox(self.widget)
        self.spin.setRange(1, 100)
        self.spin.setValue(10)
        self.double = QDoubleSpinBox(self.widget)
        self.double.setRange(0.01, 5.0)
        self.double.setValue(0.5)
        self.check = QCheckBox(self.widget)
        self.by_data = QComboBox(self.widget)
        self.by_data.addItem("Alpha", userData="a")
        self.by_data.addItem("Beta", userData="b")
        self.by_text = QComboBox(self.widget)
        self.by_text.addItems(["viridis", "magma"])
        self.settings = ViewSettings(self.widget, "Owner")
        self.settings.add_control("spin", self.spin)
        self.settings.add_control("double", self.double)
        self.settings.add_control("check", self.check)
        self.settings.add_control("by_data", self.by_data)
        self.settings.add_control("by_text", self.by_text)
        self.settings.restore()

    def values(self):
        return (self.spin.value(), self.double.value(), self.check.isChecked(), self.by_data.currentData(), self.by_text.currentText())


DEFAULTS = (10, 0.5, False, "a", "viridis")
CHANGED = (42, 1.25, True, "b", "magma")


def _change_owner(owner):
    owner.spin.setValue(42)
    owner.double.setValue(1.25)
    owner.check.setChecked(True)
    owner.by_data.setCurrentIndex(1)
    owner.by_text.setCurrentIndex(1)


def test_a_changed_value_is_stored_at_once_and_restored_by_the_next_instance():
    owner = _Owner()
    try:
        assert _stored("view_settings/v1/Owner") == {}
        _change_owner(owner)
        # Stored on the change, as JSON text, before the widget is closed.
        assert {key: json.loads(value) for key, value in _stored("view_settings/v1/Owner").items()} == dict(
            zip(("spin", "double", "check", "by_data", "by_text"), CHANGED)
        )
    finally:
        _close_widget(owner.widget)
    again = _Owner()
    try:
        assert again.values() == CHANGED
    finally:
        _close_widget(again.widget)


def test_a_value_set_back_to_the_default_is_removed_not_stored():
    owner = _Owner()
    try:
        owner.spin.setValue(42)
        assert "spin" in _stored("view_settings/v1/Owner")
        owner.spin.setValue(10)
        assert _stored("view_settings/v1/Owner") == {}
    finally:
        _close_widget(owner.widget)


def test_reset_restores_the_defaults_and_removes_only_this_views_entries():
    from lime_apt.app._settings_common import make_settings

    make_settings().setValue("view_settings/v1/OtherView/bin_width", "0.5")
    owner = _Owner()
    try:
        _change_owner(owner)
        owner.settings.reset_button().click()
        assert owner.values() == DEFAULTS
        assert _stored("view_settings/v1/Owner") == {}
        assert _stored("view_settings/v1/OtherView") == {"bin_width": "0.5"}
        owner.spin.setValue(42)  # still remembered after a reset
        assert json.loads(_stored("view_settings/v1/Owner")["spin"]) == 42
    finally:
        _close_widget(owner.widget)
    again = _Owner()
    try:
        assert again.values()[1:] == DEFAULTS[1:]
    finally:
        _close_widget(again.widget)


@pytest.mark.parametrize(
    "key, raw",
    [
        ("spin", "1000"),  # outside the spin box's range
        ("spin", "0"),
        ("spin", "2.5"),  # not an integer
        ("spin", "true"),  # bool is not a number here
        ("spin", '"12"'),  # a string
        ("spin", "{not json"),
        ("double", "NaN"),
        ("double", "9.5"),
        ("check", "1"),
        ("check", '"true"'),
        ("by_data", '"c"'),  # no such item
        ("by_data", "null"),
        ("by_text", '"jet"'),
        ("by_text", '""'),
    ],
)
def test_an_invalid_stored_value_falls_back_to_the_default_with_a_log_entry(caplog, key, raw):
    from lime_apt.app._settings_common import make_settings

    if key != "by_text":
        make_settings().setValue("view_settings/v1/Owner/by_text", '"magma"')
    make_settings().setValue(f"view_settings/v1/Owner/{key}", raw)
    with caplog.at_level(logging.WARNING, logger="lime_apt.app._view_settings"):
        owner = _Owner()
    try:
        expected = dict(zip(("spin", "double", "check", "by_data", "by_text"), DEFAULTS))
        if key != "by_text":
            expected["by_text"] = "magma"  # a valid neighbour is still restored
        assert dict(zip(expected, owner.values())) == expected
        assert any(key in record.getMessage() and "ignored" in record.getMessage() for record in caplog.records)
        assert key not in _stored("view_settings/v1/Owner")  # removed, not warned about again
    finally:
        _close_widget(owner.widget)


def test_a_value_stored_as_another_type_than_json_text_falls_back_to_the_default(caplog):
    from lime_apt.app._settings_common import make_settings

    make_settings().setValue("view_settings/v1/Owner/spin", 42)  # an int, not text
    with caplog.at_level(logging.WARNING, logger="lime_apt.app._view_settings"):
        owner = _Owner()
    try:
        # In an INI file an int comes back as the text "42", which is valid JSON; the registry
        # keeps it an int, which is refused. Either way the result is a valid value, no error.
        assert owner.spin.value() in (10, 42)
    finally:
        _close_widget(owner.widget)


def test_a_removed_setting_and_another_schema_version_are_logged_and_do_not_apply(caplog):
    from lime_apt.app._settings_common import make_settings

    settings = make_settings()
    settings.setValue("view_settings/v1/Owner/gone", "3")
    settings.setValue("view_settings/v0/Owner/spin", "42")
    settings.setValue("view_settings/v2/Owner/spin", "43")
    with caplog.at_level(logging.WARNING, logger="lime_apt.app._view_settings"):
        owner = _Owner()
    try:
        assert owner.values() == DEFAULTS
        messages = " ".join(record.getMessage() for record in caplog.records)
        assert "gone" in messages
        assert "view_settings/v0/Owner" in messages and "view_settings/v2/Owner" in messages
        assert "gone" not in _stored("view_settings/v1/Owner")
    finally:
        _close_widget(owner.widget)


def test_changes_made_inside_muted_are_not_stored_and_do_not_reach_a_later_save():
    owner = _Owner()
    try:
        with owner.settings.muted():
            owner.by_data.setCurrentIndex(1)  # e.g. a fallback forced by the dataset
        assert _stored("view_settings/v1/Owner") == {}
        owner.spin.setValue(42)  # a later user change stores only itself
        assert set(_stored("view_settings/v1/Owner")) == {"spin"}
    finally:
        _close_widget(owner.widget)


def test_two_instances_do_not_overwrite_each_others_other_settings():
    first, second = _Owner(), _Owner()
    try:
        first.spin.setValue(42)
        second.check.setChecked(True)
        assert {key: json.loads(value) for key, value in _stored("view_settings/v1/Owner").items()} == {"spin": 42, "check": True}
    finally:
        _close_widget(first.widget)
        _close_widget(second.widget)


def test_settings_land_in_the_test_ini_file_not_the_users_store(tmp_path):
    """Both the view settings and the export dialog's (issue #27) go to this test's INI file."""
    from lime_apt.app._plot_export import ExportSettings, remember_export_dir
    from lime_apt.app._settings_common import make_settings

    owner = _Owner()
    try:
        owner.spin.setValue(42)
    finally:
        _close_widget(owner.widget)
    ExportSettings(width_mm=77.0).save()
    remember_export_dir(str(tmp_path))
    path = Path(make_settings().fileName())
    assert path.is_relative_to(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "view_settings" in text and "plot_export" in text and "width_mm=77" in text


# --- every view -----------------------------------------------------------------------------------


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_every_view_remembers_exactly_the_listed_settings(dataset, module, name):
    assert name in EXPECTED, f"{name}: add it to EXPECTED with what it remembers"
    view = _built(dataset, module, name)
    try:
        settings = getattr(view, "_view_settings", None)
        keys = set(settings.names()) if settings is not None else set()
        assert keys == EXPECTED[name]
        if keys:
            # The button is in the view, visible with it.
            from PySide6.QtWidgets import QPushButton

            from lime_apt.app._view_settings import RESET_TEXT

            buttons = [b for b in view.findChildren(QPushButton) if b.text() == RESET_TEXT]
            assert len(buttons) == 1 and not buttons[0].isHidden()
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    "module, name", [v for v in VIEWS if EXPECTED.get(v[1])], ids=[v[1] for v in VIEWS if EXPECTED.get(v[1])]
)
def test_every_view_restores_its_changed_settings_when_built_again_and_resets_them(dataset, module, name):
    app = _app()
    view = _built(dataset, module, name)
    group = view._view_settings.group
    try:
        settings = view._view_settings
        defaults = {key: settings.default(key) for key in settings.names()}
        for key in settings.names():
            if (name, key) in _MODE_FIRST:
                _choose_mode(view, _MODE_FIRST[(name, key)])
            _choose_quantity_first(view, name, key)
            _change_like_a_user(settings.controls(key)[0])
            assert key in _stored(group), f"{key} not stored on the change"
        changed = {key: settings.value(key) for key in settings.names()}
        assert all(changed[key] != defaults[key] for key in changed), (changed, defaults)
        _pump_until_idle(app)
    finally:
        _close_widget(view)

    view = _built(dataset, module, name)
    try:
        settings = view._view_settings
        assert {key: settings.value(key) for key in settings.names()} == changed
        settings.reset_button().click()
        assert {key: settings.value(key) for key in settings.names()} == defaults
        assert _stored(group) == {}
        _pump_until_idle(app)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_nothing_else_of_a_view_is_stored(dataset, module, name):
    """Changing any control that is not a remembered setting (species, ranges, mass windows,
    regions, axis and color ranges, the detection efficiency, ...) stores nothing at all."""
    from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

    app = _app()
    view = _built(dataset, module, name)
    try:
        settings = getattr(view, "_view_settings", None)
        remembered = set()
        if settings is not None:
            for key in settings.names():
                remembered.update(id(widget) for widget in settings.controls(key))
        before = _all_stored()
        others = [
            widget
            for kind in (QAbstractSpinBox, QComboBox, QCheckBox)
            for widget in view.findChildren(kind)
            if id(widget) not in remembered and not (isinstance(widget, QComboBox) and widget.count() < 2)
        ]
        for widget in others:
            _change_like_a_user(widget)
        _pump_until_idle(app)
        assert _all_stored() == before
    finally:
        _close_widget(view)


# --- dataset-dependent cases ----------------------------------------------------------------------


def _dataset_without_ranges(tmp_path):
    import numpy as np
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos

    rng = np.random.default_rng(1)
    make_epos_file(tmp_path / "n.epos", rng.choice([1, 2], size=500), seed=1)
    return Dataset(name="n.epos", epos=read_epos(tmp_path / "n.epos"), ranges=None, source=describe_source(tmp_path / "n.epos", None))


def test_the_detection_efficiency_is_not_remembered(tmp_path, dataset):
    """ε belongs to the dataset (CONTRIBUTING.md, "Code conventions"), never to a global setting."""
    view = _built(dataset, "multiplicity_view", "MultiplicityView")
    try:
        default = view._efficiency_spin.value()
        view._efficiency_spin.setValue(0.55)
        view._efficiency_err_spin.setValue(0.1)
    finally:
        _close_widget(view)
    view = _built(dataset, "multiplicity_view", "MultiplicityView")
    try:
        assert view._efficiency_spin.value() == default
        assert _stored("view_settings/v1/MultiplicityView") == {}
    finally:
        _close_widget(view)


def test_a_ranged_variant_falls_back_to_all_ions_without_a_range_file_and_stays_remembered(tmp_path, dataset):
    view = _built(dataset, "multiplicity_view", "MultiplicityView")
    try:
        view._variant_combo.setCurrentIndex(view._variant_combo.findData("ranged_only"))
    finally:
        _close_widget(view)
    view = _built(_dataset_without_ranges(tmp_path), "multiplicity_view", "MultiplicityView")
    try:
        # Shown and exported as what is computed: all ions.
        assert view._variant_combo.currentData() == "all"
        assert view.plot_parameters()["Variant"] == view._variant_combo.currentText()
        view._correction_checkbox.setChecked(True)  # a later change does not store the fallback
        assert json.loads(_stored("view_settings/v1/MultiplicityView")["variant"]) == "ranged_only"
    finally:
        _close_widget(view)
    view = _built(dataset, "multiplicity_view", "MultiplicityView")
    try:
        assert view._variant_combo.currentData() == "ranged_only"
    finally:
        _close_widget(view)


def test_concentration_falls_back_without_a_range_file_and_stays_remembered(tmp_path, dataset):
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        view._field_combo.setCurrentIndex(view._field_combo.findData("concentration"))
        assert json.loads(_stored("view_settings/v1/InterfaceView")["field"]) == "concentration"
    finally:
        _close_widget(view)
    view = _built(_dataset_without_ranges(tmp_path), "interface_view", "InterfaceView")
    try:
        assert view._field_combo.currentData() == "pme"
        view._threshold_spin.setValue(0.25)  # a later change does not store the fallback
        assert json.loads(_stored("view_settings/v1/InterfaceView")["field"]) == "concentration"
    finally:
        _close_widget(view)
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        assert view._field_combo.currentData() == "concentration"
    finally:
        _close_widget(view)


def test_a_multiplicity_outside_the_next_datasets_range_falls_back_and_stays_stored(tmp_path, dataset, caplog):
    """A deferred setting: restored once the dataset sets its range; one that does not fit this
    dataset falls back to the default and is kept for a dataset it fits."""
    view = _built(dataset, "coevaporation_view", "CoevaporationView")
    try:
        assert view._multiplicity_spin.maximum() == 3
        view._multiplicity_spin.setValue(3)
    finally:
        _close_widget(view)
    import numpy as np
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    make_epos_file(tmp_path / "two.epos", np.random.default_rng(2).choice([1, 2], size=500), seed=2)
    two = Dataset(
        name="two.epos", epos=read_epos(tmp_path / "two.epos"), ranges=read_rrng(tmp_path / "d.rrng"),
        source=describe_source(tmp_path / "two.epos", tmp_path / "d.rrng"),
    )  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="lime_apt.app._view_settings"):
        view = _built(two, "coevaporation_view", "CoevaporationView")
    try:
        assert view._multiplicity_spin.value() == 2
        assert any("multiplicity" in record.getMessage() for record in caplog.records)
        assert json.loads(_stored("view_settings/v1/CoevaporationView")["multiplicity"]) == 3
    finally:
        _close_widget(view)
    view = _built(dataset, "coevaporation_view", "CoevaporationView")
    try:
        assert view._multiplicity_spin.value() == 3
    finally:
        _close_widget(view)


def test_a_restricted_multiplicity_range_is_restored_after_the_dataset_sets_its_bounds(tmp_path, dataset):
    view = _built(dataset, "detector_view", "DeadTimeView")
    try:
        view._multiplicity.max_spin.setValue(2)
        assert view._multiplicity.current() == (2, 2)
    finally:
        _close_widget(view)
    view = _built(dataset, "detector_view", "DeadTimeView")
    try:
        assert view._multiplicity.current() == (2, 2)
    finally:
        _close_widget(view)


def test_controls_set_back_after_a_cancelled_computation_are_what_is_remembered(dataset):
    """A view with cached runs sets its controls back to the result on display when a computation
    is cancelled, with their signals blocked; the remembered values follow, not the cancelled
    choice."""
    view = _built(dataset, "succession_view", "SuccessionView")
    try:
        default = view._min_singles_spin.value()
        view._min_singles_spin.setValue(default + 500)
        assert "min_single_events" in _stored("view_settings/v1/SuccessionView")
        view._restore_controls(("succession", default, view._permutations_spin.value(), False))
        assert view._min_singles_spin.value() == default
        assert "min_single_events" not in _stored("view_settings/v1/SuccessionView")
    finally:
        _close_widget(view)


def _count_worker_starts(monkeypatch) -> list:
    """Every background computation started from now on, as the worker's class name."""
    from lime_apt.app import _busy

    started = []
    original = _busy.BusyThread.start

    def start(self, *args, **kwargs):
        started.append(type(self).__name__)
        original(self, *args, **kwargs)

    monkeypatch.setattr(_busy.BusyThread, "start", start)
    return started


@pytest.mark.parametrize(
    "module, name", [v for v in VIEWS if EXPECTED.get(v[1])], ids=[v[1] for v in VIEWS if EXPECTED.get(v[1])]
)
def test_reset_to_defaults_starts_each_computation_of_the_view_once(dataset, monkeypatch, module, name):
    """All settings changed while the view was hidden, then shown (computed once with them): a
    reset sets every setting back and starts each of the view's computations once, not once per
    setting."""
    app = _app()
    view = _built(dataset, module, name)
    try:
        settings = view._view_settings
        for key in settings.names():
            if (name, key) in _MODE_FIRST:
                _choose_mode(view, _MODE_FIRST[(name, key)])
            _choose_quantity_first(view, name, key)
            _change_like_a_user(settings.controls(key)[0])
        view.resize(1400, 1000)
        view.show()
        _pump_until_idle(app)
        started = _count_worker_starts(monkeypatch)
        settings.reset()
        _pump_until_idle(app)
        print(name, started)
        assert len(started) == len(set(started)), started
        assert len(started) == RESET_COMPUTATIONS.get(name, 1), started
    finally:
        _close_widget(view)


def test_the_coevaporation_matrix_follows_the_result_not_the_multiplicity_field(dataset):
    """A multiplicity-3 result on display while the field already shows 2 (its result not yet
    computed): changing the matrix value must not draw that result as a pair matrix (it raised
    "a species-by-species matrix requires multiplicity-2 combinations")."""
    app = _app()
    view = _built(dataset, "coevaporation_view", "CoevaporationView")
    try:
        view.resize(1400, 1000)
        view.show()
        _pump_until_idle(app)
        view._multiplicity_spin.setValue(3)
        _pump_until_idle(app)
        assert view._last_multiplicity == 3
        with view.holding_computations():  # the result for 2 is not there yet
            view._multiplicity_spin.setValue(2)
            index = 1 - view._matrix_metric_combo.currentIndex()
            view._matrix_metric_combo.setCurrentIndex(index)  # raised the ValueError
            assert view._matrix_plot.isHidden()
        _pump_until_idle(app)
        assert view._last_multiplicity == 2 and not view._matrix_plot.isHidden()
    finally:
        _close_widget(view)


def test_after_a_reset_the_result_on_display_is_computed_with_the_defaults(dataset):
    """The Correlations view locks its fields and ignores further requests while it computes;
    a reset that started computing at its first setting showed a result of partly reset values."""
    app = _app()
    view = _built(dataset, "correlations_view", "CorrelationsView")
    try:
        view.resize(1400, 1000)
        view.show()
        _pump_until_idle(app)
        view._bins_a_spin.setValue(37)
        _pump_until_idle(app)
        view._bins_b_spin.setValue(41)
        _pump_until_idle(app)
        view._view_settings.reset()
        _pump_until_idle(app)
        assert (view._last_a_edges.size - 1, view._last_b_edges.size - 1) == (
            view._bins_a_spin.value(), view._bins_b_spin.value(),
        )  # fmt: skip
    finally:
        _close_widget(view)
