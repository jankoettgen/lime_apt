"""The collapsible settings groups in the Field, Interface and 3D PME views (issue #113).

The component itself is tested in `test_settings_group.py`. What is checked here is what the views
make of it: which groups they have, that every remembered setting inside a group shows in the
group's summary when it differs from its default (so no active setting is hidden by a closed
group), that nothing else changed (the remembered settings keep their keys and an old stored state
loads), and how much room the settings take.
"""

from __future__ import annotations

import json

import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle
from test_view_settings import _all_stored, _change_like_a_user, _stored

pytest.importorskip("PySide6")

VIEWS = [
    ("field_view", "FieldView"),
    ("interface_view", "InterfaceView"),
    ("pme_volume_view", "PmeVolumeView"),
]

# The groups of each view, in the order shown.
GROUPS = {
    "FieldView": ["charge_states", "background", "map"],
    "InterfaceView": ["grid", "region", "proxigram", "cylinder", "display", "isosurface"],
    "PmeVolumeView": ["color", "rendering", "profile"],
}

# What the settings block of each view measured at 1400 px wide before the groups (#113, commit c45f8d6):
# the distance from the view's top to its explanation card -- the controls and what sits beside them (the
# Field view's disclaimer, 24 px, is in that number before and after). Measured by running this test on that
# commit in a separate worktree, with this test's synthetic dataset.
HEIGHT_BEFORE = {"FieldView": 129, "InterfaceView": 171, "InterfaceView/isosurface": 225, "PmeVolumeView": 107}
# The most the groups may leave it at: three quarters of that.
MAX_HEIGHT_RATIO = 0.75
# In another font the limit follows the font in use (issues #129, #151), not a figure per platform. The
# block is the part above the strip of group headers (the main row and the notes beside it), which was
# there before the groups in the same form, and the strip, which the groups brought. Measured on Windows
# (Segoe UI 9, as `HEIGHT_BEFORE`) with this test's dataset, at 1400 px:
SHARED_WINDOWS = {"FieldView": 62, "InterfaceView": 40, "InterfaceView/isosurface": 62, "PmeVolumeView": 40}
STRIP_WINDOWS = {"FieldView": 30, "InterfaceView": 60, "InterfaceView/isosurface": 60, "PmeVolumeView": 30}
HEADER_WINDOWS = 24  # a group header's height there
# What made the old figures per platform: Linux with its fonts (Pop!_OS, #129) had the Field view's block
# at 147 px before the groups, not 129, its disclaimer and main row taller; with a qt5ct theme (#151) the
# Interface view's main row wrapped onto a second line at 1400 px and the block measured 133 px against a
# limit of 128. Not the pixel ratio: on Windows the blocks are the same at 100, 125, 150 and 200 %. The
# same wrap shows here with Fusion and Verdana 11 (138 px).


def _settings_parts(view) -> tuple[int, int, int]:
    """(the part above the strip, the strip with the spacing above it, a header's height) of the
    settings block, in logical pixels."""
    panel = view._settings_panel
    strip = panel.strip.height() + panel.layout().spacing() if panel.strip.isVisible() else 0
    header = max((g.header.height() for g in view.settings_groups() if g.header.isVisible()), default=HEADER_WINDOWS)
    return _settings_height(view) - strip, strip, header


def _height_limit(key: str, view) -> float:
    """Three quarters of the height before the groups, on Windows exactly that. Elsewhere, what is above
    the strip grows or shrinks with the font as it would have before the groups (it is the same), so its
    difference to Windows counts in full; the strip may grow only with the height of its headers, so a
    strip wrapping onto a further line still fails."""
    shared, _strip, header = _settings_parts(view)
    return (
        HEIGHT_BEFORE[key] * MAX_HEIGHT_RATIO
        + (shared - SHARED_WINDOWS[key])
        + STRIP_WINDOWS[key] * (header / HEADER_WINDOWS - 1)
    )


def _close(widget) -> None:
    """Let the computations a test started finish (they deliver their `finished` to the busy count), then
    delete the widget."""
    if widget is not None:
        _pump_until_idle(_app())
    _close_widget(widget)


@pytest.fixture
def dataset(tmp_path):
    return _dataset(tmp_path)


def _built(dataset, module, name, *, mode=None):
    import importlib

    _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    if mode is not None:
        view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))
    view.show()  # a view computes only while it is shown (issue #51)
    view.set_dataset(dataset)
    return view


def _group_of(view, widget):
    """The group whose body holds `widget`, or None (the main row)."""
    for group in view.settings_groups():
        if group.body.isAncestorOf(widget):
            return group
    return None


def _settings_height(view) -> int:
    card = view._explanation_label
    return card.mapTo(view, card.rect().topLeft()).y()


# --- what the views have -----------------------------------------------------------------------


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_the_views_have_their_groups_closed_by_default_with_their_controls_hidden(dataset, module, name):
    from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

    app = _app()
    view = _built(dataset, module, name)
    try:
        _pump_until_idle(app)
        groups = view.settings_groups()
        assert [group.key for group in groups] == GROUPS[name]
        assert not any(group.is_expanded() for group in groups)
        for group in groups:
            assert not group.body.isVisibleTo(view)
            for kind in (QAbstractSpinBox, QComboBox, QCheckBox):
                for control in group.body.findChildren(kind):
                    assert not control.isVisibleTo(view), (group.key, control)
        # and what is not in a group stays in view
        assert view._settings_panel.main_widget().isVisibleTo(view)
    finally:
        _close(view)


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_opening_a_group_shows_its_controls_and_closing_hides_them_again(dataset, module, name):
    app = _app()
    view = _built(dataset, module, name)
    try:
        _pump_until_idle(app)
        group = next(g for g in view.settings_groups() if g.is_available())
        group.set_expanded(True, remember=False)
        assert group.body.isVisibleTo(view)
        from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

        shown = [
            c for kind in (QAbstractSpinBox, QComboBox, QCheckBox) for c in group.body.findChildren(kind)
            if c.isVisibleTo(view)
        ]  # fmt: skip
        assert shown
        group.set_expanded(False, remember=False)
        assert not group.body.isVisibleTo(view)
    finally:
        _close(view)


def test_the_interface_views_isosurface_group_exists_in_that_mode_only(dataset):
    app = _app()
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        _pump_until_idle(app)
        group = view._settings_panel.group("isosurface")
        assert not group.is_available() and not group.header.isVisibleTo(view)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        assert group.is_available() and group.header.isVisibleTo(view)
        # the cylinder ROI's group is there with that profile only (issue #127)
        assert [g.key for g in view.settings_groups() if g.is_available()] == [
            key for key in GROUPS["InterfaceView"] if key != "cylinder"
        ]
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        assert not group.header.isVisibleTo(view)
    finally:
        _close(view)


# --- the summaries ------------------------------------------------------------------------------


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_a_fresh_view_shows_no_value_as_changed(dataset, module, name):
    app = _app()
    view = _built(dataset, module, name)
    try:
        _pump_until_idle(app)
        for group in view.settings_groups():
            assert group.changed_parts() == [], (group.key, group.summary_text())
            assert group.summary_text().startswith(group.title + ": ")
    finally:
        _close(view)


def _projection_state(view, projection_view):
    combo = view._projection.view_combo
    previous = combo.currentData()
    combo.setCurrentIndex(combo.findData(projection_view))
    return lambda: combo.setCurrentIndex(combo.findData(previous))


def _display_state(view, display):
    previous = view._display_combo.currentData()
    view._display_combo.setCurrentIndex(view._display_combo.findData(display))
    return lambda: view._display_combo.setCurrentIndex(view._display_combo.findData(previous))


def _checked_state(check):
    previous = check.isChecked()
    check.setChecked(True)
    return lambda: check.setChecked(previous)


def _mode_state(view, mode):
    previous = view._mode_combo.currentData()
    view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))
    return lambda: view._mode_combo.setCurrentIndex(view._mode_combo.findData(previous))


def _profile_state(view, profile):
    previous = view._profile_combo.currentData()
    view._profile_combo.setCurrentIndex(view._profile_combo.findData(profile))
    return lambda: view._profile_combo.setCurrentIndex(view._profile_combo.findData(previous))


def _both(first, second):
    return lambda: (second(), first())


# The interface view's cylinder ROI settings, which act with that profile only (issue #127).
_CYLINDER_KEYS = (
    "show_markers", "cylinder_x", "cylinder_y", "cylinder_z", "cylinder_radius", "cylinder_length",
    "cylinder_theta", "cylinder_phi",
)  # fmt: skip

# For a setting that does nothing in the state a view starts in: how to put the view into a state where it
# does. Each function does it and returns the function that puts the view back.
ACTING = {
    "FieldView": {
        "sideband_width_higher": lambda v: _checked_state(v._background_check),
        "sideband_gap_higher": lambda v: _checked_state(v._background_check),
        "sideband_width_lower": lambda v: _checked_state(v._background_check),
        "sideband_gap_lower": lambda v: _checked_state(v._background_check),
        "projection_theta": lambda v: _projection_state(v, "side"),
        "pixel_size": lambda v: _projection_state(v, "top"),
    },
    "InterfaceView": {
        "smoothing_sigma": lambda v: _mode_state(v, "plane"),
        **{key:(lambda v: _profile_state(v, "cylinder")) for key in _CYLINDER_KEYS},
    },
    "PmeVolumeView": {
        "profile_axis_2d": lambda v: _display_state(v, "2d"),
        "projection_view": lambda v: _display_state(v, "2d"),
        "projection_theta": lambda v: _both(_display_state(v, "2d"), _projection_state(v, "side")),
    },
}


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_every_remembered_setting_in_a_group_shows_in_its_summary_when_it_differs_from_the_default(
    dataset, module, name
):
    """The point of the summary: a closed group hides no setting in effect. Every remembered control that
    sits in a group, changed the way a user changes it, marks its group's summary (the values shown change,
    a part is flagged) and, set back, the summary is as before. A setting that does nothing in the state the
    view starts in is flagged only in a state where it acts (issue #116): there it is muted at most. The
    settings in the main row are in view."""
    app = _app()
    view = _built(dataset, module, name, mode="isosurface" if name == "InterfaceView" else None)
    try:
        _pump_until_idle(app)
        settings = view._view_settings
        checked = acting = 0
        for key in settings.names():
            if name == "PmeVolumeView" and key in ("fix_range", "fix_range_pmi"):  # acts in its own quantity
                view._quantity_combo.setCurrentIndex(view._quantity_combo.findData("pmi" if key.endswith("pmi") else "pme"))
                _pump_until_idle(app)
            for widget in settings.controls(key):
                group = _group_of(view, widget)
                if group is None:
                    continue
                before = group.summary_text()
                assert group.changed_parts() == []
                original = settings.value(key)
                _change_like_a_user(widget)
                assert settings.value(key) != original, key
                if not group.changed_parts():
                    # no effect in this state: not flagged now ...
                    assert key in ACTING[name], (name, key, group.summary_text())
                    undo = ACTING[name][key](view)
                    try:
                        # ... and flagged in the state where it acts, no longer muted
                        assert group.changed_parts(), (name, key, group.summary_text())
                        assert group.dimmed_parts() == [], (name, key, group.summary_text())
                    finally:
                        undo()
                    acting += 1
                else:
                    assert group.summary_text() != before, (name, key)
                _set_back(view, key, widget, original)
                assert group.changed_parts() == [], (name, key, group.summary_text())
                assert group.dimmed_parts() == [], (name, key, group.summary_text())
                assert group.summary_text() == before, (name, key)
                checked += 1
            _pump_until_idle(app)
        assert checked >= 8
    finally:
        _close(view)


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_no_group_is_flagged_fresh_after_a_reset_and_after_loading_a_dataset(dataset, module, name):
    """Issue #116, (1): with default settings no group is highlighted, nor muted -- right after the start,
    after a dataset is loaded, and after "Reset to defaults" of a view that had settings changed."""
    import importlib

    app = _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    try:
        assert all(g.changed_parts() == [] and g.dimmed_parts() == [] for g in view.settings_groups())
        view.show()
        view.set_dataset(dataset)
        _pump_until_idle(app)
        assert all(g.changed_parts() == [] and g.dimmed_parts() == [] for g in view.settings_groups())
        for key in view._view_settings.names():
            for widget in view._view_settings.controls(key):
                if _group_of(view, widget) is not None:
                    _change_like_a_user(widget)
        _pump_until_idle(app)
        assert any(g.changed_parts() or g.dimmed_parts() for g in view.settings_groups())
        view._view_settings.reset()
        _pump_until_idle(app)
        assert all(g.changed_parts() == [] and g.dimmed_parts() == [] for g in view.settings_groups())
    finally:
        _close(view)


def test_the_header_tooltip_says_what_highlighted_means(dataset):
    from lime_apt.app._settings_group import HIGHLIGHT_TIP

    view = _built(dataset, "pme_volume_view", "PmeVolumeView")
    try:
        assert HIGHLIGHT_TIP == (
            "Highlighted: differs from the default. Settings are remembered between sessions; "
            "Reset to defaults clears them."
        )
        for group in view.settings_groups():
            assert HIGHLIGHT_TIP in group.header.toolTip()
    finally:
        _close(view)


def test_the_sigma_of_the_other_mode_is_not_in_the_interface_views_grid_group(dataset):
    """Issue #116, (3): the plane mode's sigma is not part of the isosurface mode's group (and the other
    way round); in its own mode it is treated normally (4)."""
    app = _app()
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        _pump_until_idle(app)
        grid = view._settings_panel.group("grid")
        view._sigma_spin.setValue(5.0)  # the plane mode's
        assert grid.changed_parts() and "σ 5.00 nm" in grid.summary_text()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        assert "5.00" not in grid.summary_text()
        assert grid.changed_parts() == [] and grid.dimmed_parts() == []
        view._iso_sigma_spin.setValue(4.0)
        assert "σ 4.00 nm" in grid.summary_text() and grid.changed_parts()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        assert "4.00" not in grid.summary_text() and "σ 5.00 nm" in grid.summary_text()
        assert grid.changed_parts()
    finally:
        _close(view)


def test_a_changed_setting_without_effect_now_is_muted_not_flagged_and_acts_when_the_state_changes(dataset):
    """Issue #116, (3) and (4): the Field view's θ when it is not a side view, the sideband widths with the
    background off, a sigma with the smoothing off, the PME view's 2D settings in the 3D display: listed in
    the summary, muted, not highlighted; the state where they act highlights them."""
    app = _app()
    view = _built(dataset, "field_view", "FieldView")
    try:
        _pump_until_idle(app)
        group = view._settings_panel.group("map")
        view._projection.theta_spin.setValue(30.0)
        assert group.changed_parts() == [] and len(group.dimmed_parts()) == 1
        assert "θ" in group.summary_text()
        _projection_state(view, "side")
        assert group.changed_parts() and group.dimmed_parts() == []
        background = view._settings_panel.group("background")
        view._width_high_spin.setValue(view._width_high_spin.value() + 0.01)
        assert background.changed_parts() == [] and background.dimmed_parts()
        view._background_check.setChecked(True)
        assert any("sidebands" in text for text in background.changed_parts()) and background.dimmed_parts() == []
    finally:
        _close(view)

    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        _pump_until_idle(app)
        grid = view._settings_panel.group("grid")
        view._sigma_spin.setValue(5.0)
        view._smooth_checkbox.setChecked(False)
        assert "no smoothing" in grid.summary_text()
        # the smoothing off is itself a change from the default; the sigma it leaves without effect is muted
        assert grid.dimmed_parts() == ["σ 5.00 nm"] and grid.changed_parts() == ["no smoothing"]
        view._smooth_checkbox.setChecked(True)
        assert grid.dimmed_parts() == [] and "smoothing σ 5.00 nm" in grid.changed_parts()
    finally:
        _close(view)

    view = _built(dataset, "pme_volume_view", "PmeVolumeView")
    try:
        _pump_until_idle(app)
        profile = view._settings_panel.group("profile")
        view._map_axis_combo.setCurrentIndex(0)
        assert profile.changed_parts() == [] and profile.dimmed_parts()
        view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
        assert profile.changed_parts() and profile.dimmed_parts() == []
    finally:
        _close(view)


def test_a_muted_value_reads_on_the_header_in_both_schemes():
    """The muted color has at least the contrast of text against the header (4.5:1), and is neither the
    text color nor the highlight color, in a light and a dark scheme."""
    from PySide6.QtGui import QColor, QPalette

    from lime_apt.app._brand import contrast_ratio
    from lime_apt.app._settings_group import MIN_CONTRAST, _GroupHeader

    _app()
    for window, text in ((QColor(250, 250, 250), QColor(20, 20, 20)), (QColor(30, 30, 30), QColor(235, 235, 235))):
        header = _GroupHeader("T", None)
        try:
            palette = header.palette()
            palette.setColor(QPalette.ColorRole.Window, window)
            palette.setColor(QPalette.ColorRole.WindowText, text)
            header.setPalette(palette)
            background = header._background(window, text)
            dim = header.dim_color()
            ratio = contrast_ratio(
                (dim.red(), dim.green(), dim.blue()), (background.red(), background.green(), background.blue())
            )
            assert ratio >= MIN_CONTRAST
            assert dim != text and dim != header.highlight_color()
        finally:
            del header


def _set_back(view, key, widget, value) -> None:
    from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

    if key == "colormap" and value is None:
        # The Field view's scale follows the theme until one is chosen; choosing it again is a choice, so
        # "back" is a reset (which must show in the summary, though no control of the group signals it).
        view._view_settings.reset()
    elif isinstance(widget, QCheckBox):
        widget.setChecked(value)
    elif isinstance(widget, QAbstractSpinBox):
        widget.setValue(value)
    elif isinstance(widget, QComboBox):
        index = widget.findData(value)
        widget.setCurrentIndex(index if index >= 0 else widget.findText(value))
    elif hasattr(widget, "set_selection"):  # a menu of check boxes (the proxigram's quantities)
        widget.set_selection(value)
    else:
        raise TypeError(type(widget).__name__)


def test_the_summaries_show_the_values_in_use(dataset):
    app = _app()
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        _pump_until_idle(app)
        panel = view._settings_panel
        view._proxigram_bin_width_spin.setValue(1.0)
        view._proxigram_max_distance_spin.setValue(12.0)
        text = panel.group("proxigram").summary_text()
        assert "1.00 nm bins" in text and "±12.0 nm" in text
        assert panel.group("proxigram").changed_parts() == ["1.00 nm bins", "±12.0 nm"]
        assert panel.group("region").summary_text() == "Region: off, margin 4.0 nm"
        view._roi_checkbox.setChecked(True)
        assert panel.group("region").summary_text() == "Region: on, margin 4.0 nm"
        assert panel.group("region").changed_parts() == ["on"]
        assert "Region: x " in panel.group("region").header.toolTip()  # the bounds, which the header has no room for
        view._margin_spin.setValue(6.0)
        assert panel.group("region").summary_text().endswith("margin 6.0 nm")
    finally:
        _close(view)


def test_a_group_follows_the_mode_or_display_its_summary_depends_on(dataset):
    """The Interface view's smoothing shows the sigma of the mode chosen, the 3D PME view's profile the axis
    of the display chosen: the header changes with the switch, not only with a control of the group."""
    app = _app()
    view = _built(dataset, "interface_view", "InterfaceView")
    try:
        _pump_until_idle(app)
        grid = view._settings_panel.group("grid")
        view._sigma_spin.setValue(5.0)  # the plane mode's
        assert "σ 5.00 nm" in grid.summary_text() and grid.changed_parts()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        assert "σ 5.00 nm" not in grid.summary_text()  # the plane mode's is not this mode's (issue #116)
    finally:
        _close(view)

    view = _built(dataset, "pme_volume_view", "PmeVolumeView")
    try:
        _pump_until_idle(app)
        profile = view._settings_panel.group("profile")
        view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
        text_2d = profile.summary_text()
        view._display_combo.setCurrentIndex(view._display_combo.findData("3d"))
        assert profile.summary_text() != text_2d
    finally:
        _close(view)


def test_a_setting_without_effect_now_is_listed_only_when_it_is_not_at_its_default(dataset):
    """The Field view's pixel size acts on a projection only: at its default, in the detector view, the
    summary leaves it out; changed, it is there (muted, issue #116) although it does nothing yet."""
    app = _app()
    view = _built(dataset, "field_view", "FieldView")
    try:
        _pump_until_idle(app)
        group = view._settings_panel.group("map")
        assert "pixels" not in group.summary_text() and "mm bins" in group.summary_text()
        view._pixel_spin.setValue(view._pixel_spin.value() + 1.0)
        assert "pixels" in group.summary_text() and any("pixels" in part for part in group.dimmed_parts())
        assert group.changed_parts() == []
    finally:
        _close(view)


# --- remembered: open or closed -------------------------------------------------------------------


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_open_or_closed_is_remembered_per_group_and_view(dataset, module, name):
    app = _app()
    first = _built(dataset, module, name)
    second = third = None
    try:
        _pump_until_idle(app)
        opened = first.settings_groups()[0]
        opened.set_expanded(True)  # as a click does: remembered
        _close(first)
        second = _built(dataset, module, name)
        groups = second.settings_groups()
        assert [g.is_expanded() for g in groups] == [True] + [False] * (len(groups) - 1)
        # "Reset to defaults" resets analysis settings, not what the user has open
        second._view_settings.reset()
        _pump_until_idle(app)
        assert groups[0].is_expanded()
        groups[0].set_expanded(False)
        _close(second)
        second = None
        third = _built(dataset, module, name)
        assert not any(g.is_expanded() for g in third.settings_groups())
    finally:
        for view in (first, second, third):
            _close(view)


# --- nothing else changed -------------------------------------------------------------------------

# A stored state as the version before the groups wrote it (`view_settings/v1/<view>`, JSON values), with
# settings that now sit in groups. It must load as it did.
OLD_STATE = {
    "FieldView": {
        "tolerance": 0.3, "background": True, "sideband_gap_higher": 0.5, "map_bin": 12.0,
        "course_sections": 30, "events": "singles", "projection_view": "top",
    },
    "InterfaceView": {
        "mode": "isosurface", "smoothing_sigma": 5.0, "iso_smoothing_sigma": 3.0, "threshold": 0.6,
        "proxigram_bin_width": 1.0, "proxigram_max_distance": 12.0, "margin": 6.0,
        "iso_min_feature_size": 25, "opacity": 40, "interpolation": 50,
    },
    "PmeVolumeView": {
        "voxel_size": 3.0, "opacity": 40, "colormap": "viridis", "fix_range": False,
        "show_axes": False, "grid": True, "interpolation": 50,
    },
}  # fmt: skip


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_a_state_stored_before_the_groups_loads_unchanged_and_the_groups_start_closed(dataset, module, name):
    from lime_apt.app._settings_common import make_settings, view_settings_group

    app = _app()
    group = view_settings_group(name)
    settings = make_settings()
    for key, value in OLD_STATE[name].items():
        settings.setValue(f"{group}/{key}", json.dumps(value))
    settings.sync()
    stored_before = _stored(group)
    view = _built(dataset, module, name)
    try:
        _pump_until_idle(app)
        remembered = view._view_settings
        for key, value in OLD_STATE[name].items():
            assert remembered.value(key) == value, (name, key)
        # the settings were applied, not dropped or rewritten, and no key was added to the stored state
        assert _stored(group) == stored_before
        assert not any(g.is_expanded() for g in view.settings_groups())
        # the groups show them: every group holding one of them flags a value
        flagged = [g for g in view.settings_groups() if g.changed_parts()]
        assert flagged
    finally:
        _close(view)


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_opening_groups_stores_nothing_among_the_analysis_settings(dataset, module, name):
    app = _app()
    view = _built(dataset, module, name)
    try:
        _pump_until_idle(app)
        before = {key: value for key, value in _all_stored().items() if key.startswith("view_settings")}
        for group in view.settings_groups():
            group.set_expanded(True)
            group.set_expanded(False)
        after = {key: value for key, value in _all_stored().items() if key.startswith("view_settings")}
        assert after == before
    finally:
        _close(view)


# --- room -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module, name, mode, before_key",
    [
        ("field_view", "FieldView", None, "FieldView"),
        ("interface_view", "InterfaceView", "plane", "InterfaceView"),
        ("interface_view", "InterfaceView", "isosurface", "InterfaceView/isosurface"),
        ("pme_volume_view", "PmeVolumeView", None, "PmeVolumeView"),
    ],
    ids=["field", "interface-plane", "interface-isosurface", "pme"],
)
@pytest.mark.parametrize("font", [None, ("Verdana", 11)], ids=["app-font", "fusion-verdana-11"])
def test_the_settings_take_clearly_less_room_at_1400_px(dataset, module, name, mode, before_key, font):
    """With the application's font, and with a wider and taller one under Fusion (as a Linux desktop
    theme gives: the Interface view's main row wraps onto a second line there, issue #151)."""
    from PySide6.QtGui import QFont, QFontInfo

    app = _app()
    style, app_font = app.style().name(), app.font()
    if font is not None:
        if QFontInfo(QFont(*font)).family() != font[0]:
            pytest.skip(f"no {font[0]} here")
        app.setStyle("fusion")
        app.setFont(QFont(*font))
    view = None
    try:
        view = _built(dataset, module, name, mode=mode)
        view.resize(1400, 900)
        _pump_until_idle(app)
        app.processEvents()
        height = _settings_height(view)
        limit = _height_limit(before_key, view)
        print(f"{before_key}: settings block {height} px at 1400 px, limit {limit:.1f} (before the groups: {HEIGHT_BEFORE[before_key]})")
        assert height <= limit, f"{before_key}: {height} px, limit {limit:.0f} (before: {HEIGHT_BEFORE[before_key]})"
        if font is None and app_font.family() == "Segoe UI" and app_font.pointSizeF() == 9:
            # where the constants were measured, the limit is the old one, three quarters of the height before
            shared, strip, header = _settings_parts(view)
            assert (shared, strip, header) == (SHARED_WINDOWS[before_key], STRIP_WINDOWS[before_key], HEADER_WINDOWS)
            assert limit == HEIGHT_BEFORE[before_key] * MAX_HEIGHT_RATIO
    finally:
        _close(view)
        app.setStyle(style)
        app.setFont(app_font)
