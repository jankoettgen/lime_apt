"""The analysis settings a view remembers across sessions, and its "Reset to defaults" button.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).

**What is remembered:** the method settings of a view -- bin widths, voxel size, minimum
occupancy, smoothing, thresholds, color scales, event selection, tolerances --, i.e. values that
make sense for another dataset as well. **Not remembered:** whatever depends on the dataset:
species and range choices, pairs, mass windows, depth or region bounds, zoom, axis and color
ranges, the detection efficiency. Each view lists both in its own `_view_settings` setup.
Reproducibility is not this module's job: an exported plot records the parameters it was made
with (`_plot_export`, issue #27); a remembered setting only saves retyping it.

**Storage:** `make_settings()`, one group per schema version and view class
(`_settings_common.view_settings_group`), one key per setting, the value JSON-encoded, so it
comes back with its type whatever the QSettings backend (the registry and an INI file store
numbers differently). A value equal to the default is not stored but removed, so a default
changed in the code reaches the user unless they chose otherwise. Saved on every change, not on
closing, so a crash loses nothing; only the settings that changed are written, so two views of
the same class (two datasets) do not overwrite each other's other settings.

**Restoring never fails.** A stored value that is not valid JSON, has the wrong type, lies
outside the control's range or names an item the control does not have is ignored -- the control
keeps its default -- and logged (`logging`, warning), and removed. So are keys of the view that no
setting reads any more. Groups of another schema version are logged and left alone.

Some controls only get their valid range from the dataset (a multiplicity from 2 to the dataset's
largest one). They are registered with `deferred=True`, and the view's `set_dataset` restores
them once the range is set (`restore_deferred`). A value outside the range of this dataset falls
back to the default; it stays stored, since it may fit the next dataset.

Changes a view makes itself because of the dataset (e.g. falling back to "all ions" without a
range file) go inside `muted()`: they are shown, not stored.

A setting whose start value comes from the dataset (the interface view's cylinder ROI, issue #127:
its centre, radius and length) gets that value as its default once the dataset is known
(`set_default`): a fresh view then shows nothing as changed, and a reset puts it back there.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Signal, SignalInstance
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QPushButton,
    QSpinBox,
    QWidget,
)

from lime_apt.app._settings_common import (
    RENAMED_VIEWS,
    VIEW_SETTINGS,
    VIEW_SETTINGS_SCHEMA,
    make_settings,
    migrate_renamed_views,
    view_settings_group,
)

log = logging.getLogger(__name__)

RESET_TEXT = "Reset to defaults"
RESET_TOOLTIP = (
    "Set this view's analysis settings (bin widths, thresholds, color scales, event selection, "
    "...) back to the program's defaults and forget the ones remembered for it. The view "
    "remembers them otherwise for the next time it opens, on any dataset. Choices that depend on "
    "the dataset -- species, ranges, mass windows, regions, zoom -- are not remembered and are "
    "left as they are. Other views keep their settings. An exported plot records the settings it "
    "was made with either way."
)


@dataclass
class _Setting:
    get: Callable[[], Any]
    apply: Callable[[Any], None]
    valid: Callable[[Any], str | None]  # None if valid, else why not
    default: Any
    deferred: bool
    controls: tuple[QWidget, ...]  # the widgets a user changes it with
    last: Any = None  # the value last stored or restored; only a change from it is written


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def spin_check(spin: QSpinBox | QDoubleSpinBox) -> Callable[[Any], str | None]:
    """`valid` for a value of `spin`: a number (an integer for a `QSpinBox`) in its range."""
    integer = isinstance(spin, QSpinBox)

    def check(value) -> str | None:
        if not _is_number(value) or (integer and not isinstance(value, int)):
            return f"not {'an integer' if integer else 'a number'}"
        if not spin.minimum() <= value <= spin.maximum():
            return f"outside {spin.minimum():g}..{spin.maximum():g}"
        return None

    return check


def _combo_items(combo: QComboBox) -> list[int]:
    """The rows of the combo that are items, not separators."""
    return [i for i in range(combo.count()) if combo.itemText(i) or combo.itemData(i) is not None]


class ViewSettings(QObject):
    """The remembered settings of one view (`owner`), stored under its class name.

    `applied` is emitted once stored values have been applied to the controls (`restore`,
    `restore_deferred`) or the defaults have (`reset`): what shows the settings (the summaries of
    the collapsible groups, issue #113) looks again, whatever a control's own signals did or did not
    say -- a value set to what it already was, say, sends none."""

    applied = Signal()

    def __init__(self, owner: QWidget, name: str | None = None) -> None:
        super().__init__(owner)
        self._owner = owner
        self.name = name or type(owner).__name__
        self._settings: dict[str, _Setting] = {}
        self._muted = 0

    @property
    def group(self) -> str:
        return view_settings_group(self.name)

    def names(self) -> list[str]:
        return list(self._settings)

    def value(self, key: str):
        return self._settings[key].get()

    def default(self, key: str):
        return self._settings[key].default

    def controls(self, key: str) -> tuple[QWidget, ...]:
        return self._settings[key].controls

    def set_default(self, key: str, value) -> None:
        """Make `value` the default of `key`: for a setting whose sensible start comes from the
        dataset (the interface view's cylinder, issue #127, starts in the middle of the dataset).
        A value equal to it is then not stored, "Reset to defaults" applies it, and the summary of a
        group (`differs`) compares with it. Changes nothing shown; call it before the view sets the
        new start value, inside `muted()`."""
        self._settings[key].default = value

    def is_deferred(self, key: str) -> bool:
        return self._settings[key].deferred

    # --- registration -------------------------------------------------------------------------

    def add_control(self, key: str, widget: QWidget, *, deferred: bool = False) -> None:
        """Remember a spin box, check box or combo box, its current value being the default. A
        combo is stored by its items' data where every item has data, else by their text."""
        signal: SignalInstance
        if isinstance(widget, QCheckBox):
            get, apply, signal = widget.isChecked, widget.setChecked, widget.toggled

            def valid(value):
                return None if isinstance(value, bool) else "not true/false"

        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            get, signal, valid = widget.value, widget.valueChanged, spin_check(widget)
            apply = widget.setValue
        elif isinstance(widget, QComboBox):
            rows = _combo_items(widget)
            by_data = bool(rows) and all(
                isinstance(widget.itemData(i), (str, int, float)) and not isinstance(widget.itemData(i), bool)
                for i in rows
            )
            signal = widget.currentIndexChanged
            if by_data:
                get = widget.currentData

                def apply(value, combo=widget):
                    combo.setCurrentIndex(combo.findData(value))

                def valid(value, combo=widget):
                    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                        return "not an item"
                    return None if combo.findData(value) >= 0 else "no such item"

            else:
                get, apply = widget.currentText, widget.setCurrentText

                def valid(value, combo=widget):
                    if not isinstance(value, str) or not value:
                        return "not an item"
                    return None if combo.findText(value) >= 0 else "no such item"

        else:
            raise TypeError(f"cannot remember a {type(widget).__name__}")
        self.add_value(key, get, apply, valid, [signal], controls=[widget], deferred=deferred)

    def add_value(
        self,
        key: str,
        get: Callable[[], Any],
        apply: Callable[[Any], None],
        valid: Callable[[Any], str | None],
        signals: list[SignalInstance],
        *,
        controls: list[QWidget],
        deferred: bool = False,
    ) -> None:
        """Remember a value that is not simply a control's: `get()` gives it as JSON data (its
        current value is the default), `apply(value)` shows it, `valid(value)` says why a stored
        value cannot be applied (None if it can); each of `signals` means it may have changed;
        `controls` are the widgets the user changes it with."""
        if key in self._settings:
            raise ValueError(f"{self.name}: {key} registered twice")
        default = get()
        self._settings[key] = _Setting(get, apply, valid, default, deferred, tuple(controls), default)
        for signal in signals:
            signal.connect(self.save)  # a bound method of this QObject (see "Code conventions" in CONTRIBUTING.md)

    # --- restoring, saving, resetting --------------------------------------------------------

    def restore(self) -> None:
        """Apply the stored values of the settings not deferred. Called once the view is built."""
        if self.name in RENAMED_VIEWS.values():
            migrate_renamed_views()  # what the view's old name stored (issue #92)
        settings = make_settings()
        settings.beginGroup(self.group)
        stale = [key for key in settings.childKeys() if key not in self._settings]
        settings.endGroup()
        for key in stale:
            log.warning("view settings: %s/%s is no longer a setting of this view; removed", self.group, key)
            settings.remove(f"{self.group}/{key}")
        settings.beginGroup(VIEW_SETTINGS)
        versions = [group for group in settings.childGroups() if group != f"v{VIEW_SETTINGS_SCHEMA}"]
        settings.endGroup()
        for version in versions:
            other = f"{VIEW_SETTINGS}/{version}/{self.name}"
            settings.beginGroup(other)
            stored_there = bool(settings.allKeys())
            settings.endGroup()
            if stored_there:
                log.warning("view settings: %s is not of schema version v%d; ignored", other, VIEW_SETTINGS_SCHEMA)
        self._restore(settings, deferred=False)

    def restore_deferred(self) -> None:
        """Apply the stored values of the settings registered `deferred=True` (from `set_dataset`,
        once their range is that of the dataset)."""
        self._restore(make_settings(), deferred=True)

    def _restore(self, settings, deferred: bool) -> None:
        with self.muted():
            for key, setting in self._settings.items():
                if setting.deferred != deferred:
                    continue
                full_key = f"{self.group}/{key}"
                raw = settings.value(full_key)
                if raw is None:
                    continue
                problem = None
                value = None
                if not isinstance(raw, str):
                    problem = f"stored as {type(raw).__name__}, not as JSON text"
                else:
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        problem = "not valid JSON"
                if problem is None:
                    problem = setting.valid(value)
                if problem is None:
                    setting.apply(value)
                    continue
                log.warning("view settings: ignored %s = %r (%s); using the default", full_key, raw, problem)
                setting.apply(setting.default)
                if not setting.deferred:  # a deferred value may suit another dataset
                    settings.remove(full_key)
        settings.sync()
        self.applied.emit()

    def save(self, *_args) -> None:
        """Store the settings that changed since they were last stored or restored."""
        if self._muted:
            return
        settings = None
        for key, setting in self._settings.items():
            value = setting.get()
            if value == setting.last and type(value) is type(setting.last):
                continue
            setting.last = value
            if settings is None:
                settings = make_settings()
            full_key = f"{self.group}/{key}"
            if value == setting.default:
                settings.remove(full_key)
            else:
                settings.setValue(full_key, json.dumps(value))
        if settings is not None:
            settings.sync()

    def reset(self, *_args) -> None:
        """Back to the defaults in the code, and forget what is stored for this view (only).

        The settings are set one by one with their signals, so what depends on them follows
        (enabled fields, texts, a slider beside a spin box); the computations they request are
        held and started once at the end, if the view holds them (`HoldComputationsMixin`)."""
        hold = getattr(self._owner, "holding_computations", None)
        with hold() if hold is not None else nullcontext():
            with self.muted():
                for setting in self._settings.values():
                    setting.apply(setting.default)
            settings = make_settings()
            settings.remove(self.group)
            settings.sync()
        self.applied.emit()

    @contextmanager
    def muted(self) -> Iterator[None]:
        """Changes made inside are shown but not stored: the values they leave become the ones a
        later change is compared with."""
        self._muted += 1
        try:
            yield
        finally:
            self._muted -= 1
            if not self._muted:
                for setting in self._settings.values():
                    setting.last = setting.get()

    def reset_button(self) -> QPushButton:
        button = QPushButton(RESET_TEXT, self._owner)
        button.setToolTip(RESET_TOOLTIP)
        button.clicked.connect(self.reset)
        return button
