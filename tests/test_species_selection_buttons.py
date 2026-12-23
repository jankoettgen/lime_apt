""""Select all" and "Remove all" of the species selection (issue #133): every species at once,
announced as one change of the selection."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton
from test_app import _close_widget

from lime_apt.app.load_worker import Dataset
from lime_apt.app.main_window import MainWindow
from lime_apt.app.species_selector_view import SpeciesSelectorView
from lime_apt.io.epos import EPOS_DTYPE, read_epos
from lime_apt.io.rrng import read_rrng

SPECIES = ["Al", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"]
MASSES = [10.0 * (i + 1) for i in range(len(SPECIES))]


def _rrng_text() -> str:
    ions = "".join(f"Ion{i}={name}\n" for i, name in enumerate(SPECIES, 1))
    ranges = "".join(
        f"Range{i}={mass - 0.5} {mass + 0.5} Vol:0.01 {name}:1 Color:808080\n"
        for i, (name, mass) in enumerate(zip(SPECIES, MASSES), 1)
    )
    return f"[Ions]\nNumber={len(SPECIES)}\n{ions}[Ranges]\nNumber={len(SPECIES)}\n{ranges}"


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    records = np.zeros(n, dtype=EPOS_DTYPE)
    records["m_n"] = rng.choice(MASSES, n)
    records["det_x"], records["det_y"] = rng.uniform(-20, 20, (2, n))
    records["x"], records["y"] = rng.uniform(-20, 20, (2, n))
    records["z"] = np.sort(rng.uniform(0, 40, n))
    records["v_dc"], records["v_pulse"], records["tof"] = 5000.0, 750.0, 500.0
    records["pslep"], records["ipp"] = 10, 1
    epos_path, rrng_path = tmp_path / "ten.epos", tmp_path / "ten.rrng"
    records.tofile(epos_path)
    rrng_path.write_text(_rrng_text())
    return Dataset(name="ten", epos=read_epos(epos_path), ranges=read_rrng(rrng_path))


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _buttons(selector) -> dict[str, QPushButton]:
    return {button.text(): button for button in selector.findChildren(QPushButton)}


def _enabled(selector) -> tuple[bool, bool]:
    buttons = _buttons(selector)
    return buttons["Select all"].isEnabled(), buttons["Remove all"].isEnabled()


def _check_states(selector) -> set:
    return {selector._list.item(i).checkState() for i in range(selector._list.count())}


def test_the_buttons_check_every_species_and_announce_one_change(dataset):
    _app()
    selector = SpeciesSelectorView()
    try:
        selector.set_dataset(dataset)
        buttons = _buttons(selector)
        assert buttons["Select all"].toolTip() and buttons["Remove all"].toolTip()
        changes = []
        selector.selection_changed.connect(lambda: changes.append(set(dataset.disabled_species)))

        buttons["Remove all"].click()
        assert changes == [set(SPECIES)] and _check_states(selector) == {Qt.CheckState.Unchecked}
        buttons["Select all"].click()
        assert changes == [set(SPECIES), set()] and _check_states(selector) == {Qt.CheckState.Checked}
    finally:
        _close_widget(selector)


def test_a_button_with_nothing_to_do_is_gray(dataset):
    _app()
    selector = SpeciesSelectorView()
    try:
        assert _enabled(selector) == (False, False)  # no dataset
        selector.set_dataset(dataset)
        assert _enabled(selector) == (False, True)  # all species selected
        selector._list.item(0).setCheckState(Qt.CheckState.Unchecked)
        assert _enabled(selector) == (True, True)
        _buttons(selector)["Remove all"].click()
        assert _enabled(selector) == (True, False)
        selector._list.item(0).setCheckState(Qt.CheckState.Checked)
        assert _enabled(selector) == (True, True)

        dataset.disabled_species = set(SPECIES)
        selector.set_dataset(dataset)  # the state is the dataset's, also after switching back to it
        assert _enabled(selector) == (True, False)
        selector.set_dataset(Dataset(name="bare", epos=dataset.epos, ranges=None))
        assert _enabled(selector) == (False, False)
        selector.set_dataset(None)
        assert _enabled(selector) == (False, False)
    finally:
        _close_widget(selector)


@pytest.mark.parametrize("button", ["Remove all", "Select all"])
def test_every_dependent_view_is_refreshed_once(dataset, monkeypatch, button):
    _app()
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        window._dataset_list.setCurrentRow(0)
        selector = window._species_selector_view
        if button == "Select all":
            _buttons(selector)["Remove all"].click()
        views = window._species_aware_views[0]
        assert len(views) == 9
        refreshed = []
        for view in views:
            original = type(view).refresh_species_selection

            def counted(self, original=original):
                refreshed.append(type(self).__name__)
                original(self)

            monkeypatch.setattr(type(view), "refresh_species_selection", counted)

        _buttons(selector)[button].click()

        assert sorted(refreshed) == sorted(type(view).__name__ for view in views)
        assert dataset.disabled_species == (set(SPECIES) if button == "Remove all" else set())
    finally:
        _close_widget(window)


def test_remove_all_leaves_what_unticking_one_by_one_leaves(dataset):
    _app()
    selector = SpeciesSelectorView()
    try:
        selector.set_dataset(dataset)
        for i in range(selector._list.count()):
            selector._list.item(i).setCheckState(Qt.CheckState.Unchecked)
        one_by_one = set(dataset.disabled_species)
        dataset.disabled_species = set()
        selector.set_dataset(dataset)
        _buttons(selector)["Remove all"].click()
        assert dataset.disabled_species == one_by_one == set(SPECIES)
    finally:
        _close_widget(selector)
