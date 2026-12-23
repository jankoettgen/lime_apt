"""Guards the `tests/conftest.py` QSettings isolation fixture against regressing.

`QSettings(organization, application)` always uses `NativeFormat` and ignores
`setDefaultFormat`/`setPath` -- confirmed empirically (see `_settings_common.py`'s
docstring) -- so a settings user constructed that way would silently escape the
`_isolate_qsettings` fixture and read/write the real per-user store. This test
constructs the exact `QSettings` object the app uses, inside that fixture (autouse,
so it is already in effect here), and checks it stayed under `tmp_path`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lime_apt.app._settings_common import make_settings


def test_make_settings_is_redirected_under_the_test_tmp_path(tmp_path):
    settings = make_settings()
    assert Path(settings.fileName()).is_relative_to(tmp_path)


@pytest.fixture
def _names():
    """Sets the application's names back to what the test found (`conftest` sets the app's)."""
    from PySide6.QtCore import QCoreApplication

    before = QCoreApplication.organizationName(), QCoreApplication.applicationName()
    try:
        yield QCoreApplication
    finally:
        QCoreApplication.setOrganizationName(before[0])
        QCoreApplication.setApplicationName(before[1])


@pytest.mark.parametrize(
    ("organization", "application"),
    [("", "python"), ("", ""), ("lime-apt", "python"), ("other", "lime-apt")],
)
def test_without_the_apps_names_nothing_reaches_the_users_store(tmp_path, _names, organization, application):
    """A bare `QApplication` is named "python": its settings went to `lime-apt/python` beside the
    real store (`HKCU\\Software\\lime-apt\\python`). Here `tmp_path` stands in for the user's
    store (the conftest redirect): nothing of it may land there, but the process can read back
    what it wrote."""
    _names.setOrganizationName(organization)
    _names.setApplicationName(application)
    settings = make_settings()
    settings.setValue("probe/value", 17)
    settings.sync()
    assert not Path(settings.fileName()).is_relative_to(tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and b"probe" in p.read_bytes()]
    assert int(make_settings().value("probe/value", 0)) == 17


def test_with_the_apps_names_the_store_is_the_redirected_one(tmp_path, _names):
    _names.setOrganizationName("lime-apt")
    _names.setApplicationName("lime-apt")
    settings = make_settings()
    settings.setValue("probe/value", 3)
    settings.sync()
    assert Path(settings.fileName()) == tmp_path / "lime-apt" / "lime-apt.ini"


def test_isolate_settings_names_the_app_and_uses_a_folder_of_its_own(tmp_path, _names):
    from lime_apt.app._settings_common import (
        APPLICATION,
        ORGANIZATION,
        isolate_settings,
    )

    _names.setApplicationName("python")
    folder = isolate_settings(tmp_path / "script")
    assert folder == tmp_path / "script"
    assert (_names.organizationName(), _names.applicationName()) == (ORGANIZATION, APPLICATION)
    assert Path(make_settings().fileName()).is_relative_to(folder)
    fresh = isolate_settings()  # a new temporary folder
    try:
        assert fresh != folder and Path(make_settings().fileName()).is_relative_to(fresh)
    finally:
        isolate_settings(tmp_path)  # back to the conftest's folder before removing the other
        import shutil

        shutil.rmtree(fresh, ignore_errors=True)


STUDIES = Path(__file__).resolve().parents[1] / "studies"
_GUI = re.compile(r"\b(PySide6|lime_apt\.app|test_app|test_plot_export_views|pyqtgraph)\b")


def _gui_scripts():
    return sorted(p for p in STUDIES.rglob("*.py") if _GUI.search(p.read_text(encoding="utf-8")))


# Study scripts using the GUI layer that are always there, also where only the published studies are.
PUBLISHED_GUI_SCRIPTS = {
    "issue109_isosurface/isosurface.py", "issue114_meta/02_app_export.py",
    "performance/20_field_bit_identical.py", "performance/21_field_compare.py",
}  # fmt: skip


def test_there_are_study_scripts_using_the_gui_layer():
    """The scan below finds them: at least the published ones (other studies are checked too where
    they are present)."""
    assert PUBLISHED_GUI_SCRIPTS <= {p.relative_to(STUDIES).as_posix() for p in _gui_scripts()}


@pytest.mark.parametrize("path", _gui_scripts(), ids=lambda p: p.relative_to(STUDIES).as_posix())
def test_every_study_script_using_the_gui_layer_isolates_its_settings(path):
    """A study script that imports Qt or the app layer isolates the settings (`isolate_settings`)
    rather than relying on the throwaway store of `make_settings` or setting paths by hand."""
    text = path.read_text(encoding="utf-8")
    assert "isolate_settings(" in text, f"{path.name}: call lime_apt.app._settings_common.isolate_settings()"
