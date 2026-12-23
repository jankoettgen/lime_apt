"""Environment LIME sets on Linux before Qt and PyOpenGL start (issue #129, `app/_platform_env.py`):
a platform theme that follows the desktop's dark scheme, and PyOpenGL's EGL or GLX as Qt's. Nothing
on Windows or macOS; a choice in the environment that works stays."""

from __future__ import annotations

import pytest

from lime_apt.app import _platform_env as env


@pytest.fixture(autouse=True)
def _own_notes(monkeypatch):
    """The notes of these calls stay out of the process' own (the session head of other tests)."""
    monkeypatch.setattr(env, "_notes", [])


@pytest.fixture
def folders(tmp_path):
    """A plugin folder like PySide6's: gtk3 and the portal, no qt5ct."""
    folder = tmp_path / "platformthemes"
    folder.mkdir()
    for name in ("libqgtk3.so", "libqxdgdesktopportal.so"):
        (folder / name).write_bytes(b"")
    return [folder]


@pytest.mark.parametrize(
    ("before", "after", "by_lime"),
    [
        (None, "xdgdesktopportal", True),  # unset: the portal
        ("", "xdgdesktopportal", True),
        ("qt5ct", "xdgdesktopportal", True),  # what the COSMIC session sets: no such plugin in PySide6
        ("cosmic", "xdgdesktopportal", True),
        ("gtk3", "gtk3", False),  # the user's choice, and PySide6 has it
        ("xdgdesktopportal", "xdgdesktopportal", False),
        ("flatpak", "flatpak", False),  # the portal's other name
    ],
)
def test_on_linux_the_theme_is_the_portal_unless_a_working_one_is_chosen(folders, before, after, by_lime):
    environ = {} if before is None else {env.PLATFORM_THEME_VARIABLE: before}
    note = env.choose_platform_theme(environ, "linux", folders)
    assert environ[env.PLATFORM_THEME_VARIABLE] == after
    assert ("set by LIME" in note) == by_lime and after in note
    if before:
        assert before in note


def test_a_theme_from_qt_plugin_path_counts_as_available(tmp_path, folders):
    extra = tmp_path / "extra" / "platformthemes"
    extra.mkdir(parents=True)
    (extra / "libqt5ct.so").write_bytes(b"")
    environ = {env.PLATFORM_THEME_VARIABLE: "qt5ct"}
    env.choose_platform_theme(environ, "linux", [*folders, extra])
    assert environ[env.PLATFORM_THEME_VARIABLE] == "qt5ct"


def test_pyside6_has_the_portal_theme_on_linux():
    """The theme LIME sets must be one PySide6's Qt can load (it ships the plugin on Linux)."""
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("the platform theme plugins are Linux's")
    assert env.theme_available(env.LINUX_PLATFORM_THEME, env._plugin_folders({}))
    assert not env.theme_available("qt5ct", env._plugin_folders({}))


@pytest.mark.parametrize(
    ("qt_platform", "extra", "expected"),
    [
        ("xcb", {}, "glx"),  # XWayland or X11: Qt's GLX (issue #129: PyOpenGL looked for EGL)
        ("xcb", {"QT_XCB_GL_INTEGRATION": "xcb_egl"}, "egl"),
        ("wayland", {}, "egl"),
        ("offscreen", {}, None),  # left to PyOpenGL
    ],
)
def test_pyopengl_uses_the_opengl_of_qts_platform(qt_platform, extra, expected):
    environ = dict(extra)
    note = env.choose_pyopengl_platform(qt_platform, environ, "linux")
    assert environ.get(env.PYOPENGL_VARIABLE) == expected
    assert qt_platform in note


def test_a_pyopengl_platform_in_the_environment_stays():
    environ = {env.PYOPENGL_VARIABLE: "egl"}
    env.choose_pyopengl_platform("xcb", environ, "linux")
    assert environ[env.PYOPENGL_VARIABLE] == "egl"


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_nothing_is_set_on_windows_or_macos(platform, folders):
    environ: dict[str, str] = {}
    assert env.choose_platform_theme(environ, platform, folders) is None
    assert env.choose_pyopengl_platform("windows", environ, platform) is None
    assert environ == {}


def test_main_sets_the_theme_before_the_application_and_pyopengl_before_its_import():
    """The order in `main()`: the theme before `QApplication` (Qt reads it once, at its start), and
    PyOpenGL's platform before `_load_gui` imports pyqtgraph.opengl and with it PyOpenGL."""
    import inspect

    from lime_apt.app import main

    source = inspect.getsource(main.main)
    assert source.index("choose_platform_theme()") < source.index("qt.QApplication(")
    assert source.index("qt.QApplication(") < source.index("choose_pyopengl_platform(app.platformName())")
    assert source.index("choose_pyopengl_platform(") < source.index("import_or_report(_load_gui")
