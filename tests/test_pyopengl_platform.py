"""`conftest.py` sets PyOpenGL's platform to the one that fits Qt's platform plugin (issue #57)."""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenGL")


def test_pyopengl_uses_the_platform_of_qts_plugin():
    """Under xcb Qt makes a GLX context, in a Wayland session PyOpenGL would pick EGL by itself: the
    platform PyOpenGL ended up with is the one of the plugin the tests run on."""
    from OpenGL import platform
    from PySide6.QtWidgets import QApplication

    if not sys.platform.startswith("linux"):
        pytest.skip("PyOpenGL's platform is chosen by the system on Windows and macOS")
    name = QApplication.instance().platformName()
    expected = {"xcb": "GLXPlatform", "wayland": "EGLPlatform", "wayland-egl": "EGLPlatform"}.get(name)
    if expected is None:
        pytest.skip(f"no PyOpenGL platform is tied to the Qt plugin {name!r}")
    assert type(platform.PLATFORM).__name__ == expected
