"""Environment variables LIME sets on Linux before Qt and PyOpenGL start (issue #129). Windows and
macOS: nothing.

- **The platform theme** (`choose_platform_theme`, before the `QApplication`). Without one, Qt on
  Linux does not learn the desktop's color scheme, and LIME stayed light on a dark desktop. With
  `QT_QPA_PLATFORMTHEME=xdgdesktopportal` Qt asks the desktop portal, which every current desktop
  has, and follows its light or dark scheme. LIME sets it when the variable is unset, and also when
  it names a theme that PySide6 cannot load: the COSMIC session sets `qt5ct` once qt5ct is
  installed, a plugin for the system's Qt that PySide6's own Qt does not have, which leaves Qt
  without a theme just the same. A theme PySide6 has (`gtk3`, `xdgdesktopportal`, or one in a folder
  of `QT_PLUGIN_PATH`) is the user's choice and stays.
- **PyOpenGL's platform** (`choose_pyopengl_platform`, after the `QApplication`, before anything
  imports `OpenGL`). PyOpenGL picks EGL or GLX from `XDG_SESSION_TYPE`, not from what Qt uses: in a
  Wayland session with `QT_QPA_PLATFORM=xcb` (XWayland) Qt made its contexts with GLX while PyOpenGL
  looked for an EGL one, found none ("Attempt to retrieve context when no valid context"), and the
  3D views drew nothing. LIME sets `PYOPENGL_PLATFORM` to what Qt's platform uses (`xcb`: GLX, or EGL
  with `QT_XCB_GL_INTEGRATION=xcb_egl`; `wayland`: EGL) unless it is set already.

What was decided is kept (`notes`) for the session's head in the log (`_diagnostics`).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, MutableMapping
from pathlib import Path

PLATFORM_THEME_VARIABLE = "QT_QPA_PLATFORMTHEME"
LINUX_PLATFORM_THEME = "xdgdesktopportal"
PYOPENGL_VARIABLE = "PYOPENGL_PLATFORM"

_notes: list[str] = []


def notes() -> list[str]:
    """What this module decided in this process, for the log."""
    return list(_notes)


def _plugin_folders(environ: MutableMapping[str, str]) -> list[Path]:
    """The `platformthemes` folders PySide6's Qt looks in: its own and those of `QT_PLUGIN_PATH`."""
    from PySide6.QtCore import QLibraryInfo

    roots = [Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))]
    roots += [Path(p) for p in environ.get("QT_PLUGIN_PATH", "").split(os.pathsep) if p]
    return [root / "platformthemes" for root in roots]


def theme_available(name: str, folders: Iterable[Path]) -> bool:
    """Whether a plugin for the platform theme `name` lies in one of `folders` (by its file name:
    `gtk3` is `libqgtk3.so`, `qt5ct` `libqt5ct.so`, `cosmic` `libcutecosmictheme.so`). The portal's
    other names, `flatpak` and `snap`, count as `xdgdesktopportal`."""
    key = name.strip().lower()
    if key in ("flatpak", "snap"):
        key = LINUX_PLATFORM_THEME
    if not key:
        return False
    for folder in folders:
        try:
            if any(key in entry.name.lower() for entry in folder.iterdir()):
                return True
        except OSError:
            continue
    return False


def choose_platform_theme(environ: MutableMapping[str, str] | None = None, platform: str | None = None, folders=None) -> str | None:
    """Set `QT_QPA_PLATFORMTHEME` on Linux as the module docstring says; returns the note, or None
    where nothing was looked at (not Linux)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux"):
        return None
    current = environ.get(PLATFORM_THEME_VARIABLE)
    if current:
        names = [n for n in current.split(":") if n.strip()]
        folders = _plugin_folders(environ) if folders is None else folders
        if any(theme_available(n, folders) for n in names):
            note = f"platform theme {current} (from the environment)"
        else:
            environ[PLATFORM_THEME_VARIABLE] = LINUX_PLATFORM_THEME
            note = f"platform theme {LINUX_PLATFORM_THEME} (set by LIME; {current} from the environment is not available to PySide6)"
    else:
        environ[PLATFORM_THEME_VARIABLE] = LINUX_PLATFORM_THEME
        note = f"platform theme {LINUX_PLATFORM_THEME} (set by LIME; none in the environment)"
    _notes.append(note)
    return note


def choose_pyopengl_platform(qt_platform: str, environ: MutableMapping[str, str] | None = None, platform: str | None = None) -> str | None:
    """Set `PYOPENGL_PLATFORM` on Linux to what Qt's platform `qt_platform` (`QGuiApplication.
    platformName()`) uses, as the module docstring says; returns the note, or None (not Linux)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux"):
        return None
    current = environ.get(PYOPENGL_VARIABLE)
    if current:
        note = f"PyOpenGL platform {current} (from the environment), Qt platform {qt_platform}"
    else:
        wanted = None
        if qt_platform == "xcb":
            wanted = "egl" if environ.get("QT_XCB_GL_INTEGRATION", "").lower() == "xcb_egl" else "glx"
        elif qt_platform.startswith("wayland") or qt_platform == "eglfs":
            wanted = "egl"
        if wanted is None:
            note = f"PyOpenGL platform chosen by PyOpenGL, Qt platform {qt_platform}"
        else:
            environ[PYOPENGL_VARIABLE] = wanted
            note = f"PyOpenGL platform {wanted} (set by LIME for Qt platform {qt_platform})"
        if "OpenGL" in sys.modules:
            note += "; PyOpenGL was imported before, too late"
    _notes.append(note)
    return note
