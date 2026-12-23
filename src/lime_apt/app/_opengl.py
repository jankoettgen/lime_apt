"""Is there an OpenGL the 3D views can use? One check for the self-test and for the views (issue #63).

The 3D views draw through PyOpenGL in Qt's context. Without a usable OpenGL (Remote Desktop, a
virtual machine, a runner without a graphics card) a view shows `NO_OPENGL_TEXT` instead of the 3D
image and the rest of the view works as before; the self-test fails, or skips the 3D views with
`--allow-no-gl` (`self_test`). `opengl_problem` runs the check once per process.
"""

from __future__ import annotations

import logging

log = logging.getLogger("lime_apt.opengl")

NO_OPENGL_TEXT = (
    "The 3D view needs OpenGL, which is not available here (e.g. Remote Desktop or a virtual machine). "
    "All other views work."
)

_checked = False
_logged = False
_problem: str | None = None


def check_opengl() -> str | None:
    """None if PyOpenGL can read an OpenGL version >= 2 in a context Qt makes current; otherwise
    what is wrong. Qt creating a context is not enough: with Qt's software OpenGL PyOpenGL still
    talks to Windows' `opengl32.dll` (see `self_test`)."""
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext

    context = QOpenGLContext()
    if not context.create():
        return "Qt could not create an OpenGL context"
    surface = QOffscreenSurface()
    surface.setFormat(context.format())
    surface.create()
    try:
        if not context.makeCurrent(surface):
            return "Qt could not make its OpenGL context current"
        try:
            from OpenGL import GL

            version = GL.glGetString(GL.GL_VERSION)
            renderer = GL.glGetString(GL.GL_RENDERER)
        except Exception as exc:  # noqa: BLE001 - any failure means: not usable
            return f"PyOpenGL cannot use Qt's OpenGL context: {type(exc).__name__}"
        finally:
            context.doneCurrent()
    finally:
        surface.destroy()
    if not version:
        return "PyOpenGL got no OpenGL version in Qt's context"
    text = version.decode("ascii", "replace")
    try:
        major = int(text.split(".")[0])
    except ValueError:
        return f"unreadable OpenGL version {text!r}"
    if major < 2:
        return f"OpenGL {text} ({(renderer or b'').decode('ascii', 'replace')})"
    from lime_apt.app import _diagnostics

    _diagnostics.note(f"OpenGL {text} ({(renderer or b'').decode('ascii', 'replace')})")  # logged, and in crash.log
    return None


def opengl_problem() -> str | None:
    """`check_opengl()`, run once per process: None if the 3D views can draw, else what is wrong."""
    global _checked, _problem
    if not _checked:
        _problem = check_opengl()
        _checked = True
    return _problem


def log_unavailable_once(problem: str) -> None:
    """One line in the log that the 3D views show their notice, however many views there are."""
    global _logged
    if not _logged:
        _logged = True
        log.warning("3D views show a notice instead of the image: %s", problem)
