"""Console entry point for the GUI (`lime-apt-gui`, see `[project.scripts]`).

`--self-test` runs `self_test.run_self_test` instead of opening the window and exits with its
code (0 passed, 1 failed); see that module. `--allow-no-gl` with it skips the 3D views when
there is no usable OpenGL (only the GitHub workflow sets it). It uses settings of its own in a temporary folder, so
it neither reads nor changes the user's (recent files, window layout, view settings).
"""

from __future__ import annotations

import ctypes
import logging
import sys
import tempfile
import types

from lime_apt.app import _crash_log, _platform_env, _startup_errors

# Not imported here but in `main()`: Qt (`_load_qt`), then, after the log is set up, the window and
# everything it needs (`_load_gui`), which pull in every compiled library (NumPy, SciPy,
# pyqtgraph, ...). When Windows blocks one of them (Smart App Control, issue #97),
# `_startup_errors.import_or_report` shows a message instead of a traceback nobody sees in the
# installed program: a Qt dialog, or a Windows message box if Qt itself is blocked.
SELF_TEST_FLAG = "--self-test"  # as in `self_test`, imported later (a test checks they agree)
ALLOW_NO_GL_FLAG = "--allow-no-gl"

APP_USER_MODEL_ID = "jankoettgen.lime.apt.3"


def _set_windows_app_user_model_id() -> None:
    """Give the app its own taskbar identity instead of inheriting python.exe's.

    Windows groups taskbar windows by AppUserModelID; without an explicit
    one it falls back to the hosting interpreter's, so the taskbar shows
    python.exe's icon instead of `setWindowIcon`'s. Must run before
    `QApplication` is constructed. `ctypes.windll` only exists on Windows.
    """
    if not hasattr(ctypes, "windll"):
        return
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)


def _use_temporary_settings() -> tempfile.TemporaryDirectory:
    """Point QSettings at an empty ini folder that goes away with the returned object."""
    from PySide6.QtCore import QSettings

    folder = tempfile.TemporaryDirectory(prefix="lime-self-test-settings-", ignore_cleanup_errors=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, folder.name)
    return folder


def _load_qt() -> types.SimpleNamespace:
    """Qt and what the log needs (see the comment at the imports)."""
    # In dependency order, each on its own: when a Qt module that another one needs fails to load,
    # shiboken replaces the error with its own ("libshiboken: could not import module
    # 'PySide6.QtGui'", no chained cause), which would hide that Windows blocked the file.
    import PySide6.QtCore
    import PySide6.QtGui  # noqa: F401
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._log_file import configure_logging
    from lime_apt.app._number_fields import install_number_locale
    from lime_apt.app._settings_common import APPLICATION, ORGANIZATION

    return types.SimpleNamespace(
        QApplication=QApplication,
        configure_logging=configure_logging,
        install_number_locale=install_number_locale,
        APPLICATION=APPLICATION,
        ORGANIZATION=ORGANIZATION,
    )


def _log_without_qt() -> None:
    _startup_errors.log_without_qt(_startup_errors.fallback_log_path())


def _load_gui() -> types.SimpleNamespace:
    """The modules behind the window, imported now (see the comment at the imports)."""
    from lime_apt.app import _diagnostics, self_test
    from lime_apt.app._fonts import register_fonts
    from lime_apt.app._gc_main_thread import collect_garbage_in_main_thread
    from lime_apt.app._palette import install_brand_palette
    from lime_apt.app._plot_common import install_wheel_scrolling
    from lime_apt.app._plot_export import lime_commit, lime_version
    from lime_apt.app._tooltips import install_tooltip_duration
    from lime_apt.app.icon import load_app_icon
    from lime_apt.app.main_window import MainWindow

    return types.SimpleNamespace(
        run_self_test=self_test.run_self_test,
        diagnostics=_diagnostics,
        register_fonts=register_fonts,
        collect_garbage_in_main_thread=collect_garbage_in_main_thread,
        install_brand_palette=install_brand_palette,
        install_wheel_scrolling=install_wheel_scrolling,
        install_tooltip_duration=install_tooltip_duration,
        load_app_icon=load_app_icon,
        lime_version=lime_version,
        lime_commit=lime_commit,
        MainWindow=MainWindow,
    )


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv if argv is None else argv)
    self_test = SELF_TEST_FLAG in argv[1:]
    allow_no_gl = ALLOW_NO_GL_FLAG in argv[1:]
    _set_windows_app_user_model_id()
    qt = _startup_errors.import_or_report(
        _load_qt,
        _startup_errors.fallback_log_path(),
        show=_startup_errors.show_native_message,
        before_report=_log_without_qt,
    )
    if qt is None:  # Qt itself blocked: a Windows message box has said so (issue #97)
        sys.exit(1)
    # Linux only: a platform theme that follows the desktop's dark scheme (issue #129).
    _platform_env.choose_platform_theme()
    app = qt.QApplication.instance() or qt.QApplication(
        [a for a in argv if a not in (SELF_TEST_FLAG, ALLOW_NO_GL_FLAG)]
    )
    # Linux only, before `_load_gui` imports PyOpenGL: its EGL or GLX as Qt's (XWayland, issue #129).
    _platform_env.choose_pyopengl_platform(app.platformName())
    # A decimal point whatever the system language, for every widget built from here on (issue #112).
    qt.install_number_locale()
    app.setOrganizationName(qt.ORGANIZATION)
    app.setApplicationName(qt.APPLICATION)
    log_path = qt.configure_logging()  # after the names: the log folder is the app's own data folder
    # A stack in crash.log if LIME dies in native code, before anything else can (crash report of
    # 2026-11-26); the previous run's crash log goes into the log.
    crash_log = _crash_log.start(log_path.parent)
    gui = _startup_errors.import_or_report(_load_gui, log_path)
    if gui is None:  # a blocked library: the dialog has said so (issue #97)
        sys.exit(1)
    # The session's head, the trace and Qt's and the threads' errors in the log (crash report of
    # 2026-11-26): what the log has to tell when nobody can say what was done before a crash.
    gui.diagnostics.attach(crash_log)
    gui.diagnostics.install_error_hooks()
    gui.diagnostics.log_session_head(gui.lime_version(), gui.lime_commit(), app)
    logging.getLogger("lime_apt").info("crash log %s", crash_log.path)
    app.setWindowIcon(gui.load_app_icon())
    gui.install_brand_palette(app)  # the selection and accent color is LIME's green, not Windows' (issue #92)
    gui.register_fonts()  # Carlito, the export font where Calibri is missing (issue #61)
    if self_test:
        settings = _use_temporary_settings()
        try:
            code = gui.run_self_test(allow_no_gl=allow_no_gl)
        finally:
            settings.cleanup()
        sys.exit(code)
    gui.install_tooltip_duration(app)  # every tooltip of the application stays for 10 s
    gui.install_wheel_scrolling(app)  # the wheel over a 2D plot scrolls the view, it does not zoom
    window = gui.MainWindow()
    window.follow_color_scheme()  # the plots light or dark with Windows, the menu entry overrides (#128)
    # Garbage is collected only here, in the main thread, never by a worker (issue #42, #51).
    gui.collect_garbage_in_main_thread(window)
    window.show()
    message = _crash_log.status_message(crash_log)
    if message:
        window.show_previous_crash(message, _crash_log.status_tooltip(crash_log))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
