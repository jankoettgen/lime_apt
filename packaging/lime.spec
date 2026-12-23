# PyInstaller spec of the Windows program (issue #60): a folder `dist/LIME` with `LIME.exe`
# (onedir: starts faster than onefile, which unpacks itself on every start, and is less often
# taken for malware by virus scanners). Build with `packaging/build.ps1`.
#
# LIME_EXCLUDE_UNUSED=0 in the environment leaves the unused Qt modules and other packages in
# (to compare sizes); anything else, or unset, excludes them.

import os
import subprocess
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH is set by PyInstaller
BUILD = ROOT / "build"


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


# The frozen program has no git: the commit goes into a file `lime_commit()` reads
# (`lime_apt.build_info.BUILD_COMMIT_FILE`, in `lime_apt/app`), "+dirty" as in a checkout.
commit = _git("rev-parse", "--short=12", "HEAD") or "unknown"
if commit != "unknown" and _git("status", "--porcelain", "--untracked-files=no"):
    commit += "+dirty"
BUILD.mkdir(exist_ok=True)
commit_file = BUILD / "_build_commit.txt"
commit_file.write_text(commit + "\n", encoding="utf-8")
print(f"lime.spec: commit {commit}")

datas = [
    # tables/tegg2024, tables/nist, the app's images and resources/fonts (Carlito, the export font
    # where Calibri is missing, with its licence OFL.txt; issue #61) and icons/tabs (the view tabs'
    # SVG icons, issue #92; the self-test loads each); not the notes for developers.
    *collect_data_files("lime_apt", excludes=["**/CLAUDE.md", "**/__pycache__/**"]),
    # importlib.metadata.version("lime-apt"): the version in title, About and exports.
    *copy_metadata("lime-apt"),
    (str(commit_file), "lime_apt/app"),
    # The user guide (issue #118): its page and pictures, opened by Help -> User guide and F1
    # (`lime_apt.app._user_guide` looks in lime_apt/user_guide/).
    (str(ROOT / "docs" / "user_guide"), "lime_apt/user_guide"),
]

hiddenimports = [
    # pyqtgraph imports these only when a 3D view is built or a colormap is looked up.
    *collect_submodules("pyqtgraph.opengl"),
    "OpenGL.platform.win32",
    "OpenGL.arrays.numpymodule",
    "OpenGL.arrays.ctypesarrays",
    "OpenGL.arrays.numbers",
    "OpenGL.arrays.strings",
    "OpenGL.arrays.lists",
    "OpenGL.arrays.nones",
    # pg.colormap.get(..., source="matplotlib") imports matplotlib at run time.
    "matplotlib",
    "matplotlib.cm",
    "matplotlib.colors",
    "fast_histogram._histogram_core",
]

excludes = []
if os.environ.get("LIME_EXCLUDE_UNUSED", "1") != "0":
    excludes = [
        # Qt modules LIME does not use (it needs QtCore, QtGui, QtWidgets, QtOpenGL,
        # QtOpenGLWidgets, QtSvg).
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtWebView",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuick3D",
        "PySide6.QtQuickControls2",
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtSpatialAudio",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DLogic",
        "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
        "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtGraphsWidgets",
        "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtUiTools",
        "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
        "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSerialBus", "PySide6.QtRemoteObjects",
        "PySide6.QtScxml", "PySide6.QtStateMachine", "PySide6.QtTextToSpeech", "PySide6.QtHttpServer",
        "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtNetworkAuth", "PySide6.QtAxContainer",
        "PySide6.QtConcurrent", "PySide6.QtDBus", "PySide6.QtXml", "PySide6.QtNetwork",
        # Of scipy LIME uses special and ndimage (which needs linalg); the self-test loads no other.
        "scipy.optimize", "scipy.sparse", "scipy.spatial", "scipy.stats", "scipy.fft", "scipy.fftpack",
        "scipy.interpolate", "scipy.signal", "scipy.integrate", "scipy.io", "scipy.odr", "scipy.cluster",
        "scipy.datasets", "scipy.differentiate", "scipy.misc",
        # pyqtgraph's optional bindings and the other GUI toolkits matplotlib could use.
        "PyQt5", "PyQt6", "PySide2", "tkinter", "_tkinter",
        "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_qtagg",
        "matplotlib.backends.backend_webagg",
        "IPython", "jupyter_client", "pytest", "setuptools", "pip",
    ]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
# Qt plugins LIME does not need, and the Qt libraries only they pull in: the virtual keyboard
# (Qt Quick and QML), the PDF image reader (Qt PDF), network and TLS, the Direct2D and minimal
# platforms, TUIO touch. Kept: the Windows and offscreen platforms, the image formats, the Windows
# styles, the SVG icon engine, and opengl32sw.dll, Qt's software OpenGL. With it (QT_OPENGL=software,
# or Qt's own fallback on a machine without a usable graphics driver: remote desktop, virtual
# machine) Qt's own widgets work; the 3D views do not, because they draw through PyOpenGL, which always calls Windows'
# opengl32.dll, where Qt's context is not current (the self-test reports it).
UNUSED_QT = (
    "plugins/platforminputcontexts/", "plugins/imageformats/qpdf", "plugins/platforms/qdirect2d",
    "plugins/platforms/qminimal", "plugins/tls/", "plugins/networkinformation/", "plugins/generic/",
    "qt6quick", "qt6qml", "qt6pdf", "qt6virtualkeyboard", "qt6network",
)
if excludes:
    def _used(entry):
        dest = entry[0].replace("\\", "/").lower()
        return not (dest.startswith("pyside6/") and any(part in dest for part in UNUSED_QT))

    a.binaries = [b for b in a.binaries if _used(b)]
    a.datas = [d for d in a.datas if _used(d)]

# PyOpenGL ships freeglut and GLE (vc9, vc10, vc14; 32 and 64 bit) in OpenGL/DLLS and loads one of
# them only when OpenGL.GLUT or OpenGL.GLE is imported, which neither LIME nor pyqtgraph does. The
# vc9/vc10 ones import MSVCR90.dll/MSVCR100.dll (Visual C++ 2008/2010 runtimes, the latter collected
# from system32), which no other file of the program imports. All of it is left out: less to
# redistribute, and no freeglut or GLE licence to account for.
UNUSED_OPENGL_DLLS = ("opengl/dlls/",)
UNUSED_RUNTIMES = ("msvcr100.dll", "msvcr90.dll")
# The Universal C Runtime (ucrtbase.dll and the api-ms-win-*.dll forwarders, which PyInstaller collects
# from the Windows SDK) is left out as well: Windows 10 and later always use the UCRT of the system, even
# when the program ships a copy (https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment,
# "Local deployment"). The program runs on Windows 10 at least: PySide6 6.11 is built for Qt 6.11, which
# supports "Windows 10 (1809 or later)" and Windows 11 (https://doc.qt.io/qt-6.11/supported-platforms.html).
# vcruntime140*.dll and msvcp140*.dll stay in.


def _needed(entry):
    dest = entry[0].replace("\\", "/").lower()
    name = dest.rsplit("/", 1)[-1]
    return not (
        dest.startswith(UNUSED_OPENGL_DLLS) or dest in UNUSED_RUNTIMES
        or name == "ucrtbase.dll" or name.startswith("api-ms-win-")
    )


a.binaries = [b for b in a.binaries if _needed(b)]
a.datas = [d for d in a.datas if _needed(d)]

# The version resource of LIME.exe (issue #131), from pyproject.toml and _about.py.
sys.path.insert(0, str(ROOT / "packaging"))
import version_info  # noqa: E402

version_file = version_info.write_version_file(BUILD / "version_info.txt")

pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LIME",
    icon=str(ROOT / "src" / "lime_apt" / "app" / "resources" / "logo.png"),
    version=str(version_file),
    console=False,
    upx=False,
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    name="LIME",
    upx=False,
)

# Licence notices (THIRD_PARTY_LICENSES.txt and the folder "licenses") next to LIME.exe: every
# packaged file (module, DLL, data) is traced back to the installed package that owns it, so the
# list follows what PyInstaller really packed (packaging/third_party_licenses.py).
import third_party_licenses  # noqa: E402

_packed = [Path(entry[1]) for toc in (a.pure, a.binaries, a.datas) for entry in toc if Path(entry[1]).is_file()]  # noqa: F821
_folder = Path(DISTPATH) / "LIME"  # noqa: F821 - DISTPATH is set by PyInstaller
_notices = third_party_licenses.write_notices(
    _folder, third_party_licenses.shipped_distributions(_packed), third_party_licenses.folder_files(_folder)
)
print(f"lime.spec: license notices in {_notices.parent}")
