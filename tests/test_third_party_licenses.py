"""Licence notices of the Windows program (`packaging/third_party_licenses.py`, `lime.spec`).

The overview `THIRD_PARTY_LICENSES.txt` and the folder `licenses` are written by the build. These
tests write them from the installed packages (no PyInstaller needed) and check that every package
LIME ships is named, that its licence texts are there, that the Qt paragraph says what the LGPL
asks for, and that the installer script only refers to files that exist. If a `dist/LIME` of a
local build is present, its own overview is checked against the packages inside it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
DIST = ROOT / "dist" / "LIME"

# File names that make the generator list the libraries that belong to no Python package.
TYPICAL_FILES = {
    "python314.dll", "libssl-3.dll", "libcrypto-3.dll", "libffi-8.dll", "vcruntime140.dll",
    "msvcp140.dll", "ucrtbase.dll", "api-ms-win-core-file-l1-1-0.dll", "opengl32sw.dll",
    "libscipy_openblas-abc.dll", "libscipy_openblas64_-abc.dll", "qt6core.dll",
}  # fmt: skip


def _load():
    spec = importlib.util.spec_from_file_location("third_party_licenses", PACKAGING / "third_party_licenses.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass looks its module up here
    spec.loader.exec_module(module)
    return module


tpl = _load()


def _without_pyinstaller() -> bool:
    try:
        importlib.metadata.distribution("pyinstaller")
    except importlib.metadata.PackageNotFoundError:
        return True
    return False


# The notices name PyInstaller's bootloader with its version and licence text, read from its
# installed package: without the `freeze` group (e.g. a Linux checkout, issue #129) they cannot be
# written, which is no defect of the program.
needs_pyinstaller = pytest.mark.skipif(_without_pyinstaller(), reason="PyInstaller is not installed (uv sync --group freeze)")


@pytest.fixture(scope="module")
def notices(tmp_path_factory):
    if _without_pyinstaller():
        pytest.skip("PyInstaller is not installed (uv sync --group freeze)")
    out = tmp_path_factory.mktemp("lime_folder")
    path = tpl.write_notices(out, tpl.runtime_closure(), TYPICAL_FILES)
    return out, path.read_text(encoding="utf-8")


def _names(text: str) -> set[str]:
    """Normalised package names at the head of the numbered entries."""
    return {tpl.normalize(m.group(1)) for m in re.finditer(r"^\d+\. (\S+) ", text, re.MULTILINE)}


def test_every_runtime_package_is_named(notices):
    _, text = notices
    closure = tpl.runtime_closure()
    assert {"numpy", "scipy", "matplotlib", "pyqtgraph", "pyopengl", "fast-histogram", "pyside6", "shiboken6"} <= closure
    missing = closure - _names(text)
    assert not missing, f"not in THIRD_PARTY_LICENSES.txt: {sorted(missing)}"


def test_lime_itself_and_the_build_tool_are_not_listed_as_packages(notices):
    _, text = notices
    assert not re.search(r"^\d+\. (lime[-_]apt|pyinstaller\S*) \d", text, re.MULTILINE | re.IGNORECASE)
    assert "PyInstaller bootloader" in text


def test_no_package_has_an_unknown_license(notices):
    _, text = notices
    assert "UNKNOWN" not in text


def test_every_listed_text_exists_and_is_not_empty(notices):
    out, text = notices
    listed = re.findall(r"^\s+(?:Texts:)?\s+(licenses/\S.*)$", text, re.MULTILINE)
    assert listed
    for relative in listed:
        path = out / relative.strip()
        assert path.is_file() and path.stat().st_size > 0, relative


def test_the_qt_license_texts_are_shipped_and_the_commercial_reference_is_not(notices):
    out, _ = notices
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in (out / "licenses" / "LGPL-3.0.txt").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in (out / "licenses" / "GPL-3.0.txt").read_text(encoding="utf-8")
    assert not list((out / "licenses").rglob("*Commercial*"))


def test_the_qt_paragraph_says_what_the_lgpl_asks_for(notices):
    _, text = notices
    paragraph = text[text.index("Qt 6 and PySide6 (Qt for Python)") :]
    for needed in ("LGPL-3.0", "separate dynamic libraries", "replace", "source code of Qt", "code.qt.io", "no modifications"):
        assert needed in paragraph, needed


def test_libraries_without_a_package_are_listed_by_their_file_names(notices):
    _, text = notices
    for part in ("Python (runtime", "OpenSSL", "libffi", "OpenBLAS", "Microsoft C/C++ runtime", "Mesa 3D", "Carlito", "logo"):
        assert part in text, part


def test_the_logo_attribution_is_in_every_place_and_separate_from_the_gpl(notices):
    """Issue #144: author, CC BY 4.0 with its link, and the logo apart from the GPL code. The logo was
    only scaled, which is no adaptation under CC BY 4.0, so it is nowhere called "adapted" (the lime
    icon, cut out from it, is: see below)."""
    _, text = notices
    resources = ROOT / "src" / "lime_apt" / "app" / "resources" / "README.md"
    sources = {
        "THIRD_PARTY_LICENSES.txt": text,
        "README.md": (ROOT / "README.md").read_text(encoding="utf-8"),
        "resources/README.md": resources.read_text(encoding="utf-8"),
    }
    for place, content in sources.items():
        content = " ".join(content.split())
        assert "Elias Hildebrand" in content, place
        assert "CC BY 4.0" in content or "CC-BY-4.0" in content, place
        assert "creativecommons.org/licenses/by/4.0" in content or place == "THIRD_PARTY_LICENSES.txt", place
    readme = " ".join(sources["README.md"].split())
    assert "licensed separately from the GPL" in readme
    flat = " ".join(text.split())
    logo_entry = flat.split("LIME logo (resources/logo.png)", 1)[1].split("LIME icon (resources/limette.png)", 1)[0]
    logo_part = sources["resources/README.md"].split("limette.png", 1)[0]
    for place, content in (("THIRD_PARTY_LICENSES.txt", logo_entry), ("README.md", readme), ("resources/README.md", logo_part)):
        assert "adapted" not in content and "modified version" not in " ".join(content.split()), place


# Notice of AtomProbeLab v0.2.4 (SourceForge), as its own files give it: "AtomProbeLab  Copyright (C)
# 2016 / 2017 / 2020 Andrew J. London" in the .m file headers, "Copyright (C) 2019 Andrew J. London"
# in README.txt, licence "either version 3 of the License, or (at your option) any later version".
APL_NOTICE = "Copyright (C) 2016, 2017, 2019, 2020 Andrew J. London"


def test_the_atomprobelab_notice_is_the_original_one_in_every_place(notices):
    _, text = notices
    sources = {
        "THIRD_PARTY_LICENSES.txt": text,
        "README.md": " ".join((ROOT / "README.md").read_text(encoding="utf-8").split()),
        "About dialog": (ROOT / "src" / "lime_apt" / "app" / "_about.py").read_text(encoding="utf-8"),
    }
    for place, content in sources.items():
        content = " ".join(content.replace('"\n    "', "").split())
        assert APL_NOTICE in content, place
        assert "2017 Andrew J. London" not in content.replace(APL_NOTICE, ""), place
        assert "(c) 2017" not in content and "© 2017" not in content, place


@needs_pyinstaller
def test_a_library_that_is_not_in_the_folder_is_not_listed(tmp_path):
    path = tpl.write_notices(tmp_path, tpl.runtime_closure(), {"qt6core.dll"})
    text = path.read_text(encoding="utf-8")
    assert "OpenSSL" not in text and "Mesa 3D" not in text and "OpenBLAS" not in text


def test_a_package_without_a_known_license_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(tpl, "license_expression", lambda dist: "UNKNOWN")
    with pytest.raises(RuntimeError, match="No license known"):
        tpl.write_notices(tmp_path, {"numpy"}, set())


def test_the_spec_writes_the_notices_from_what_pyinstaller_packed():
    spec = (PACKAGING / "lime.spec").read_text(encoding="utf-8")
    assert "third_party_licenses.write_notices" in spec
    assert "shipped_distributions" in spec
    assert "a.pure" in spec and "a.binaries" in spec and "a.datas" in spec


def test_the_installer_installs_only_files_that_exist_and_lime_s_own_terms():
    iss = (PACKAGING / "lime.iss").read_text(encoding="utf-8")
    sources = re.findall(r'^Source: "\.\.\\([^"*]+)"', iss, re.MULTILINE)
    # LIME's own terms: the LICENSE, and NOTICE.txt where the repository has one.
    assert "LICENSE" in sources
    assert ((ROOT / "NOTICE.txt").is_file()) == ("NOTICE.txt" in sources)
    for relative in sources:
        assert (ROOT / relative).is_file(), f"lime.iss installs {relative}, which does not exist"
    # THIRD_PARTY_LICENSES.txt and licenses\ are part of dist\LIME (the first Source line).
    assert r'Source: "..\dist\LIME\*"' in iss
    assert r'Name: "{app}\licenses"' in iss  # an older version's licences do not stay behind


def test_the_installer_refuses_windows_older_than_1809():
    # Qt 6.11 (PySide6 6.11) supports "Windows 10 (1809 or later)" = build 10.0.17763
    # (https://doc.qt.io/qt-6.11/supported-platforms.html); the program ships no UCRT of its own.
    iss = (PACKAGING / "lime.iss").read_text(encoding="utf-8")
    assert re.search(r"^MinVersion=10\.0\.17763\s*$", iss, re.MULTILINE)
    assert "doc.qt.io/qt-6.11/supported-platforms" in iss


@pytest.mark.skipif(not (DIST / "THIRD_PARTY_LICENSES.txt").is_file(), reason="no local build with notices in dist/LIME")
def test_a_local_build_names_every_package_it_contains():
    text = (DIST / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
    inside = {
        tpl.normalize(re.sub(r"-\d.*$", "", p.name.removesuffix(".dist-info")))
        for p in (DIST / "_internal").glob("*.dist-info")
    } - tpl.NOT_LISTED
    assert inside, "no dist-info folders in the build"
    assert not inside - _names(text)
    assert (DIST / "licenses").is_dir()


def test_the_spec_leaves_out_the_glut_and_gle_libraries_and_the_vc10_runtime():
    """PyOpenGL ships freeglut and GLE DLLs (vc9, vc10, vc14) that it loads only for
    `OpenGL.GLUT`/`OpenGL.GLE`, which neither LIME nor pyqtgraph imports. The vc10 ones pull in
    MSVCR100.dll (Visual C++ 2010 runtime), which nothing else in the program needs."""
    spec = (PACKAGING / "lime.spec").read_text(encoding="utf-8")
    assert "opengl/dlls/" in spec.lower()
    assert "msvcr100.dll" in spec.lower()
    assert "a.binaries" in spec and "a.datas" in spec


@pytest.mark.skipif(not (DIST / "THIRD_PARTY_LICENSES.txt").is_file(), reason="no local build in dist/LIME")
def test_a_local_build_has_no_msvcr100_no_ucrt_and_no_glut_or_gle_dlls():
    names = {p.name.lower() for p in DIST.rglob("*.dll")}
    assert "msvcr100.dll" not in names and "msvcr90.dll" not in names
    assert "ucrtbase.dll" not in names and not [n for n in names if n.startswith("api-ms-win-")]
    assert not [n for n in names if n.startswith(("freeglut", "gle"))]


def _entry(text: str, title: str) -> str:
    """The block of THIRD_PARTY_LICENSES.txt that starts with the numbered entry `title`."""
    start = text.index(title)
    end = re.search(r"^\d+\. ", text[start + len(title) :], re.MULTILINE)
    return text[start : start + len(title) + end.start()] if end else text[start:]


def test_the_software_opengl_entry_gives_version_and_licenses_of_the_library_in_pyside6(notices):
    """opengl32sw.dll of PySide6 6.11.2 reports Mesa 11.2.2 and LLVM 3.6.2 (strings in the file).
    LLVM was under the University of Illinois/NCSA license until version 9, not Apache-2.0 with the
    LLVM exception; Qt's attribution page gives MIT and BSL-1.0 for the Mesa llvmpipe sources."""
    out, text = notices
    block = _entry(text, "Mesa 3D software OpenGL")
    for needed in ("11.2.2", "LLVM 3.6.2", "NCSA", "MIT", "Boost", "doc.qt.io/qt-6/qt-attribution-llvmpipe.html"):
        assert needed in block, needed
    license_line = next(line for line in block.splitlines() if line.strip().startswith("License:"))
    assert "Apache" not in license_line and "LLVM-exception" not in license_line
    assert "University of Illinois/NCSA" in (out / "licenses" / "LLVM-3.6.2-LICENSE.TXT").read_text(encoding="utf-8")
    assert "Boost Software License" in (out / "licenses" / "Mesa-llvmpipe-MIT-BSL-1.0.txt").read_text(encoding="utf-8")
    for relative in re.findall(r"licenses/\S+", block):
        assert (out / relative).is_file(), relative


def test_the_microsoft_runtime_entry_names_each_origin_and_its_basis(notices):
    out, text = notices
    block = _entry(text, "Microsoft C/C++ runtime")
    for needed in ("VCRUNTIME140", "MSVCP140", "Python", "PySide6", "NumPy", "RECORD",
                   "Additional Conditions for this Windows binary build", "Microsoft Distributable Code",
                   "licenses/Python-LICENSE.txt",
                   "learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files"):  # fmt: skip
        assert needed in block, needed
    # What the entry cites is in the shipped Python license, and the files that are left out are not named.
    assert "Additional Conditions for this Windows binary build" in (out / "licenses" / "Python-LICENSE.txt").read_text(encoding="utf-8")
    assert "MSVCR100" not in block and "Visual C++ 2010" not in block and "ucrtbase" not in block
    # The Universal C Runtime is the system's (Windows 10 and later, which Qt 6.11 requires).
    assert "Universal C Runtime" in block and "Windows 10" in block
    # Not shown as established: the LLVM 9 license change.
    assert "version 9" not in text


def test_the_spec_leaves_out_the_universal_c_runtime():
    """Windows 10 and later always use the system's UCRT (Microsoft, universal-crt-deployment), and
    PySide6 6.11 needs Windows 10 (1809) at least (Qt 6.11, supported platforms)."""
    spec = (PACKAGING / "lime.spec").read_text(encoding="utf-8").lower()
    assert "ucrtbase.dll" in spec and "api-ms-win-" in spec
    assert "learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment" in spec
    assert "doc.qt.io/qt-6.11/supported-platforms.html" in spec


# Copyright notice agreed with the university's IP management (2026-11-24): one wording everywhere.
COPYRIGHT_LINE = (
    "Copyright (C) 2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen."
)


def _flat(text: str) -> str:
    return " ".join(text.replace('"\n    "', "").replace('"\r\n    "', "").split())


def test_the_copyright_notice_is_the_same_in_readme_about_dialog_notices_and_installer(notices):
    _, text = notices
    about = (ROOT / "src" / "lime_apt" / "app" / "_about.py").read_text(encoding="utf-8")
    sources = {
        "THIRD_PARTY_LICENSES.txt": text,
        "README.md": (ROOT / "README.md").read_text(encoding="utf-8"),
        "About dialog": about,
        "NOTICE.txt": (ROOT / "NOTICE.txt").read_text(encoding="utf-8"),
    }
    for place, content in sources.items():
        content = _flat(content)
        assert COPYRIGHT_LINE in content, place
        assert APL_NOTICE in content or place == "NOTICE.txt", place
        assert "I. Institute of Physics (IA)" in content, place
    iss = (PACKAGING / "lime.iss").read_text(encoding="utf-8-sig")
    assert f"AppCopyright={COPYRIGHT_LINE}" in iss
    assert "AppPublisher=RWTH Aachen University, I. Institute of Physics (IA)" in iss
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Jan Köttgen" in pyproject and "Jens Keutgen" in pyproject
    # The origin in one sentence, the same everywhere (issue #128: two sentences said it twice over)
    for place in ("README.md", "THIRD_PARTY_LICENSES.txt", "About dialog"):
        flat = _flat(sources[place])
        assert flat.count(ORIGIN) == 1, place
        assert "LIME is based on EPOSA" not in flat, place
        assert "It grew out of EPOSA" not in flat and "LIME grew out of EPOSA; parts" not in flat, place


# The one sentence on LIME's origin (issue #128), in the License part of README.md, the About dialog and
# THIRD_PARTY_LICENSES.txt; README's acknowledgements say more, in their own words. EPOSA takes code
# from AtomProbeLab and is therefore under its license as well (Jens Keutgen, issue #145).
ORIGIN = (
    "LIME is a rebuild of EPOSA (Jens Keutgen); EPOSA takes code from AtomProbeLab (Copyright (C) 2016, 2017, "
    "2019, 2020 Andrew J. London, GPL-3.0-or-later) and is therefore under the GPL-3.0-or-later as well."
)


def _own_terms_places(text: str) -> dict[str, str]:
    return {
        "THIRD_PARTY_LICENSES.txt": text,
        "README.md": (ROOT / "README.md").read_text(encoding="utf-8"),
        "About dialog": (ROOT / "src" / "lime_apt" / "app" / "_about.py").read_text(encoding="utf-8"),
        "NOTICE.txt": (ROOT / "NOTICE.txt").read_text(encoding="utf-8"),
        "lime.iss": (PACKAGING / "lime.iss").read_text(encoding="utf-8-sig"),
    }


def test_no_place_asks_not_to_pass_lime_on_and_the_notice_asks_for_feedback(notices):
    """Issue #145: LIME may be passed on; feedback is welcome."""
    _, text = notices
    for place, content in _own_terms_places(text).items():
        flat = _flat(content).lower()
        assert "pass it on" not in flat and "pass them on" not in flat and "pass this version on" not in flat, place
    notice = _flat((ROOT / "NOTICE.txt").read_text(encoding="utf-8"))
    assert "feedback" in notice.lower()


# Wording that ties LIME to a version before 1.0 (issue #153): it is to stay true with every version.
PRE_RELEASE_WORDING = re.compile(r"pre-?release|preview version|versions? before 1\.0|still in development|for testing", re.IGNORECASE)


def test_no_text_calls_lime_a_pre_release(notices):
    """Issue #153: the license notices, the About dialog, README, SECURITY.md, the user guide and
    CITATION.cff say nothing that a version 1.0 would make untrue; the notices still ask for
    feedback."""
    from lime_apt.app import _about

    _, text = notices
    places = dict(_own_terms_places(text))
    places["About dialog"] = _about.LICENSE_LINE
    for name in ("README.md", "SECURITY.md", "CITATION.cff", "docs/user_guide.md"):
        places[name] = (ROOT / name).read_text(encoding="utf-8")
    for place, content in places.items():
        found = PRE_RELEASE_WORDING.findall(_flat(content))
        assert not found, f"{place}: {found}"
    assert "feedback" in _about.LICENSE_LINE.lower()


def test_eposa_is_said_to_be_under_the_gpl_and_not_to_have_no_open_source_license(notices):
    """Issue #145: EPOSA takes code from AtomProbeLab and is GPL-3.0-or-later too. Nowhere a bare
    "GPL-3.0" for it, and `.gitignore` (in English) no longer says it had no open-source license."""
    _, text = notices
    places = _own_terms_places(text)
    # Of the notices only LIME's own terms, ahead of the components (Qt is offered as GPL-3.0-only too).
    places["THIRD_PARTY_LICENSES.txt"] = text[: text.index("It contains the components below")]
    for place, content in places.items():
        assert not re.search(r"(?<!L)GPL-3\.0(?!-or-later)", _flat(content)), place
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "Open-Source-Lizenz" not in ignore and "open-source license" not in ignore.lower()
    assert "EPOSA" in ignore and "GPL-3.0-or-later" in ignore
    assert not re.search(r"[äöüÄÖÜß]|Messdaten|Referenzausgaben|Lokale|Generierte|Virtuelle|Editoren", ignore)
    assert "pulse_gap" not in ignore  # the figures of an unpublished study


def test_the_lime_icon_is_credited_like_the_logo_in_the_resources_and_the_notices(notices):
    """Issue #145: `limette.png` is cut out from the logo; credited in resources/README.md and
    THIRD_PARTY_LICENSES.txt, not in the About dialog or the main part of README.md."""
    _, text = notices
    credit = "Lime icon: cut out from the LIME logo by Elias Hildebrand, CC BY 4.0 (adapted)"
    resources = " ".join((ROOT / "src" / "lime_apt" / "app" / "resources" / "README.md").read_text(encoding="utf-8").split())
    assert "limette.png" in resources and credit in resources
    assert "creativecommons.org/licenses/by/4.0" in resources.split("limette.png", 1)[1]
    flat = " ".join(text.split())
    assert "resources/limette.png" in flat and credit in flat
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    about = (ROOT / "src" / "lime_apt" / "app" / "_about.py").read_text(encoding="utf-8")
    for place, content in (("README.md", readme), ("About dialog", about)):
        assert "limette" not in content and "Lime icon" not in content, place
