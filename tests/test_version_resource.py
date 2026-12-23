"""The version resource of LIME.exe (issue #131): `packaging/version_info.py` writes PyInstaller's
version file from `pyproject.toml` (version) and `app/_about.py` (copyright line), `lime.spec` gives
it to the program, and `check_dist.py` reads it back from the built LIME.exe.
"""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PACKAGING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _evaluate(text: str) -> tuple[dict, dict]:
    """(arguments of FixedFileInfo, the strings) of a version file, with stand-ins for PyInstaller's
    classes (it is not installed in every environment)."""
    fixed, strings = {}, {}
    names = {
        "VSVersionInfo": lambda ffi, kids: None,
        "FixedFileInfo": lambda **kwargs: fixed.update(kwargs),
        "StringFileInfo": lambda kids: None,
        "StringTable": lambda _lang, kids: None,
        "StringStruct": lambda key, value: strings.__setitem__(key, value),
        "VarFileInfo": lambda kids: None,
        "VarStruct": lambda key, value: None,
    }
    eval(compile(text, "version_info.txt", "eval"), {"__builtins__": {}}, names)
    return fixed, strings


def test_the_strings_come_from_pyproject_and_the_about_dialog(tmp_path):
    pytest.importorskip("PySide6")
    from lime_apt.app._about import COPYRIGHT_LINE

    vi = _load("version_info")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    path = vi.write_version_file(tmp_path / "version_info.txt")
    fixed, strings = _evaluate(path.read_text(encoding="utf-8"))
    assert strings["CompanyName"] == "RWTH Aachen University, I. Institute of Physics (IA)"
    assert strings["ProductName"] == "LIME" and strings["OriginalFilename"] == "LIME.exe"
    assert strings["FileDescription"].startswith("LIME")
    assert strings["FileVersion"] == strings["ProductVersion"] == version
    assert strings["LegalCopyright"] == COPYRIGHT_LINE
    assert fixed["filevers"] == fixed["prodvers"] == vi.numbers(version)
    assert f"AppPublisher={strings['CompanyName']}\n" in (PACKAGING / "lime.iss").read_text(encoding="utf-8")


@pytest.mark.parametrize(("version", "numbers"), [
    ("0.23.0.dev0", (0, 23, 0, 0)), ("0.22.0", (0, 22, 0, 0)), ("1.2.3.4", (1, 2, 3, 4)), ("2.0rc1", (2, 0, 0, 0)),
])  # fmt: skip
def test_the_number_tuple(version, numbers):
    assert _load("version_info").numbers(version) == numbers


def test_another_pyproject_and_copyright_line_give_another_file(tmp_path):
    """No second source of the version or the copyright: both are read from the tree given."""
    (tmp_path / "src" / "lime_apt" / "app").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "9.8.7"\n', encoding="utf-8")
    (tmp_path / "src" / "lime_apt" / "app" / "_about.py").write_text(
        'COPYRIGHT_LINE = (\n    "Copyright (C) 2030 " "Somebody."\n)\n', encoding="utf-8")
    vi = _load("version_info")
    fixed, strings = _evaluate(vi.write_version_file(tmp_path / "v.txt", tmp_path).read_text(encoding="utf-8"))
    assert strings["FileVersion"] == "9.8.7" and fixed["filevers"] == (9, 8, 7, 0)
    assert strings["LegalCopyright"] == "Copyright (C) 2030 Somebody."


def test_pyinstaller_reads_the_file(tmp_path):
    versioninfo = pytest.importorskip("PyInstaller.utils.win32.versioninfo")
    vi = _load("version_info")
    info = versioninfo.load_version_info_from_text_file(str(vi.write_version_file(tmp_path / "v.txt")))
    assert "RWTH Aachen University" in str(info)


def test_the_spec_gives_the_program_the_version_file():
    spec = (PACKAGING / "lime.spec").read_text(encoding="utf-8")
    assert "version_info.write_version_file(" in spec and "version=str(version_file)" in spec


@pytest.mark.skipif(sys.platform != "win32", reason="the version resource is a Windows one")
def test_check_dist_reads_the_resource_of_a_program(tmp_path):
    cd = _load("check_dist")
    found = cd.read_version_resource(Path(sys.executable))  # python.exe has one
    assert found["ProductName"] == "Python" and found["FileVersion"]
    assert len(found["filevers"]) == 4
    empty = tmp_path / "empty.exe"
    empty.write_bytes(b"MZ")
    assert cd.read_version_resource(empty) is None
