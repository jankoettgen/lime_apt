"""The version resource of LIME.exe (issue #131): company, product, description, version and copyright
in the file properties Windows shows.

`write_version_file` writes the text file PyInstaller takes as `EXE(version=...)` (`lime.spec`).
The version comes from `pyproject.toml`, the copyright line from `src/lime_apt/app/_about.py`; neither
is written down a second time. `check_dist.py` compares the built program with `version_strings`.

Only the standard library: `check_dist.py` imports this too, and `_about.py` is read, not imported
(that would load Qt).
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMPANY = "RWTH Aachen University, I. Institute of Physics (IA)"
DESCRIPTION = "LIME - multi-hit analysis of atom probe tomography data"


def project_version(root: Path = ROOT) -> str:
    with open(root / "pyproject.toml", "rb") as file:
        return tomllib.load(file)["project"]["version"]


def copyright_line(root: Path = ROOT) -> str:
    """`COPYRIGHT_LINE` of `_about.py`."""
    source = (root / "src" / "lime_apt" / "app" / "_about.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "COPYRIGHT_LINE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("no COPYRIGHT_LINE in _about.py")


def numbers(version: str) -> tuple[int, int, int, int]:
    """The four numbers of the resource's fixed part: those the version starts with, filled with
    zeros ("0.23.0.dev0" -> 0, 23, 0, 0)."""
    leading = re.match(r"\d+(\.\d+){0,3}", version)
    if leading is None:
        raise ValueError(f"no number at the start of the version {version!r}")
    parts = [int(part) for part in leading.group().split(".")]
    return tuple((parts + [0, 0, 0])[:4])


def version_strings(root: Path = ROOT) -> dict[str, str]:
    version = project_version(root)
    return {
        "CompanyName": COMPANY,
        "FileDescription": DESCRIPTION,
        "FileVersion": version,
        "InternalName": "LIME",
        "LegalCopyright": copyright_line(root),
        "OriginalFilename": "LIME.exe",
        "ProductName": "LIME",
        "ProductVersion": version,
    }


def write_version_file(path: Path, root: Path = ROOT) -> Path:
    """Write PyInstaller's version file to `path` and return it. Language 0409 (English, US),
    code page 04B0 (Unicode)."""
    tuple_ = numbers(project_version(root))
    strings = ",\n".join(f"        StringStruct({key!r}, {value!r})" for key, value in version_strings(root).items())
    path.write_text(
        f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(filevers={tuple_}, prodvers={tuple_}, mask=0x3F, flags=0x0, OS=0x40004,
                    fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([
      StringTable('040904B0', [
{strings}
      ])
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""",
        encoding="utf-8",
        newline="\n",
    )
    return path
