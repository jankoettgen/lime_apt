"""Checks the frozen program folder before the installer is built (`packaging/build.ps1`).

    python packaging/check_dist.py [dist\\LIME]

Exit code 0 if the folder is as the installer and the license notices expect, 1 with one line per
deviation otherwise. What it checks:

- `LIME.exe` is there and has the version resource of `version_info.py` (issue #131): company,
  product, description, copyright, and the version of `pyproject.toml` as text and as numbers;
- present: `licenses/`, `THIRD_PARTY_LICENSES.txt` (written by `lime.spec`), and the user guide's page
  `lime_apt/user_guide/index.html` (Help -> User guide opens it, issue #118);
- absent: the Visual C++ 2005-2010 runtimes (`msvcr*.dll`), the Universal C Runtime
  (`ucrtbase.dll`, `api-ms-win-*.dll`: Windows 10 has it, see `lime.spec`), the freeglut and GLE
  libraries of PyOpenGL (`freeglut*`, `gle*.dll`), which LIME never loads;
- `LICENSE` and `NOTICE.txt` exist in the repository root: `lime.iss` installs them from there.

Where it finds deviations and a file the folder is built from changed after `LIME.exe` was written,
it also says "dist is stale" and how to rebuild (`stale_sources`, issue #153): a local build older
than the sources fails the check for reasons that are not defects (the version, the user guide).

Only the standard library is used, so it runs the same locally and in the GitHub workflow (both on
Windows: the version resource is read with `version.dll`).
"""

from __future__ import annotations

import ctypes
import fnmatch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import version_info

REQUIRED_IN_DIST = ("licenses", "THIRD_PARTY_LICENSES.txt")
FORBIDDEN_IN_DIST = ("msvcr*.dll", "ucrtbase.dll", "api-ms-win-*.dll", "freeglut*", "gle*.dll")
REQUIRED_IN_ROOT = ("LICENSE", "NOTICE.txt")
USER_GUIDE = "lime_apt/user_guide/index.html"


class _FixedFileInfo(ctypes.Structure):
    """The start of Windows' VS_FIXEDFILEINFO."""

    _fields_ = tuple(
        (name, ctypes.c_uint32)
        for name in ("signature", "struct_version", "file_ms", "file_ls", "product_ms", "product_ls")
    )


def read_version_resource(exe: Path) -> dict | None:
    """The version resource of a Windows program: its strings, and the numbers of the fixed part as
    `filevers` and `prodvers`. None if the file has none."""
    api = ctypes.WinDLL("version")
    size = api.GetFileVersionInfoSizeW(str(exe), None)
    if not size:
        return None
    data = ctypes.create_string_buffer(size)
    if not api.GetFileVersionInfoW(str(exe), 0, size, data):
        return None

    def query(key: str):
        pointer, length = ctypes.c_void_p(), ctypes.c_uint()
        found = api.VerQueryValueW(data, key, ctypes.byref(pointer), ctypes.byref(length))
        return (pointer.value, length.value) if found and length.value else (None, 0)

    out: dict = {}
    address, _ = query("\\")
    if address:
        fixed = _FixedFileInfo.from_address(address)
        for key, ms, ls in (("filevers", fixed.file_ms, fixed.file_ls), ("prodvers", fixed.product_ms, fixed.product_ls)):
            out[key] = (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)
    address, _ = query("\\VarFileInfo\\Translation")
    if address:
        language, codepage = (ctypes.c_uint16 * 2).from_address(address)
        for key in version_info.version_strings():
            text, _length = query(f"\\StringFileInfo\\{language:04x}{codepage:04x}\\{key}")
            if text:
                out[key] = ctypes.wstring_at(text)
    return out


def expected_version_resource() -> dict:
    numbers = version_info.numbers(version_info.project_version())
    return version_info.version_strings() | {"filevers": numbers, "prodvers": numbers}


def _check_program(exe: Path) -> list[str]:
    if not exe.is_file():
        return [f"LIME.exe is missing in {exe.parent}"]
    found = read_version_resource(exe)
    if found is None:
        return [f"{exe.name} has no version resource (lime.spec writes it)"]
    return [
        f"version resource of {exe.name}: {key} is {found.get(key)!r}, expected {value!r}"
        for key, value in expected_version_resource().items()
        if found.get(key) != value
    ]


def check(dist: Path, root: Path = ROOT) -> list[str]:
    """The deviations of `dist` (the folder with LIME.exe) and `root` (the repository) as texts."""
    if not dist.is_dir():
        return [f"{dist} does not exist"]
    problems = _check_program(dist / "LIME.exe")
    for name in REQUIRED_IN_DIST:
        if not (dist / name).exists():
            problems.append(f"{name} is missing in {dist}")
    if not (dist / "licenses").is_dir():
        problems.append(f"licenses is not a folder in {dist}")
    if not any(dist.rglob(USER_GUIDE)):
        problems.append(f"{USER_GUIDE} is missing in {dist} (Help -> User guide opens it)")
    for path in sorted(p for p in dist.rglob("*") if p.is_file()):
        for pattern in FORBIDDEN_IN_DIST:
            if fnmatch.fnmatch(path.name.lower(), pattern):
                problems.append(f"{path.relative_to(dist)} must not be in {dist} (matches {pattern})")
    for name in REQUIRED_IN_ROOT:
        if not (root / name).is_file():
            problems.append(f"{name} is missing in {root} (lime.iss installs it from there)")
    return problems


# What the frozen folder is built from: a newer file here means the folder is stale.
BUILD_SOURCES = ("src", "pyproject.toml", "uv.lock", "packaging/lime.spec", "packaging/version_info.py")
REBUILD = r"packaging\build.ps1 -SelfTest"


def stale_sources(dist: Path, root: Path | None = None) -> list[Path]:
    """The files `dist` is built from (`BUILD_SOURCES` in `root`, the repository; caches aside) that
    changed after its `LIME.exe` was written, newest first; empty without a program to compare with."""
    root = ROOT if root is None else root
    exe = dist / "LIME.exe"
    if not exe.is_file():
        return []
    built = exe.stat().st_mtime
    newer = []
    for name in BUILD_SOURCES:
        path = root / name
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else []
        for file in files:
            if "__pycache__" in file.parts or file.suffix == ".pyc":
                continue
            mtime = file.stat().st_mtime
            if mtime > built:
                newer.append((mtime, file))
    return [file for _mtime, file in sorted(newer, reverse=True)]


def stale_message(dist: Path, newer: list[Path], root: Path | None = None) -> str:
    """"dist is stale" with the newest source files and the remedy."""
    root = ROOT if root is None else root
    names = ", ".join(str(p.relative_to(root)) for p in newer[:3]) + (f" and {len(newer) - 3} more" if len(newer) > 3 else "")
    return f"dist is stale: {len(newer)} source file(s) changed after {dist / 'LIME.exe'} was built ({names}); rebuild it with {REBUILD}"


def main(argv: list[str]) -> int:
    dist = Path(argv[1]) if len(argv) > 1 else ROOT / "dist" / "LIME"
    problems = check(dist)
    for line in problems:
        print(f"check_dist: {line}", file=sys.stderr)
    newer = stale_sources(dist, ROOT) if problems else []
    if newer:
        print(f"check_dist: {stale_message(dist, newer, ROOT)}", file=sys.stderr)
    if not problems:
        print(f"check_dist: {dist} is as expected")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
