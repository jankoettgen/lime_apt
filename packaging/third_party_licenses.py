"""Licence notices of the Windows program (`lime.spec` calls `write_notices` after COLLECT).

Writes into the program folder `dist/LIME`
  * `THIRD_PARTY_LICENSES.txt`: every third-party component with version, licence and source,
    and a paragraph on Qt/PySide6 (LGPL-3.0: where the source is, that the libraries are
    replaceable DLLs);
  * `licenses/`: the licence texts, taken from the packages' own metadata (dist-info) and files,
    plus the few texts that no package carries (`packaging/third_party/`).

Which packages are listed is not a hand-kept list: the spec hands over the source files
PyInstaller put into the program (modules, DLLs, data), and each file is traced back to the
installed distribution that owns it. The libraries that belong to no distribution (Python, the
C runtime, OpenSSL, ...) are recognised by their file names in the finished folder.

Only the standard library and `packaging` (always installed with matplotlib) are used, so the
module also runs in the tests without PyInstaller.
"""

from __future__ import annotations

import importlib.metadata as md
import os
import re
import shutil
import ssl
import sys
from dataclasses import dataclass, field
from pathlib import Path

from packaging.requirements import Requirement

HERE = Path(__file__).resolve().parent
STATIC = HERE / "third_party"
ROOT = HERE.parent

NOTICES_NAME = "THIRD_PARTY_LICENSES.txt"
LICENSES_DIR = "licenses"

# Distributions that are not listed as Python packages: LIME itself, and PyInstaller, whose
# bootloader is LIME.exe and which has its own component entry below.
NOT_LISTED = {"lime-apt", "pyinstaller", "pyinstaller-hooks-contrib"}

# A licence file name; the Qt Commercial reference the PySide6 wheels carry is not a licence LIME
# uses (it uses Qt under the LGPL) and would mislead, so it is not copied.
LICENSE_FILE = re.compile(r"(licen[sc]e|copying|notice|authors)", re.IGNORECASE)
SKIPPED_TEXTS = {"licenseref-qt-commercial.txt"}

# Licences where the metadata is full text, a bare "BSD" or missing. Each was checked against the
# licence file the package ships (clauses counted); tests/test_third_party_licenses.py fails for a
# package that has neither an entry here nor a usable SPDX expression in its metadata.
LICENSE_OVERRIDES = {
    "colorama": "BSD-3-Clause",
    "contourpy": "BSD-3-Clause",
    "cycler": "BSD-3-Clause",
    "fast-histogram": "BSD-2-Clause",
    "kiwisolver": "BSD-3-Clause",
    "matplotlib": "Matplotlib license (PSF-based; see the license file)",
    "pyopengl": "BSD-3-Clause",
    "python-dateutil": "Apache-2.0 OR BSD-3-Clause",
    "scipy": "BSD-3-Clause (the wheel bundles further libraries; see the license file)",
    "pyside6": "LGPL-3.0-only (offered as LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only)",
    "pyside6-essentials": "LGPL-3.0-only (offered as LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only)",
    "pyside6-addons": "LGPL-3.0-only (offered as LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only)",
    "shiboken6": "LGPL-3.0-only (offered as LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only)",
}
QT_DISTRIBUTIONS = {"pyside6", "pyside6-essentials", "pyside6-addons", "shiboken6"}

SOURCE_KEYS = ("source", "source code", "repository", "homepage", "home")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ----------------------------------------------------------------------------- distributions


def _located(dist: md.Distribution, file: md.PackagePath) -> Path:
    return Path(os.path.normcase(os.path.realpath(dist.locate_file(file))))


def file_owners() -> dict[Path, str]:
    """Every installed file -> normalised name of the distribution whose RECORD lists it."""
    owners: dict[Path, str] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        for file in dist.files or ():
            owners[_located(dist, file)] = normalize(name)
    return owners


def shipped_distributions(source_files) -> set[str]:
    """Distributions that own at least one of `source_files` (PyInstaller's modules, DLLs, data)."""
    owners = file_owners()
    found = set()
    for path in source_files:
        owner = owners.get(Path(os.path.normcase(os.path.realpath(path))))
        if owner:
            found.add(owner)
    return found - NOT_LISTED


def runtime_closure(roots=("lime-apt",), extras=("gui",)) -> set[str]:
    """The runtime dependencies of `roots` (with `extras` of the roots), transitively.

    A superset of what PyInstaller ends up packing; the tests use it as the minimum the notices
    must name.
    """
    found: set[str] = set()
    queue = [(normalize(root), tuple(extras)) for root in roots]
    while queue:
        name, active = queue.pop()
        if name in found:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        found.add(name)
        for text in dist.requires or ():
            req = Requirement(text)
            if req.marker is not None and not any(req.marker.evaluate({"extra": e}) for e in (*active, "")):
                continue
            queue.append((normalize(req.name), ()))
    return found - NOT_LISTED


# ----------------------------------------------------------------------------- one entry


@dataclass
class Entry:
    name: str
    version: str
    license: str
    source: str
    texts: list[str] = field(default_factory=list)  # paths relative to the program folder
    note: str = ""


def license_expression(dist: md.Distribution) -> str:
    key = normalize(dist.metadata["Name"])
    if key in LICENSE_OVERRIDES:
        return LICENSE_OVERRIDES[key]
    expression = dist.metadata.get("License-Expression") or ""
    if expression:
        return expression
    text = dist.metadata.get("License") or ""
    if text and "\n" not in text and len(text) <= 60:
        return text
    classifiers = [
        c.split("::")[-1].strip() for c in dist.metadata.get_all("Classifier") or [] if c.startswith("License ::")
    ]
    return " / ".join(classifiers) or "UNKNOWN"


def source_url(dist: md.Distribution) -> str:
    urls = {}
    for item in dist.metadata.get_all("Project-URL") or []:
        label, _, url = item.partition(",")
        urls[label.strip().lower()] = url.strip()
    for key in SOURCE_KEYS:
        if urls.get(key):
            return urls[key]
    return dist.metadata.get("Home-page") or f"https://pypi.org/project/{dist.metadata['Name']}/"


def license_files(dist: md.Distribution) -> list[tuple[str, Path]]:
    """(name inside the licence folder, path) of every licence text the distribution ships."""
    found = []
    seen = set()
    for file in dist.files or ():
        if not LICENSE_FILE.search(file.name) or file.name.lower() in SKIPPED_TEXTS:
            continue
        path = Path(dist.locate_file(file))
        if not path.is_file():
            continue
        parts = [p for p in file.parts if not p.endswith(".dist-info") and p != "licenses"]
        label = "__".join(parts)
        if label in seen:  # the same text under dist-info/licenses and in the package folder
            continue
        seen.add(label)
        found.append((label, path))
    return found


def describe(name: str, out_dir: Path) -> Entry:
    """Copy the licence texts of the distribution `name` into `out_dir/licenses/` and describe it."""
    dist = md.distribution(name)
    title = dist.metadata["Name"]
    folder = f"{title}-{dist.version}"
    texts = []
    for label, path in license_files(dist):
        target = out_dir / LICENSES_DIR / folder / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        texts.append(f"{LICENSES_DIR}/{folder}/{label}")
    note = ""
    if normalize(title) in QT_DISTRIBUTIONS:
        note = "Part of Qt for Python; the LGPL-3.0 text and the Qt paragraph are below."
    return Entry(title, dist.version, license_expression(dist), source_url(dist), texts, note)


# ----------------------------------------------------------------------------- other components


def _copy_static(out_dir: Path, source: Path, target_name: str) -> str:
    target = out_dir / LICENSES_DIR / target_name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return f"{LICENSES_DIR}/{target_name}"


def _dist_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "unknown"


def _openblas_version() -> str:
    try:
        import numpy

        config = numpy.__config__.CONFIG["Build Dependencies"]["blas"]
        return str(config.get("version") or config.get("openblas configuration", "unknown")).split()[0:2][-1]
    except Exception:  # noqa: BLE001 - only for the version label
        return "as bundled in the NumPy and SciPy wheels"


_EXPECTED_OPENGL32SW = ("11.2.2", "3.6.2")


def _opengl32sw_versions() -> tuple[str, str]:
    """Mesa and LLVM version that PySide6's opengl32sw.dll reports (strings inside the file).

    The license texts shipped for it (MIT/BSL-1.0 for Mesa llvmpipe, NCSA for LLVM before version 9)
    were checked for exactly these versions; another library stops the build until they are checked
    again.
    """
    data = md.distribution("pyside6-essentials").locate_file("PySide6/opengl32sw.dll").read_bytes()
    mesa = re.search(rb"%s%u\.%u%s Mesa (\d+\.\d+\.\d+)", data)
    llvm = re.search(rb"llvm-mc \(based on LLVM (\d+\.\d+\.\d+)\)", data)
    found = (mesa.group(1).decode() if mesa else "?", llvm.group(1).decode() if llvm else "?")
    if found != _EXPECTED_OPENGL32SW:
        raise RuntimeError(
            f"opengl32sw.dll reports Mesa {found[0]} / LLVM {found[1]}, the licenses were checked for "
            f"Mesa {_EXPECTED_OPENGL32SW[0]} / LLVM {_EXPECTED_OPENGL32SW[1]}: check them again"
        )
    return found


def bundled_components(files: set[str], out_dir: Path) -> list[Entry]:
    """Libraries that belong to no Python package, recognised by their file names in the folder.

    `files` are the lower-case file names found in the program folder. LIME's own resources and
    the executable's bootloader are always present and always listed.
    """

    def has(pattern: str) -> bool:
        return any(re.match(pattern, name) for name in files)

    entries: list[Entry] = []
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    entries.append(
        Entry(
            "PyInstaller bootloader and runtime (LIME.exe)",
            _dist_version("pyinstaller"),
            "GPL-2.0-or-later WITH Bootloader-exception (the exception lets programs of any licence be frozen)",
            "https://pyinstaller.org",
            [
                _copy_static(out_dir, dict(license_files(md.distribution("pyinstaller")))["COPYING.txt"], "PyInstaller-COPYING.txt")
            ],
        )
    )
    if has(r"python3\d+\.dll$"):
        python_license = Path(sys.base_prefix) / "LICENSE.txt"
        entries.append(
            Entry(
                "Python (runtime and standard library)",
                python_version,
                "PSF-2.0 (Python Software Foundation License)",
                "https://www.python.org",
                [_copy_static(out_dir, python_license, "Python-LICENSE.txt")],
            )
        )
    if has(r"(libssl|libcrypto)-3\.dll$"):
        entries.append(
            Entry(
                "OpenSSL (libssl-3.dll, libcrypto-3.dll)",
                ssl.OPENSSL_VERSION.split()[1] if ssl.OPENSSL_VERSION.startswith("OpenSSL") else ssl.OPENSSL_VERSION,
                "Apache-2.0",
                "https://www.openssl.org",
                [_copy_static(out_dir, STATIC / "Apache-2.0.txt", "Apache-2.0.txt")],
            )
        )
    if has(r"libffi-\d+\.dll$"):
        entries.append(
            Entry(
                "libffi (libffi-8.dll)",
                "as bundled with Python",
                "MIT",
                "https://github.com/libffi/libffi",
                [_copy_static(out_dir, STATIC / "libffi-MIT.txt", "libffi-MIT.txt")],
            )
        )
    if has(r"libscipy_openblas.*\.dll$"):
        entries.append(
            Entry(
                "OpenBLAS with LAPACK and GCC runtime (libscipy_openblas*.dll, in numpy.libs and scipy.libs)",
                _openblas_version(),
                "BSD-3-Clause (OpenBLAS), BSD-3-Clause-Open-MPI (LAPACK), GPL-3.0-or-later WITH GCC-exception-3.1 (GCC runtime)",
                "https://github.com/OpenMathLib/OpenBLAS/",
                [],
                "Built into the NumPy and SciPy wheels; the texts are in their license files "
                "(blocks 'OpenBLAS', 'LAPACK', 'GCC runtime library'), copied below.",
            )
        )
    if has(r"(vcruntime140|msvcp140)"):
        entries.append(
            Entry(
                "Microsoft C/C++ runtime (VCRUNTIME140*, MSVCP140*)",
                "as bundled with Python, PySide6 and NumPy (file versions differ by origin)",
                "Microsoft redistributable runtime (not open source)",
                "https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files",
                [f"{LICENSES_DIR}/Python-LICENSE.txt"] if has(r"python3\d+\.dll$") else [],
                "Origins: VCRUNTIME140.dll and VCRUNTIME140_1.dll beside python314.dll come from the Python "
                "installation the program was built with. Python's license (licenses/Python-LICENSE.txt, "
                "section \"Additional Conditions for this Windows binary build\") says that its Windows build "
                "uses Microsoft Distributable Code, and sets the conditions for passing it on: comply with "
                "Microsoft's restrictions on distribution, require distributors and end users to agree to "
                "terms that protect the Microsoft Distributable Code at least as much as Microsoft's own "
                "requirements; no alteration of Microsoft's notices, no use of Microsoft's trademarks, no "
                "distribution for platforms other than Microsoft's, no use in malicious, deceptive or "
                "unlawful programs. The VCRUNTIME140*/MSVCP140* files in PySide6 and shiboken6 and "
                "msvcp140-<hash>.dll in numpy.libs are part of those wheels (their RECORD files list them); "
                "the license files of these packages (LicenseRef-Qt-Commercial.txt, LICENSE.txt) say nothing "
                "about these files. Microsoft states: \"Distribution of the Visual C++ Runtime Redistributable "
                "package, merge modules, and individual binaries is limited to licensed Visual Studio users "
                "and is subject to Microsoft Software License Terms\" (the page above; terms: "
                "https://visualstudio.microsoft.com/license-terms/). The terms are not reproduced here. The "
                "Universal C Runtime is not included: Windows 10 and later, which Qt 6.11 requires, use the "
                "one of the system (https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment).",
            )
        )
    if has(r"opengl32sw\.dll$"):
        mesa, llvm = _opengl32sw_versions()
        entries.append(
            Entry(
                "Mesa 3D software OpenGL (opengl32sw.dll, Mesa llvmpipe, from PySide6)",
                f"Mesa {mesa} with LLVM {llvm} (as the file reports itself)",
                "MIT and Boost Software License 1.0 (Mesa llvmpipe, as listed by Qt); LLVM 3.6.2: University of Illinois/NCSA "
                "Open Source License",
                "https://doc.qt.io/qt-6/qt-attribution-llvmpipe.html",
                [
                    _copy_static(out_dir, STATIC / "Mesa-llvmpipe-MIT-BSL-1.0.txt", "Mesa-llvmpipe-MIT-BSL-1.0.txt"),
                    _copy_static(out_dir, STATIC / "LLVM-3.6.2-LICENSE.TXT", "LLVM-3.6.2-LICENSE.TXT"),
                ],
                "Used only where the machine has no usable graphics driver. License names for Mesa llvmpipe: "
                "Qt's attribution page above; for LLVM: its release license of version 3.6.2 "
                "(https://releases.llvm.org/3.6.2/LICENSE.TXT).",
            )
        )
    entries.append(
        Entry(
            "Carlito font (resources/fonts/Carlito-Regular.ttf)",
            "as distributed by Google Fonts",
            "OFL-1.1 (SIL Open Font License 1.1)",
            "https://github.com/googlefonts/carlito",
            [
                _copy_static(
                    out_dir, ROOT / "src" / "lime_apt" / "app" / "resources" / "fonts" / "OFL.txt", "Carlito-OFL.txt"
                )
            ],
            "(c) 2013 The Carlito Project Authors. Used for plot exports where Calibri is missing.",
        )
    )
    entries.append(
        Entry(
            "LIME logo (resources/logo.png)",
            "-",
            "CC-BY-4.0",
            "https://creativecommons.org/licenses/by/4.0/",
            [],
            "Logo: Elias Hildebrand, CC BY 4.0. Licensed separately from LIME's GPL code and not "
            "covered by LIME's own license terms; credit the author when reusing it.",
        )
    )
    entries.append(
        Entry(
            "LIME icon (resources/limette.png)",
            "-",
            "CC-BY-4.0",
            "https://creativecommons.org/licenses/by/4.0/",
            [],
            "Lime icon: cut out from the LIME logo by Elias Hildebrand, CC BY 4.0 (adapted). Licensed "
            "separately from LIME's GPL code and not covered by LIME's own license terms; credit the author "
            "when reusing it.",
        )
    )
    entries.append(
        Entry(
            "Field coefficients F(CSR) (tables/tegg2024)",
            "supplementary data of the article, 2024",
            "CC-BY-4.0",
            "https://doi.org/10.1093/mam/ozae047",
            [],
            "L. Tegg, L. T. Stephenson, J. M. Cairney, Microscopy and Microanalysis 30 (2024) 466-475; "
            "used unchanged.",
        )
    )
    entries.append(
        Entry(
            "Atomic weights and isotopic compositions (tables/nist)",
            "retrieved 2026-10-07",
            "Data published by NIST, a U.S. government agency",
            "https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl",
            [],
        )
    )
    return entries


def _own_terms() -> str:
    """What applies to LIME itself: the GPL, its origin, and the notice (NOTICE.txt) if there is one."""
    text = (
        "Copyright (C) 2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen. "
        "LIME is a rebuild of EPOSA (Jens Keutgen); EPOSA takes code from AtomProbeLab (Copyright (C) 2016, 2017, "
        "2019, 2020 Andrew J. London, GPL-3.0-or-later) and is therefore under the GPL-3.0-or-later as well. "
        "LIME itself is free software under the GPL-3.0-or-later (file LICENSE)."
    )
    if (ROOT / "NOTICE.txt").is_file():
        text += " Feedback to the developers is welcome: see NOTICE.txt."
    return text


def qt_paragraph(out_dir: Path) -> str:
    version = _dist_version("pyside6")
    lgpl = _copy_static(out_dir, STATIC / "LGPL-3.0.txt", "LGPL-3.0.txt")
    gpl = _copy_static(out_dir, STATIC / "GPL-3.0.txt", "GPL-3.0.txt")
    return f"""Qt 6 and PySide6 (Qt for Python)

LIME uses Qt {version} through PySide6 {version} (with shiboken6) under the GNU Lesser General
Public License, version 3 (LGPL-3.0). The license texts are {lgpl} and {gpl} (the LGPL is
a set of additional permissions on top of the GPL).

- Qt is not built into LIME.exe. The Qt libraries (Qt6*.dll), the PySide6 modules (*.pyd), the Qt
  plugins and shiboken6 are separate dynamic libraries in the program folder (below _internal\\PySide6
  and _internal\\shiboken6). You can replace them with another build of the same Qt and PySide6
  version, and LIME then uses that build.
- LIME contains no modifications of Qt or PySide6; the libraries are those of the PySide6 wheels
  published on PyPI.
- The source code of Qt {version} is available from https://download.qt.io/official_releases/qt/
  (folder of the release, "single" or "submodules"); the source of PySide6 {version} from
  https://code.qt.io/cgit/pyside/pyside-setup.git (tag v{version}).
- Qt contains third-party components under their own licenses:
  https://doc.qt.io/qt-6/licenses-used-in-qt.html
- Qt and the Qt logo are trademarks of The Qt Company Ltd."""


# ----------------------------------------------------------------------------- writing


def _format(entry: Entry, number: int) -> str:
    lines = [f"{number}. {entry.name} {entry.version}".rstrip()]
    lines.append(f"   License: {entry.license}")
    lines.append(f"   Source:  {entry.source}")
    if entry.texts:
        lines.append("   Texts:   " + ("\n            ".join(entry.texts)))
    if entry.note:
        lines.append("   Note:    " + entry.note)
    return "\n".join(lines)


def write_notices(out_dir: Path, distributions: set[str], files: set[str]) -> Path:
    """Write `THIRD_PARTY_LICENSES.txt` and `licenses/` into `out_dir`.

    `distributions` are the normalised names of the Python packages in the program, `files` the
    lower-case file names found in it (to recognise the libraries that belong to no package).
    Returns the path of the overview. A package without a recognisable licence is an error: the
    build stops instead of shipping a line that says "UNKNOWN".
    """
    out_dir = Path(out_dir)
    licenses = out_dir / LICENSES_DIR
    if licenses.exists():
        shutil.rmtree(licenses)
    licenses.mkdir(parents=True)

    packages = [describe(name, out_dir) for name in sorted(distributions - NOT_LISTED)]
    unknown = [e.name for e in packages if e.license == "UNKNOWN"]
    if unknown:
        raise RuntimeError(f"No license known for {unknown}: add them to LICENSE_OVERRIDES in third_party_licenses.py")
    others = bundled_components(files, out_dir)
    qt = qt_paragraph(out_dir)

    blocks = [
        "LIME - third-party components",
        "=" * 29,
        "",
        _own_terms(),
        "It contains the components below. Each keeps its own",
        "license; the license texts are in the folder 'licenses' next to this file. The versions are those",
        "of the program folder this file belongs to.",
        "",
        "Python packages",
        "---------------",
        "",
        *[_format(e, i) + "\n" for i, e in enumerate(packages, 1)],
        "Other libraries, fonts and data",
        "-------------------------------",
        "",
        *[_format(e, i) + "\n" for i, e in enumerate(others, len(packages) + 1)],
        "Qt and PySide6",
        "--------------",
        "",
        qt,
        "",
    ]
    path = out_dir / NOTICES_NAME
    path.write_text("\n".join(blocks), encoding="utf-8", newline="\n")
    return path


def folder_files(folder: Path) -> set[str]:
    """Lower-case file names found anywhere below `folder`."""
    return {name.lower() for _, _, names in os.walk(folder) for name in names}
