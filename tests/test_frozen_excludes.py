"""The Windows program (`packaging/lime.spec`, issue #60) leaves out modules LIME does not use,
e.g. most of scipy. A module in that list that LIME does import is missing from the frozen
program, and only that program fails, with an ImportError, when it gets there.

These tests read every import under `src/lime_apt/` and the spec's exclude list with `ast`
(neither is run) and check that no import hits an excluded module.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "lime.spec"
SOURCE = ROOT / "src" / "lime_apt"


def spec_excludes(spec: Path = SPEC) -> list[str]:
    """The module names in the spec's non-empty `excludes = [...]` list."""
    lists = [
        node.value
        for node in ast.walk(ast.parse(spec.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "excludes" for t in node.targets)
        and isinstance(node.value, ast.List)
        and node.value.elts
    ]
    assert len(lists) == 1, f"expected one non-empty excludes list in {spec.name}, found {len(lists)}"
    return [ast.literal_eval(element) for element in lists[0].elts]


def imported_modules(source: Path = SOURCE) -> dict[str, list[str]]:
    """Every absolute module an `import` under `source` may load, with the places it is imported.

    `from a.b import c` counts both `a.b` and `a.b.c`, since `c` can be a submodule
    (`from scipy import stats`). Relative imports are LIME's own and left out.
    """
    found: dict[str, list[str]] = {}
    for path in sorted(source.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            where = f"{path.relative_to(source.parent).as_posix()}:{node.lineno}"
            for name in names:
                found.setdefault(name, []).append(where)
    return found


def excluded_imports(imports: dict[str, list[str]], excludes: list[str]) -> list[str]:
    """"module (place)" for every import that is an excluded module or lies inside one."""
    return [
        f"{name} ({', '.join(places)})"
        for name, places in sorted(imports.items())
        for excluded in excludes
        if name == excluded or name.startswith(excluded + ".")
    ]


def test_the_spec_excludes_unused_scipy_and_qt_modules():
    """Guard for the parsing below: the list it reads is the one with the scipy subpackages."""
    excludes = spec_excludes()
    assert "scipy.stats" in excludes
    assert "PySide6.QtNetwork" in excludes


def test_lime_imports_no_module_the_windows_program_leaves_out():
    imports = imported_modules()
    assert "scipy.special" in imports  # the scan sees LIME's scipy imports at all
    assert excluded_imports(imports, spec_excludes()) == []


def test_an_import_of_an_excluded_module_is_found(tmp_path):
    """Counter-check: an artificial `import scipy.stats`, in each form, is reported."""
    package = tmp_path / "lime_apt"
    package.mkdir()
    (package / "uses_stats.py").write_text(
        "import scipy.stats\n"
        "from scipy import stats\n"
        "from scipy.stats import chi2\n"
        "from scipy.special import gammaincc\n"
        "from . import scipy\n",
        encoding="utf-8",
    )

    found = excluded_imports(imported_modules(package), spec_excludes())

    assert found == [
        "scipy.stats (lime_apt/uses_stats.py:1, lime_apt/uses_stats.py:2, lime_apt/uses_stats.py:3)",
        "scipy.stats.chi2 (lime_apt/uses_stats.py:3)",
    ]
