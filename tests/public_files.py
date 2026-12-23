"""Which files of this repository go into the public one (issue #145).

The repository is the development repository and stays private; the public repository is made from
it without history. What is not published: every `CLAUDE.md`, the studies except the three below,
`docs/open_questions.md`, `docs/EPOSA_function_inventory.md`, `scripts/`, `tests/private/` (the
tests on measured datasets) and the export script itself. `tests/test_public_ready.py` checks the
files that are published, and `tests/test_user_guide.py` that the user guide links only to them.

`packaging/export_public.py` (issue #146) exports exactly these files, reading this file from the
commit it exports; it also requires every file of `REQUIRED_PUBLIC_FILES` in the export.
"""

from __future__ import annotations

# Studies published as a whole (folders) and single files of the others.
PUBLIC_STUDY_FOLDERS = ("studies/issue109_isosurface/", "studies/issue114_meta/")
PUBLIC_STUDY_FILES = frozenset(
    f"studies/performance/{name}"
    for name in ("19_field_steps.py", "20_field_bit_identical.py", "21_field_compare.py", "common.py", "config.example.toml")
)
PRIVATE_FOLDERS = ("tests/private/", "scripts/")
PRIVATE_FILES = frozenset({"docs/open_questions.md", "docs/EPOSA_function_inventory.md", "packaging/export_public.py"})
# Files a public repository needs (issue #146): the export stops without one of them.
REQUIRED_PUBLIC_FILES = (
    "LICENSE",
    "NOTICE.txt",  # lime.iss installs it beside LICENSE, check_dist requires it
    "README.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "uv.lock",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/workflows/tests.yml",
    # The 3D PME kernel, for use outside LIME, and its tests (issue #147).
    "src/lime_apt/analysis/pme3d.py",
    "tests/test_pme3d.py",
)


def is_public(path: str) -> bool:
    """Whether the file at `path` (relative to the repository root, with `/`) is published."""
    path = path.replace("\\", "/").removeprefix("./")
    if path == "CLAUDE.md" or path.endswith("/CLAUDE.md"):
        return False
    if path in PRIVATE_FILES or path.startswith(PRIVATE_FOLDERS):
        return False
    if path.startswith("studies/"):
        return path.startswith(PUBLIC_STUDY_FOLDERS) or path in PUBLIC_STUDY_FILES
    return True
