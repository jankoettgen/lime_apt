"""Every reference to a file under `docs/` points to a file that exists.

The documentation files were renamed when they were translated to English (issue #24); this test
keeps the references in the package, the tests, the README, the CHANGELOG, the CLAUDE.md files and
the documents themselves from pointing to a file that is not there, whatever the next rename is.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OLD_NAMES = ("Methoden_doku", "EPOSA_Funktionsinventar", "Volumendarstellung", "offene_fragen")
# `docs/name.ext`, with a name of letters, digits, `_`, `-` and `.`; a path in prose ends at the extension
REFERENCE = re.compile(r"docs/([A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*\.(?:md|png|csv|txt))")


def _text_files():
    for folder in ("src", "tests", "docs"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix in (".py", ".md") and "__pycache__" not in path.parts:
                yield path
    yield ROOT / "README.md"
    yield ROOT / "CHANGELOG.md"
    for path in sorted(ROOT.rglob("CLAUDE.md")):
        if ".venv" not in path.parts:
            yield path


def test_no_reference_points_to_a_file_in_docs_that_does_not_exist():
    own_name = Path(__file__).name
    missing = []
    for path in _text_files():
        # public_files.py names the documents that stay private, to leave them out: in the public
        # repository they are not there (issue #146).
        if path.name in (own_name, "public_files.py"):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in REFERENCE.findall(line):
                if not (DOCS / name).is_file():
                    missing.append(f"{path.relative_to(ROOT)}:{number}: docs/{name}")
    assert not missing, "references to files that do not exist:\n" + "\n".join(missing)


def test_the_old_german_file_names_appear_nowhere():
    own_name = Path(__file__).name
    found = []
    for path in _text_files():
        if path.name in (own_name, "CHANGELOG.md"):  # the changelog says what was renamed
            continue
        text = path.read_text(encoding="utf-8")
        found += [f"{path.relative_to(ROOT)}: {old}" for old in OLD_NAMES if old in text]
    assert not found, "old file names still mentioned:\n" + "\n".join(found)


def test_a_published_file_refers_only_to_published_files_in_docs():
    """Issue #146: the public repository holds only the files `public_files.is_public` marks. A
    reference from one of them to a document that stays private (the legacy application's function
    inventory) points nowhere there, although the document exists here. `public_files.py` names the
    private documents to leave them out, and is not checked."""
    from public_files import is_public

    private = []
    for path in _text_files():
        relative = path.relative_to(ROOT).as_posix()
        if not is_public(relative) or relative == "tests/public_files.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in REFERENCE.findall(line):
                if not is_public(f"docs/{name}"):
                    private.append(f"{relative}:{number}: docs/{name}")
    assert not private, "published files referring to documents that are not published:\n" + "\n".join(private)
