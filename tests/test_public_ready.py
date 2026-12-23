"""The files to be published hold no local path and no dataset number (issue #145).

Checked are the tracked files that go into the public repository (`public_files.is_public`), zip
archives (`.limecompare`) member by member:

- no path into the developer's user folder;
- the folder of the local measurement scripts named only where the line says the script is outside
  the repository;
- none of the dataset numbers of the deny list of the local configuration (`config.local.toml`,
  `[user_guide] deny = [...]`, the entries that are numbers, with or without a leading `R`). That list
  is not committed, so that this test does not publish the numbers itself; without it, this check
  is skipped;
- none of the sample names of that list, other than as a chemical formula named in
  `[export] allow_formulas` of the same file (issue #146).
"""

from __future__ import annotations

import io
import re
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest
from public_files import REQUIRED_PUBLIC_FILES, is_public

ROOT = Path(__file__).resolve().parents[1]
LOCAL_CONFIG = ROOT / "config.local.toml"
# A path into the user folder, with `\`, `\\` or `/` (written so that this file does not hold one).
USER_FOLDER = re.compile(r"C:(?:\\\\|\\|/)Users(?:\\\\|\\|/)" + "Jan" + r"\b", re.IGNORECASE)
SCRIPT_FOLDER = re.compile(r"apt[_]test")
NEUTRAL = "outside the repository"
DATASET_NUMBER = re.compile(r"R?\d+", re.IGNORECASE)
# Not read as text: pictures, fonts, NumPy archives and the like.
BINARY = {".png", ".ico", ".icns", ".jpg", ".jpeg", ".gif", ".ttf", ".otf", ".npz", ".npy", ".pdf", ".svgz", ".exe", ".dll"}


def _published_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout: the list of tracked files was not found")
    return sorted(p for p in out.decode("utf-8").split("\0") if p and is_public(p) and (ROOT / p).is_file())


def _texts() -> list[tuple[str, str]]:
    """(name, text) of every published text file; a zip archive gives one entry per member."""
    texts = []
    for relative in _published_files():
        path = ROOT / relative
        if path.suffix.lower() in BINARY:
            continue
        data = path.read_bytes()
        if zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for member in archive.namelist():
                    try:
                        texts.append((f"{relative}:{member}", archive.read(member).decode("utf-8")))
                    except UnicodeDecodeError:
                        continue
            continue
        try:
            texts.append((relative, data.decode("utf-8-sig")))
        except UnicodeDecodeError:
            continue
    return texts


def _found(pattern: re.Pattern[str], allowed=lambda line: False) -> list[str]:
    hits = []
    for name, text in _texts():
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line) and not allowed(line):
                hits.append(f"{name}:{number}: {line.strip()[:120]}")
    return hits


def test_the_published_files_are_found():
    files = _published_files()
    assert "README.md" in files and "src/lime_apt/__init__.py" in files
    assert not [p for p in files if p.endswith("CLAUDE.md") or p.startswith(("tests/private/", "scripts/"))]
    assert "packaging/export_public.py" not in files


def test_every_required_file_is_tracked_and_published():
    """The export stops without one of them (issue #146)."""
    files = _published_files()
    assert [p for p in REQUIRED_PUBLIC_FILES if p not in files] == []


# The published text files that need their byte order mark, and why.
NEEDS_BOM = {
    "packaging/lime.iss": "has non-ASCII text, and Inno Setup reads a script without a BOM in the ANSI code page",
}
BOMS = (b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")


def test_no_published_text_file_starts_with_a_byte_order_mark():
    """A BOM at the start of `.gitattributes` switched off its first rule while git checked out a
    clone, so that a clone on Windows got CRLF line endings."""
    marked = {
        relative: (ROOT / relative).read_bytes()
        for relative in _published_files()
        if Path(relative).suffix.lower() not in BINARY and (ROOT / relative).read_bytes().startswith(BOMS)
    }
    assert sorted(set(marked) - set(NEEDS_BOM)) == []
    for relative in NEEDS_BOM:  # an exception that is no longer needed goes
        assert relative in marked and not marked[relative].isascii() and not marked[relative][3:].isascii(), relative


def test_no_published_file_holds_a_path_into_the_user_folder():
    hits = _found(USER_FOLDER)
    assert not hits, "\n".join(hits)


def test_the_local_script_folder_is_named_only_as_outside_the_repository():
    hits = _found(SCRIPT_FOLDER, allowed=lambda line: NEUTRAL in line)
    assert not hits, "\n".join(hits)


def _dataset_numbers() -> list[str]:
    if not LOCAL_CONFIG.is_file():
        pytest.skip(f"no deny list: {LOCAL_CONFIG.name} not found")
    deny = tomllib.loads(LOCAL_CONFIG.read_text(encoding="utf-8")).get("user_guide", {}).get("deny", [])
    numbers = [word for word in deny if DATASET_NUMBER.fullmatch(word)]
    if not numbers:
        pytest.skip(f"no dataset number in the deny list of {LOCAL_CONFIG.name} (not found)")
    return numbers


def test_no_published_file_names_a_dataset_number():
    """A number counts where it stands alone: not inside a longer number or a hash (letters or digits
    on either side)."""
    numbers = _dataset_numbers()
    pattern = re.compile(r"(?<![0-9A-Za-z])(?:" + "|".join(map(re.escape, numbers)) + r")(?![0-9A-Za-z])", re.IGNORECASE)
    hits = _found(pattern)
    assert not hits, f"{len(hits)} lines:\n" + "\n".join(hits[:200])


def _normalized(text: str) -> str:
    """Sub- and superscript digits as plain ones, so that "Sb₂Te₃" is found as "Sb2Te3"."""
    return text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789"))


def test_a_sample_name_is_published_only_as_a_chemical_formula():
    """The names of the deny list that are no numbers (samples) appear nowhere, in any case, with
    letters or digits on neither side (`_` counts as a side, so a name in `name_x` is found) --
    except a name of `[export] allow_formulas` in exactly that spelling: a chemical formula used as
    an example (`Bi2Te3`), not the label of a dataset in another case (`bi2te3`). The same rule as
    the export script's."""
    if not LOCAL_CONFIG.is_file():
        pytest.skip(f"no deny list: {LOCAL_CONFIG.name} not found")
    config = tomllib.loads(LOCAL_CONFIG.read_text(encoding="utf-8"))
    names = [w for w in config.get("user_guide", {}).get("deny", []) if not DATASET_NUMBER.fullmatch(w)]
    if not names:
        pytest.skip(f"no sample name in the deny list of {LOCAL_CONFIG.name}")
    formulas = set(config.get("export", {}).get("allow_formulas", []))
    pattern = re.compile(r"(?<![^\W_])(?:" + "|".join(re.escape(_normalized(n)) for n in names) + r")(?![^\W_])", re.IGNORECASE)
    hits = []
    for name, text in _texts():
        for number, line in enumerate(_normalized(text).splitlines(), start=1):
            if any(m.group(0) not in formulas for m in pattern.finditer(line)):
                hits.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not hits, f"{len(hits)} lines:\n" + "\n".join(hits[:200])


# Files whose job is to deal with the private instruction files themselves: the list of what is
# not published, the checks of that list and of the program's texts, the documentation reference
# check and the build specification that leaves them out of the setup.
NAMES_PRIVATE_FILES = {
    "tests/public_files.py",
    "tests/test_public_ready.py",
    "tests/test_ui_texts.py",
    "tests/test_docs_references.py",
    "packaging/lime.spec",
}
PRIVATE_NOTES = re.compile("CLAUDE", re.IGNORECASE)


def test_no_published_file_refers_to_the_private_instruction_files():
    """The files are not in the public repository: a reference to one points nowhere (issue #146).

    A rule is written out where it applies, or in "Code conventions" of CONTRIBUTING.md.
    """
    hits = []
    for name, text in _texts():
        if name in NAMES_PRIVATE_FILES:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if PRIVATE_NOTES.search(line):
                hits.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not hits, f"{len(hits)} reference(s):\n" + "\n".join(hits)
