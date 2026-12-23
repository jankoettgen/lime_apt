"""Name filters of the file dialogs (issue #150).

Qt name filters are case-sensitive on Linux (`*.epos` hides `A.EPOS`), while Windows matches file
names case-insensitively. CAMECA software often writes upper-case extensions. A filter built here
names the extension in lower case, upper case and capitalised (`*.epos *.EPOS *.Epos`), readable in
the dialog, and every open dialog also offers "All files (*)" for any other spelling.

Saving keeps the lower-case default extension (callers set it with `Path.with_suffix`).
Reading never decides by the extension of a file name: the readers look at the content.
"""

from __future__ import annotations

ALL_FILES = "All files (*)"


def extension_patterns(suffix: str) -> str:
    """`.epos` -> `*.epos *.EPOS *.Epos`."""
    bare = suffix.lstrip(".")
    spellings = dict.fromkeys((bare.lower(), bare.upper(), bare.capitalize()))
    return " ".join(f"*.{s}" for s in spellings)


def save_filter(label: str, suffix: str) -> str:
    """One filter for a save dialog; the default extension stays lower case."""
    return f"{label} ({extension_patterns(suffix)})"


def open_filter(label: str, suffix: str) -> str:
    """The filter of an open dialog: the files of one kind in any spelling, then all files."""
    return f"{save_filter(label, suffix)};;{ALL_FILES}"


EPOS_FILES = open_filter("EPOS files", ".epos")
RRNG_FILES = open_filter("RRNG files", ".rrng")
RANGE_FILES = open_filter("Range files", ".rrng")
SESSION_FILES = open_filter("Meta analysis session", ".limecompare")
