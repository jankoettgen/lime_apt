"""Display names of ions: atom counts subscript, charge superscript (issue #100).

`Sb2Te3` with charge 3 is shown as `Sb₂Te₃³⁺`; charge 1 is a bare `⁺` (`Sb⁺`). These are the
Unicode characters U+2080..2089 (subscript digits), U+2070/B9/B2/B3/2074..2079 (superscript
digits) and U+207A/207B (superscript plus/minus). Carlito and Calibri (plot exports) and Segoe UI
(Windows screen font) have all of them; `tests/test_ion_names.py` checks that for the fonts the
application really uses.

This is the one place that builds such a name. It is for *display only*: data exports (CSV),
export metadata, logs, stored settings and cache keys keep the ASCII spelling (`Sb2Te3 3+`, the
species name as the range file writes it), so files stay machine-readable and old files and
settings stay valid. A species name that is not a composition of chemical elements (a free name
such as `Cluster1`) is shown unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

# Every character the display names can contain beyond ASCII; the font tests check these.
DISPLAY_CHARACTERS = "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"

_ELEMENTS = frozenset(
    ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"]
)
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def charge_suffix(charge: int) -> str:
    """The charge as superscript: `⁺`, `²⁺`, `³⁺`; `⁻`, `²⁻` for a negative one."""
    sign = "+" if charge > 0 else "-"
    return ("" if abs(charge) == 1 else str(abs(charge)).translate(SUPERSCRIPT)) + sign.translate(SUPERSCRIPT)


def formula(composition: Iterable[tuple[str, int]]) -> str:
    """`[("Sb", 2), ("Te", 3)]` as `Sb₂Te₃`; a count of 1 is not written."""
    return "".join(element + (str(count).translate(SUBSCRIPT) if count > 1 else "") for element, count in composition)


def species_name(name: str) -> str:
    """A species name as the range file writes it (`Sb2Te3`) with subscript counts (`Sb₂Te₃`).
    A name that is not a composition of chemical elements is returned unchanged."""
    position = 0
    parts: list[str] = []
    while position < len(name):
        found = _TOKEN.match(name, position)
        if found is None or found.group(1) not in _ELEMENTS:
            return name
        parts.append(found.group(1) + found.group(2).translate(SUBSCRIPT))
        position = found.end()
    return "".join(parts) if parts else name


_PLAIN_COUNT = re.compile("(?<=[A-Za-z])[₀-₉]+")
_PLAIN_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def plain_counts(text: str) -> str:
    """`text` with the subscript atom counts after element letters written as ordinary digits
    (`Sb₂Te₃` -> `Sb2Te3`): what a data export keeps of a species name that an axis shows in the
    display form. Charges are not touched (no axis carries one)."""
    return _PLAIN_COUNT.sub(lambda found: found.group().translate(_PLAIN_DIGITS), text)


def ion_name(composition_or_name: str | Iterable[tuple[str, int]], charge: int) -> str:
    """The ion of a species (its name, or a composition as `(element, count)` pairs) in `charge`:
    `Sb₂Te₃³⁺`, `Sb⁺`."""
    base = species_name(composition_or_name) if isinstance(composition_or_name, str) else formula(composition_or_name)
    return base + charge_suffix(charge)
