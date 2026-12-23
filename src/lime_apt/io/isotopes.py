"""Naturally occurring isotopes of the elements (issue #47).

Read from NIST's "Atomic Weights and Isotopic Compositions for All Elements", shipped unchanged in
`lime_apt/tables/nist/isotopic_compositions.txt` (source in `SOURCE.md` next to it). An isotope
counts as naturally occurring when its isotopic composition is given and greater than zero; that
includes a few with half-lives far beyond the age of the earth that occur naturally (e.g. Te-128,
Te-130, Bi-209), which matters here, since they show up in mass spectra like stable ones.
Hydrogen's isotopes are written `D` and `T` in the source and are read as H.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from importlib import resources

ISOTOPE_FILE = ("tables", "nist", "isotopic_compositions.txt")

_SYMBOL_ALIASES = {"D": "H", "T": "H"}
_UNCERTAINTY = re.compile(r"\(\d+#?\)$")


@dataclass(frozen=True)
class Isotope:
    """One naturally occurring isotope: element symbol, mass number, relative atomic mass (Da)
    and natural abundance (fraction of the element's atoms)."""

    element: str
    mass_number: int
    mass: float
    abundance: float


def _number(text: str) -> float | None:
    """A NIST value such as `26.98153841(11)` or `0.999885(70)` without its uncertainty; None
    for an empty field (nothing or `&nbsp;`)."""
    text = text.replace("&nbsp;", "").strip()
    if not text:
        return None
    return float(_UNCERTAINTY.sub("", text))


@cache
def natural_isotopes() -> dict[str, tuple[Isotope, ...]]:
    """Naturally occurring isotopes by element symbol, each element's isotopes by mass number."""
    text = resources.files("lime_apt").joinpath(*ISOTOPE_FILE).read_text(encoding="ascii")
    found: dict[str, list[Isotope]] = {}
    for record in text.strip().split("\n\n"):
        fields = dict(line.split(" = ", 1) for line in record.splitlines() if " = " in line)
        abundance = _number(fields.get("Isotopic Composition", ""))
        if abundance is None or abundance <= 0:
            continue
        symbol = fields["Atomic Symbol"].strip()
        element = _SYMBOL_ALIASES.get(symbol, symbol)
        mass = _number(fields["Relative Atomic Mass"])
        found.setdefault(element, []).append(
            Isotope(element=element, mass_number=int(fields["Mass Number"]), mass=mass, abundance=abundance)
        )
    return {element: tuple(sorted(isotopes, key=lambda i: i.mass_number)) for element, isotopes in found.items()}
