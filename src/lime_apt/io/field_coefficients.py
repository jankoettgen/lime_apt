"""Coefficients of the field as a function of the charge state ratio (Tegg et al. 2024, issue #47).

`F(CSR)_parameters.csv` from the supplementary data of Tegg, Stephenson, Cairney, Microsc.
Microanal. 30 (2024) 466-475, doi:10.1093/mam/ozae047, is shipped unchanged in
`lime_apt/tables/tegg2024/` (source and license in `SOURCE.md` next to it). Each row gives a and b
of equation 14, F = a (1 - b / (CSR^0.3 + b + 0.256)) V/nm, for one element and one pair of charge
states n+1 / n (`lime_apt.analysis.field.field_from_csr`).

The element name `C (graphite)` is the only one that is not a chemical symbol; it is read as C.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from importlib import resources

COEFFICIENT_FILE = ("tables", "tegg2024", "F(CSR)_parameters.csv")

# Element names in the file that are not chemical symbols, and the symbol they stand for.
_ELEMENT_ALIASES = {"C (graphite)": "C"}


@dataclass(frozen=True)
class CsrCoefficients:
    """a (V/nm) and b of equation 14 for one element and the charge states `n_low + 1` / `n_low`.

    `element` is the chemical symbol; `source_name` the name as written in the file (e.g.
    `C (graphite)`); `csr` the ratio as written there (`++/+`, `+++/++`, `++++/+++`)."""

    atomic_number: int
    element: str
    source_name: str
    csr: str
    n_low: int
    a: float
    b: float


def read_csr_coefficients() -> list[CsrCoefficients]:
    """Every row of the shipped coefficient file, in file order."""
    text = resources.files("lime_apt").joinpath(*COEFFICIENT_FILE).read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    expected = ["Atomic number", "Element name", "CSR (string)", "CSR (lower n)", "a", "b"]
    if [h.strip() for h in header] != expected:
        raise ValueError(f"unexpected header in {'/'.join(COEFFICIENT_FILE)}: {header}")
    result = []
    for row in body:
        if not row:
            continue
        number, name, csr, n_low, a, b = (field.strip() for field in row)
        result.append(
            CsrCoefficients(
                atomic_number=int(number),
                element=_ELEMENT_ALIASES.get(name, name),
                source_name=name,
                csr=csr,
                n_low=int(n_low),
                a=float(a),
                b=float(b),
            )
        )
    return result


def csr_coefficients_for(element: str, n_low: int) -> CsrCoefficients | None:
    """The coefficients for `element` (chemical symbol) and charge states `n_low + 1` / `n_low`,
    or None if the file has none."""
    for row in read_csr_coefficients():
        if row.element == element and row.n_low == n_low:
            return row
    return None
