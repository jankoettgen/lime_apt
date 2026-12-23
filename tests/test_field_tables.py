"""The shipped tables of issue #47: Tegg et al.'s F(CSR) coefficients and NIST's isotopes."""

import hashlib
import re
from importlib import resources

import pytest

from lime_apt.io.field_coefficients import (
    COEFFICIENT_FILE,
    csr_coefficients_for,
    read_csr_coefficients,
)
from lime_apt.io.isotopes import ISOTOPE_FILE, natural_isotopes


def _sha256_in_source_note(table_dir: str) -> set[str]:
    note = resources.files("lime_apt").joinpath("tables", table_dir, "SOURCE.md").read_text(encoding="utf-8")
    return set(re.findall(r"`([0-9a-f]{64})`", note))


def test_the_coefficient_file_is_the_unchanged_supplementary_file():
    data = resources.files("lime_apt").joinpath(*COEFFICIENT_FILE).read_bytes()
    assert hashlib.sha256(data).hexdigest() in _sha256_in_source_note("tegg2024")


def test_the_isotope_file_is_the_one_described_in_its_source_note():
    data = resources.files("lime_apt").joinpath(*ISOTOPE_FILE).read_bytes()
    assert hashlib.sha256(data).hexdigest() in _sha256_in_source_note("nist")


def test_coefficients_are_read_as_written_and_graphite_is_carbon():
    rows = read_csr_coefficients()
    assert len(rows) == 153
    al = csr_coefficients_for("Al", 1)
    assert (al.a, al.b, al.csr, al.atomic_number) == (29.99, 0.2196, "++/+", 13)
    carbon = csr_coefficients_for("C", 1)
    assert carbon.source_name == "C (graphite)" and carbon.element == "C"
    assert csr_coefficients_for("Al", 2).csr == "+++/++"
    assert csr_coefficients_for("H", 1) is None  # not in the file
    assert all(re.fullmatch(r"[A-Z][a-z]?", r.element) for r in rows), "every element is a symbol"


@pytest.mark.parametrize(
    ("element", "mass_numbers"),
    [("Al", [27]), ("Ni", [58, 60, 61, 62, 64]), ("Sb", [121, 123]), ("Te", [120, 122, 123, 124, 125, 126, 128, 130])],
)
def test_natural_isotopes_of_the_study_elements(element, mass_numbers):
    isotopes = natural_isotopes()[element]
    assert [i.mass_number for i in isotopes] == mass_numbers
    assert abs(sum(i.abundance for i in isotopes) - 1) < 2e-3
    assert all(abs(i.mass - i.mass_number) < 0.1 for i in isotopes)


def test_hydrogen_isotopes_written_d_are_read_as_h_and_abundances_sum_to_one():
    table = natural_isotopes()
    assert [i.mass_number for i in table["H"]] == [1, 2] and "D" not in table and "T" not in table
    for element, isotopes in table.items():
        assert abs(sum(i.abundance for i in isotopes) - 1) < 2e-3, element
