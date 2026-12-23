"""The meta analysis keeps the field of every charge state pair (issue #125).

On the synthetic dataset with three pairs of `tests/test_field_pairs.py` -- Al ++/+, Al +++/++
(sharing the Al2+ range) and Si ++/+ on two isotopes --: the extraction's field of every pair is bit
for bit what the field view's functions give for that pair alone (`field_map` over the whole
measurement, `field_projection_map` on the same grid); a custom isotope choice changes only its
pair; one pair can be computed again on its own (`extract_fields`).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_field_pairs import (
    KEYS,
    PAIRS_RRNG,
    pairs_dataset,
)

from lime_apt.analysis import compare
from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.field import field_map, field_projection_map
from lime_apt.core.projection import Projection
from lime_apt.io.rrng import read_rrng


@pytest.fixture
def ranges(tmp_path):
    path = tmp_path / "pairs.rrng"
    path.write_text(PAIRS_RRNG)
    return read_rrng(path)


SETTINGS = compare.ExtractionSettings(pixel_size=10.0)
ARRAY_FIELDS = ("high", "low", "valid", "bound", "csr", "csr_err", "csr_err_poisson", "field", "field_err",
                "field_err_poisson", "n_events", "csr_upper", "field_upper")  # fmt: skip


def _same(a, b) -> bool:
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def test_the_range_file_has_three_pairs(ranges):
    found = {compare.pair_key(p.element, p.n_low) for p in charge_state_pairs(ranges)}
    assert found == set(KEYS)


def test_extract_keeps_the_field_of_every_pair_as_the_field_view_computes_it(ranges):
    data = pairs_dataset()
    result = compare.extract(data, ranges, SETTINGS)
    assert set(result.fields) == set(KEYS)
    top = Projection()
    edges = (result.maps.h_edges, result.maps.v_edges)
    for key in KEYS:
        pair = compare.resolve_pair(ranges, compare.PairChoice(*compare.split_key(key)))
        kept = result.fields[key]
        assert kept.requested is None and tuple(kept.pair["isotopes"]) == pair.isotopes and kept.error is None
        whole = field_map(data.m_n, data.event, np.zeros(data.m_n.size), np.zeros(data.m_n.size), ranges, pair,
                          compare._ONE_BIN, 1, 0).result  # fmt: skip
        for name, value in (("field", whole.field[0]), ("field_err", whole.field_err[0]),
                            ("field_err_poisson", whole.field_err_poisson[0]), ("csr", whole.csr[0]),
                            ("csr_err", whole.csr_err[0]), ("csr_err_poisson", whole.csr_err_poisson[0]),
                            ("n_high", whole.high[0]), ("n_low", whole.low[0])):  # fmt: skip
            assert _same(kept.means[name], value), (key, name)
        local = field_projection_map(data.m_n, data.event, data.x, data.y, data.z, ranges, pair, top, 10.0, 0, edges=edges)
        for name, source in (("high", "high"), ("low", "low"), ("field", "field"), ("field_err", "field_err")):
            assert _same(getattr(kept, name), local.grid(getattr(local.result, source))), (key, name)
    assert result.fields["Al:1"].means["n_high"] == 90 and result.fields["Si:1"].means["n_low"] == 315  # by hand
    assert "field" not in result.means and "field" not in compare.LocalMaps.ARRAYS


def test_a_custom_isotope_choice_changes_only_its_pair_and_one_pair_can_be_computed_alone(ranges):
    data = pairs_dataset()
    proposed = compare.extract(data, ranges, SETTINGS)
    custom = compare.ExtractionSettings(pixel_size=10.0, isotopes=(("Si:1", (28,)),))
    result = compare.extract(data, ranges, custom)
    assert result.fields["Si:1"].requested == (28,) and result.fields["Si:1"].pair["isotopes"] == [28]
    assert result.fields["Si:1"].means["n_low"] == 280  # 28Si+ only
    for key in ("Al:1", "Al:2"):
        assert result.fields[key].means == proposed.fields[key].means
    edges = (proposed.maps.h_edges, proposed.maps.v_edges)
    alone = compare.extract_fields(data, ranges, custom, ["Si:1"], edges)
    assert set(alone) == {"Si:1"}
    for name in compare.PairField.ARRAYS:
        assert _same(getattr(alone["Si:1"], name), getattr(result.fields["Si:1"], name)), name
    assert alone["Si:1"].means == result.fields["Si:1"].means


def test_a_pair_left_without_ions_on_its_isotopes_fails_alone(ranges):
    data = pairs_dataset()
    result = compare.extract(data, ranges, compare.ExtractionSettings(pixel_size=10.0, isotopes=(("Si:1", (30,)),)))
    assert result.fields["Si:1"].error and "30" in result.fields["Si:1"].error
    assert np.isnan(compare.mean_value(result, {}, "field", "Si:1")[0])
    assert result.fields["Al:1"].error is None


def test_values_of_a_pair(ranges):
    data = pairs_dataset()
    result = compare.extract(data, ranges, SETTINGS)
    for key in KEYS:
        f = result.fields[key]
        assert compare.mean_value(result, {}, "field", key) == (f.means["field"], f.means["field_err"])
        assert compare.mean_value(result, {}, "csr", key) == (f.means["csr"], f.means["csr_err"])
    assert np.isnan(compare.mean_value(result, {}, "field")[0])  # which pair?
    assert np.isnan(compare.mean_value(result, {}, "field", "Fe:1")[0])  # not in this range file
    assert compare.mean_value(result, {}, "pme") == (result.means["pme"], result.means["pme_err"])
    minimum = compare.MinCounts(field=10)
    x, y = compare.local_points(result, "field", "pme", minimum, "Si:1")
    assert y.size == 2
    assert x.size == 2 and np.array_equal(x, result.fields["Si:1"].field.ravel())
    assert compare.quantity("field").per_pair and compare.quantity("csr").per_pair and not compare.quantity("pme").per_pair
