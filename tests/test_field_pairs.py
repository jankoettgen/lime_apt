"""The charge state ratios of several pairs in one pass over the ions (issue #125,
`charge_state_ratios_for_pairs`): on a synthetic dataset with three pairs in its range file -- Al
++/+, Al +++/++ (sharing the Al2+ range) and Si ++/+ on two isotopes -- each pair's ratios are bit for
bit those of the pair alone, in every binning, on one thread or several. The dataset is also that of
the meta analysis tests of every pair (`tests/test_compare_pairs.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.analysis.charge_states import (
    charge_state_pairs,
    range_charge_states,
    restrict_pair,
    suggested_isotopes,
)
from lime_apt.analysis.field import (
    charge_state_ratio,
    charge_state_ratios,
    charge_state_ratios_for_pairs,
)
from lime_apt.io.epos import EposData
from lime_apt.io.rrng import read_rrng

PAIRS_RRNG = """[Ions]
Number=3
Ion1=Al
Ion2=O
Ion3=Si
[Ranges]
Number=8
Range1=8.9000 9.1000 Vol:0.01661 Al:1 Color:FF0000
Range2=13.3000 13.7000 Vol:0.01661 Al:1 Color:FF0000
Range3=26.5000 27.5000 Vol:0.01661 Al:1 Color:FF0000
Range4=42.5000 43.5000 Vol:0.02000 Al:1 O:1 Color:00FF00
Range5=13.9000 14.1000 Vol:0.02000 Si:1 Color:0000FF
Range6=14.4000 14.6000 Vol:0.02000 Si:1 Color:0000FF
Range7=27.8000 28.2000 Vol:0.02000 Si:1 Color:0000FF
Range8=28.8000 29.2000 Vol:0.02000 Si:1 Color:0000FF
"""

# Events as lists of masses, per pixel (A: x < 10.5 nm, B: x >= 10.5 nm)
PIXEL_A = ([[27.0]] * 300 + [[13.5]] * 30 + [[9.0]] * 5 + [[27.0, 43.0]] * 20 + [[28.0]] * 150 + [[29.0]] * 20
           + [[14.0]] * 40 + [[14.5]] * 6 + [[28.0, 14.0]] * 10 + [[100.0]] * 50)  # fmt: skip
PIXEL_B = ([[27.0]] * 200 + [[13.5]] * 60 + [[9.0]] * 12 + [[27.0, 27.0, 43.0]] * 40 + [[28.0]] * 120 + [[29.0]] * 15
           + [[14.0]] * 60 + [[14.5]] * 9)  # fmt: skip

KEYS = ("Al:1", "Al:2", "Si:1")


def pairs_dataset(seed: int = 0, extra_si_high: int = 0) -> EposData:
    """`EposData` of the two pixels, events in random order; `extra_si_high` more Si2+ single events
    in pixel B (another Si field there)."""
    rng = np.random.default_rng(seed)
    events = [(0, e) for e in PIXEL_A] + [(1, e) for e in PIXEL_B] + [(1, [14.0])] * extra_si_high
    order = rng.permutation(len(events))
    x, y, z, m_n, mult, event = [], [], [], [], [], []
    for k, index in enumerate(order):
        pixel, masses = events[index]
        for m in masses:
            x.append(rng.uniform(0.5, 9.5) if pixel == 0 else rng.uniform(11.0, 19.5))
            y.append(rng.uniform(1.0, 9.0))
            z.append(rng.uniform(0.0, 50.0))
            m_n.append(m)
            mult.append(len(masses))
            event.append(k)
    first_a = next(i for i, xi in enumerate(x) if xi < 10.0)
    x[first_a] = 0.5  # the grid starts here
    f32 = np.float32
    n = len(x)
    return EposData(
        x=np.asarray(x, f32), y=np.asarray(y, f32), z=np.asarray(z, f32), m_n=np.asarray(m_n, f32),
        tof=np.zeros(n, f32), v_dc=np.zeros(n, f32), v_pulse=np.zeros(n, f32),
        det_x=np.zeros(n, f32), det_y=np.zeros(n, f32), pslep=np.zeros(n, np.uint32), ipp=np.zeros(n, np.uint32),
        mult=np.asarray(mult, np.uint8), event=np.asarray(event, np.int32),
    )  # fmt: skip


@pytest.fixture
def ranges(tmp_path):
    path = tmp_path / "pairs.rrng"
    path.write_text(PAIRS_RRNG)
    return read_rrng(path)


ARRAY_FIELDS = ("high", "low", "valid", "bound", "csr", "csr_err", "csr_err_poisson", "field", "field_err",
                "field_err_poisson", "n_events", "csr_upper", "field_upper")  # fmt: skip


def _same(a, b) -> bool:
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


@pytest.mark.parametrize("n_threads", [1, 3])
def test_all_pairs_in_one_pass_are_bit_for_bit_each_pair_alone(ranges, n_threads):
    data = pairs_dataset()
    states = {s.range_index: s for s in range_charge_states(ranges)}
    pairs = [restrict_pair(p, states, suggested_isotopes(p, states)) for p in charge_state_pairs(ranges)]
    assert [(p.element, p.n_low, p.isotopes) for p in pairs] == [("Al", 1, (27,)), ("Al", 2, (27,)), ("Si", 1, (28, 29))]
    bins = (lambda start, stop: (np.asarray(data.x[start:stop]) >= 10.5).astype(np.int64), 2, 0)
    binnings = [(None, 1, 0), bins]
    together = charge_state_ratios_for_pairs(data.m_n, data.event, ranges, pairs, binnings, n_threads=n_threads)
    for pair, results in zip(pairs, together, strict=True):
        alone = charge_state_ratios(data.m_n, data.event, ranges, pair, binnings, n_threads=1)
        single = charge_state_ratio(data.m_n, data.event, ranges, pair, min_counts=0)
        for a, b in zip(results, alone, strict=True):
            for name in ARRAY_FIELDS:
                assert _same(getattr(a, name), getattr(b, name)), (pair.element, pair.n_low, name)
        for name in ARRAY_FIELDS:
            assert _same(getattr(results[0], name), getattr(single, name)), name
