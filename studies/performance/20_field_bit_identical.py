"""Issue #91: bit-identity of the field on real datasets -- the charge state ratio on threads, and the
whole measurement, the course and the map in one pass (`compute_field_maps`) -- against the frozen
code before #91 (`tests/frozen_field.py`), with `np.array_equal` (NaN equal to NaN) and dtypes for
every array of every `ChargeStateRatio`, and the edges.

Per dataset, the first pair `charge_state_pairs` finds, as the field worker computes it:
- all events, no background: whole measurement, course (20), detector map (8 mm) in one pass, on
  8 threads with the groups kept and on 1 thread with the groups computed again; the top view and
  a side view at 37 deg (5 nm) each with whole measurement and course, 8 threads
- multiples only, with the default sidebands (own width, gap 0.3 Da): whole measurement, course and
  detector map in one pass, 8 threads, groups kept

Point 5 (`others`): the composition's three functions, `ratio_over_events` of the multiplicity
statistics and of the PME-vs-voltage profile (200 bins), against their frozen code.

Usage: uv run python 20_field_bit_identical.py [dataset keys] [--others-only]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from common import DATASETS, free_gib, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import frozen_field as F

from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.field import (
    compute_field_maps,
    field_map_plan,
    field_projection_map_plan,
)
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.app._field_compute import (
    _EventKeep,
    _MaskedDetector,
    pair_background,
)
from lime_apt.app._settings_common import isolate_settings
from lime_apt.core.projection import Projection

isolate_settings()  # no view setting reaches the user's store
KEYS = [a for a in sys.argv[1:] if a in DATASETS] or list(DATASETS)
failures = []


def equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return a == b or (np.isnan(a) and np.isnan(b))


def compare(name, new, old):
    """`new` a planned map after `compute_field_maps`, `old` the frozen function's map."""
    bad = [f for f in old.result.__dataclass_fields__ if not equal(getattr(new.layout.result, f), getattr(old.result, f))]
    bad += [e for e in ("x_edges", "y_edges", "h_edges", "v_edges") if hasattr(old, e) and not equal(getattr(new.layout, e), getattr(old, e))]
    print(f"  {'OK  ' if not bad else 'DIFF'} {name}{'' if not bad else ': ' + ', '.join(bad)}", flush=True)
    if bad:
        failures.append(name)


def timed(label, function):
    t = time.perf_counter()
    result = function()
    print(f"    ({label}: {time.perf_counter() - t:.1f} s)", flush=True)
    return result


def run(dataset):
    epos, ranges = load_dataset(dataset)
    pair = charge_state_pairs(ranges)[0]
    n = int(epos.m_n.size)
    m_n, event = epos.m_n, epos.event
    print(f"{dataset['label']}: {n} ions, pair {pair.element} {pair.n_low}+/{pair.n_low + 1}+, free {free_gib():.1f} GiB", flush=True)

    def detector_triple(keep):
        zero = _MaskedDetector(None, keep, n)
        det_x, det_y = _MaskedDetector(epos.det_x, keep, n), _MaskedDetector(epos.det_y, keep, n)
        return [
            ("whole measurement", field_map_plan(event, zero, zero, 1000.0, 1, 0), (zero, zero, 1000.0, 1, 0)),
            ("course 20", field_map_plan(event, zero, zero, 1000.0, 20, 100), (zero, zero, 1000.0, 20, 100)),
            ("detector 8 mm", field_map_plan(event, det_x, det_y, 8.0, 1, 100), (det_x, det_y, 8.0, 1, 100)),
        ]

    def check_triple(label, keep, background, n_threads, keep_groups):
        planned = detector_triple(keep)
        timed(f"new, {n_threads} thread(s)", lambda: compute_field_maps(
            m_n, event, ranges, pair, [p for _, p, _ in planned], background=background,
            n_threads=n_threads, keep_groups=keep_groups))  # fmt: skip
        for name, p, args in planned:
            old = timed("frozen", lambda a=args: F.field_map(m_n, event, a[0], a[1], ranges, pair, *a[2:], background=background))
            compare(f"{label}: {name}", p, old)

    check_triple("all, no background, 8 threads, groups kept", None, None, 8, True)
    check_triple("all, no background, 1 thread, groups computed again", None, None, 1, False)
    multiples = _EventKeep(epos, "multiples", None)
    check_triple("multiples, sidebands, 8 threads", multiples, pair_background(pair, (0.0, 0.3, 0.0, 0.3)), 8, None)

    for projection in (Projection("top"), Projection("side", 37.0)):
        edges = projection_edges(epos.x, epos.y, epos.z, 5.0, projection)
        planned = field_projection_map_plan(event, epos.x, epos.y, epos.z, projection, 5.0, 100, edges=edges)
        zero = _MaskedDetector(None, None, n)
        whole = field_map_plan(event, zero, zero, 1000.0, 1, 0)
        course = field_map_plan(event, zero, zero, 1000.0, 20, 100)
        timed("new, 8 threads", lambda p=planned, w=whole, c=course: compute_field_maps(
            m_n, event, ranges, pair, [w, c, p], n_threads=8))  # fmt: skip
        old = timed("frozen", lambda p=projection, e=edges: F.field_projection_map(
            m_n, event, epos.x, epos.y, epos.z, ranges, pair, p, 5.0, 100, edges=e))  # fmt: skip
        compare(f"{projection.describe()}, 5 nm, with whole measurement and course", planned, old)


def others(dataset):
    """Point 5: the other users of the error over events, as the views call them."""
    import dataclasses

    from lime_apt.analysis.composition import (
        atomic_composition,
        mean_fragment_size,
        molecular_ion_fraction,
    )
    from lime_apt.analysis.event_ratio import histogram_bin_index, ratio_over_events
    from lime_apt.analysis.multiplicity import multiplicity_statistics
    from lime_apt.io.rrng import assign_species

    epos, ranges = load_dataset(dataset)
    species = assign_species(epos.m_n, ranges, on_overlap="mark")
    event, mult = epos.event, epos.mult
    v = np.asarray(epos.v_dc, dtype=np.float64)
    bins = histogram_bin_index(v, np.linspace(v.min(), v.max(), 201))
    cases = [
        ("molecular_ion_fraction", lambda: molecular_ion_fraction(species, ranges.n_atoms, event=event),
         lambda: F.molecular_ion_fraction(species, ranges.n_atoms, event=event)),
        ("mean_fragment_size", lambda: mean_fragment_size(species, ranges.n_atoms, event=event),
         lambda: F.mean_fragment_size(species, ranges.n_atoms, event=event)),
        ("atomic_composition", lambda: atomic_composition(species, ranges.species_composition, event=event),
         lambda: F.atomic_composition(species, ranges.species_composition, event=event)),
        ("ratio_over_events (PME, multiplicity statistics)", lambda: ratio_over_events(event, mult > 1),
         lambda: F.ratio_over_events(event, mult > 1)),
        ("ratio_over_events (PME vs. voltage, 200 bins)", lambda: ratio_over_events(event, mult > 1, bin_index=bins, n_bins=200),
         lambda: F.ratio_over_events(event, mult > 1, bin_index=bins, n_bins=200)),
    ]  # fmt: skip
    for name, new_f, old_f in cases:
        new = timed("new", new_f)
        old = timed("frozen", old_f)
        bad = [f.name for f in dataclasses.fields(old) if not equal(getattr(new, f.name), getattr(old, f.name))]
        print(f"  {'OK  ' if not bad else 'DIFF'} {dataset['label']}: {name}{'' if not bad else ': ' + ', '.join(bad)}", flush=True)
        if bad:
            failures.append(name)
    stats = timed("new", lambda: multiplicity_statistics(mult, event))
    print(f"  (multiplicity_statistics pme_err {stats.pme_err!r})", flush=True)


def main():
    for key in KEYS:
        if "--others-only" not in sys.argv:
            run(DATASETS[key])
        others(DATASETS[key])
    if failures:
        raise SystemExit(f"not bit-identical: {failures}")
    print("all bit-identical", flush=True)


if __name__ == "__main__":
    main()
