"""Issue #91, step 1: where the time of a field computation goes (before the change).

The field view computes, per ticked pair, `charge_state_ratio` three times on its first run -- the
whole measurement (one bin), the course (20 sections) and the map (detector 8 mm, or a top or side
view of 5 nm) -- each with the two passes of `ratio_over_event_blocks` over every block of ions.
This script runs those calls as the worker does (`_field_compute.FieldWorker`: all events, no
background, the first pair `charge_state_pairs` finds) and splits each into steps:

- assignment: `m_n` of the block read, `_range_index` (`assign_species`), the two `np.isin`
- bins: the bin function of the call (`bins(start, stop)`)
- groups: `_groups` (the (bin, event) groups of the block)
- counts: the per-bin sums of the first pass (`np.add.at`, `np.bincount` in `ratio_from_group_blocks`)
- error over events: the residuals of the second pass (`np.add.at`); the second pass's assignment,
  bins and groups are counted under their own steps (marked "pass 2")
- field model: `_derived` (thresholds, bound, CSR, log10, field)

Per step: wall time, CPU time (cores = CPU / wall) and the largest NumPy allocation peak within
one call of the step (`tracemalloc`, which NumPy reports to). Per whole call: wall time, mean and
peak cores, peak private bytes (external monitor, `common.Recorder`). The instrumented copy is
checked against the real `charge_state_ratio` (`np.array_equal`, NaN = NaN) and the real call is
timed as well.

Runs only with at least 12 GiB free and on mains power.

Usage: uv run python 19_field_steps.py [dataset keys]   (default: the last dataset of the configuration)
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from collections import defaultdict

import numpy as np
from common import (
    DATASETS,
    Recorder,
    free_gib,
    load_dataset,
    output_dir,
    print_steps,
    require_ac_power,
)

from lime_apt.analysis import field as F
from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.event_ratio import BinnedRatio, _groups
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.core.events import EVENT_BLOCK, event_blocks
from lime_apt.core.projection import Projection

MIN_FREE_GIB = 12.0
KEYS = [a for a in sys.argv[1:] if a in DATASETS] or [list(DATASETS)[-1]]


class Steps:
    """Accumulated wall time, CPU time and largest allocation peak per step."""

    def __init__(self):
        self.wall = defaultdict(float)
        self.cpu = defaultdict(float)
        self.peak = defaultdict(int)
        self.order: list[str] = []

    def run(self, name, function, *args):
        if name not in self.wall:
            self.order.append(name)
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        w, c = time.perf_counter(), time.process_time()
        result = function(*args)
        self.wall[name] += time.perf_counter() - w
        self.cpu[name] += time.process_time() - c
        self.peak[name] = max(self.peak[name], tracemalloc.get_traced_memory()[1] - base)
        return result

    def rows(self):
        return [
            {"step": n, "seconds": self.wall[n], "cpu_seconds": self.cpu[n], "alloc_peak_gib": self.peak[n] / 2**30}
            for n in self.order
        ]


def instrumented(m_n, event, ranges, pair, bins, n_bins, min_counts, steps: Steps) -> F.ChargeStateRatio:
    """`charge_state_ratio` without background, as of the commit before #91, with timed steps."""
    blocks = list(event_blocks(np.asarray(event), EVENT_BLOCK))
    high_ranges = np.asarray(pair.high_ranges, dtype=np.int64)
    low_ranges = np.asarray(pair.low_ranges, dtype=np.int64)

    def assign(start, stop):
        index = F._range_index(np.asarray(m_n[start:stop]), ranges)
        return np.isin(index, high_ranges).astype(np.float64), np.isin(index, low_ranges).astype(np.float64)

    def block_groups(start, stop, label):
        high, low = steps.run(f"assignment{label}", assign, start, stop)
        bin_index = None if bins is None else steps.run(f"bins{label}", lambda: np.asarray(bins(start, stop)))
        return steps.run(f"groups{label}", _groups, np.asarray(event[start:stop]), high, low, bin_index, n_bins)

    z_sum, n_sum, z_sq_sum = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    n_events = np.zeros(n_bins, dtype=np.intp)
    n_groups = 0

    def count(z_group, n_group, bin_group):
        nonlocal n_events
        np.add.at(z_sum, bin_group, z_group)
        np.add.at(n_sum, bin_group, n_group)
        np.add.at(z_sq_sum, bin_group, z_group**2)
        n_events += np.bincount(bin_group, minlength=n_bins)

    for start, stop in blocks:
        z_group, n_group, bin_group = block_groups(start, stop, "")
        steps.run("counts", count, z_group, n_group, bin_group)
        n_groups += bin_group.size
    if n_groups == 0:
        z_sum = n_sum = z_sq_sum = np.bincount(np.zeros(0, np.intp), weights=np.zeros(0), minlength=n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_sum > 0, z_sum / n_sum, np.nan)
        sum_sq = np.zeros(n_bins) if n_groups else z_sq_sum

        def residuals(z_group, n_group, bin_group):
            residual = z_group - ratio[bin_group] * n_group
            np.add.at(sum_sq, bin_group, residual**2)

        for start, stop in blocks:
            groups = block_groups(start, stop, " (pass 2)")
            steps.run("error over events", residuals, *groups)
        variance = n_events / (n_events - 1.0) * sum_sq / n_sum**2
    ratio_err = np.where((n_events >= 2) & (n_sum > 0), np.sqrt(variance), np.nan)
    counted = BinnedRatio(ratio, ratio_err, z_sum, np.sqrt(z_sq_sum), n_sum, n_events)
    return steps.run("field model", F._derived, pair, counted, min_counts, F.MIN_NUMERATOR, F.CONFIDENCE)


def same(a: F.ChargeStateRatio, b: F.ChargeStateRatio) -> bool:
    return all(
        np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)
        for name in a.__dataclass_fields__
        if isinstance(getattr(a, name), np.ndarray)
    )


def main():
    require_ac_power()
    free = free_gib()
    if free < MIN_FREE_GIB:
        raise SystemExit(f"only {free:.1f} GiB free, at least {MIN_FREE_GIB:g} GiB needed: not measured")
    print(f"free {free:.1f} GiB, mains power", flush=True)
    tracemalloc.start()
    for key in KEYS:
        measure(DATASETS[key], key)


def measure(dataset, key):
    out = output_dir(key)
    epos, ranges = load_dataset(dataset)
    pair = charge_state_pairs(ranges)[0]
    n = int(epos.m_n.size)
    print(f"{dataset['label']}: {n} ions; pair {pair.element} {pair.n_low}+/{pair.n_low + 1}+", flush=True)
    event = epos.event
    first, total = int(event[0]), int(event[-1]) - int(event[0]) + 1

    # the calls of the worker: whole measurement, course, detector map (8 mm), top view (5 nm)
    def one_bin_layout(sections):
        return F.FieldMap(np.array([0.0, 1000.0]), np.array([0.0, 1000.0]), sections, first, total)

    detector = F.FieldMap(
        F._detector_edges(epos.det_x, 8.0), F._detector_edges(epos.det_y, 8.0), 1, first, total
    )
    top = Projection("top")
    h_edges, v_edges = projection_edges(epos.x, epos.y, epos.z, 5.0, top)
    top_layout = F.ProjectionFieldMap(top, h_edges, v_edges)
    columns = top.columns(epos.x, epos.y, epos.z)
    zeros = {}

    def zero(start, stop):
        if (start, stop) not in zeros:
            zeros.clear()
            zeros[start, stop] = np.zeros(stop - start)
        return zeros[start, stop]

    whole, course = one_bin_layout(1), one_bin_layout(20)

    def whole_bins(s, e):
        return whole.ion_bin(zero(s, e), zero(s, e), event[s:e])

    def course_bins(s, e):
        return course.ion_bin(zero(s, e), zero(s, e), event[s:e])

    def detector_bins(s, e):
        x = np.array(epos.det_x[s:e], dtype=np.float64)
        return detector.ion_bin(x, np.array(epos.det_y[s:e], dtype=np.float64), event[s:e])

    def top_bins(s, e):
        return top_layout.ion_bin(*columns(s, e))

    calls = {
        "whole measurement": (whole_bins, 1, 0),
        "course (20)": (course_bins, 20, F.MIN_COUNTS),
        "detector 8 mm": (detector_bins, int(np.prod(detector.shape)), F.MIN_COUNTS),
        "top 5 nm": (top_bins, int(np.prod(top_layout.shape)), F.MIN_COUNTS),
    }
    recorder = Recorder(out, "19_field_steps")
    tables = {}
    for name, (bins, n_bins, min_counts) in calls.items():
        steps = Steps()
        with recorder.step("field", f"{name}: instrumented", n_bins=n_bins):
            mine = instrumented(epos.m_n, event, ranges, pair, bins, n_bins, min_counts, steps)
        tables[name] = steps.rows()
        with recorder.step("field", f"{name}: charge_state_ratio", n_bins=n_bins):
            real = F.charge_state_ratio(epos.m_n, event, ranges, pair, bins, n_bins, min_counts)
        print(f"{name}: instrumented copy {'equals' if same(mine, real) else 'DIFFERS FROM'} charge_state_ratio",
              flush=True)  # fmt: skip
    recorded = recorder.close()
    print_steps(recorded)
    lines = [f"# Field steps, {dataset['label']} ({n} ions), pair {pair.element} {pair.n_low}+/{pair.n_low + 1}+", ""]
    for name, rows in tables.items():
        total_s = sum(r["seconds"] for r in rows)
        lines += [f"## {name}", "", "| step | time (s) | share | cores | alloc peak (GiB) |", "|---|---|---|---|---|"]
        for r in rows:
            cores = r["cpu_seconds"] / r["seconds"] if r["seconds"] else float("nan")
            lines.append(f"| {r['step']} | {r['seconds']:.2f} | {r['seconds'] / total_s:.0%} | {cores:.2f} "
                         f"| {r['alloc_peak_gib']:.3f} |")  # fmt: skip
        lines.append(f"| sum | {total_s:.2f} | | | |")
        lines.append("")
    lines += ["## whole calls", "", "| call | time (s) | cores (peak) | private peak (GiB) | + (GiB) |", "|---|---|---|---|---|"]
    for s in recorded:
        lines.append(f"| {s['step']} | {s['seconds']:.2f} | {s['cores_mean']:.2f} ({s['cores_peak']:.2f}) "
                     f"| {s['private_peak_gib']:.2f} | {s['private_extra_gib']:.2f} |")  # fmt: skip
    text = "\n".join(lines)
    (out / "19_field_steps.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
