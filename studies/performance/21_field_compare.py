"""Issue #91: the field before and after, in one session: the frozen code before #91
(`tests/frozen_field.py`, one thread, every map its own two passes) against the new one (threads,
whole measurement, course and map in one pass), alternating, on mains power.

The calls the field worker makes for one pair (the first `charge_state_pairs` finds), all events,
no background, default settings:
- "first computation" (`repeats_default` runs): whole measurement, course (20 sections) and the
  detector map (8 mm) -- before three `field_map` calls, after one `compute_field_maps`
- one run each of a map alone, as when the whole measurement and the course are cached: the
  detector map (8 mm), the top view and a side view at 37 deg (5 nm)
- one run of the first computation with the top view

Per run: wall time, cores (CPU time / wall time, mean and peak over 200 ms) and peak private bytes
(external monitor, `common.Recorder`). The thread count LIME chooses is logged. Runs only with at
least 12 GiB free before the dataset is loaded (and 4 GiB before every run).

Usage: uv run python 21_field_compare.py [dataset keys]   (default: the last dataset of the configuration)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from common import (
    DATASETS,
    MEASURE,
    Recorder,
    free_gib,
    load_dataset,
    output_dir,
    require_ac_power,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import frozen_field as F

from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.field import (
    compute_field_maps,
    field_map_plan,
    field_projection_map_plan,
)
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.app._field_compute import _MaskedDetector
from lime_apt.app._settings_common import isolate_settings
from lime_apt.core.projection import Projection

logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(name)s: %(message)s")
MIN_FREE_GIB = 12.0  # before the dataset is loaded (its resident pages are not free memory then)
RUN_FREE_GIB = 4.0  # before every run
isolate_settings()  # no view setting reaches the user's store
KEYS = [a for a in sys.argv[1:] if a in DATASETS] or [list(DATASETS)[-1]]


def measure(dataset, key):
    out = output_dir(key)
    epos, ranges = load_dataset(dataset)
    pair = charge_state_pairs(ranges)[0]
    m_n, event, n = epos.m_n, epos.event, int(epos.m_n.size)
    zero = _MaskedDetector(None, None, n)
    det_x, det_y = _MaskedDetector(epos.det_x, None, n), _MaskedDetector(epos.det_y, None, n)
    views = {"top": Projection("top"), "side 37": Projection("side", 37.0)}
    edges = {name: projection_edges(epos.x, epos.y, epos.z, 5.0, p) for name, p in views.items()}
    print(f"{dataset['label']}: {n} ions, pair {pair.element} {pair.n_low}+/{pair.n_low + 1}+", flush=True)

    def old_parts():
        F.field_map(m_n, event, zero, zero, ranges, pair, 1000.0, 1, 0)
        F.field_map(m_n, event, zero, zero, ranges, pair, 1000.0, 20, 100)

    def old_map(name):
        if name == "detector":
            return F.field_map(m_n, event, det_x, det_y, ranges, pair, 8.0, 1, 100)
        return F.field_projection_map(m_n, event, epos.x, epos.y, epos.z, ranges, pair, views[name], 5.0, 100, edges=edges[name])

    def new_plans(name, parts):
        planned = []
        if parts:
            planned += [field_map_plan(event, zero, zero, 1000.0, 1, 0), field_map_plan(event, zero, zero, 1000.0, 20, 100)]
        if name == "detector":
            planned.append(field_map_plan(event, det_x, det_y, 8.0, 1, 100))
        else:
            planned.append(field_projection_map_plan(event, epos.x, epos.y, epos.z, views[name], 5.0, 100, edges=edges[name]))
        return planned

    def run_old(name, parts):
        if parts:
            old_parts()
        old_map(name)

    def run_new(name, parts):
        compute_field_maps(m_n, event, ranges, pair, new_plans(name, parts))

    cases = [("first computation, detector", "detector", True, MEASURE["repeats_default"])]
    cases += [(f"map only, {name}", name, False, 1) for name in ("detector", "top", "side 37")]
    cases += [("first computation, top", "top", True, 1)]
    recorder = Recorder(out, "21_field_compare")
    for label, name, parts, repeats in cases:
        for r in range(repeats):
            for code, function in (("before", run_old), ("after", run_new)):
                require_ac_power()
                free = free_gib()
                if free < RUN_FREE_GIB:
                    raise SystemExit(f"only {free:.1f} GiB free before '{label}' ({code}): stopped")
                print(f"{label} [{code}] run {r + 1}/{repeats}, free {free:.1f} GiB", flush=True)
                with recorder.step(code, label, run=r + 1, free_gib=round(free, 2)):
                    function(name, parts)
    steps = recorder.close()
    lines = ["| case | code | run | time (s) | cores (peak) | private peak (GiB) | + (GiB) |", "|---|---|---|---|---|---|---|"]
    for s in steps:
        lines.append(f"| {s['step']} | {s['view']} | {s['params']['run']} | {s['seconds']:.2f} | {s['cores_mean']:.2f} "
                     f"({s['cores_peak']:.2f}) | {s['private_peak_gib']:.2f} | {s['private_extra_gib']:.2f} |")  # fmt: skip
    lines += ["", "| case | before (s) | after (s) | factor |", "|---|---|---|---|"]
    for label, *_ in cases:
        before = [s["seconds"] for s in steps if s["step"] == label and s["view"] == "before"]
        after = [s["seconds"] for s in steps if s["step"] == label and s["view"] == "after"]

        def text(values):
            if len(values) == 1:
                return f"{values[0]:.2f}"
            return f"{np.median(values):.2f} [{min(values):.2f}–{max(values):.2f}]"

        lines.append(f"| {label} | {text(before)} | {text(after)} | {np.median(before) / np.median(after):.1f} |")
    text_out = "\n".join(lines)
    (out / "21_field_compare.md").write_text(text_out, encoding="utf-8")
    print(text_out, flush=True)


def main():
    require_ac_power()
    free = free_gib()
    if free < MIN_FREE_GIB:
        raise SystemExit(f"only {free:.1f} GiB free, at least {MIN_FREE_GIB:g} GiB needed: not measured")
    print(f"free {free:.1f} GiB before loading, mains power", flush=True)
    for key in KEYS:
        measure(DATASETS[key], key)


if __name__ == "__main__":
    main()
