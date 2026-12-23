"""How many refinement passes the grid distance needs (`isosurface._refine_owners`): the distance after
0 to 16 passes against the exact distance to the triangles on a sample of ions in the proxigram range,
and the time per pass. Decides how the step-2 implementation bounds the refinement.

    uv run python 07_refine_passes.py [keys...]      (default: interface diffuse)
"""

from __future__ import annotations

import sys
import time

import isosurface as iso
import numpy as np
from common import ANALYSIS, DATASETS, counts_for, load, output_dir, save_json

PASSES = [0, 1, 2, 3, 4, 8, 16]


def main():
    keys = sys.argv[1:] or ["interface", "diffuse"]
    out = {}
    for key in keys:
        dataset = DATASETS[key]
        data = load(dataset)
        res = iso.run_pipeline(None, None, None, None, None, bin_size=ANALYSIS["bin_size"], min_counts=ANALYSIS["min_counts"],
                               sigma=2.0, level=dataset["level"], side=dataset["side"], min_voxels=ANALYSIS["min_voxels"],
                               counts=counts_for(dataset), margin=4.0)  # fmt: skip
        selected = [f.label for f in res.features]
        sub = res.mesh().select(selected)
        rng = np.random.default_rng(1)
        pick = np.sort(rng.choice(data.x.size, 200000, replace=False))
        points = np.stack([np.asarray(v[pick], dtype=np.float64) for v in (data.x, data.y, data.z)], axis=1)
        reference = None
        print(f"{dataset['label']}: grid {res.grid.shape}, {len(selected)} features")
        print("passes  used  time s   |grid - exact| nm: p95   p99    max    (valid ions within 20 nm)")
        rows = []
        for passes in PASSES:
            t = time.perf_counter()
            d = iso.SignedDistance.build(res.field, res.valid, res.level, res.grid, res.labels, selected, res.side,
                                         "gradient", refine_passes=passes)  # fmt: skip
            seconds = time.perf_counter() - t
            g = d.at(*points.T)
            if reference is None:
                keep = np.isfinite(g) & (np.abs(g) <= 20) & d.valid_at(*points.T)
                exact, _ = iso.mesh_distance(points[keep], sub.vertices, sub.faces)
                reference = keep
            dev = np.abs(np.abs(g[reference]) - exact)
            row = {"passes": passes, "used": d.passes, "seconds": seconds, "p95": np.quantile(dev, 0.95),
                   "p99": np.quantile(dev, 0.99), "max": dev.max()}  # fmt: skip
            rows.append(row)
            print(f"{passes:5d}  {d.passes:4d}  {seconds:6.2f}      {row['p95']:.3f}  {row['p99']:.3f}  {row['max']:.3f}")
        out[key] = rows
    save_json(output_dir("distance") / "07_refine_passes.json", out)


if __name__ == "__main__":
    main()
