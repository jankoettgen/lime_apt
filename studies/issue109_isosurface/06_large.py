"""Run time and memory of every step of the isosurface mode on the largest dataset (about 120 million
ions), at 2 nm voxels (the view's default) and 1 nm voxels.

Steps as a worker would run them: read, count the voxels, field (margin and smoothing), features,
marching cubes, signed distance on the grid, proxigram over all ions; plus the exact distance to the
triangles on a sample (time per ion, to judge it for all ions) and the size of the exported mesh
(PLY) and proxigram (CSV). Free physical memory is logged before and after every step.

    uv run python 06_large.py [key]      (default: large)
"""

from __future__ import annotations

import sys
import time

import isosurface as iso
import numpy as np
from common import (
    ANALYSIS,
    DATASETS,
    Recorder,
    free_gib,
    load,
    output_dir,
    private_gib,
    save_json,
)

from lime_apt.analysis.multiplicity import multiplicity_counts

SIGMA = 2.0
MARGIN = 4.0


def run(data, dataset, bin_size, rec, out_dir):
    level, side = dataset["level"], dataset["side"]
    tag = f"{bin_size:g} nm"
    with rec.step(f"[{tag}] counts", ions=int(data.x.size)):
        counts = multiplicity_counts(data.x, data.y, data.z, data.mult, bin_size)
    # The minimum occupancy scaled with the voxel volume (30 ions at 2 nm: 4 at 1 nm); with 30 at 1 nm
    # no voxel of this dataset is valid.
    min_counts = max(1, round(ANALYSIS["min_counts"] * (bin_size / ANALYSIS["bin_size"]) ** 3))
    with rec.step(f"[{tag}] field, margin, smoothing, features", voxels=int(counts.count_volume.size), min_counts=min_counts):
        res = iso.run_pipeline(None, None, None, None, None, bin_size=bin_size, min_counts=min_counts, sigma=SIGMA,
                               level=level, side=side, min_voxels=ANALYSIS["min_voxels"], counts=counts, margin=MARGIN)  # fmt: skip
    kept = [f.label for f in res.features]
    print(f"  grid {res.grid.shape} = {res.field.size:,} voxels, valid {res.valid.sum():,}; {len(kept)} features >= "
          f"{ANALYSIS['min_voxels']} voxels, {sum(f.touches_edge for f in res.features)} touching the edge")  # fmt: skip
    with rec.step(f"[{tag}] marching cubes"):
        mesh = res.mesh()
    print(f"  mesh: {mesh.vertices.shape[0]:,} vertices, {mesh.faces.shape[0]:,} triangles")
    with rec.step(f"[{tag}] signed distance, largest feature"):
        d_one = res.signed_distance([kept[0]], "gradient")
    print(f"  refinement passes used: {d_one.passes}")
    with rec.step(f"[{tag}] signed distance, all features"):
        d_all = res.signed_distance(kept, "gradient")
    print(f"  refinement passes used: {d_all.passes}, band voxels {d_all.band.size:,}")
    w, r = ANALYSIS["proxigram_bin_width"], ANALYSIS["proxigram_max_distance"]
    edges = -r + np.arange(int(np.ceil(2 * r / w)) + 1) * w
    with rec.step(f"[{tag}] proxigram, all ions, all features"):
        p = iso.proxigram(res, kept, data.x, data.y, data.z, data.mult, data.event, edges, distance=d_all)
    print(f"  proxigram: {int(p.n_ions.sum()):,} ions in +-{r:g} nm")
    rng = np.random.default_rng(1)
    pick = np.sort(rng.choice(data.x.size, 20000, replace=False))
    points = np.stack([np.asarray(v[pick], dtype=np.float64) for v in (data.x, data.y, data.z)], axis=1)
    sub = mesh.select(kept)
    t = time.perf_counter()
    iso.mesh_distance(points, sub.vertices, sub.faces)
    per_ion = (time.perf_counter() - t) / points.shape[0]
    print(f"  exact distance to the triangles: {per_ion * 1e6:.1f} us per ion (single call, all cores) -> "
          f"{per_ion * data.x.size / 60:.0f} min for all ions")  # fmt: skip
    path = out_dir / f"surface_{bin_size:g}nm.ply"
    with rec.step(f"[{tag}] write PLY"):
        iso.write_ply(path, mesh)
    csv = out_dir / f"proxigram_{bin_size:g}nm.csv"
    centres = (edges[:-1] + edges[1:]) / 2
    np.savetxt(csv, np.column_stack([centres, p.fraction, p.fraction_err, p.n_ions]), delimiter=",",
               header="distance_nm,pme,pme_err,n_ions", comments="")  # fmt: skip
    return {"bin_size": bin_size, "grid": res.grid.shape, "voxels": int(res.field.size), "valid": int(res.valid.sum()),
            "features": len(kept), "vertices": int(mesh.vertices.shape[0]), "triangles": int(mesh.faces.shape[0]),
            "passes_one": d_one.passes, "passes_all": d_all.passes, "exact_us_per_ion": per_ion * 1e6,
            "ply_bytes": path.stat().st_size, "csv_bytes": csv.stat().st_size, "ions_in_range": int(p.n_ions.sum())}  # fmt: skip


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "large"
    dataset = DATASETS[key]
    out_dir = output_dir(key)
    rec = Recorder()
    print(f"{dataset['label']}: free memory {free_gib():.1f} GiB, private {private_gib():.2f} GiB at the start")
    with rec.step("read (memory-mapped)"):
        data = load(dataset)
    summary = []
    for bin_size in (2.0, 1.0):
        summary.append(run(data, dataset, bin_size, rec, out_dir))
    save_json(out_dir / "06_large.json", {"summary": summary, "steps": rec.steps})
    print("\nsummary:", summary)


if __name__ == "__main__":
    main()
