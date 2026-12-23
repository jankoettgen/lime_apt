"""Accuracy of the signed distance on the grid against the exact distance to the triangles.

For a synthetic sphere and the two real datasets: the selected features' surface (marching cubes),
then, per seed, a sample of ions within the proxigram range (|d| <= max distance), and for each of
the three grid methods (`binary`, `gradient`, `mesh`, see `isosurface.SignedDistance`) the deviation
from the exact distance to the triangles (`isosurface.mesh_distance`; its sign from the `mesh` grid,
which only matters within a few hundredths of a nm of the surface). Reported in nm, in voxels and
in proxigram bins, overall and by distance from the surface; plus the run times.

    uv run python 03_distance.py [keys...]     (keys: synthetic, interface, diffuse)
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import isosurface as iso
import matplotlib.pyplot as plt
import numpy as np
import synth
from common import (
    ANALYSIS,
    DATASETS,
    counts_for,
    figure_path,
    load,
    output_dir,
    save_json,
)

SIGMA = 2.0
MARGIN = 4.0  # nm, to the specimen surface (02_valid_region)
METHODS = ["binary", "gradient", "mesh"]
RANGES = [(0, 1), (1, 3), (3, 10), (10, 20)]


def setup(key):
    """Ion arrays, pipeline result and the selected feature labels of one case."""
    if key == "synthetic":
        data = synth.sphere(seed=1)
        result = iso.run_pipeline(data.x, data.y, data.z, data.mult, data.event, bin_size=2.0,
                                  min_counts=ANALYSIS["min_counts"], sigma=SIGMA, level=0.6, min_voxels=ANALYSIS["min_voxels"])  # fmt: skip
        return (data.x, data.y, data.z), result, [result.features[0].label]
    dataset = DATASETS[key]
    data = load(dataset)
    result = iso.run_pipeline(None, None, None, None, None, bin_size=ANALYSIS["bin_size"], min_counts=ANALYSIS["min_counts"],
                              sigma=SIGMA, level=dataset["level"], side=dataset["side"], min_voxels=ANALYSIS["min_voxels"],
                              counts=counts_for(dataset), margin=MARGIN)  # fmt: skip
    selected = [result.features[0].label] if key == "interface" else [f.label for f in result.features]
    return (data.x, data.y, data.z), result, selected


def main():
    import sys

    keys = [a for a in sys.argv[1:]] or ["synthetic", "interface", "diffuse"]
    max_distance = ANALYSIS["proxigram_max_distance"]
    h = ANALYSIS["bin_size"]
    bin_width = ANALYSIS["proxigram_bin_width"]
    summary = {}
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), constrained_layout=True, squeeze=False)
    for ax, key in zip(axes[0], keys):
        print(key, flush=True)
        (x, y, z), result, selected = setup(key)
        mesh = result.mesh()
        sub = mesh.select(selected)
        distances, build = {}, {}
        for method in METHODS:
            t = time.perf_counter()
            distances[method] = result.signed_distance(selected, method, mesh=mesh)
            build[method] = time.perf_counter() - t
        print(f"  grid {result.grid.shape}, {len(selected)} feature(s), {sub.faces.shape[0]:,} triangles; "
              f"build s: " + ", ".join(f"{m} {build[m]:.2f}" for m in METHODS))  # fmt: skip
        rows = []
        all_dev = {m: [] for m in METHODS}
        all_exact = []
        all_valid, all_cut = [], []
        n = np.asarray(x).size
        for seed in ANALYSIS["seeds"]:
            rng = np.random.default_rng(seed)
            pick = np.sort(rng.choice(n, size=min(n, 20 * ANALYSIS["distance_sample"]), replace=False))
            px, py, pz = (np.asarray(v[pick], dtype=np.float64) for v in (x, y, z))
            d_mesh = distances["mesh"].at(px, py, pz)
            inside = np.isfinite(d_mesh) & (np.abs(d_mesh) <= max_distance)
            idx = np.nonzero(inside)[0][: ANALYSIS["distance_sample"]]
            points = np.stack([px[idx], py[idx], pz[idx]], axis=1)
            t = time.perf_counter()
            exact, _ = iso.mesh_distance(points, sub.vertices, sub.faces)
            t_exact = (time.perf_counter() - t) / idx.size
            exact = np.where(d_mesh[idx] >= 0, exact, -exact)
            all_exact.append(exact)
            row = {"seed": seed, "n": int(idx.size), "exact_us_per_ion": t_exact * 1e6}
            for method in METHODS:
                t = time.perf_counter()
                d = distances[method].at(*points.T)
                row[f"{method}_at_us_per_ion"] = (time.perf_counter() - t) / idx.size * 1e6
                dev = d - exact
                all_dev[method].append(dev)
                a = np.abs(dev)
                row[method] = {"median": np.median(a), "p95": np.quantile(a, 0.95), "p99": np.quantile(a, 0.99),
                               "max": a.max(), "mean": dev.mean(), "sign_flips": int(((d > 0) != (exact > 0)).sum())}  # fmt: skip
            row["cut_fraction"] = float(distances["gradient"].cut_at(*points.T).mean())
            all_valid.append(distances["gradient"].valid_at(*points.T))
            all_cut.append(distances["gradient"].cut_at(*points.T))
            rows.append(row)
        exact = np.concatenate(all_exact)
        print(f"  sample {exact.size:,} ions in {len(ANALYSIS['seeds'])} seeds; exact {np.mean([r['exact_us_per_ion'] for r in rows]):.1f} us/ion; "
              f"cut-edge fraction {np.mean([r['cut_fraction'] for r in rows]):.3f}")  # fmt: skip
        print("  method    |dev| nm: median   p95    p99    max   (max in voxels / in bins)  mean dev  spread of p95 over seeds  at() us/ion")
        table = {}
        for method in METHODS:
            dev = np.concatenate(all_dev[method])
            a = np.abs(dev)
            p95s = [r[method]["p95"] for r in rows]
            table[method] = {"median": np.median(a), "p95": np.quantile(a, 0.95), "p99": np.quantile(a, 0.99), "max": a.max(),
                             "mean": dev.mean(), "p95_seed_range": (min(p95s), max(p95s)),
                             "by_range": {f"{lo}-{hi}": {"p95": float(np.quantile(a[(np.abs(exact) >= lo) & (np.abs(exact) < hi)], 0.95)),
                                                          "mean": float(dev[(np.abs(exact) >= lo) & (np.abs(exact) < hi)].mean())}
                                          for lo, hi in RANGES if ((np.abs(exact) >= lo) & (np.abs(exact) < hi)).any()}}  # fmt: skip
            t = table[method]
            print(f"  {method:<9}          {t['median']:.3f}  {t['p95']:.3f}  {t['p99']:.3f}  {t['max']:.3f}  "
                  f"({t['max'] / h:.2f} / {t['max'] / bin_width:.2f})   {t['mean']:+.3f}    "
                  f"{t['p95_seed_range'][0]:.3f}-{t['p95_seed_range'][1]:.3f}     "
                  f"{np.mean([r[f'{method}_at_us_per_ion'] for r in rows]):.2f}")  # fmt: skip
            print("            p95 by |d| (nm): " + "  ".join(f"{k}: {v['p95']:.3f} (mean {v['mean']:+.3f})" for k, v in t["by_range"].items()))
        valid, cut = np.concatenate(all_valid), np.concatenate(all_cut)
        print(f"  ions in valid voxels {valid.mean():.3f}; of them with the nearest surface point at a cut edge {cut[valid].mean():.3f}")
        subsets = {"valid": valid, "valid, not cut": valid & ~cut, "invalid": ~valid, "valid, cut": valid & cut}
        for method in METHODS:
            a = np.abs(np.concatenate(all_dev[method]))
            parts = []
            for name, m in subsets.items():
                if m.any():
                    parts.append(f"{name}: p95 {np.quantile(a[m], 0.95):.3f} p99 {np.quantile(a[m], 0.99):.3f} max {a[m].max():.3f}")
                    table[method][f"subset {name}"] = {"p95": np.quantile(a[m], 0.95), "p99": np.quantile(a[m], 0.99), "max": a[m].max(), "n": int(m.sum())}
            print(f"  {method:<9} " + " | ".join(parts))
        summary[key] = {"rows": rows, "table": table, "build_seconds": build, "triangles": int(sub.faces.shape[0]),
                        "grid": result.grid.shape}  # fmt: skip
        for method, colour in zip(METHODS, ("C3", "C0", "C2")):
            dev = np.concatenate(all_dev[method])
            ax.hist(dev, bins=np.linspace(-1.2, 1.2, 121), histtype="step", color=colour, label=method, density=True)
        ax.axvline(-bin_width / 2, color="0.6", ls=":")
        ax.axvline(bin_width / 2, color="0.6", ls=":", label="half a proxigram bin")
        ax.set_yscale("log")
        ax.set_xlabel("grid distance - exact distance to the triangles (nm)")
        ax.set_title(f"{key}: {exact.size:,} ions, voxel {result.grid.bin_size:g} nm, sigma {SIGMA:g} nm"
                     + (f", margin {MARGIN:g} nm" if key != "synthetic" else ""), fontsize=9)
        ax.legend(fontsize=8)
    fig.savefig(figure_path("03_distance_deviation.png"), dpi=110)
    plt.close(fig)
    save_json(output_dir("distance") / "03_distance.json", summary)


if __name__ == "__main__":
    main()
