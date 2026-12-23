"""Features of the diffuse dataset: how their number and shape depend on the smoothing, the minimum
size, the connectivity and the threshold; a 3D view; and the proxigram per feature.

Number: features at or above the threshold (all, and at least `min_voxels`), the share touching
the edge of the valid region. Shape: per smoothing, the voxels of all features kept, compared with
those at the next smoothing (Jaccard index: shared voxels over voxels in either), and the surface
area and volume of the largest feature. Connectivity: features with 26- against 6-connectivity.

    uv run python 05_features.py [key]      (default: diffuse)
"""

from __future__ import annotations

import sys
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import isosurface as iso
import matplotlib.pyplot as plt
import numpy as np
from common import (
    ANALYSIS,
    DATASETS,
    counts_for,
    figure_path,
    load,
    output_dir,
    save_json,
)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SIGMAS = [0.0, 2.0, 4.0, 8.0]
MARGIN = 4.0
MIN_SIZES = [1, 5, 10, 20, 50]


def area(mesh):
    tri = mesh.vertices[mesh.faces]
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def draw_features(ax, res, mesh, title, limit=12):
    colours = plt.cm.tab10.colors
    for k, feature in enumerate(res.features[:limit]):
        sub = mesh.select([feature.label])
        if sub.faces.shape[0] == 0:
            continue
        colour = "0.6" if feature.touches_edge else colours[k % 10]
        poly = Poly3DCollection(sub.vertices[sub.faces], facecolor=colour, edgecolor="none", alpha=0.35 if feature.touches_edge else 0.8)
        ax.add_collection3d(poly)
    e = res.grid.edges
    ax.set_xlim(e[0][0], e[0][-1])
    ax.set_ylim(e[1][0], e[1][-1])
    ax.set_zlim(e[2][0], e[2][-1])
    ax.set_box_aspect([e[a][-1] - e[a][0] for a in range(3)])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z (nm)")
    ax.set_title(title, fontsize=9)


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "diffuse"
    dataset = DATASETS[key]
    level, side = dataset["level"], dataset["side"]
    h = ANALYSIS["bin_size"]
    counts = counts_for(dataset)
    out = {"level": level, "margin": MARGIN}
    results = {}
    print(f"{dataset['label']}: threshold {level} ({side}), margin {MARGIN:g} nm, voxels {h:g} nm")
    print("sigma  level  features: all / >=5 / >=10 / >=20 / >=50   >=10 touching edge   largest (voxels, ions)  26- vs 6-conn (>=10)")
    for lv in (level, level + 0.05):
        for sigma in SIGMAS:
            res = iso.run_pipeline(None, None, None, None, None, bin_size=h, min_counts=ANALYSIS["min_counts"], sigma=sigma,
                                   level=lv, side=side, min_voxels=1, counts=counts, margin=MARGIN)  # fmt: skip
            sizes = np.array([f.n_voxels for f in res.features])
            by_min = [int((sizes >= m).sum()) for m in MIN_SIZES]
            kept = [f for f in res.features if f.n_voxels >= ANALYSIS["min_voxels"]]
            edge = sum(f.touches_edge for f in kept)
            _, six = iso.find_features(res.field, res.valid, lv, res.grid, counts.count_volume, side, ANALYSIS["min_voxels"], connectivity=6)
            largest = res.features[0] if res.features else None
            print(f"{sigma:4.0f}  {lv:.2f}   " + " / ".join(f"{n}" for n in by_min)
                  + f"        {edge} of {len(kept)}          "
                  + (f"{largest.n_voxels:,}, {largest.n_ions:,}" if largest else "-")
                  + f"      {len(kept)} vs {len(six)}")  # fmt: skip
            results[(lv, sigma)] = res
            out.setdefault("counts", []).append({"level": lv, "sigma": sigma, "by_min_size": dict(zip(MIN_SIZES, by_min)),
                                                 "kept": len(kept), "kept_touching_edge": edge, "six_connected": len(six),
                                                 "largest_voxels": largest.n_voxels if largest else 0})  # fmt: skip

    print(f"\nshape against the smoothing (threshold {level:.2f}): voxels of the features kept, Jaccard with the next sigma; largest feature")
    masks = {}
    for sigma in SIGMAS:
        res = results[(level, sigma)]
        keep = [f.label for f in res.features if f.n_voxels >= ANALYSIS["min_voxels"]]
        masks[sigma] = np.isin(res.labels, keep)
    shape_rows = []
    for a, b in pairwise(SIGMAS):
        inter = (masks[a] & masks[b]).sum()
        union = (masks[a] | masks[b]).sum()
        res = results[(level, b)]
        mesh = res.mesh().select([res.features[0].label])
        row = {"from": a, "to": b, "voxels_from": int(masks[a].sum()), "voxels_to": int(masks[b].sum()), "jaccard": inter / union,
               "largest_area_nm2": area(mesh), "largest_volume_nm3": res.features[0].n_voxels * h**3}  # fmt: skip
        shape_rows.append(row)
        print(f"  sigma {a:g} -> {b:g} nm: {row['voxels_from']:,} -> {row['voxels_to']:,} voxels, Jaccard {row['jaccard']:.2f}; "
              f"largest at {b:g} nm: {row['largest_volume_nm3']:,.0f} nm3, surface {row['largest_area_nm2']:,.0f} nm2")  # fmt: skip
    out["shape"] = shape_rows

    # 3D view at sigma 0, 2, 4 and 8
    fig = plt.figure(figsize=(16, 5.2), constrained_layout=True)
    for i, sigma in enumerate(SIGMAS):
        res = results[(level, sigma)]
        mesh = res.mesh()
        kept = [f for f in res.features if f.n_voxels >= ANALYSIS["min_voxels"]]
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        res_kept = iso.PipelineResult(res.grid, res.counts, res.field, res.valid, res.level, res.side, res.labels, kept)
        draw_features(ax, res_kept, mesh, f"sigma {sigma:g} nm: {len(kept)} features >= {ANALYSIS['min_voxels']} voxels\n(grey: touching the edge)")
        ax.view_init(elev=15, azim=-60)
    fig.savefig(figure_path(f"05_features_3d_{key}.png"), dpi=100)
    plt.close(fig)

    # proxigram per feature, sigma 2 nm
    res = results[(level, 2.0)]
    data = load(dataset)
    w, r = ANALYSIS["proxigram_bin_width"], ANALYSIS["proxigram_max_distance"]
    edges = -r + np.arange(int(np.ceil(2 * r / w)) + 1) * w
    centres = (edges[:-1] + edges[1:]) / 2
    kept = [f for f in res.features if f.n_voxels >= ANALYSIS["min_voxels"]]
    print(f"\nfeatures at sigma 2 nm (threshold {level:.2f}):")
    print("label  voxels   ions      centroid (nm)            edge  ions in +-20 nm  PME at -10..-5 / 0..+3 nm  error")
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    selections = [[f.label] for f in kept[:6]] + [[f.label for f in kept]]
    for k, sel in enumerate(selections):
        p = iso.proxigram(res, sel, data.x, data.y, data.z, data.mult, data.event, edges)
        outside = (centres > -10) & (centres < -5)
        inside = (centres > 0) & (centres < 3)

        def mean(m, p=p):
            n = p.n_ions[m].sum()
            return (p.fraction[m] * p.n_ions[m]).sum() / n if n else np.nan

        if len(sel) == 1:
            f = next(f for f in kept if f.label == sel[0])
            name = f"feature {f.label}" + (" (edge)" if f.touches_edge else "")
            row = {"label": f.label, "voxels": f.n_voxels, "ions": f.n_ions, "centroid": f.centroid, "touches_edge": f.touches_edge,
                   "edge_voxels": f.edge_voxels, "ions_in_range": int(p.n_ions.sum()), "pme_outside": mean(outside), "pme_inside": mean(inside)}  # fmt: skip
            table.append(row)
            err = np.nanmedian(p.fraction_err[inside])
            print(f"{f.label:5d}  {f.n_voxels:6,}  {f.n_ions:9,}  {np.array2string(f.centroid, precision=1):<24} {f.touches_edge!s:<5} "
                  f"{int(p.n_ions.sum()):>11,}      {row['pme_outside']:.3f} / {row['pme_inside']:.3f}           {err:.3f}")  # fmt: skip
        else:
            name = f"all {len(sel)} features"
            print(f"all {len(sel)} features: ions in range {int(p.n_ions.sum()):,}, PME {mean(outside):.3f} / {mean(inside):.3f}")
        ok = p.n_ions >= 100
        style = "k-" if len(sel) > 1 else f"C{k}-"
        axes[0].errorbar(centres[ok], p.fraction[ok], p.fraction_err[ok], fmt=style, ms=2, lw=1, label=name)
        axes[1].plot(centres, p.n_ions, style, lw=1, label=name)
    axes[0].set_xlabel("signed distance to the feature's surface (nm, positive inside)")
    axes[0].set_ylabel("PME")
    axes[0].set_title(f"{dataset['label']}: proxigram per feature (sigma 2 nm, threshold {level})", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("signed distance (nm)")
    axes[1].set_ylabel("ions per 0.5 nm bin")
    fig.savefig(figure_path(f"05_feature_proxigrams_{key}.png"), dpi=110)
    plt.close(fig)
    out["features_sigma2"] = table
    save_json(output_dir(key) / "05_features.json", out)


if __name__ == "__main__":
    main()
