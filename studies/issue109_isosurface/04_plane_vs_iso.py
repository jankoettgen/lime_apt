"""Cross-check on the dataset with a clear interface: the plane mode as the interface view runs it
against the isosurface mode, at the same threshold.

Plane mode: PME field (smoothing 8 nm, the view's default), grid-edge crossings, plane fit, proxigram
over every ion (`lime_apt.analysis.multiplicity.multiplicity_proxigram`). Its normal is oriented
towards the side of higher PME here (the view leaves its sign to the SVD). Isosurface mode: the
largest feature above the threshold (the upper layer), its surface and the proxigram of the ions in
valid voxels, for smoothing 2 and 8 nm and a margin of 0 and 4 nm to the specimen surface.

Compared: where the surface lies relative to the plane (signed distance of its vertices), the share
of the surface that is the interface and not the specimen's side, and the proxigrams.

    uv run python 04_plane_vs_iso.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import isosurface as iso
import matplotlib.pyplot as plt
import numpy as np
from common import (
    ANALYSIS,
    DATASETS,
    Recorder,
    counts_for,
    figure_path,
    load,
    output_dir,
    save_json,
)

from lime_apt.analysis.interface import (
    fit_plane,
    isosurface_points,
    signed_distance_to_plane,
    smooth_volume,
)
from lime_apt.analysis.multiplicity import (
    multiplicity_proxigram,
    multiplicity_volume_from_counts,
)

CASES = [(2.0, 0.0), (2.0, 4.0), (8.0, 0.0), (8.0, 4.0)]  # (sigma, margin)


def _crossing(c, f, level, near):
    """Where the curve `f` over `c` rises through `level` (linear between points), the crossing
    nearest to `near` if there are several."""
    j = np.nonzero((f[:-1] < level) & (f[1:] >= level))[0]
    if j.size == 0:
        return np.nan
    j = j[np.argmin(np.abs(c[j] - near))]
    return c[j] + (level - f[j]) / (f[j + 1] - f[j]) * (c[j + 1] - c[j])


def main():
    dataset = DATASETS["interface"]
    level = dataset["level"]
    h = ANALYSIS["bin_size"]
    w, r = ANALYSIS["proxigram_bin_width"], ANALYSIS["proxigram_max_distance"]
    edges = -r + np.arange(int(np.ceil(2 * r / w)) + 1) * w
    centres = (edges[:-1] + edges[1:]) / 2
    rec = Recorder()
    with rec.step("read"):
        data = load(dataset)
    with rec.step("counts"):
        counts = counts_for(dataset, data)

    # plane mode, as InterfaceWorker runs it
    with rec.step("plane: field, crossings, fit"):
        field = smooth_volume(multiplicity_volume_from_counts(counts, ANALYSIS["min_counts"]).pme_volume, 8.0, h)
        points, axis_counts = isosurface_points(field, counts.x_edges, counts.y_edges, counts.z_edges, level)
        plane = fit_plane(points)
        above = np.argwhere(field >= level).mean(axis=0)  # orient towards the higher PME
        grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
        plane = fit_plane(points, orient_towards=grid.to_world(above[None])[0])
    with rec.step("plane: proxigram (all ions)"):
        p_plane = multiplicity_proxigram(data.x, data.y, data.z, data.mult, plane, bins=edges, event=data.event)
    tilt = np.degrees(np.arccos(abs(plane.normal[2])))
    print(f"plane: {points.shape[0]:,} crossings (x/y/z {axis_counts.tolist()}), rms {plane.rms_distance:.2f} nm, "
          f"normal {np.round(plane.normal, 3)} ({tilt:.1f} deg from z), centroid {np.round(plane.centroid, 1)}")  # fmt: skip

    results = {"plane": {"rms": plane.rms_distance, "normal": plane.normal, "centroid": plane.centroid,
                         "crossings": int(points.shape[0]), "axis_counts": axis_counts}}  # fmt: skip
    proxigrams = {"plane, sigma 8 nm": p_plane}
    meshes = {}
    for sigma, margin in CASES:
        name = f"iso, sigma {sigma:g} nm, margin {margin:g} nm"
        with rec.step(f"iso {sigma:g}/{margin:g}: field, features"):
            res = iso.run_pipeline(None, None, None, None, None, bin_size=h, min_counts=ANALYSIS["min_counts"], sigma=sigma,
                                   level=level, side="above", min_voxels=ANALYSIS["min_voxels"], counts=counts, margin=margin)  # fmt: skip
        feature = res.features[0]
        with rec.step(f"iso {sigma:g}/{margin:g}: mesh"):
            mesh = res.mesh().select([feature.label])
        with rec.step(f"iso {sigma:g}/{margin:g}: signed distance"):
            dist = res.signed_distance([feature.label], "gradient")
        with rec.step(f"iso {sigma:g}/{margin:g}: proxigram"):
            p_iso = iso.proxigram(res, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges, distance=dist)
        p_cut = iso.proxigram(res, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges, distance=dist,
                              exclude_cut=True)  # fmt: skip
        # Where the surface lies: vertices within 30 nm of the plane are taken as the interface part.
        dv = signed_distance_to_plane(*mesh.vertices.T, plane)
        tri = mesh.vertices[mesh.faces]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        d_face = signed_distance_to_plane(*tri.mean(axis=1).T, plane)
        near = np.abs(d_face) < 30
        info = {
            "features": len(res.features), "feature_voxels": feature.n_voxels, "touches_edge": feature.touches_edge,
            "triangles": int(mesh.faces.shape[0]), "area_nm2": float(area.sum()),
            "area_share_near_plane": float(area[near].sum() / area.sum()),
            "vertex_offset_mean": float(dv[np.abs(dv) < 30].mean()), "vertex_offset_rms": float(np.sqrt(np.mean(dv[np.abs(dv) < 30] ** 2))),
            "ions_in_range": int(p_iso.n_ions.sum()), "ions_in_range_not_cut": int(p_cut.n_ions.sum()),
        }  # fmt: skip
        results[name] = info
        proxigrams[name] = p_iso
        proxigrams[name + ", without cut edge"] = p_cut
        meshes[name] = mesh
        print(f"{name}: {len(res.features)} features, largest {feature.n_voxels:,} voxels, {mesh.faces.shape[0]:,} triangles, "
              f"area {area.sum():,.0f} nm2 of which {info['area_share_near_plane']:.1%} within 30 nm of the plane; "
              f"offset to the plane {info['vertex_offset_mean']:+.2f} nm (rms {info['vertex_offset_rms']:.2f}); "
              f"ions in range {info['ions_in_range']:,}, without cut edge {info['ions_in_range_not_cut']:,}")  # fmt: skip

    print("\nproxigram plateaus (mean PME over bins, n_ions-weighted) and 50 % crossing:")
    for name, p in proxigrams.items():
        lo = (centres < -8) & (p.n_ions > 0)
        hi = (centres > 8) & (p.n_ions > 0)
        f_lo = (p.fraction[lo] * p.n_ions[lo]).sum() / p.n_ions[lo].sum()
        f_hi = (p.fraction[hi] * p.n_ions[hi]).sum() / p.n_ions[hi].sum()
        mid = (f_lo + f_hi) / 2
        ok = np.isfinite(p.fraction)
        c, f = centres[ok], p.fraction[ok]
        x0 = _crossing(c, f, mid, 0.0)
        width = _crossing(c, f, f_lo + 0.9 * (f_hi - f_lo), x0) - _crossing(c, f, f_lo + 0.1 * (f_hi - f_lo), x0)
        results.setdefault("proxigram", {})[name] = {"low": f_lo, "high": f_hi, "crossing": x0, "width_10_90": width,
                                                      "ions": int(p.n_ions.sum())}  # fmt: skip
        print(f"  {name:<52} below {f_lo:.3f}  above {f_hi:.3f}  crossing {x0:+.2f} nm  10-90 % width {width:.2f} nm  ions {p.n_ions.sum():,}")

    save_json(output_dir("interface") / "04_plane_vs_iso.json", {"results": results, "steps": rec.steps})

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    for (name, p), style in zip(proxigrams.items(), ["k-", "C0-", "C0--", "C1-", "C1--", "C2-", "C2--", "C3-", "C3--"]):
        if "without cut" in name and "margin 4" not in name:
            continue
        ok = p.n_ions >= 100
        axes[0].errorbar(centres[ok], p.fraction[ok], p.fraction_err[ok], fmt=style, ms=2, lw=1, label=name)
        axes[1].plot(centres, p.n_ions, style, lw=1, label=name)
    axes[0].set_xlabel("signed distance (nm; positive: upper layer, higher PME)")
    axes[0].set_ylabel("PME")
    axes[0].legend(fontsize=7)
    axes[0].set_title("proxigram: plane mode vs isosurface mode")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("signed distance (nm)")
    axes[1].set_ylabel("ions per 0.5 nm bin")
    fig.savefig(figure_path("04_plane_vs_iso_proxigrams.png"), dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True, width_ratios=[2.2, 1])
    for ax, name in zip(axes, ["iso, sigma 2 nm, margin 0 nm", "iso, sigma 2 nm, margin 4 nm"]):
        v = meshes[name].vertices
        ax.scatter(v[:, 2], v[:, 0], s=0.3, c="C1", label="isosurface vertices")
        zz = np.linspace(v[:, 2].min(), v[:, 2].max(), 2)
        # plane: n.(p - c) = 0 in the x-z plane at y = c_y
        n, c = plane.normal, plane.centroid
        xs = np.linspace(-60, 60, 2)
        if abs(n[2]) > 1e-6:
            ax.plot(c[2] - n[0] * (xs - c[0]) / n[2], xs, "k-", lw=1.5, label="fitted plane (y = centroid)")
        ax.set_xlim(zz if "margin 0" in name else (-260, -180))
        ax.set_ylim(-60, 60)
        ax.set_aspect("equal")
        ax.set_xlabel("z (nm)")
        ax.set_ylabel("x (nm)")
        ax.set_title(name)
        ax.legend(fontsize=8, markerscale=10)
    fig.savefig(figure_path("04_plane_vs_iso_side.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
