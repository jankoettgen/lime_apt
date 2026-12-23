"""Synthetic sphere and cylinder with known PME inside (0.8) and outside (0.4): does the whole chain
(PME field -> feature -> surface -> signed distance -> proxigram) give the known step back?

Per shape, smoothing and seed: the features found, the radius of the surface found against the true
one, the plateaus of the proxigram away from the surface (pull against its error), and where the
proxigram crosses the midpoint (0.6), i.e. where the step lies on the distance axis.

    uv run python 01_synthetic.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import isosurface as iso
import matplotlib.pyplot as plt
import numpy as np
import synth
from common import ANALYSIS, figure_path, output_dir, save_json

BIN = 2.0
SIGMAS = [0.0, 2.0, 4.0]
METHODS = ["binary", "gradient"]
EDGES = np.arange(-10.0, 10.0 + 1e-9, 0.5)


def surface_radius(mesh, data, shape):
    if shape == "sphere":
        r = np.linalg.norm(mesh.vertices - data.centre, axis=1)
    else:  # only the side of the cylinder, away from the cut-off ends
        r = np.linalg.norm(mesh.vertices[:, :2] - data.centre[:2], axis=1)
    return float(r.mean()), float(r.std())


def crossing(edges, fraction, level):
    """Distance where the proxigram crosses `level` (linear between the bin centres around it)."""
    c = (edges[:-1] + edges[1:]) / 2
    ok = np.isfinite(fraction)
    c, f = c[ok], fraction[ok]
    i = np.nonzero((f[:-1] < level) & (f[1:] >= level))[0]
    if i.size == 0:
        return np.nan
    i = i[np.argmin(np.abs(c[i]))]
    return float(c[i] + (level - f[i]) / (f[i + 1] - f[i]) * (c[i + 1] - c[i]))


def main():
    rows = []
    keep = {}
    for shape in ("sphere", "cylinder"):
        for seed in ANALYSIS["seeds"]:
            data = getattr(synth, shape)(seed=seed)
            level = (data.pme_inside + data.pme_outside) / 2
            for sigma in SIGMAS:
                result = iso.run_pipeline(
                    data.x, data.y, data.z, data.mult, data.event, bin_size=BIN, min_counts=ANALYSIS["min_counts"],
                    sigma=sigma or None, level=level, side="above", min_voxels=1,
                )  # fmt: skip
                sizes = [f.n_voxels for f in result.features]
                big = [f for f in result.features if f.n_voxels >= ANALYSIS["min_voxels"]]
                main_feature = result.features[0]
                mesh = result.mesh()
                r_mean, r_std = surface_radius(mesh.select([main_feature.label]), data, shape)
                for method in METHODS:
                    for exclude_cut in (False, True) if shape == "cylinder" else (False,):
                        p = iso.proxigram(result, [main_feature.label], data.x, data.y, data.z, data.mult, data.event,
                                          EDGES, method=method, exclude_cut=exclude_cut)  # fmt: skip
                        c = (EDGES[:-1] + EDGES[1:]) / 2
                        expected = np.where(c > 0, data.pme_inside, data.pme_outside)
                        far = (np.abs(c) > 1.5) & (p.n_ions > 500)
                        pull = (p.fraction - expected)[far] / p.fraction_err[far]
                        row = {
                            "shape": shape, "seed": seed, "sigma": sigma, "method": method, "exclude_cut": exclude_cut,
                            "n_features": len(sizes), "n_features_min": len(big), "largest": sizes[0],
                            "touches_edge": main_feature.touches_edge, "radius": r_mean, "radius_std": r_std,
                            "radius_true": data.radius, "crossing": crossing(EDGES, p.fraction, level),
                            "pull_max": float(np.abs(pull).max()), "pull_rms": float(np.sqrt(np.mean(pull**2))),
                            "n_ions_in_range": int(p.n_ions.sum()),
                        }  # fmt: skip
                        rows.append(row)
                        if seed == ANALYSIS["seeds"][0]:
                            keep[(shape, sigma, method, exclude_cut)] = p
                            if method == "gradient" and not exclude_cut:
                                keep[(shape, sigma, "mesh")] = mesh.select([main_feature.label])
    save_json(output_dir("synthetic") / "01_synthetic.json", rows)

    print("shape     sigma method   cut   features(>=min) radius-R (spread)  crossing (spread)  |pull|max  pull rms")
    for shape in ("sphere", "cylinder"):
        for sigma in SIGMAS:
            for method in METHODS:
                for exclude_cut in (False, True) if shape == "cylinder" else (False,):
                    sel = [r for r in rows if r["shape"] == shape and r["sigma"] == sigma and r["method"] == method
                           and r["exclude_cut"] == exclude_cut]  # fmt: skip
                    dr = np.array([r["radius"] - r["radius_true"] for r in sel])
                    cr = np.array([r["crossing"] for r in sel])
                    nf = [r["n_features"] for r in sel]
                    nfm = [r["n_features_min"] for r in sel]
                    print(f"{shape:<9} {sigma:4.0f}  {method:<8} {exclude_cut!s:<5} {min(nf)}-{max(nf)} ({min(nfm)}-{max(nfm)})"
                          f"        {dr.mean():+.2f} ({dr.min():+.2f}..{dr.max():+.2f})   "
                          f"{cr.mean():+.2f} ({cr.min():+.2f}..{cr.max():+.2f})   "
                          f"{max(r['pull_max'] for r in sel):5.1f}   {np.mean([r['pull_rms'] for r in sel]):.2f}")  # fmt: skip

    # proxigrams of the first seed
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    c = (EDGES[:-1] + EDGES[1:]) / 2
    for ax, shape in zip(axes, ("sphere", "cylinder")):
        for sigma, colour in zip(SIGMAS, ("C0", "C1", "C2")):
            p = keep[(shape, sigma, "gradient", False)]
            ax.errorbar(c, p.fraction, p.fraction_err, fmt="o-", ms=3, color=colour, label=f"sigma {sigma:g} nm, grid distance")
            pb = keep[(shape, sigma, "binary", False)]
            ax.plot(c, pb.fraction, ":", color=colour, label=f"sigma {sigma:g} nm, binary distance")
        ax.step(c, np.where(c > 0, 0.8, 0.4), where="mid", color="k", lw=1, label="true PME")
        ax.set_xlabel("signed distance to the surface (nm, positive inside)")
        ax.set_ylabel("PME")
        ax.set_title(f"synthetic {shape} (R = {12 if shape == 'sphere' else 10} nm), 2 nm voxels")
        ax.legend(fontsize=7)
    fig.savefig(figure_path("01_synthetic_proxigrams.png"), dpi=110)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 4.5), constrained_layout=True)
    for i, shape in enumerate(("sphere", "cylinder")):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        mesh = keep[(shape, 2.0, "mesh")]
        ax.plot_trisurf(*mesh.vertices.T, triangles=mesh.faces, color="C1", alpha=0.6, linewidth=0.1, edgecolor="k")
        ax.set_title(f"{shape}: surface, sigma 2 nm")
        ax.set_box_aspect((1, 1, 1))
    fig.savefig(figure_path("01_synthetic_surfaces.png"), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
