"""Which voxels have a meaningful PME: occupancy, holes inside the specimen, and the PME as a function
of the depth below the specimen's surface.

The exterior is the region of voxels below the minimum occupancy that is connected to a face of the
grid; any other such region is a hole inside the specimen. The depth of a voxel is its distance to
the exterior (`distance_transform_edt`). Per depth shell: the PME of all ions in it (the multiple-
event ions over all ions) -- if the PME near the surface differs from the inside, an isosurface wraps
the specimen there, as seen on the layer boundary (step 03). For the smaller dataset, the PME error
over events per voxel (`multiplicity_volume` with `event`) against the binomial error from the ion
count, to turn a wanted error into a minimum occupancy.

    uv run python 02_valid_region.py [keys...]
"""

from __future__ import annotations

from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import (
    ANALYSIS,
    counts_for,
    figure_path,
    load,
    output_dir,
    save_json,
    selected_datasets,
)
from scipy.ndimage import distance_transform_edt, label

from lime_apt.analysis.multiplicity import multiplicity_volume


def exterior_and_holes(count_volume, min_counts):
    low = count_volume < min_counts
    labels, _ = label(low)
    border = np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(), labels[:, -1].ravel(),
                                       labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))  # fmt: skip
    exterior = np.isin(labels, border[border > 0])
    return exterior, low & ~exterior


def main():
    h = ANALYSIS["bin_size"]
    min_counts = ANALYSIS["min_counts"]
    out = {}
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for dataset in selected_datasets(["interface", "diffuse"]):
        key = dataset["key"]
        counts = counts_for(dataset)
        c = counts.count_volume
        exterior, holes = exterior_and_holes(c, min_counts)
        specimen = ~exterior
        depth = distance_transform_edt(~exterior) * h  # nm, distance of a voxel centre to the exterior
        valid = c >= min_counts
        occupied = c[valid]
        shells = np.arange(0, 21, 2.0)
        prof = []
        for lo, hi in pairwise(shells):
            m = valid & (depth > lo) & (depth <= hi)
            prof.append((c[m].sum(), counts.multi_volume[m].sum() / max(c[m].sum(), 1)))
        deep = valid & (depth > 20)
        pme_deep = counts.multi_volume[deep].sum() / max(c[deep].sum(), 1)
        info = {
            "voxels_specimen": int(specimen.sum()), "voxels_valid": int(valid.sum()),
            "voxels_holes": int(holes.sum()), "ions_in_holes": float(c[holes].sum()),
            "ions_total": float(c.sum()), "ions_exterior": float(c[exterior].sum()),
            "occupancy_quantiles_valid": np.quantile(occupied, [0.01, 0.1, 0.5, 0.9]).tolist(),
            "pme_by_depth": [(float(lo), float(hi), float(n), float(p)) for (lo, hi), (n, p) in zip(pairwise(shells), prof, strict=True)],
            "pme_deep": float(pme_deep),
        }  # fmt: skip
        out[key] = info
        print(f"{dataset['label']}: specimen voxels {specimen.sum():,}, valid {valid.sum():,}, holes {holes.sum():,} "
              f"({c[holes].sum() / c.sum():.2%} of the ions), below the occupancy at the surface {c[exterior].sum() / c.sum():.2%} of the ions")  # fmt: skip
        print("  occupancy of valid voxels, 1/10/50/90 %:", np.round(info["occupancy_quantiles_valid"]).astype(int))
        print("  PME by depth (nm): " + "  ".join(f"{lo:.0f}-{hi:.0f}: {p:.3f}" for lo, hi, _, p in info["pme_by_depth"])
              + f"  | deeper than 20: {pme_deep:.3f}")  # fmt: skip
        centres = (shells[:-1] + shells[1:]) / 2
        ax.plot(centres, [p - pme_deep for _, p in prof], "o-", label=dataset["label"])

        if key == "diffuse":
            data = load(dataset)
            volume = multiplicity_volume(data.x, data.y, data.z, data.mult, h, min_counts=1, event=data.event)
            n = volume.count_volume
            p = volume.pme_volume
            binomial = np.sqrt(p * (1 - p) / n)
            ok = (n >= 5) & np.isfinite(volume.pme_err_volume) & (binomial > 0)
            ratio = volume.pme_err_volume[ok] / binomial[ok]
            bins = [5, 10, 20, 30, 50, 100, 200, 1000]
            rows = []
            for lo, hi in pairwise(bins):
                m = (n[ok] >= lo) & (n[ok] < hi)
                if m.any():
                    rows.append((lo, hi, int(m.sum()), float(np.median(ratio[m])), float(np.median(volume.pme_err_volume[ok][m]))))
            info["error_over_events_vs_binomial"] = rows
            print("  error over events / binomial error, by ions per voxel: "
                  + "  ".join(f"{lo}-{hi}: {r:.2f} (median error {e:.3f}, {k} voxels)" for lo, hi, k, r, e in rows))  # fmt: skip
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("depth below the specimen surface (nm, voxel centre)")
    ax.set_ylabel("PME of the shell - PME deeper than 20 nm")
    ax.set_title(f"PME near the specimen surface ({h:g} nm voxels, at least {min_counts} ions)")
    ax.legend(fontsize=8)
    fig.savefig(figure_path("02_pme_by_depth.png"), dpi=110)
    plt.close(fig)
    save_json(output_dir("valid_region") / "02_valid_region.json", out)


if __name__ == "__main__":
    main()
