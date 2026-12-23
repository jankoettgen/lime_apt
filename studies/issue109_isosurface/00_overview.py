"""Overview of the candidate datasets: PME field at the interface view's voxel size, with and without
smoothing, as central slices; to pick one with a clear interface and one with diffuse features.

Stores the voxel counts per dataset (`counts.npz`), which the later scripts reuse.

    uv run python 00_overview.py [keys...]
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ANALYSIS, Recorder, counts_for, figure_path, load, selected_datasets

from lime_apt.analysis.interface import smooth_volume
from lime_apt.analysis.multiplicity import multiplicity_volume_from_counts


def main():
    bin_size = ANALYSIS["bin_size"]
    for dataset in selected_datasets():
        print(dataset["label"], flush=True)
        recorder = Recorder()
        with recorder.step("read"):
            data = load(dataset)
        with recorder.step("counts"):
            counts = counts_for(dataset, data)
        volume = multiplicity_volume_from_counts(counts, ANALYSIS["min_counts"])
        raw = volume.pme_volume
        smooth = smooth_volume(raw, 4.0, bin_size)
        valid = np.isfinite(raw)
        n = data.x.size
        print(f"  ions {n:,}  grid {raw.shape}  valid voxels {valid.sum():,} of {raw.size:,}  "
              f"ions in valid voxels {counts.count_volume[valid].sum() / n:.1%}")  # fmt: skip
        q = np.nanquantile(raw, [0.01, 0.1, 0.5, 0.9, 0.99])
        qs = np.nanquantile(smooth, [0.01, 0.1, 0.5, 0.9, 0.99])
        print("  PME quantiles 1/10/50/90/99 %: raw", np.round(q, 3), " sigma 4 nm", np.round(qs, 3))

        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        mid = [s // 2 for s in raw.shape]
        e = (counts.x_edges, counts.y_edges, counts.z_edges)
        for row, (field, name) in enumerate(((raw, "raw"), (smooth, "sigma 4 nm"))):
            slices = [
                (field[mid[0], :, :], e[2], e[1], "y-z, x = mid", "z (nm)", "y (nm)"),
                (field[:, mid[1], :], e[2], e[0], "x-z, y = mid", "z (nm)", "x (nm)"),
                (field[:, :, mid[2]], e[1], e[0], "x-y, z = mid", "y (nm)", "x (nm)"),
            ]
            for ax, (s, ex, ey, title, xl, yl) in zip(axes[row], slices):
                im = ax.pcolormesh(ex, ey, s, cmap="viridis", vmin=q[0], vmax=q[-1])
                ax.set_aspect("equal")
                ax.set_title(f"{name}: {title}")
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
            fig.colorbar(im, ax=axes[row], label="local PME", shrink=0.8)
        fig.suptitle(dataset["label"])
        fig.savefig(figure_path(f"00_overview_{dataset['key']}.png"), dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
