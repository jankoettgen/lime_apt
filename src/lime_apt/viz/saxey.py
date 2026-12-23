"""Plotting for the Saxey correlation histogram."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm

from lime_apt.analysis.correlation import SaxeyHistogram
from lime_apt.io.rrng import RrngData


def plot_saxey_histogram(
    histogram: SaxeyHistogram,
    ranges: RrngData | None = None,
    ax=None,
    cmap: str = "viridis",
    range_line_kwargs: dict | None = None,
):
    """Plot a `SaxeyHistogram` with a logarithmic color scale.

    Bins with zero counts are left blank (masked) rather than colored as
    the bottom of the log scale, since 0 has no logarithm and would
    otherwise be indistinguishable from a genuinely low but nonzero bin.

    Default colormap is `viridis`, not the legacy application's `jet`:
    `jet` is not perceptually uniform, so it manufactures visible banding
    and false edges that are artifacts of the colormap, not features of
    the data. Pass `cmap="jet"` to reproduce the legacy look for
    comparison.

    If `ranges` is given, a horizontal and a vertical line is drawn at
    every range boundary in `ranges.range_lower`/`ranges.range_upper` that
    falls within the histogram's own mass range — matching
    EPOSA's `plot_correlation_histogram_lines` (legacy MATLAB application),
    which lets dissociation
    pairs be read off against the ranged species directly. Boundaries
    outside the histogram (ranges commonly extend past 200 Da even when
    the plot is restricted to a lower mass window) are dropped rather than
    drawn: `axvline`/`axhline` autoscale the axes to their line, which
    would otherwise silently pull the plotted range wider than the
    histogram actually covers. `range_line_kwargs` overrides the default
    line style (passed to both `axvline` and `axhline`).

    Returns the `Axes` used (a new figure is created if `ax` is None).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    counts = np.ma.masked_where(histogram.counts <= 0, histogram.counts)
    edges = histogram.edges

    mesh = ax.pcolormesh(edges, edges, counts.T, cmap=cmap, norm=LogNorm())
    ax.set_xlabel("m1/n [Da]")
    ax.set_ylabel("m2/n [Da]")
    ax.set_aspect("equal")
    ax.figure.colorbar(mesh, ax=ax, label="counts")

    if ranges is not None:
        line_kwargs = {"color": "white", "linewidth": 0.4, "alpha": 0.6}
        if range_line_kwargs:
            line_kwargs.update(range_line_kwargs)
        boundaries = np.unique(np.concatenate([ranges.range_lower, ranges.range_upper]))
        boundaries = boundaries[(boundaries >= edges[0]) & (boundaries <= edges[-1])]
        for boundary in boundaries:
            ax.axvline(boundary, **line_kwargs)
            ax.axhline(boundary, **line_kwargs)

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[0], edges[-1])

    return ax
