"""Tests for lime_apt.viz.saxey."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lime_apt.analysis.correlation import SaxeyHistogram
from lime_apt.io.rrng import RrngData
from lime_apt.viz.saxey import plot_saxey_histogram


def _ranges_extending_past_the_histogram():
    # range_upper reaches 960 Da, far beyond the 0-200 Da histogram below;
    # axvline/axhline would otherwise autoscale the axes out to that.
    return RrngData(
        species_names=["Fe", "Sb3Te4"],
        species_colors=["FF0000", "00FF00"],
        species_composition=[(("Fe", 1),), (("Sb", 3), ("Te", 4))],
        n_atoms=np.array([1, 7]),
        range_lower=np.array([10.0, 950.0]),
        range_upper=np.array([12.0, 960.0]),
        range_species=np.array([0, 1]),
        overlaps=[],
    )


def test_axis_limits_stay_at_histogram_edges_with_out_of_range_ranges():
    edges = np.linspace(0.0, 200.0, 11)
    counts = np.zeros((10, 10))
    counts[0, 0] = 1
    histogram = SaxeyHistogram(counts=counts, edges=edges)

    ax = plot_saxey_histogram(histogram, ranges=_ranges_extending_past_the_histogram())

    assert ax.get_xlim() == (edges[0], edges[-1])
    assert ax.get_ylim() == (edges[0], edges[-1])
    plt.close(ax.figure)
