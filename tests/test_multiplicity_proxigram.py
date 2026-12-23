"""Tests for lime_apt.analysis.multiplicity.multiplicity_proxigram."""

import numpy as np

from lime_apt.analysis.interface import Plane
from lime_apt.analysis.multiplicity import multiplicity_proxigram


def test_proxigram_separates_single_sided_multiples():
    # z=0 plane, normal +z. All mult=1 ions on the negative side, all
    # mult=2 ions on the positive side, three ions per 0.5 nm bin -- PME
    # must be exactly 0 on the negative side and exactly 1 on the positive.
    plane = Plane(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        rms_distance=0.0,
        singular_values=np.array([1.0, 1.0, 0.0]),
    )

    z_neg = np.repeat([-2.25, -1.75, -1.25, -0.75, -0.25], 3)
    z_pos = np.repeat([0.25, 0.75, 1.25, 1.75, 2.25], 3)
    z = np.concatenate([z_neg, z_pos])
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    mult = np.concatenate([np.ones(15, dtype=int), np.full(15, 2, dtype=int)])

    edges = np.arange(-2.5, 3.0, 0.5)
    event = np.concatenate([np.arange(15), 15 + np.repeat(np.arange(8), 2)[:15]])
    result = multiplicity_proxigram(x, y, z, mult, plane, bins=edges, event=event)

    assert list(result.edges) == list(edges)
    assert list(result.n_ions) == [3] * 10
    assert list(result.fraction[:5]) == [0.0] * 5
    assert list(result.fraction[5:]) == [1.0] * 5
    # p=0 and p=1 both give zero variance exactly
    assert np.allclose(result.fraction_err, 0.0)


def test_proxigram_default_bin_width_is_half_nm():
    plane = Plane(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        rms_distance=0.0,
        singular_values=np.array([1.0, 1.0, 0.0]),
    )
    z = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    mult = np.ones_like(z, dtype=int)

    result = multiplicity_proxigram(x, y, z, mult, plane, event=np.arange(z.size))

    widths = np.diff(result.edges)
    assert np.allclose(widths, 0.5)


def test_ion_mask_leaves_ions_out_like_removing_them_from_the_input():
    """`ion_mask` drops ions before they are binned: the proxigram equals that of the remaining ions
    (counts exactly; the error over events up to rounding, as the blocks differ)."""
    from lime_apt.analysis.interface import concentration_proxigram

    plane = Plane(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, np.array([1.0, 1.0, 0.0]))
    rng = np.random.default_rng(5)
    n_events = 4000
    size = 1 + (rng.random(n_events) < 0.5)
    event = np.repeat(np.arange(n_events), size)
    mult = size[event]
    x, y, z = (rng.uniform(-10, 10, (3, n_events))[:, event] + rng.normal(0, 0.1, (3, event.size)))
    species = rng.integers(-1, 2, event.size)
    edges = np.arange(-10.0, 10.5, 1.0)

    def mask(xs, ys, zs):
        return xs > -3.0  # a rule on the coordinates alone, as a voxel lookup is

    keep = mask(x, y, z)
    for with_mask, without in (
        (multiplicity_proxigram(x, y, z, mult, plane, bins=edges, event=event, ion_mask=mask),
         multiplicity_proxigram(x[keep], y[keep], z[keep], mult[keep], plane, bins=edges, event=event[keep])),
        (concentration_proxigram(x, y, z, species, 0, plane, bins=edges, event=event, ion_mask=mask),
         concentration_proxigram(x[keep], y[keep], z[keep], species[keep], 0, plane, bins=edges, event=event[keep])),
    ):  # fmt: skip
        np.testing.assert_array_equal(with_mask.n_ions, without.n_ions)
        np.testing.assert_array_equal(with_mask.fraction, without.fraction)
        np.testing.assert_allclose(with_mask.fraction_err, without.fraction_err, rtol=1e-12, equal_nan=True)
    # bin count and default edges too (the other two paths of the function)
    for bins in (10, None):
        a = multiplicity_proxigram(x, y, z, mult, plane, bins=bins, event=event, ion_mask=mask)
        b = multiplicity_proxigram(x[keep], y[keep], z[keep], mult[keep], plane, bins=bins, event=event[keep])
        np.testing.assert_array_equal(a.n_ions, b.n_ions)
        np.testing.assert_allclose(a.fraction_err, b.fraction_err, rtol=1e-12, equal_nan=True)
