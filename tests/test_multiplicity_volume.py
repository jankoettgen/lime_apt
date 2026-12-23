"""Tests for lime_apt.analysis.multiplicity.multiplicity_volume."""

import numpy as np

from lime_apt.analysis.multiplicity import multiplicity_volume

# All ions share y=z=0.1, so y/z collapse to a single bin (bin_size=1.0
# covers [0.1, 1.1) for a single point) and the grid is effectively 1D
# along x, with three known voxels:
#   voxel0, x in [0.1,1.1): 4 ions, 2 with mult>1 -> PME 0.5
#   voxel1, x in [1.1,2.1): empty
#   voxel2, x in [2.1,3.1]: 2 ions, 1 with mult>1 -> PME 0.5
X = np.array([0.1, 0.2, 0.3, 0.4, 2.5, 2.6])
Y = np.full(6, 0.1)
Z = np.full(6, 0.1)
MULT = np.array([2, 2, 1, 1, 3, 1])


def test_pme_per_voxel_matches_hand_computation():
    result = multiplicity_volume(X, Y, Z, MULT, bin_size=1.0)

    assert result.count_volume.shape == (3, 1, 1)
    assert list(result.count_volume[:, 0, 0]) == [4, 0, 2]
    assert result.pme_volume[0, 0, 0] == 0.5
    assert result.pme_volume[2, 0, 0] == 0.5


def test_empty_voxel_is_nan_with_zero_count():
    result = multiplicity_volume(X, Y, Z, MULT, bin_size=1.0)

    assert result.count_volume[1, 0, 0] == 0
    assert np.isnan(result.pme_volume[1, 0, 0])


def test_min_counts_masks_low_occupancy_voxels():
    # with min_counts=3, voxel2 (count 2) drops below threshold and
    # becomes NaN too, while voxel0 (count 4) is unaffected.
    result = multiplicity_volume(X, Y, Z, MULT, bin_size=1.0, min_counts=3)

    assert result.pme_volume[0, 0, 0] == 0.5
    assert np.isnan(result.pme_volume[1, 0, 0])
    assert np.isnan(result.pme_volume[2, 0, 0])


def test_edges_are_bin_size_cubes_covering_the_data():
    result = multiplicity_volume(X, Y, Z, MULT, bin_size=1.0)

    assert list(result.x_edges) == [0.1, 1.1, 2.1, 3.1]
    assert list(result.y_edges) == [0.1, 1.1]
    assert list(result.z_edges) == [0.1, 1.1]


def test_roi_drops_ions_outside_it_before_the_grid_is_built():
    # Same convention as concentration_volume's roi (see
    # test_interface.test_concentration_volume_target_species_list_and_roi):
    # restricting to voxel0's neighbourhood drops the ions that would have
    # formed voxel2, so the grid no longer reaches it at all.
    result = multiplicity_volume(
        X, Y, Z, MULT, bin_size=1.0, roi=((0.0, 2.0), (0.0, 1.0), (0.0, 1.0))
    )

    assert list(result.x_edges) == [0.1, 1.1]
    assert result.count_volume.shape == (1, 1, 1)
    assert result.pme_volume[0, 0, 0] == 0.5


def test_pme_error_per_voxel_is_taken_over_events():
    """Ions 0 and 1 are one event, every other ion its own. voxel0: event 0 (2 of 2
    multi-hit), two single ions (0 of 1): residuals 1, -0.5, -0.5, Var = 3/2 * 1.5 / 4^2
    -> 0.375 (binomial over ions: 0.25). voxel2: two one-ion events, one multi-hit:
    Var = 2 * 0.5 / 2^2 -> 0.5. The empty voxel stays NaN; without `event` there is no
    error volume."""
    event = np.array([0, 0, 1, 2, 3, 4])
    result = multiplicity_volume(X, Y, Z, MULT, bin_size=1.0, event=event)

    assert result.pme_err_volume.shape == result.pme_volume.shape
    assert np.isclose(result.pme_err_volume[0, 0, 0], 0.375)
    assert np.isnan(result.pme_err_volume[1, 0, 0])
    assert np.isclose(result.pme_err_volume[2, 0, 0], 0.5)
    assert multiplicity_volume(X, Y, Z, MULT, bin_size=1.0).pme_err_volume is None
