"""Tests for lime_apt.analysis.multiplicity.multiplicity_profile."""

import math

import numpy as np

from lime_apt.analysis.multiplicity import MultiplicityVolume, multiplicity_profile

# A 2x2x2 pme_volume with one NaN voxel at (0,1,1), hand-computed profiles
# below for each axis.
PME_VOLUME = np.array(
    [
        [[0.0, 0.2], [0.4, np.nan]],
        [[0.6, 0.8], [1.0, 0.0]],
    ]
)
VOLUME = MultiplicityVolume(
    x_edges=np.array([0.0, 1.0, 2.0]),
    y_edges=np.array([0.0, 1.0, 2.0]),
    z_edges=np.array([0.0, 1.0, 2.0]),
    pme_volume=PME_VOLUME,
    count_volume=np.ones((2, 2, 2)),
)


def test_profile_along_x_matches_hand_computation():
    # x=0: mean(0.0,0.2,0.4) [nan skipped] = 0.6/3 = 0.2
    # x=1: mean(0.6,0.8,1.0,0.0) = 2.4/4 = 0.6
    profile = multiplicity_profile(VOLUME, axis=0)

    assert list(profile.edges) == [0.0, 1.0, 2.0]
    assert math.isclose(profile.profile[0], 0.2)
    assert math.isclose(profile.profile[1], 0.6)


def test_profile_along_y_matches_hand_computation():
    # y=0: mean(0.0,0.2,0.6,0.8) = 1.6/4 = 0.4
    # y=1: mean(0.4,1.0,0.0) [nan skipped] = 1.4/3
    profile = multiplicity_profile(VOLUME, axis=1)

    assert math.isclose(profile.profile[0], 0.4)
    assert math.isclose(profile.profile[1], 1.4 / 3)


def test_profile_along_z_matches_hand_computation():
    # z=0: mean(0.0,0.4,0.6,1.0) = 2.0/4 = 0.5
    # z=1: mean(0.2,0.8,0.0) [nan skipped] = 1.0/3
    profile = multiplicity_profile(VOLUME, axis=2)

    assert math.isclose(profile.profile[0], 0.5)
    assert math.isclose(profile.profile[1], 1.0 / 3)


def test_all_nan_layer_gives_nan_profile_value():
    volume = MultiplicityVolume(
        x_edges=np.array([0.0, 1.0, 2.0]),
        y_edges=np.array([0.0, 1.0]),
        z_edges=np.array([0.0, 1.0]),
        pme_volume=np.array([[[0.5]], [[np.nan]]]),
        count_volume=np.array([[[3]], [[0]]]),
    )

    profile = multiplicity_profile(volume, axis=0)

    assert profile.profile[0] == 0.5
    assert np.isnan(profile.profile[1])
