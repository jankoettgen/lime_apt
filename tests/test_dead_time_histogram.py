"""Tests for lime_apt.analysis.detector.dead_time_histogram."""

import numpy as np
import pytest

from lime_apt.analysis.detector import dead_time_histogram

# Four ions: index0/1 form pair0, index2/3 form pair1.
#   pair0: det (0,0) -> (3,4), distance hypot(3,4)=5; tof 10 -> 11, delta=1
#   pair1: det (1,1) -> (1,4), distance hypot(0,3)=3; tof 20 -> 15, delta=-5
DET_X = np.array([0.0, 3.0, 1.0, 1.0])
DET_Y = np.array([0.0, 4.0, 1.0, 4.0])
TOF = np.array([10.0, 11.0, 20.0, 15.0])
I = np.array([0, 2])
J = np.array([1, 3])
MULT = np.array([5, 5, 7, 7])

DISTANCE_EDGES = np.array([0.0, 2.0, 4.0, 6.0])  # bins: [0,2) [2,4) [4,6)
TOF_EDGES = np.array([-6.0, -2.0, 2.0, 6.0])  # bins: [-6,-2) [-2,2) [2,6]


def test_occupied_bins_match_hand_computation():
    # pair0: distance=5 -> distance bin 2, delta_tof=1 -> tof bin 1
    # pair1: distance=3 -> distance bin 1, delta_tof=-5 -> tof bin 0
    result = dead_time_histogram(
        DET_X, DET_Y, TOF, I, J, distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES
    )

    assert list(result.distance_edges) == list(DISTANCE_EDGES)
    assert list(result.tof_edges) == list(TOF_EDGES)
    assert result.counts.shape == (3, 3)
    assert result.counts.sum() == 2
    assert result.counts[2, 1] == 1
    assert result.counts[1, 0] == 1

    expected_nonzero = {(2, 1), (1, 0)}
    actual_nonzero = set(zip(*np.nonzero(result.counts)))
    assert actual_nonzero == expected_nonzero


def test_multiplicity_filter_selects_only_matching_pairs():
    # multiplicity=7 keeps only pair1 (ions 2,3); pair0 (mult 5) is dropped.
    result = dead_time_histogram(
        DET_X, DET_Y, TOF, I, J,
        distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES,
        mult=MULT, multiplicity=7,
    )

    assert result.counts.sum() == 1
    assert result.counts[1, 0] == 1
    assert result.counts[2, 1] == 0


def test_multiplicity_without_mult_raises():
    with pytest.raises(ValueError, match="mult"):
        dead_time_histogram(
            DET_X, DET_Y, TOF, I, J,
            distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES,
            multiplicity=7,
        )


# --- multiplicity range (issue #30 follow-up) -----------------------------------------------------


def _larger_dataset():
    from lime_apt.core.pairs import event_pairs

    rng = np.random.default_rng(2)
    ipp = rng.choice([1, 2, 2, 3, 3, 4, 5], size=3000)
    mult = np.repeat(ipp, ipp)
    event = np.repeat(np.arange(ipp.size), ipp)
    det_x = rng.uniform(-30, 30, mult.size)
    det_y = rng.uniform(-30, 30, mult.size)
    tof = rng.uniform(100, 400, mult.size)
    i, j = event_pairs(mult, event)
    return det_x, det_y, tof, i, j, mult


def _same(a, b):
    return (
        a.counts.tobytes() == b.counts.tobytes()
        and a.distance_edges.tobytes() == b.distance_edges.tobytes()
        and a.tof_edges.tobytes() == b.tof_edges.tobytes()
    )


def test_single_multiplicity_range_is_identical_to_the_single_value():
    det_x, det_y, tof, i, j, mult = _larger_dataset()
    bins = {"distance_bins": 40, "tof_bins": np.linspace(-300, 300, 41)}
    for m in (2, 3, 5):
        old = dead_time_histogram(det_x, det_y, tof, i, j, mult=mult, multiplicity=m, **bins)
        new = dead_time_histogram(det_x, det_y, tof, i, j, mult=mult, multiplicity_range=(m, m), **bins)
        assert old.counts.sum() > 0 and _same(old, new)


def test_full_multiplicity_range_is_identical_to_no_restriction():
    det_x, det_y, tof, i, j, mult = _larger_dataset()
    bins = {"distance_bins": 40, "tof_bins": np.linspace(-300, 300, 41)}
    none = dead_time_histogram(det_x, det_y, tof, i, j, **bins)
    full = dead_time_histogram(
        det_x, det_y, tof, i, j, mult=mult, multiplicity_range=(2, int(mult.max())), **bins
    )
    assert _same(none, full)


def test_multiplicity_range_selects_the_pairs_of_every_multiplicity_in_it():
    det_x, det_y, tof, i, j, mult = _larger_dataset()
    bins = {"distance_bins": 40, "tof_bins": np.linspace(-300, 300, 41)}
    ranged = dead_time_histogram(det_x, det_y, tof, i, j, mult=mult, multiplicity_range=(3, 4), **bins)
    assert ranged.counts.sum() == np.count_nonzero((mult[i] >= 3) & (mult[i] <= 4))
    assert ranged.counts.sum() > 0


def test_multiplicity_range_misuse_is_refused():
    with pytest.raises(ValueError, match="mult"):
        dead_time_histogram(
            DET_X, DET_Y, TOF, I, J, distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES,
            multiplicity_range=(5, 7),
        )
    with pytest.raises(ValueError, match="empty"):
        dead_time_histogram(
            DET_X, DET_Y, TOF, I, J, distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES,
            mult=MULT, multiplicity_range=(7, 5),
        )
    with pytest.raises(ValueError, match="not both"):
        dead_time_histogram(
            DET_X, DET_Y, TOF, I, J, distance_bins=DISTANCE_EDGES, tof_bins=TOF_EDGES,
            mult=MULT, multiplicity=5, multiplicity_range=(5, 7),
        )
