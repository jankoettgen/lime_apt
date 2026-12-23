"""`lime_apt.analysis.isosurface.carry_selection`: which features of a new computation stand for the
features that were selected in the old one (isosurface mode, issue #109, follow-up).

The cases are hand-built label volumes -- boxes of known voxel counts, so that every overlap is a
number one can read off -- and analytic fields (spheres) sampled on grids of different voxel size
and extent. The rule being tested:

* same grid: each selected old feature goes to the new feature it overlaps most, if the overlap is
  at least half of the *smaller* of the two features;
* other grid (voxel size, region): the new feature that contains the old one's centroid;
* all selected before: all selected after; a selected feature without a counterpart is reported.
"""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.analysis import isosurface as iso


def _grid(shape, bin_size=1.0, origin=(0.0, 0.0, 0.0)):
    return iso.Grid(tuple(origin[a] + np.arange(shape[a] + 1) * bin_size for a in range(3)))


def _features(mask, grid):
    """Labels and features of the boolean volume `mask` (one voxel one ion)."""
    labels, features = iso.find_features(
        mask.astype(float), np.ones(mask.shape, bool), 0.5, grid, np.ones(mask.shape), "above"
    )
    return labels, features


def _boxes(shape, *boxes):
    """A boolean volume with the boxes `((x0, x1), (y0, y1), (z0, z1))` set."""
    mask = np.zeros(shape, bool)
    for (x0, x1), (y0, y1), (z0, z1) in boxes:
        mask[x0:x1, y0:y1, z0:z1] = True
    return mask


def _label_at(labels, x, y, z):
    return int(labels[x, y, z])


SHAPE = (24, 24, 8)
GRID = _grid(SHAPE)
A = ((2, 8), (2, 8), (1, 7))  # 216 voxels
B = ((14, 17), (14, 17), (2, 5))  # 27 voxels
D = ((20, 23), (20, 23), (0, 2))  # 18 voxels: a second feature that is not selected. With one feature
# only, "it is selected" is "all are selected", which carries over as "all" (the tests below).


def _carry(old_mask, new_mask, selected, new_grid=None, old_grid=GRID):
    old_labels, old_features = _features(old_mask, old_grid)
    new_grid = old_grid if new_grid is None else new_grid
    new_labels, _ = _features(new_mask, new_grid)
    return old_labels, new_labels, iso.carry_selection(old_labels, old_grid, old_features, selected, new_labels, new_grid)


# -- the same grid ------------------------------------------------------------------------------------


def test_a_selected_feature_is_found_again_when_the_numbers_change():
    """The numbers follow the size, largest first: when A shrinks below B they swap."""
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, ((3, 6), (3, 6), (2, 5)), ((13, 19), (13, 19), (1, 6)))  # A: 27 voxels, B: 180
    old_labels, new_labels, carry = _carry(old, new, (1,))
    assert (_label_at(old_labels, 4, 4, 3), _label_at(old_labels, 15, 15, 3)) == (1, 2)
    assert (_label_at(new_labels, 4, 4, 3), _label_at(new_labels, 15, 15, 3)) == (2, 1)  # swapped
    assert carry.selected == (2,) and carry.lost == () and carry.method == "overlap"
    carry = iso.carry_selection(*_args(old, new, (2,)))
    assert carry.selected == (1,)


def _args(old_mask, new_mask, selected):
    old_labels, old_features = _features(old_mask, GRID)
    new_labels, _ = _features(new_mask, GRID)
    return old_labels, GRID, old_features, selected, new_labels, GRID


def test_a_feature_that_shrinks_to_its_core_is_still_the_feature():
    """The case the share of the *old* feature's voxels alone loses: A's core of 27 voxels lies
    wholly inside A (216 voxels), 12.5 % of them."""
    old = _boxes(SHAPE, A, D)
    new = _boxes(SHAPE, ((3, 6), (3, 6), (2, 5)), D)
    old_labels, new_labels, carry = _carry(old, new, (1,))
    assert int((old_labels == 1).sum()) == 216 and int((new_labels == 1).sum()) == 27
    assert carry.selected == (1,) and carry.lost == ()


def test_a_feature_that_grows_is_still_the_feature():
    old = _boxes(SHAPE, B, D)
    new = _boxes(SHAPE, ((12, 19), (12, 19), (1, 7)), D)
    _, _, carry = _carry(old, new, (1,))
    assert carry.selected == (1,) and carry.lost == ()


def test_a_feature_that_splits_keeps_the_larger_part():
    """A of 100 voxels splits in two parts of 70 and 25 voxels: the one with the most overlap stays."""
    old = _boxes(SHAPE, ((2, 12), (2, 12), (1, 2)), D)
    new = _boxes(SHAPE, ((2, 9), (2, 12), (1, 2)), ((10, 15), (8, 13), (1, 2)), D)
    # the second box lies partly outside A: 25 voxels, of which (10..12) x (8..12) = 8 overlap A
    _, new_labels, carry = _carry(old, new, (1,))
    assert (_label_at(new_labels, 4, 4, 1), _label_at(new_labels, 12, 10, 1), _label_at(new_labels, 21, 21, 1)) == (1, 2, 3)
    assert carry.selected == (1,) and carry.lost == ()


def test_a_feature_that_moves_away_is_reported_lost():
    """A (216 voxels) is gone from its place; what is there now is a feature of 81 voxels that
    covers 18 voxels of A -- less than half of the smaller one."""
    old = _boxes(SHAPE, A, D)
    new = _boxes(SHAPE, ((5, 11), (5, 11), (6, 8)), ((2, 5), (2, 5), (6, 7)), D)
    new_labels = _features(new, GRID)[0]
    assert new_labels.max() == 2 and int((new_labels == 1).sum()) == 81  # one feature (the boxes touch at a corner)
    assert int((old & new).sum()) == 18 + 18  # the 18 of A and all of D, which is in both
    _, _, carry = _carry(old, new, (1,))
    assert carry.selected == () and carry.lost == (1,)


@pytest.mark.parametrize(("overlap_voxels", "kept"), [(10, True), (9, False)])
def test_half_of_the_smaller_feature_is_the_threshold(overlap_voxels, kept):
    """A row of 20 voxels; the new row has 20 as well and lies shifted by 20 - overlap, so it covers
    `overlap_voxels` of the old one: exactly half of either, or one voxel less."""
    shape = (40, 3, 3)
    grid = _grid(shape)
    other = ((36, 39), (1, 2), (1, 2))  # a feature that is not selected
    old = _boxes(shape, ((0, 20), (1, 2), (1, 2)), other)
    new = _boxes(shape, ((20 - overlap_voxels, 40 - overlap_voxels), (1, 2), (1, 2)), other)
    assert int((old & new).sum()) == overlap_voxels + 3  # the other feature is in both
    _, _, carry = _carry(old, new, (1,), old_grid=grid)
    assert carry.selected == ((1,) if kept else ()) and carry.lost == (() if kept else (1,))


def test_a_feature_that_disappears_is_reported_lost():
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, A)
    _, _, carry = _carry(old, new, (2,))
    assert carry.selected == () and carry.lost == (2,)
    _, _, carry = _carry(old, np.zeros(SHAPE, bool), (1,))
    assert carry.selected == () and carry.lost == (1,)
    # everything selected and nothing left: nothing selected, nothing to report ("no feature" says it)
    _, _, carry = _carry(old, np.zeros(SHAPE, bool), (1, 2))
    assert carry.selected == () and carry.lost == ()


def test_all_selected_before_stays_all_selected_with_a_new_feature_too():
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, A, B, ((18, 22), (2, 6), (1, 4)))  # a third, new one
    _, _, carry = _carry(old, new, (1, 2))
    assert carry.selected == (1, 2, 3) and carry.lost == ()
    new = _boxes(SHAPE, A)  # B gone, nothing selected is lost: "all" is simply all that exists
    _, _, carry = _carry(old, new, (1, 2))
    assert carry.selected == (1,) and carry.lost == ()


def test_a_partial_selection_is_not_widened():
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, A, B, ((18, 22), (2, 6), (1, 4)))
    _, new_labels, carry = _carry(old, new, (1,))
    assert carry.selected == (_label_at(new_labels, 4, 4, 3),) == (1,) and carry.lost == ()


def test_merging_features_stand_for_each_selected_one_once():
    old = _boxes(SHAPE, ((2, 8), (2, 8), (1, 7)), ((10, 16), (2, 8), (1, 7)))  # two 216-voxel boxes
    new = _boxes(SHAPE, ((2, 16), (2, 8), (1, 7)))  # one box joining them (the gap closed)
    for selected in ((1,), (2,), (1, 2)):
        _, _, carry = _carry(old, new, selected)
        assert carry.selected == (1,) and carry.lost == ()


def test_nothing_selected_stays_nothing_unless_there_was_nothing_to_select():
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, A, B)
    _, _, carry = _carry(old, new, ())
    assert carry.selected == () and carry.lost == ()  # the user deselected everything
    _, _, carry = _carry(np.zeros(SHAPE, bool), new, ())
    assert carry.selected == (1, 2) and carry.lost == ()  # no feature before: all of the new ones


def test_a_stale_label_is_lost_and_the_order_of_the_input_does_not_matter():
    old = _boxes(SHAPE, A, B)
    new = _boxes(SHAPE, A, B)
    _, _, carry = _carry(old, new, (7,))
    assert carry.selected == () and carry.lost == (7,)
    _, _, one = _carry(old, new, (2, 1))
    _, _, other = _carry(old, new, (1, 2))
    assert one == other


def test_edges_that_differ_by_rounding_are_the_same_grid():
    old = _boxes(SHAPE, A, B)
    jittered = iso.Grid(tuple(edge + 1e-12 for edge in GRID.edges))
    old_labels, old_features = _features(old, GRID)
    new_labels, _ = _features(old, jittered)
    carry = iso.carry_selection(old_labels, GRID, old_features, (2,), new_labels, jittered)
    assert carry.method == "overlap" and carry.selected == (2,)


# -- another grid: voxel size, region -------------------------------------------------------------------


def _spheres(grid, centres, radii):
    """The boolean volume of balls (nm) sampled at the voxel centres of `grid`."""
    cx, cy, cz = np.meshgrid(*(grid.centres(a) for a in range(3)), indexing="ij")
    mask = np.zeros(grid.shape, bool)
    for (x, y, z), radius in zip(centres, radii):
        mask |= (cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2 < radius**2
    return mask


CENTRES = [(14.0, 20.0, 20.0), (34.0, 26.0, 22.0)]
RADII = [8.0, 5.0]


def _fine():
    grid = _grid((24, 24, 24), 2.0)  # 48 nm
    return grid, *_features(_spheres(grid, CENTRES, RADII), grid)


def test_another_voxel_size_follows_the_centroid():
    grid, labels, features = _fine()
    assert [f.label for f in features] == [1, 2]
    coarse = _grid((16, 16, 16), 3.0)
    coarse_labels, _ = _features(_spheres(coarse, CENTRES, RADII), coarse)
    for old, expected_centre in ((1, CENTRES[0]), (2, CENTRES[1])):
        carry = iso.carry_selection(labels, grid, features, (old,), coarse_labels, coarse)
        index = np.floor(np.array(expected_centre) / 3.0).astype(int)
        assert carry.method == "centroid"
        assert carry.selected == (int(coarse_labels[tuple(index)]),) == (old,) and carry.lost == ()


def test_another_voxel_size_loses_a_feature_that_is_gone():
    grid, labels, features = _fine()
    coarse = _grid((16, 16, 16), 3.0)
    mask = _spheres(coarse, CENTRES[:1], RADII[:1])  # the small sphere is not in the new volume
    coarse_labels, _ = _features(mask, coarse)
    carry = iso.carry_selection(labels, grid, features, (2,), coarse_labels, coarse)
    assert carry.selected == () and carry.lost == (2,)
    carry = iso.carry_selection(labels, grid, features, (1,), coarse_labels, coarse)
    assert carry.selected == (1,) and carry.lost == ()
    # and a feature dropped as too small (the minimum size) is gone as well
    labels_min, _ = iso.find_features(
        mask.astype(float), np.ones(mask.shape, bool), 0.5, coarse, np.ones(mask.shape), "above", min_voxels=10**6
    )
    carry = iso.carry_selection(labels, grid, features, (1,), labels_min, coarse)
    assert carry.selected == () and carry.lost == (1,)


def test_another_region_follows_the_centroid_and_loses_what_is_cut_off():
    """The region restricted to x from 24 nm on: the grid starts there, the first sphere (centre at
    14 nm) is outside it, the second stays (and is the only feature, number 1)."""
    grid, labels, features = _fine()
    cropped = _grid((12, 24, 24), 2.0, origin=(24.0, 0.0, 0.0))
    cropped_labels, _ = _features(_spheres(cropped, CENTRES, RADII), cropped)
    assert cropped_labels.max() == 1
    carry = iso.carry_selection(labels, grid, features, (1,), cropped_labels, cropped)
    assert carry.method == "centroid" and carry.selected == () and carry.lost == (1,)
    carry = iso.carry_selection(labels, grid, features, (2,), cropped_labels, cropped)
    assert carry.selected == (1,) and carry.lost == ()
    # both selected is "all selected": stays all, nothing to report
    carry = iso.carry_selection(labels, grid, features, (1, 2), cropped_labels, cropped)
    assert carry.selected == (1,) and carry.lost == ()


def test_all_selected_stays_all_selected_on_another_grid_too():
    grid, labels, features = _fine()
    coarse = _grid((16, 16, 16), 3.0)
    mask = _spheres(coarse, CENTRES + [(8.0, 8.0, 8.0)], RADII + [3.5])
    coarse_labels, coarse_features = _features(mask, coarse)
    assert len(coarse_features) == 3
    carry = iso.carry_selection(labels, grid, features, (1, 2), coarse_labels, coarse)
    assert carry.selected == (1, 2, 3) and carry.lost == ()
