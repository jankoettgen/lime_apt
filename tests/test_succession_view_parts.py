"""The successor matrix view computes only new permutations and assigns the species once (issue #68).

3 -> 5 -> 3 permutations: the first computes permutations 0-2 with the data pass, the second
only 3 and 4 (from the parts of the first, which stay in its cached result), the third nothing
at all (from the parts of the second). Every matrix is bit-identical to one computed from
scratch. The species assignment is made once per range assignment, kept as int16; another range
assignment (a deselected species) assigns again. The data and helpers are those of
`test_succession_view.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget, _wait_until_idle
from test_succession_parallel import _assert_same
from test_succession_view import _setup, _start

pytest.importorskip("PySide6")


def _record(monkeypatch):
    from lime_apt.analysis import succession as S
    from lime_apt.app import succession_view

    runs, assigned = [], []
    control_run = S._Context.control_run
    assign = succession_view.assign_species

    def recording_run(self, r, *args, **kwargs):
        runs.append(r)
        return control_run(self, r, *args, **kwargs)

    def recording_assign(*args, **kwargs):
        assigned.append(1)
        return assign(*args, **kwargs)

    monkeypatch.setattr(S._Context, "control_run", recording_run)
    monkeypatch.setattr(succession_view, "assign_species", recording_assign)
    return runs, assigned


def _fresh(dataset, permutations):
    from lime_apt.analysis.succession import successor_matrix
    from lime_apt.app import succession_view as sv
    from lime_apt.io.rrng import assign_species

    epos, ranges = dataset.epos, dataset.effective_ranges
    species = assign_species(epos.m_n, ranges, on_overlap="mark")
    return successor_matrix(
        species, ranges.species_names, epos.event, epos.pslep, epos.det_x, epos.det_y, min_singles=100,
        window=sv.WINDOW, block=sv.BLOCK, n_controls=permutations, partner_window=sv.PARTNER_WINDOW,
        n_bootstrap=sv.BOOTSTRAP, seed=sv.SEED,
    )  # fmt: skip


def test_three_five_three_permutations_in_the_view(tmp_path, monkeypatch):
    app, dataset, view = _setup(tmp_path)
    runs, assigned = _record(monkeypatch)
    try:
        view._permutations_spin.setValue(3)
        _start(app, dataset, view)
        assert runs == [0, 1, 2] and len(assigned) == 1
        three = view._result
        view._permutations_spin.setValue(5)
        _wait_until_idle(app, view)
        assert runs == [0, 1, 2, 3, 4], runs
        five = view._result
        view._permutations_spin.setValue(4)  # not computed yet, but nothing to compute: from the parts of 5
        _wait_until_idle(app, view)
        assert runs == [0, 1, 2, 3, 4] and len(assigned) == 1
        four = view._result
        view._permutations_spin.setValue(3)  # computed before: from the cache
        _wait_until_idle(app, view)
        assert view._result is three
        for got, n in ((three, 3), (five, 5), (four, 4)):
            _assert_same(got, _fresh(dataset, n))
    finally:
        _close_widget(view)


def test_the_species_are_assigned_once_per_range_assignment_and_kept_as_int16(tmp_path, monkeypatch):
    app, dataset, view = _setup(tmp_path)
    _runs, assigned = _record(monkeypatch)
    try:
        _start(app, dataset, view)
        view._min_singles_spin.setValue(50)  # another data pass, the same species
        _wait_until_idle(app, view)
        assert len(assigned) == 1
        species = view._species_cache._entry[1]
        assert species.dtype == np.int16
        name = dataset.ranges.species_names[0]
        dataset.disabled_species.add(name)  # another range assignment
        view.refresh_species_selection()
        _wait_until_idle(app, view)
        assert len(assigned) == 2
    finally:
        _close_widget(view)


def test_only_new_permutations_are_drawn(tmp_path, monkeypatch):
    """The same through the order of the permutations (`_Context._order`, there before #68 too):
    3 -> 5 draws the orders of permutations 3 and 4 only, 5 -> 4 none."""
    from lime_apt.analysis import succession as S

    app, dataset, view = _setup(tmp_path)
    drawn = []
    order = S._Context._order

    def recording(self, run, c0, c1, seed):
        if run is not None:
            drawn.append(run[0])
        return order(self, run, c0, c1, seed)

    monkeypatch.setattr(S._Context, "_order", recording)
    try:
        view._permutations_spin.setValue(3)
        _start(app, dataset, view)
        assert set(drawn) == {0, 1, 2}
        drawn.clear()
        view._permutations_spin.setValue(5)
        _wait_until_idle(app, view)
        assert set(drawn) == {3, 4}
        drawn.clear()
        view._permutations_spin.setValue(4)
        _wait_until_idle(app, view)
        assert drawn == []
    finally:
        _close_widget(view)
