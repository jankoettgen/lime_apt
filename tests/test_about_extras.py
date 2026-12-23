"""The logic of the small game in the About dialog (`app/_about_extras.py`), without Qt.

Expected values are worked out by hand on a 3 x 3 field with mines (limes) at (0, 0) and (0, 2):

    M . M        counts   M 2 M
    . . .                 1 2 1
    . . .                 0 0 0

(0, 1) and (1, 1) touch both limes (2); (1, 0) and (1, 2) touch one; the bottom row touches none.
Of the 7 safe cells two have at least two limes around them: the PME is 2 / 7 = 28.571... %.
"""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.app import _about_extras as extras


def _field(mines, shape=(3, 3)) -> extras.Board:
    mask = np.zeros(shape, dtype=bool)
    for cell in mines:
        mask[cell] = True
    return extras.Board.from_mines(mask)


def _small() -> extras.Board:
    return _field([(0, 0), (0, 2)])


def test_neighbour_counts_match_the_hand_calculation():
    board = _small()
    expected = np.array([[0, 2, 0], [1, 2, 1], [0, 0, 0]])
    counts = board.counts.copy()
    counts[board.mines] = 0  # a lime's own number is not shown
    assert (counts == expected).all()
    assert board.mine_count == 2


def test_a_corner_has_three_neighbours_and_the_middle_eight():
    full = _field([(r, c) for r in range(3) for c in range(3) if (r, c) != (1, 1)])
    assert full.counts[1, 1] == 8
    one = _field([(0, 0), (0, 1), (1, 0)])
    assert one.counts[1, 1] == 3 and one.counts[0, 0] == 2


def test_the_number_of_limes_is_as_asked_and_the_first_click_is_safe():
    for seed in range(60):
        for first in ((0, 0), (4, 4), (8, 8), (0, 8)):
            board = extras.Board(9, 9, 10, np.random.default_rng(seed))
            assert board.mine_count == 0 and board.state == extras.PLAYING  # nothing placed before the click
            board.reveal(*first)
            assert board.mine_count == 10
            assert not board.mines[first]
            assert board.state != extras.LOST
            assert board.revealed[first]


def test_the_same_seed_gives_the_same_field_and_the_global_random_state_is_untouched():
    before = np.random.get_state()[1].copy()
    a = extras.Board(9, 9, 10, np.random.default_rng(5))
    b = extras.Board(9, 9, 10, np.random.default_rng(5))
    c = extras.Board(9, 9, 10, np.random.default_rng(6))
    for board in (a, b, c):
        board.reveal(4, 4)
    assert (a.mines == b.mines).all()
    assert not (a.mines == c.mines).all()
    assert (np.random.get_state()[1] == before).all()


def test_too_many_limes_for_the_field_is_refused():
    with pytest.raises(ValueError):
        extras.Board(3, 3, 9, np.random.default_rng(0))  # the first click must have a cell left
    with pytest.raises(ValueError):
        extras.Board(3, 3, -1, np.random.default_rng(0))


def test_flood_fill_opens_the_empty_region_and_stops_at_the_numbers():
    board = _small()
    board.reveal(2, 2)
    assert board.revealed.sum() == 6
    assert board.revealed[1:].all() and not board.revealed[0].any()
    assert board.state == extras.PLAYING


def test_flood_fill_does_not_open_a_flagged_cell():
    board = _small()
    board.toggle_flag(2, 0)
    board.reveal(2, 2)
    assert not board.revealed[2, 0] and board.flags[2, 0]
    assert board.revealed[2, 1] and board.revealed[2, 2]


def test_revealing_every_safe_cell_wins():
    board = _small()
    board.reveal(2, 2)
    board.reveal(0, 1)
    assert board.state == extras.WON
    assert board.revealed.sum() == 7 and not board.revealed[board.mines].any()


def test_revealing_a_lime_loses_and_shows_all_limes():
    board = _small()
    board.reveal(0, 0)
    assert board.state == extras.LOST
    assert board.exploded == (0, 0)
    assert board.revealed[board.mines].all()


def test_nothing_changes_after_the_game_is_over():
    board = _small()
    board.reveal(0, 0)
    revealed = board.revealed.copy()
    board.reveal(2, 2)
    board.toggle_flag(1, 1)
    assert (board.revealed == revealed).all() and not board.flags.any()


def test_flags_toggle_block_reveals_and_count():
    board = _small()
    assert board.flags_left == 2
    board.toggle_flag(0, 0)
    assert board.flags[0, 0] and board.flags_left == 1
    board.reveal(0, 0)  # a flagged cell is not opened
    assert board.state == extras.PLAYING and not board.revealed[0, 0]
    board.toggle_flag(0, 0)
    assert not board.flags[0, 0] and board.flags_left == 2
    board.reveal(2, 2)
    board.toggle_flag(2, 2)  # a revealed cell takes no flag
    assert not board.flags[2, 2]


def test_the_pme_is_known_only_when_the_game_is_over():
    """PME = share of the safe cells with at least two lime neighbours, in percent; None while playing."""
    board = _small()
    assert board.pme_percent() is None
    board.reveal(2, 2)
    assert board.pme_percent() is None
    board.reveal(0, 1)
    assert board.state == extras.WON
    assert board.pme_percent() == pytest.approx(200 / 7)
    lost = _small()
    lost.reveal(0, 0)
    assert lost.pme_percent() == pytest.approx(200 / 7)  # a property of the field, not of how it ended


def test_the_pme_of_a_field_with_no_cell_touching_two_limes_is_zero():
    board = _field([(0, 1)], shape=(1, 3))
    board.reveal(0, 1)
    assert board.state == extras.LOST
    assert board.pme_percent() == 0.0


def test_cell_labels_are_numbers_or_element_symbols():
    assert [extras.cell_label(n, False) for n in range(9)] == ["", "1", "2", "3", "4", "5", "6", "7", "8"]
    assert [extras.cell_label(n, True) for n in range(9)] == ["", "H", "He", "Li", "Be", "B", "C", "N", "O"]


def test_seven_quick_clicks_trigger_and_the_count_starts_again():
    now = [0.0]
    clicks = extras.ClickSequence(clock=lambda: now[0])
    results = []
    for _ in range(7):
        now[0] += 0.3
        results.append(clicks.register())
    assert results == [False] * 6 + [True]
    for _ in range(6):
        now[0] += 0.3
        assert not clicks.register()  # reset after the trigger: six more are not seven
    now[0] += 0.3
    assert clicks.register()


def test_six_clicks_or_a_pause_over_two_seconds_do_not_trigger():
    now = [0.0]
    clicks = extras.ClickSequence(clock=lambda: now[0])
    for _ in range(6):
        now[0] += 0.5
        assert not clicks.register()
    now[0] += 2.5  # too long since the sixth: this click is the first of a new run
    assert not clicks.register()
    for _ in range(5):
        now[0] += 0.5
        assert not clicks.register()
    now[0] += 0.5
    assert clicks.register()


def test_a_gap_of_exactly_two_seconds_still_counts():
    now = [0.0]
    clicks = extras.ClickSequence(clock=lambda: now[0])
    results = []
    for _ in range(7):
        now[0] += 2.0
        results.append(clicks.register())
    assert results[-1] is True
