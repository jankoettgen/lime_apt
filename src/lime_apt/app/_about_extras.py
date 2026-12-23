"""A small field game for the About dialog: the logic, without Qt.

The limes are the mines. A number counts the limes among the (up to) 8 neighbours of a cell; the first
click is never a lime, an empty cell opens its neighbourhood (flood fill), and a flag marks a cell
the player takes for a lime. The game keeps no state outside its `Board`: no settings, no files, no
high score, and it knows nothing of any dataset or result.

Randomness comes from the `numpy.random.Generator` the caller passes in; the global NumPy random
state is never used.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

PLAYING = "playing"
WON = "won"
LOST = "lost"

# What a number of neighbouring limes (1 to 8) is called in the element mode.
ELEMENT_SYMBOLS = ("H", "He", "Li", "Be", "B", "C", "N", "O")

DEFAULT_ROWS = 9
DEFAULT_COLUMNS = 9
DEFAULT_MINES = 10


def cell_label(count: int, elements: bool) -> str:
    """The text of a revealed cell with `count` neighbouring limes: "" for none, else the number, or in
    the element mode the symbol of the element with that atomic number (1 H ... 8 O)."""
    if count <= 0:
        return ""
    return ELEMENT_SYMBOLS[count - 1] if elements else str(count)


def _neighbour_counts(mines: np.ndarray) -> np.ndarray:
    """For every cell the number of limes among its 8 neighbours (the cell itself not counted)."""
    rows, columns = mines.shape
    padded = np.zeros((rows + 2, columns + 2), dtype=np.int8)
    padded[1:-1, 1:-1] = mines
    total = np.zeros((rows, columns), dtype=np.int8)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            if (dr, dc) != (1, 1):
                total += padded[dr : dr + rows, dc : dc + columns]
    return total


class Board:
    """One game. Cells are `(row, column)`. Limes are placed at the first `reveal`, avoiding the cell
    clicked, so the first click is always safe; `from_mines` makes a board with a given layout.

    `state` is `PLAYING`, `WON` (every safe cell revealed) or `LOST` (a lime was revealed; every lime
    is then shown and `exploded` is the cell that was clicked).
    """

    def __init__(self, rows: int, columns: int, mines: int, rng: np.random.Generator) -> None:
        if rows < 1 or columns < 1:
            raise ValueError("the field needs at least one cell")
        if not 0 <= mines <= rows * columns - 1:
            raise ValueError(f"{mines} limes do not fit a field of {rows * columns} cells with a safe first click")
        self._rng = rng
        self.total_mines = mines
        self.mines = np.zeros((rows, columns), dtype=bool)
        self.counts = np.zeros((rows, columns), dtype=np.int8)
        self.revealed = np.zeros((rows, columns), dtype=bool)
        self.flags = np.zeros((rows, columns), dtype=bool)
        self.state = PLAYING
        self.exploded: tuple[int, int] | None = None
        self._placed = False

    @classmethod
    def from_mines(cls, mines: np.ndarray) -> Board:
        """A board whose limes are the True cells of `mines` (already placed: no first-click rule)."""
        mines = np.asarray(mines, dtype=bool)
        board = cls(mines.shape[0], mines.shape[1], 0, np.random.default_rng(0))
        board.mines = mines.copy()
        board.total_mines = int(mines.sum())
        board.counts = _neighbour_counts(board.mines)
        board._placed = True
        return board

    @property
    def shape(self) -> tuple[int, int]:
        return self.mines.shape

    @property
    def mine_count(self) -> int:
        """The number of limes on the field (0 until the first click has placed them)."""
        return int(self.mines.sum())

    @property
    def flags_left(self) -> int:
        """Limes minus flags set; negative when more flags are set than there are limes."""
        return self.total_mines - int(self.flags.sum())

    def _place(self, safe: tuple[int, int]) -> None:
        cells = self.mines.size
        choices = np.delete(np.arange(cells), np.ravel_multi_index(safe, self.shape))
        chosen = self._rng.choice(choices, size=self.total_mines, replace=False)
        self.mines.flat[chosen] = True
        self.counts = _neighbour_counts(self.mines)
        self._placed = True

    def toggle_flag(self, row: int, column: int) -> None:
        """Set or remove a flag; ignored on a revealed cell and once the game is over."""
        if self.state != PLAYING or self.revealed[row, column]:
            return
        self.flags[row, column] = not self.flags[row, column]

    def reveal(self, row: int, column: int) -> None:
        """Open a cell (ignored when flagged, already open, or the game is over). A lime loses the game;
        a cell with no limes around it opens its neighbours too, and so on (flood fill)."""
        if self.state != PLAYING or self.flags[row, column] or self.revealed[row, column]:
            return
        if not self._placed:
            self._place((row, column))
        if self.mines[row, column]:
            self.state = LOST
            self.exploded = (row, column)
            self.revealed[self.mines] = True
            return
        rows, columns = self.shape
        stack = [(row, column)]
        while stack:
            r, c = stack.pop()
            if self.revealed[r, c] or self.flags[r, c]:
                continue
            self.revealed[r, c] = True
            if self.counts[r, c] == 0:
                for nr in range(max(r - 1, 0), min(r + 2, rows)):
                    for nc in range(max(c - 1, 0), min(c + 2, columns)):
                        if not self.revealed[nr, nc]:
                            stack.append((nr, nc))
        if self.revealed[~self.mines].all():
            self.state = WON

    def pme_percent(self) -> float | None:
        """The "PME" of the field, in percent; `None` while the game is still going.

        As in atom probe multi-hit analysis, where PME is the fraction of ions that belong to a
        multiple event, here it is the share of the *safe* cells (those without a lime) that have at
        least two limes among their 8 neighbours: 100 * (safe cells with a neighbour count of 2 or
        more) / (safe cells). It is a property of the field alone, the same whether the game was won
        or lost, and it is meant to be shown only when the game is over; a field with no safe cell
        (not possible with a safe first click) would give 0.
        """
        if self.state == PLAYING:
            return None
        safe = ~self.mines
        n_safe = int(safe.sum())
        if n_safe == 0:
            return 0.0
        return 100.0 * int((safe & (self.counts >= 2)).sum()) / n_safe


class ClickSequence:
    """Counts quick successive clicks: `register()` is True on the `count`-th click that follows the
    one before within `window_s` seconds, and the count then starts again. A longer pause makes the
    click the first of a new run. `clock` is injectable for tests."""

    def __init__(
        self,
        count: int = 7,
        window_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._count = count
        self._window_s = window_s
        self._clock = clock
        self._clicks = 0
        self._last = 0.0

    def register(self) -> bool:
        now = self._clock()
        if self._clicks and now - self._last > self._window_s:
            self._clicks = 0
        self._clicks += 1
        self._last = now
        if self._clicks >= self._count:
            self._clicks = 0
            return True
        return False
