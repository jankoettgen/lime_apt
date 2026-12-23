"""The window of the small field game opened from the About dialog (logic: `_about_extras.py`).

A modeless top-level window that deletes itself when closed. It reads and writes nothing outside
itself: no `QSettings`, no files, no export, no high score, and it never touches a dataset or a result.
The limes are `resources/limette.png`, the cut-out lime of the loading indicator.

Left click opens a cell, right click sets a flag. The PME of the field appears when the game is over,
never while it is going on (`Board.pme_percent`). The key E switches the numbers to element symbols.
"""

from __future__ import annotations

from importlib import resources

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap, QPolygon
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from lime_apt.app import _about_extras as game

CELL = 30  # logical pixels
OBJECT_NAME = "about_extras_window"

# One color per neighbour count 1..8, mid-tones that read on a light and on a dark background.
_NUMBER_COLORS = (
    QColor(70, 130, 230),
    QColor(60, 160, 70),
    QColor(225, 80, 80),
    QColor(150, 100, 220),
    QColor(200, 130, 40),
    QColor(40, 170, 170),
    QColor(150, 150, 150),
    QColor(200, 200, 90),
)


def _load_lime() -> QPixmap:
    source = resources.files("lime_apt.app") / "resources" / "limette.png"
    with resources.as_file(source) as path:
        return QPixmap(str(path))


class _BoardWidget(QWidget):
    """The field, painted by hand; mouse presses go to the board."""

    def __init__(self, window: ExtrasWindow) -> None:
        super().__init__(window)
        self._owner = window
        self._lime = _load_lime()
        self.setAccessibleName("Field")
        self._resize_to_board()

    def _resize_to_board(self) -> None:
        rows, columns = self._owner.board.shape
        self.setFixedSize(QSize(columns * CELL, rows * CELL))

    def _cell_at(self, point: QPoint) -> tuple[int, int] | None:
        row, column = point.y() // CELL, point.x() // CELL
        rows, columns = self._owner.board.shape
        return (row, column) if 0 <= row < rows and 0 <= column < columns else None

    def mousePressEvent(self, event) -> None:
        cell = self._cell_at(event.position().toPoint())
        if cell is not None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._owner.board.reveal(*cell)
            elif event.button() == Qt.MouseButton.RightButton:
                self._owner.board.toggle_flag(*cell)
            self._owner.board_changed()
        event.accept()

    def paintEvent(self, event) -> None:
        board = self._owner.board
        palette = self.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setBold(True)
        font.setPixelSize(int(CELL * 0.5))
        painter.setFont(font)
        hidden = palette.button().color()
        shown = palette.base().color()
        light, dark = hidden.lighter(130), hidden.darker(150)
        rows, columns = board.shape
        for r in range(rows):
            for c in range(columns):
                rect = QRect(c * CELL, r * CELL, CELL, CELL)
                inner = rect.adjusted(2, 2, -2, -2)
                if not board.revealed[r, c]:
                    painter.fillRect(rect, hidden)
                    painter.fillRect(QRect(rect.left(), rect.top(), CELL, 2), light)
                    painter.fillRect(QRect(rect.left(), rect.top(), 2, CELL), light)
                    painter.fillRect(QRect(rect.left(), rect.bottom() - 1, CELL, 2), dark)
                    painter.fillRect(QRect(rect.right() - 1, rect.top(), 2, CELL), dark)
                    if board.flags[r, c]:
                        self._paint_flag(painter, inner)
                    continue
                exploded = board.exploded == (r, c)
                painter.fillRect(rect, QColor(200, 60, 60) if exploded else shown)
                painter.setPen(dark)
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
                if board.mines[r, c]:
                    painter.drawPixmap(inner, self._lime)
                elif board.counts[r, c]:
                    painter.setPen(_NUMBER_COLORS[board.counts[r, c] - 1])
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, game.cell_label(int(board.counts[r, c]), self._owner.elements))
        painter.end()

    @staticmethod
    def _paint_flag(painter: QPainter, rect: QRect) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(210, 50, 50))
        x, top, bottom = rect.center().x(), rect.top() + 2, rect.bottom() - 2
        painter.drawPolygon(QPolygon([QPoint(x, top), QPoint(x, top + 10), QPoint(x - 8, top + 5)]))
        painter.setBrush(QColor(60, 60, 60))
        painter.drawRect(QRect(x, top, 2, bottom - top))
        painter.drawRect(QRect(x - 6, bottom - 1, 12, 3))


class ExtrasWindow(QWidget):
    """The game window. `rng` lets a test fix the field; by default each game is a new random one."""

    def __init__(self, parent: QWidget | None = None, rng: np.random.Generator | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName(OBJECT_NAME)
        self.setWindowTitle("Limes")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._rng = rng if rng is not None else np.random.default_rng()
        self.elements = False  # numbers (default) or element symbols
        self.board = self._new_board()

        self._status = QLabel()
        self._status.setObjectName("about_extras_status")
        self._result = QLabel()
        self._result.setObjectName("about_extras_result")
        self._field = _BoardWidget(self)
        hint = QLabel("Left click: open a cell. Right click: flag a lime.")
        hint.setWordWrap(True)
        again = QPushButton("New game")
        again.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        again.clicked.connect(self._new_game)

        top = QHBoxLayout()
        top.addWidget(self._status, 1)
        top.addWidget(again)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self._field, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._result)
        layout.addWidget(hint)
        self.board_changed()

    def _new_board(self) -> game.Board:
        return game.Board(game.DEFAULT_ROWS, game.DEFAULT_COLUMNS, game.DEFAULT_MINES, self._rng)

    def _new_game(self) -> None:
        self.board = self._new_board()
        self.board_changed()

    def board_changed(self) -> None:
        """Refresh the texts and the field after a move. The PME is set only when the game is over."""
        board = self.board
        self._status.setText(f"Limes left: {board.flags_left}")
        pme = board.pme_percent()
        if board.state == game.PLAYING or pme is None:
            self._result.setText("")
        else:
            outcome = "You found every safe cell." if board.state == game.WON else "That was a lime."
            self._result.setText(f"{outcome} PME of the field: {pme:.1f} %")
        self._field.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_E and not event.modifiers():
            self.elements = not self.elements
            self._field.update()
            event.accept()
            return
        super().keyPressEvent(event)
