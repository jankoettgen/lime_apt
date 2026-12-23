"""Species selector view: per-species checkboxes to exclude species from display, per dataset.

No analysis logic of its own: this view only edits `dataset.disabled_species`
(`lime_apt.app.load_worker.Dataset`) and emits `selection_changed` so
`main_window.py` can refresh the views that actually use species information
(`mass_spectrum_view`, `multiplicity_view`, `composition_view`,
`coevaporation_view`, `saxey_view`) for the same dataset — none of them read
`dataset.ranges` directly any more, they read `dataset.effective_ranges`,
which is `dataset.ranges` with every disabled species' own ranges removed
(`lime_apt.io.rrng.filter_species`). Deselecting a species is therefore
exactly like deleting its ranges from the .rrng file for those views, without
ever touching the file itself, and the file's full species list is always
one checkbox away from being restored.

Unlike the views it affects, there is only **one** `SpeciesSelectorView` for
the whole window (`main_window.py`'s left column, below the dataset list),
not one per dataset — so, unlike them, `set_dataset` is called again every
time the selected dataset changes, not once at load time. Selection state
itself still lives entirely on `Dataset.disabled_species`, not on this
widget: `_populate` always rebuilds the checkbox list from whichever
dataset `set_dataset` last passed in, so switching the dataset selection
back and forth just re-reads each dataset's own state — this widget itself
holds nothing dataset-specific between calls except the current `_dataset`
reference.

The checkbox list always shows every species the range file defines,
regardless of the current selection — unlike `dataset.effective_ranges`,
which is what would need to be shown to re-select something already
deselected. Colors match the species-colored tables elsewhere
(`mass_spectrum_view`'s range table, in particular): the same
`adapt_species_color` swatch, re-applied on a theme change.

This view sits in the main window's narrow left column (below the dataset
list), not in the wide per-view tab area the rest of `app/` uses — the
usual full-sentence explanation `QLabel` every other view keeps on-screen
would dominate that column at the expense of the checkbox list itself, the
one thing this view actually exists to show. The explanation instead lives
as a tooltip on `_heading_label`, per the rule that every
view still explain itself to a user without access to the code — a tooltip
still satisfies that, unlike a docstring, since it is reachable from the
GUI itself. The "no range file loaded" hint is not folded into the tooltip
this way: it names a state-dependent fact (there is nothing to select
from **right now**), not a fixed explanation of the control, so it stays
an always-visible label, shown only while that state actually holds.
"""

from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QLabel,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app._layout_metrics import EqualButtonsLayout, stack
from lime_apt.app._plot_common import on_theme_changed, species_color, theme_color
from lime_apt.app._widget_common import TruncationAwareListWidget
from lime_apt.core.ion_names import species_name as display_species_name

_NAME_ROLE = Qt.ItemDataRole.UserRole

_EXPLANATION = (
    "Deselect a species to exclude it from every view that uses species information "
    "(mass spectrum ranges, multiplicity, composition, co-evaporation, and the Saxey "
    "range boundaries): its ions are then treated exactly as if its ranges were not in "
    "the range file, without changing the file itself. Kept per dataset — reselect a "
    "species here at any time to bring it back."
)

_SWATCH_SIZE = 12

_INDICATOR_SIZE = 14

# Cache of generated checkmark PNG paths, keyed by the (r, g, b) color
# they were drawn in — see _checkmark_image_path. There are only ever two
# entries in practice (DARK's and LIGHT's own "foreground"), but keying by
# color rather than by theme name keeps this correct even if a color value
# is tweaked without a theme name changing.
_checkmark_cache: dict[tuple[int, int, int], str] = {}


def _color_swatch(color: QColor) -> QIcon:
    pixmap = QPixmap(_SWATCH_SIZE, _SWATCH_SIZE)
    pixmap.fill(color)
    return QIcon(pixmap)


def _rgb_css(color: tuple[int, int, int]) -> str:
    r, g, b = color
    return f"rgb({r}, {g}, {b})"


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linear interpolation from `a` to `b` (`t=0` gives `a`, `t=1` gives `b`), rounded to ints."""
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _checkmark_image_path(color: tuple[int, int, int]) -> str:
    """Path to a small transparent-background checkmark PNG in `color`, generated once per color and cached.

    A Qt Style Sheet has no built-in way to draw a checkmark for
    `QListWidget::indicator:checked` — that comes from the native platform
    style, which is lost entirely as soon as any of this control's states
    are styled at all (see `_apply_theme`). `image: url(...)` is the way
    back in, but only ever loads from a real file path or a Qt resource
    path (`:/...`) — a `data:` URI is silently accepted by the QSS parser
    but never actually rendered (confirmed directly: identical PNG bytes
    rendered zero exact-color pixels via a base64 `url(data:...)` and the
    expected number of them via a plain file path). Hence a real file: one
    is written per distinct color to the OS temp directory the first time
    it's needed and left there for the life of the process — a few hundred
    bytes each, not worth tracking for cleanup, and there are only ever two
    colors in practice (one per theme's `foreground`).
    """
    if color not in _checkmark_cache:
        pixmap = QPixmap(_INDICATOR_SIZE, _INDICATOR_SIZE)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(*color))
        pen.setWidth(2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        # Short leg then long leg of a checkmark, inset from the pixmap's
        # own edges so the 2px-wide stroke isn't clipped at the border.
        painter.drawLine(3, 7, 6, 10)
        painter.drawLine(6, 10, 11, 3)
        painter.end()

        # mkstemp, not NamedTemporaryFile: the file must still exist (and
        # be writable by pixmap.save below) after this function returns —
        # NamedTemporaryFile's own delete-on-close default fights that.
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        pixmap.save(path, "PNG")
        _checkmark_cache[color] = path.replace("\\", "/")
    return _checkmark_cache[color]


class SpeciesSelectorView(QWidget):
    """Checkbox list to exclude individual species from every species-aware view, per dataset."""

    selection_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        # Guards _on_item_changed against the setCheckState calls _populate
        # itself makes while (re)building the list — those must not be
        # mistaken for the user unchecking every species at once.
        self._updating = False

        self._heading_label = QLabel("Species selection")
        heading_font = QFont()
        heading_font.setBold(True)
        self._heading_label.setFont(heading_font)
        self._heading_label.setToolTip(_EXPLANATION)

        self._no_ranges_label = QLabel(
            "No range file loaded. There is nothing to select species from."
        )
        self._no_ranges_label.setWordWrap(True)
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # reserved_width approximates the color swatch icon's own width
        # (see update_truncated_item_tooltips's docstring for why this is
        # a heuristic, not a pixel-exact one) — without it, a species name
        # that only just fits the text metric alone would still visually
        # run past the icon-narrowed space actually available to it.
        self._list = TruncationAwareListWidget(reserved_width=_SWATCH_SIZE)
        self._list.setToolTip(_EXPLANATION)
        self._list.itemChanged.connect(self._on_item_changed)

        self._select_all_button = QPushButton("Select all")
        self._select_all_button.setToolTip("Select every species of this dataset's range file.")
        self._select_all_button.clicked.connect(self._select_all)
        self._remove_all_button = QPushButton("Remove all")
        self._remove_all_button.setToolTip(
            "Deselect every species of this dataset's range file: all ions then count as "
            "unranged. The range file is not changed."
        )
        self._remove_all_button.clicked.connect(self._remove_all)
        # Equally wide: side by side where the column has room for both, one below the other in a
        # narrow column, which stays as narrow as before (issue #134).
        self._buttons = QWidget(self)
        buttons = EqualButtonsLayout(self._buttons)
        buttons.addWidget(self._select_all_button)
        buttons.addWidget(self._remove_all_button)

        # No margins: the heading, the buttons and the list on the edges of the dataset list above
        # (issue #134).
        layout = stack(QVBoxLayout(self))
        layout.addWidget(self._heading_label)
        layout.addWidget(self._buttons)
        layout.addWidget(self._no_ranges_label)
        layout.addWidget(self._list)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._update_buttons()

    def _apply_theme(self, *_args) -> None:
        """Re-style the checkbox indicators: a themed gray box with a checkmark image when checked.

        Fill and border are blends between the theme's own `background`
        and `foreground` (35%/55% of the way there — see `_blend`), which
        by construction differ visibly from the background in *either*
        theme without needing two separate hand-picked gray constants; the
        checkmark itself is drawn in plain `foreground`, "the same color
        as the rest of the text" (see `_checkmark_image_path`).
        """
        background = theme_color("background")
        foreground = theme_color("foreground")
        fill = _blend(background, foreground, 0.35)
        border = _blend(background, foreground, 0.55)
        checkmark_path = _checkmark_image_path(foreground)
        self._list.setStyleSheet(
            "QListWidget::indicator {"
            f" width: {_INDICATOR_SIZE}px;"
            f" height: {_INDICATOR_SIZE}px;"
            f" border: 1px solid {_rgb_css(border)};"
            " border-radius: 2px;"
            f" background-color: {_rgb_css(background)};"
            " }"
            "QListWidget::indicator:checked {"
            f" background-color: {_rgb_css(fill)};"
            f" image: url({checkmark_path});"
            " }"
        )
        if self._dataset is not None:
            self._populate()

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._populate()

    def _populate(self) -> None:
        dataset = self._dataset
        ranges = dataset.ranges if dataset is not None else None
        has_ranges = ranges is not None
        self._no_ranges_label.setVisible(not has_ranges)
        self._list.setVisible(has_ranges)
        if not has_ranges:
            self._update_buttons()
            return

        self._updating = True
        try:
            self._list.clear()
            for name, color_hex in zip(ranges.species_names, ranges.species_colors):
                color = species_color(color_hex)
                item = QListWidgetItem(_color_swatch(color), display_species_name(name))
                item.setData(_NAME_ROLE, name)  # the key `disabled_species` holds: the name as the range file writes it
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Unchecked
                    if name in dataset.disabled_species
                    else Qt.CheckState.Checked
                )
                self._list.addItem(item)
        finally:
            self._updating = False
        self._list.update_item_tooltips()
        self._update_buttons()

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._updating or self._dataset is None:
            return
        name = item.data(_NAME_ROLE)
        if item.checkState() == Qt.CheckState.Checked:
            self._dataset.disabled_species.discard(name)
        else:
            self._dataset.disabled_species.add(name)
        self._update_buttons()
        self.selection_changed.emit()

    def _select_all(self) -> None:
        self._set_all(Qt.CheckState.Checked)

    def _remove_all(self) -> None:
        self._set_all(Qt.CheckState.Unchecked)

    def _set_all(self, state: Qt.CheckState) -> None:
        """Set every species' box to `state` and announce it as one change of the selection.

        `_updating` keeps `_on_item_changed` out while the boxes are set: it would emit
        `selection_changed`, and every species-aware view would compute, once per species.
        """
        self._updating = True
        try:
            for row in range(self._list.count()):
                self._list.item(row).setCheckState(state)
        finally:
            self._updating = False
        names = {self._list.item(row).data(_NAME_ROLE) for row in range(self._list.count())}
        if state == Qt.CheckState.Checked:
            self._dataset.disabled_species -= names
        else:
            self._dataset.disabled_species |= names
        self._update_buttons()
        self.selection_changed.emit()

    def _update_buttons(self) -> None:
        """Gray out a button that has nothing to do: both without a range file."""
        states = []
        if self._dataset is not None and self._dataset.ranges is not None:
            states = [self._list.item(row).checkState() for row in range(self._list.count())]
        self._select_all_button.setEnabled(Qt.CheckState.Unchecked in states)
        self._remove_all_button.setEnabled(Qt.CheckState.Checked in states)
