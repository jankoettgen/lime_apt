"""The export dialog of one plot (issue #27): settings on the left, a live preview on the right.

Every change of a setting re-renders the preview through `_plot_export.render_preview`, the same
code the export itself runs, at a resolution that fits the preview area: the layout is in pt, so
the preview is the exported picture at a lower DPI. Each preview render, like the export, is one
synchronous call that sets the plot back before it returns (see `_plot_export`).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app import _fonts
from lime_apt.app._fonts import DEFAULT_EXPORT_FONT, FALLBACK_EXPORT_FONT
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_export import (
    FORMAT_NAMES,
    LIGHT_STYLE,
    PNG,
    SCREEN_STYLE,
    ExportablePlot,
    ExportSettings,
    export_plot,
    last_export_dir,
    remember_export_dir,
    render_preview,
)

PREVIEW_SIZE = QSize(520, 400)

_EXPLANATION = (
    "Exports this plot as it is shown — the current zoom, color scale and settings of the view — "
    "not the whole window. Line width and font size are in points (1 pt = 1/72 inch) at the "
    "chosen size, so a figure keeps its proportions whatever the resolution. The parameters the "
    "plot was made from (dataset, range file, the view's settings, the axis ranges) are written "
    "into the file and, if \"Write metadata file\" is checked, into a text file of the same name "
    "beside it. Maps are "
    "embedded as images in SVG and PDF; axes, lines and text stay vector graphics."
)


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "plot"


class PlotExportDialog(QDialog):
    """Settings, live preview and the "Export…" button for one `ExportablePlot`."""

    def __init__(self, entry: ExportablePlot, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._entry = entry
        self.setWindowTitle(f"Export plot: {entry.title}")
        settings = ExportSettings.load()
        if settings.fmt not in entry.formats:
            settings.fmt = PNG
        self.exported: list[Path] = []

        explanation = QLabel(_EXPLANATION)
        explanation.setWordWrap(True)

        self._format_combo = QComboBox(self)
        for fmt in entry.formats:
            self._format_combo.addItem(FORMAT_NAMES[fmt], userData=fmt)
        self._format_combo.setCurrentIndex(max(0, self._format_combo.findData(settings.fmt)))
        self._format_combo.setToolTip(
            "PNG: an image of the chosen resolution. SVG and PDF: vector graphics, maps embedded "
            "as images."
            + (" A 3D view is an image in every format (its on-screen rendering), so no SVG." if entry.is_gl else "")
        )

        # A square plot's frame is square by default: its height follows the width until it is set
        # (issue #83), and is remembered apart from the other plots' height (`ExportSettings`).
        self._remembered = settings
        self._height_follows_width = entry.square and not settings.square_height_mm
        if entry.square:
            height = settings.width_mm if self._height_follows_width else settings.square_height_mm
        else:
            height = settings.height_mm
        self._width_spin = self._mm_spin(settings.width_mm, "Width of the whole figure (axes, labels and color bar included).")
        self._height_spin = self._mm_spin(height, "Height of the whole figure.")
        if entry.is_gl:
            self._width_spin.setToolTip(
                "Width of the frame. The 3D image with its color bar is fitted into width × height "
                "without distortion and centered; the size line below the preview gives the area "
                "it occupies."
            )
            self._height_spin.setToolTip("Height of the frame the 3D image is fitted into (see the width).")
        if entry.square:
            self._width_spin.setToolTip(
                "Width of the frame. The plot area of this plot is square: the largest square that "
                "fits with its axes, labels and color bar, centered; the size line below the "
                "preview gives the area the figure occupies."
            )
            self._height_spin.setToolTip(
                "Height of the frame the square plot is fitted into (see the width). It follows the "
                "width -- a square frame -- until you set it; set it to the width to let it follow "
                "again. Remembered for the plots with a square plot area, apart from the others."
            )
            self._width_spin.valueChanged.connect(self._on_width_changed)
            self._height_spin.valueChanged.connect(self._on_height_changed)

        self._dpi_spin = SpinBox(self)
        self._dpi_spin.setRange(72, 2400)
        self._dpi_spin.setSingleStep(50)
        self._dpi_spin.setValue(settings.dpi)
        self._dpi_spin.setSuffix(" dpi")
        self._dpi_spin.setToolTip(
            "Pixels per inch of a PNG. SVG and PDF are vector graphics and do not depend on it"
            + (" (except the 3D image, which is the on-screen rendering in every format)." if entry.is_gl else ".")
        )

        self._line_spin = DoubleSpinBox(self)
        self._line_spin.setRange(0.1, 10.0)
        self._line_spin.setSingleStep(0.25)
        self._line_spin.setDecimals(2)
        self._line_spin.setValue(settings.line_width_pt)
        self._line_spin.setSuffix(" pt")
        self._line_spin.setToolTip(
            "Width of every data line: curves, bar outlines and error bars, whatever their width "
            "on screen. Grid, frame, guide lines and markers keep their proportion to it (a 2 pixel "
            "line on screen becomes twice this); on maps it acts on those."
        )

        self._font_spin = SpinBox(self)
        self._font_spin.setRange(4, 36)
        self._font_spin.setValue(settings.font_size_pt)
        self._font_spin.setSuffix(" pt")
        self._font_spin.setToolTip("Size of axis labels, tick labels, legend and other text in the plot.")

        _fonts.register_fonts()  # Carlito in the list, also when the app was not started through `main`
        self._family_combo = QComboBox(self)
        # "@..." are Windows' vertical variants of East Asian fonts.
        families = sorted(
            {f for f in QFontDatabase.families() if not f.startswith("@") and _fonts.font_installed(f)}, key=str.casefold
        )
        if settings.font_family not in families:
            # A remembered or default font that is not installed here (Calibri on Linux): kept as
            # the choice, the export takes its fallback (the note below the field says which).
            self._family_combo.addItem(f"{settings.font_family} (not installed)", userData=settings.font_family)
        for family in families:
            self._family_combo.addItem(family, userData=family)
        self._family_combo.setCurrentIndex(max(0, self._family_combo.findData(settings.font_family)))
        self._family_combo.setToolTip(
            f"Font of all text in the exported plot; the screen keeps the system font. Default "
            f"{DEFAULT_EXPORT_FONT}. Where the chosen font is not installed the export takes "
            f"{DEFAULT_EXPORT_FONT}, and without it {FALLBACK_EXPORT_FONT}, which comes with LIME and has "
            f"{DEFAULT_EXPORT_FONT}'s letter widths. PDF embeds the font; SVG names it, with "
            f"{FALLBACK_EXPORT_FONT} as the alternative for {DEFAULT_EXPORT_FONT}."
        )
        self._family_note = QLabel(self)
        self._family_note.setWordWrap(True)

        self._style_combo = QComboBox(self)
        self._style_combo.addItem("Light background", userData=LIGHT_STYLE)
        self._style_combo.addItem("As on screen", userData=SCREEN_STYLE)
        self._style_combo.setCurrentIndex(max(0, self._style_combo.findData(settings.style)))
        self._style_combo.setToolTip(
            "Light background: dark text and lines on white, whatever the theme of the window "
            "(for print). As on screen: the window's current theme."
        )

        self._legend_check = QCheckBox("Legend", self)
        self._legend_check.setChecked(settings.legend)
        self._legend_check.setEnabled(entry.has_legend)
        self._legend_check.setToolTip(
            "Whether the exported picture has the plot's legend. Without it the axis ranges stay as "
            "shown, also where the view made room for the legend. Grayed out for a plot without a legend."
        )

        self._metadata_check = QCheckBox("Write metadata file", self)
        self._metadata_check.setChecked(settings.write_metadata_file)
        self._metadata_check.setToolTip(
            "Also write <name>.txt beside the file, as key = value lines in sections. Not needed to "
            "keep the metadata: they are in the exported file itself either way — in a PNG as the "
            "text chunk \"LIME plot parameters\", in an SVG as its <metadata> element, in a PDF as "
            "the document information (Subject); a data export (CSV) has them as comment lines "
            "above its header. Off by default; the choice is remembered."
        )

        form = QFormLayout()
        form.addRow("Format:", self._format_combo)
        form.addRow("Width:", self._width_spin)
        form.addRow("Height:", self._height_spin)
        form.addRow("Resolution:", self._dpi_spin)
        form.addRow("Line width:", self._line_spin)
        form.addRow("Font:", self._family_combo)
        form.addRow("", self._family_note)
        form.addRow("Font size:", self._font_spin)
        form.addRow("Style:", self._style_combo)
        form.addRow("", self._legend_check)
        form.addRow("", self._metadata_check)

        self._size_label = QLabel(self)
        self._size_label.setWordWrap(True)
        self._message_label = QLabel(self)
        self._message_label.setWordWrap(True)
        self._message_label.setVisible(False)

        left = QVBoxLayout()
        left.addWidget(explanation)
        left.addLayout(form)
        left.addWidget(self._size_label)
        left.addWidget(self._message_label)
        left.addStretch(1)

        self._preview = QLabel(self)
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumSize(PREVIEW_SIZE)
        self._preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._preview.setFrameShape(QFrame.Shape.StyledPanel)
        self._preview.setToolTip("The exported picture, at a lower resolution.")

        body = QHBoxLayout()
        left_widget = QWidget(self)
        left_widget.setLayout(left)
        left_widget.setMaximumWidth(380)
        body.addWidget(left_widget)
        body.addWidget(self._preview, 1)

        self._buttons = QDialogButtonBox(self)
        self._export_button = self._buttons.addButton("Export…", QDialogButtonBox.ButtonRole.AcceptRole)
        self._buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self._on_export)
        self._buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(self._buttons)

        # Re-render the preview once the settings stop changing (a timer of the dialog, not
        # `QTimer.singleShot`, which would outlive the dialog).
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self.update_preview)
        for spin in (self._width_spin, self._height_spin, self._dpi_spin, self._line_spin, self._font_spin):
            spin.valueChanged.connect(self._schedule_preview)
        for combo in (self._format_combo, self._family_combo, self._style_combo):
            combo.currentIndexChanged.connect(self._schedule_preview)
        self._legend_check.toggled.connect(self._schedule_preview)
        self._family_combo.currentIndexChanged.connect(self._update_family_note)
        self._update_family_note()
        self._format_combo.currentIndexChanged.connect(self._update_enabled)
        self._update_enabled()
        self.update_preview()

    def _mm_spin(self, value: float, tooltip: str) -> QDoubleSpinBox:
        spin = DoubleSpinBox(self)
        spin.setRange(20.0, 1000.0)
        spin.setDecimals(1)
        spin.setSingleStep(5.0)
        spin.setValue(value)
        spin.setSuffix(" mm")
        spin.setToolTip(tooltip)
        spin.setKeyboardTracking(False)
        return spin

    # --- state ------------------------------------------------------------------------------

    def settings(self) -> ExportSettings:
        return ExportSettings(
            width_mm=self._width_spin.value(),
            height_mm=self._height_spin.value(),
            dpi=self._dpi_spin.value(),
            line_width_pt=self._line_spin.value(),
            font_size_pt=self._font_spin.value(),
            font_family=self._family_combo.currentData(),
            fmt=self._format_combo.currentData(),
            style=self._style_combo.currentData(),
            write_metadata_file=self._metadata_check.isChecked(),
            legend=self._legend_check.isChecked(),
        )

    def _on_width_changed(self, width: float) -> None:
        if self._height_follows_width:
            self._height_spin.blockSignals(True)
            self._height_spin.setValue(width)
            self._height_spin.blockSignals(False)

    def _on_height_changed(self, height: float) -> None:
        """A height set by hand is the frame's from now on; one set to the width follows it again."""
        self._height_follows_width = abs(height - self._width_spin.value()) < 0.05

    def settings_to_remember(self, settings: ExportSettings) -> ExportSettings:
        """`settings` as they are stored after an export: a square plot's height goes to
        `square_height_mm` (0 while it follows the width) and leaves the other plots' height as it
        was; another plot's leaves the square plots' as it was."""
        if self._entry.square:
            square_height = 0.0 if self._height_follows_width else settings.height_mm
            return replace(settings, height_mm=self._remembered.height_mm, square_height_mm=square_height)
        return replace(settings, square_height_mm=self._remembered.square_height_mm)

    def resizeEvent(self, event) -> None:
        """Keep the dialog as tall as its layout needs at its current width.

        Qt takes a dialog's minimum height from the layout at its minimum *width*; the word-wrapped
        texts of the left column (the explanation, the note under "Font", the size line) need more
        height the narrower they get, and a dialog dragged to a height that suits the unwrapped
        text cut the last line of the note off. The minimum height follows `heightForWidth`."""
        super().resizeEvent(event)
        layout = self.layout()
        if layout is not None:
            self.setMinimumHeight(max(layout.minimumSize().height(), layout.minimumHeightForWidth(self.width())))

    def _update_family_note(self, *_args) -> None:
        wanted = self._family_combo.currentData()
        used = _fonts.export_font_family(wanted)
        self._family_note.setText("" if used == wanted else f"{wanted} is not installed; the export uses {used}.")
        self._family_note.setVisible(used != wanted)

    def _update_enabled(self, *_args) -> None:
        self._dpi_spin.setEnabled(self._format_combo.currentData() == PNG or self._entry.is_gl)

    def _schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    def _show_message(self, text: str) -> None:
        self._message_label.setText(text)
        self._message_label.setVisible(bool(text))

    def update_preview(self) -> None:
        """Render the preview now (otherwise done shortly after a setting changes)."""
        self._preview_timer.stop()
        settings = self.settings()
        refusal = self._entry.refusal_message()
        self._export_button.setEnabled(refusal is None)
        self._show_message(refusal or "")
        try:
            image, size = render_preview(self._entry, settings, self._preview.size().boundedTo(QSize(1600, 1200)).expandedTo(PREVIEW_SIZE))
        except Exception as exc:  # noqa: BLE001 - shown in the dialog, not swallowed
            self._preview.setPixmap(QPixmap())
            self._preview.setText("No preview")
            self._show_message(f"The preview failed: {exc}")
            return
        self._preview.setPixmap(QPixmap.fromImage(image))
        text = f"{size.width_mm:.1f} × {size.height_mm:.1f} mm"
        if settings.fmt == PNG:
            w = round(size.width_mm / 25.4 * settings.dpi)
            h = round(size.height_mm / 25.4 * settings.dpi)
            text += f", {w} × {h} pixels"
        if size.occupied_mm is not None:
            figure = "the 3D figure" if self._entry.is_gl else "the figure"
            text += f"; {figure} occupies {size.occupied_mm[0]:.1f} × {size.occupied_mm[1]:.1f} mm of it"
        if size.gl_image_dpi is not None:
            text += (
                f". The 3D image is its on-screen rendering, cut to the sample: about "
                f"{size.gl_image_dpi:.0f} dpi at this size, whatever the resolution chosen."
            )
        if size.too_small and self._entry.is_gl:
            text += (
                ". ⚠ The frame is too small for the figure, which is cut off: make it larger "
                "or the font smaller."
            )
        elif size.too_small and size.min_size_mm is not None:
            # Whole millimeters, rounded up, so that the size named does fit.
            width, height = (math.ceil(v - 1e-6) for v in size.min_size_mm)
            text += (
                f". ⚠ The frame is too small for the figure: its names overlap, or it does not fit. "
                f"It needs at least {width} × {height} mm at {settings.font_size_pt} pt; make the "
                "frame larger or the font smaller."
            )
        elif size.too_small:
            text += (
                ". ⚠ The frame is too small for the figure: its names overlap, or it does not fit; "
                "make it larger or the font smaller."
            )
        if size.warning:
            text += f". ⚠ {size.warning}"
        self._size_label.setText(text)

    # --- export -----------------------------------------------------------------------------

    def default_file_name(self) -> str:
        return default_file_name(self._entry)

    def _ask_path(self, settings: ExportSettings) -> str:
        directory = last_export_dir()
        start = str(Path(directory) / f"{self.default_file_name()}.{settings.fmt}") if directory else f"{self.default_file_name()}.{settings.fmt}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export plot", start, f"{settings.fmt.upper()} files (*.{settings.fmt})"
        )
        return path

    def _on_export(self) -> None:
        settings = self.settings()
        refusal = self._entry.refusal_message()
        if refusal is not None:
            self._show_message(refusal)
            return
        path = self._ask_path(settings)
        if not path:
            return
        try:
            self.exported = export_plot(self._entry, path, settings)
        except Exception as exc:  # noqa: BLE001 - shown in the dialog, not swallowed
            self._show_message(f"The export failed: {exc}")
            return
        self.settings_to_remember(settings).save()
        remember_export_dir(str(Path(path).parent))
        self.accept()


def default_file_name(entry) -> str:
    """The file name an export of `entry` is offered under (without extension): dataset, view and
    plot, made safe for a file name."""
    owner = entry.owner
    dataset = getattr(owner, "_dataset", None)
    stem = Path(dataset.name).stem if dataset is not None else "plot"
    return _safe_name(f"{stem}_{entry.view_title()}_{entry.title}")
