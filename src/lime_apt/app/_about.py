"""Help -> "About LIME" (issue #59): the version, the commit and the versions of the libraries,
the log file, for a bug report.

Version and commit are the ones the plot exports record (`_plot_export.lime_version`,
`lime_commit`, with "+dirty" for uncommitted changes). No analysis here.
"""

from __future__ import annotations

import platform
import time
from importlib import resources

from PySide6.QtCore import QRect, QSize, Qt, Signal, qVersion
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app import _log_file
from lime_apt.app._about_extras import ClickSequence
from lime_apt.app._about_extras_window import ExtrasWindow
from lime_apt.app._plot_export import lime_commit, lime_version

COPYRIGHT_LINE = (
    "Copyright (C) 2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen."
)

# LIME's origin in one sentence, the same in README.md and THIRD_PARTY_LICENSES.txt (issue #128).
ORIGIN = (
    "LIME is a rebuild of EPOSA (Jens Keutgen); EPOSA takes code from AtomProbeLab (Copyright (C) 2016, 2017, "
    "2019, 2020 Andrew J. London, GPL-3.0-or-later) and is therefore under the GPL-3.0-or-later as well."
)

LICENSE_LINE = (
    COPYRIGHT_LINE + " " + ORIGIN + " Free software under the GPL-3.0-or-later (see LICENSE). "
    "Feedback is welcome."
)


# The logo is by Elias Hildebrand, CC BY 4.0; it is only scaled, which is no adaptation (issue #144). It is licensed apart from the
# GPL code; the same statement is in README.md, resources/README.md and THIRD_PARTY_LICENSES.txt.
LOGO_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
LOGO_CREDIT = "Logo: Elias Hildebrand, CC BY 4.0"
LOGO_NOTE = "The logo is licensed separately from LIME's GPL-3.0-or-later code."
LOGO_SIZE = 160  # logical pixels; the source is 500 px, so a screen at ratio 2 or 3 still gets one pixel per pixel


def _logo_credit_html() -> str:
    """`LOGO_CREDIT` with "CC BY 4.0" as a link to the license, and the note on the license below it."""
    linked = LOGO_CREDIT.replace("CC BY 4.0", f'<a href="{LOGO_LICENSE_URL}">CC BY 4.0</a>')
    return f"{linked}<br>{LOGO_NOTE}"


_clock = time.monotonic  # looked up at every click, so that a test can replace it


class _LogoLabel(QLabel):
    """The logo at `LOGO_SIZE`, painted from the full-size source with smooth scaling at whatever device
    pixel ratio the dialog is on (a pre-scaled pixmap would be sharp at one ratio only)."""

    extras_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("about_logo")
        self._clicks = ClickSequence(clock=lambda: _clock())
        path = resources.files("lime_apt.app") / "resources" / "logo.png"
        with resources.as_file(path) as file:
            self.source = QPixmap(str(file))
        self.setFixedSize(QSize(LOGO_SIZE, LOGO_SIZE))
        self.setAccessibleName("LIME logo")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._clicks.register():
            self.extras_requested.emit()
        event.accept()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QRect(0, 0, LOGO_SIZE, LOGO_SIZE), self.source)
        painter.end()


def about_items() -> list[tuple[str, str]]:
    """(name, value) of everything the dialog shows and copies, in that order."""
    import numpy
    import pyqtgraph
    import PySide6

    return [
        ("LIME", lime_version()),
        ("Commit", lime_commit()),
        ("Python", platform.python_version()),
        ("Qt", qVersion()),
        ("PySide6", PySide6.__version__),
        ("pyqtgraph", pyqtgraph.__version__),
        ("numpy", numpy.__version__),
        ("Log file", str(_log_file.log_directory() / _log_file.LOG_FILE_NAME)),  # through the module: tests redirect it
    ]


def about_text() -> str:
    """The plain text "Copy to clipboard" puts there: one "name: value" line per item."""
    return "\n".join([*(f"{name}: {value}" for name, value in about_items()), LICENSE_LINE, LOGO_CREDIT, LOGO_NOTE])


class AboutDialog(QDialog):
    """The "About LIME" dialog. Deletes itself when closed; not modal, so it never blocks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About LIME")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        intro = QLabel(
            "LIME, multi-hit analysis of atom probe data. When you report a problem, copy these "
            "details into the report: they say exactly which version ran, with which libraries, "
            "and where its log file is."
        )
        intro.setWordWrap(True)

        form = QFormLayout()
        for name, value in about_items():
            field = QLabel(value)
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if name == "Commit":
                field.setToolTip(
                    "The git commit of the source LIME runs from, as recorded in exported plots: "
                    "\"+dirty\" when it had changes not committed. The Windows program records the "
                    "commit it was built from; \"unknown\" for an installed package outside a git checkout."
                )
            form.addRow(f"{name}:", field)
        license_label = QLabel(LICENSE_LINE)
        license_label.setWordWrap(True)

        logo = _LogoLabel()
        logo.extras_requested.connect(self._open_extras)
        credit = QLabel(_logo_credit_html())
        credit.setObjectName("about_logo_credit")
        credit.setTextFormat(Qt.TextFormat.RichText)
        credit.setOpenExternalLinks(True)  # "CC BY 4.0" opens the license in the browser
        credit.setWordWrap(True)
        credit.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        credit.setToolTip("The logo's author and license. Click \"CC BY 4.0\" to read the license.")

        copy = QPushButton("Copy to clipboard")
        copy.setToolTip("Copy every line of this dialog as plain text, e.g. to paste it into a bug report.")
        copy.clicked.connect(self._copy)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(copy, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addWidget(logo, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(credit)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(license_label)
        layout.addWidget(buttons)

    def _open_extras(self) -> None:
        """One game window at a time, modeless, a window of its own below LIME's main window."""
        for top in QApplication.topLevelWidgets():
            if isinstance(top, ExtrasWindow):
                top.show()
                top.raise_()
                top.activateWindow()
                return
        window = ExtrasWindow(self.parentWidget())
        window.show()

    def _copy(self) -> None:
        QApplication.clipboard().setText(about_text())
