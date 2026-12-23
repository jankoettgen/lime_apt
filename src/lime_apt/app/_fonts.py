"""The font of plot exports (issue #61): Calibri, or Carlito where Calibri is not installed.

Carlito (SIL Open Font License, `resources/fonts/OFL.txt`) has Calibri's metrics, so a figure
laid out with it has the same text widths and line breaks as with Calibri. It ships with LIME
and is added to Qt's font database at start (`register_fonts`, called by `main`; the export
calls it too, so it is there whoever started the application). It is an application font: LIME
can use it, other programs cannot.

The screen keeps the system font; only an export uses these (`_plot_export`).
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)

FONTS_DIR = Path(__file__).parent / "resources" / "fonts"
DEFAULT_EXPORT_FONT = "Calibri"
FALLBACK_EXPORT_FONT = "Carlito"

_registered: list[str] | None = None


def register_fonts() -> list[str]:
    """Add the fonts in `resources/fonts` to Qt's font database, once (needs a `QApplication`).
    Returns the families they added."""
    global _registered
    if _registered is None:
        families: list[str] = []
        for path in sorted(FONTS_DIR.glob("*.ttf")):
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id < 0:
                log.warning("could not load the font %s", path)
                continue
            families += QFontDatabase.applicationFontFamilies(font_id)
        _registered = families
    return list(_registered)


def registered_families() -> list[str]:
    """The families `register_fonts` added (empty before it ran)."""
    return list(_registered or [])


def font_installed(family: str) -> bool:
    """Whether `family` is in Qt's font database (installed, or added by `register_fonts`), not
    merely substituted by another font."""
    return bool(family) and QFontDatabase.hasFamily(family)


def export_font_family(wanted: str) -> str:
    """The family an export uses for `wanted`: `wanted` if it is installed, else Calibri, else
    Carlito; the application's font if not even Carlito could be loaded."""
    register_fonts()
    for family in (wanted, DEFAULT_EXPORT_FONT, FALLBACK_EXPORT_FONT):
        if font_installed(family):
            return family
    return QApplication.font().family()


def svg_font_family(family: str) -> str:
    """The CSS `font-family` value for text set in `family` in an SVG: Calibri and Carlito each
    with the other as a fallback (same metrics), then a generic family."""
    if family in (DEFAULT_EXPORT_FONT, FALLBACK_EXPORT_FONT):
        names = [DEFAULT_EXPORT_FONT, FALLBACK_EXPORT_FONT]
    else:
        names = [family]
    quoted = [name if name.replace("-", "").isalnum() else "'" + name.replace("'", "\\'") + "'" for name in names]
    return ", ".join([*quoted, "sans-serif"])
