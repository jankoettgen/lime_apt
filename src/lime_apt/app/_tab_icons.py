"""The icons of the view tabs (issue #92): SVG files drawn in the text color of the tab bar.

`icons/tabs/*.svg` are 24 x 24 line drawings of one stroke width in the color `currentColor`. An SVG
renderer would draw `currentColor` black, so `render_pixmap` replaces it by the color wanted before
rendering. `tab_icon` renders one icon in the three colors a tab needs (the selected tab, the others,
a disabled one) at the pixel density of the screen, so lines stay sharp at 200 %; `GroupedTabBar`
(`_tab_bar.py`) builds them again when the palette, the style or the pixel density changes.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

from functools import cache
from importlib import resources

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

CURRENT_COLOR = b"currentColor"

# Icon of each view, by the view's class name: the file under `icons/tabs/` without ".svg".
TAB_ICONS = {
    "MassSpectrumView": "mass_spectrum",
    "CompositionView": "composition",
    "MultiplicityView": "multiplicity",
    "PulseStatisticsView": "pulse_statistics",
    "DeadTimeView": "dead_time",
    "SaxeyView": "saxey",
    "CorrelationsView": "correlations",
    "PairCorrelationView": "pair_correlation",
    "CoevaporationView": "co_evaporation",
    "SuccessionView": "succession",
    "FieldView": "field",
    "InterfaceView": "interface",
    "PmeVolumeView": "3d_pme",
    # Not a tab: the "Meta analysis" entry above the dataset list (issue #114), drawn the same way.
    "MetaAnalysisView": "meta_analysis",
}


def icon_directory():
    return resources.files("lime_apt.app") / "icons" / "tabs"


def icon_stems() -> list[str]:
    """The names of the icon files shipped, without ".svg"."""
    try:
        entries = list(icon_directory().iterdir())
    except OSError:  # folder not shipped
        return []
    return sorted(entry.name[: -len(".svg")] for entry in entries if entry.name.endswith(".svg"))


@cache
def svg_source(stem: str) -> bytes:
    """The SVG file `stem` as shipped (with `currentColor`). Raises `FileNotFoundError`."""
    return (icon_directory() / f"{stem}.svg").read_bytes()


def render_pixmap(stem: str, color: QColor, size: int, device_pixel_ratio: float = 1.0) -> QPixmap:
    """The icon `stem` in `color`, `size` x `size` logical pixels, with `size * device_pixel_ratio`
    pixels on a side (rounded) and that ratio set, so Qt draws it at `size` on a screen of that
    density. An invalid file raises `ValueError`; the color's alpha is applied as opacity."""
    source = svg_source(stem)
    if CURRENT_COLOR not in source:
        raise ValueError(f"icon {stem}: no currentColor in the file")
    renderer = QSvgRenderer(QByteArray(source.replace(CURRENT_COLOR, color.name(QColor.NameFormat.HexRgb).encode())))
    if not renderer.isValid():
        raise ValueError(f"icon {stem}: not a valid SVG")
    pixels = max(1, round(size * device_pixel_ratio))
    pixmap = QPixmap(pixels, pixels)
    pixmap.setDevicePixelRatio(pixels / size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(color.alphaF())
        renderer.render(painter, QRectF(0, 0, size, size))
    finally:
        painter.end()
    return pixmap


def tab_icon(
    stem: str,
    normal: QColor,
    selected: QColor,
    disabled: QColor,
    size: int,
    device_pixel_ratio: float = 1.0,
    extra_sizes: tuple[int, ...] = (),
) -> QIcon:
    """The icon `stem` for a tab: in `selected` for the current tab, in `normal` for the others, in
    `disabled` for a tab that is switched off. Every mode and state Qt may ask for a tab is given.
    The icon holds a drawing of its own for `size` and for each of `extra_sizes`, so that it is drawn
    sharp, not scaled, at each of them."""
    icon = QIcon()
    for each in (size, *extra_sizes):
        pixmaps = {
            "normal": render_pixmap(stem, normal, each, device_pixel_ratio),
            "selected": render_pixmap(stem, selected, each, device_pixel_ratio),
            "disabled": render_pixmap(stem, disabled, each, device_pixel_ratio),
        }
        for state in (QIcon.State.Off, QIcon.State.On):
            icon.addPixmap(pixmaps["normal"], QIcon.Mode.Normal, state)
            icon.addPixmap(pixmaps["selected"], QIcon.Mode.Selected, state)
            icon.addPixmap(pixmaps["selected"], QIcon.Mode.Active, state)
            icon.addPixmap(pixmaps["disabled"], QIcon.Mode.Disabled, state)
        # The selected tab is drawn with the state On; its Normal mode shows the color of a selected tab.
        icon.addPixmap(pixmaps["selected"], QIcon.Mode.Normal, QIcon.State.On)
    return icon


def check_icons() -> list[str]:
    """What is wrong with the icons shipped: one message per problem (the self-test, `--self-test`,
    reports them). Every view has an icon file, which loads and draws something; no file is unused."""
    problems = []
    stems = set(icon_stems())
    for view, stem in TAB_ICONS.items():
        if stem not in stems:
            problems.append(f"tab icon {stem}.svg of {view} is missing")
    for stem in sorted(stems - set(TAB_ICONS.values())):
        problems.append(f"tab icon {stem}.svg belongs to no view")
    for stem in sorted(stems):
        try:
            image = render_pixmap(stem, QColor(255, 255, 255), 24, 1.0).toImage()
        except (OSError, ValueError) as exc:
            problems.append(f"tab icon {stem}.svg does not load: {exc}")
            continue
        if not any(image.pixelColor(x, y).alpha() for x in range(image.width()) for y in range(image.height())):
            problems.append(f"tab icon {stem}.svg draws nothing")
    return problems
