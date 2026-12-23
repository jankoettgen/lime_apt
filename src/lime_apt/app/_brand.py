"""LIME's brand color, from the logo, defined once (issue #92).

The logo's green is #8FB746. On a black background it reads well (~9:1 contrast); on white it only
reaches ~2.3:1, under the 3:1 usually asked of a graphical element, so a light background gets the
darker green of the logo, #647F3E (~4.5:1 against white). `_plot_common` takes the plot theme's
accent from here, the tab bar the color of its active tab.
"""

from __future__ import annotations

LOGO_GREEN = (143, 183, 70)  # #8FB746, for dark backgrounds
LOGO_GREEN_DARK = (100, 127, 62)  # #647F3E, also in the logo, for light backgrounds


def brand_green(light_background: bool) -> tuple[int, int, int]:
    """The brand green that stands out from a light or from a dark background."""
    return LOGO_GREEN_DARK if light_background else LOGO_GREEN


def _luminance(color: tuple[int, int, int]) -> float:
    """The relative luminance of an sRGB color (WCAG 2)."""

    def channel(value: int) -> float:
        value = value / 255
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    r, g, b = color
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """The WCAG contrast ratio of two colors, 1 (equal) to 21 (black on white)."""
    light, dark = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)
