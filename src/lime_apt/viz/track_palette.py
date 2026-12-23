"""Colors of the decay tracks drawn on a correlation map (issue #103): one color per parent ion,
none of them close to a color of the map's own scale, and a rim that reads on the map's ground.

Pure color arithmetic on RGB tuples (0-255) -- no Qt, no plotting. The GUI passes the colors of
the scale on display (`colormap_colors`, sampled from the color bar) and draws what comes back.

Candidates: the Okabe-Ito palette (Okabe & Ito 2008, "Color Universal Design"), whose seven colors
were chosen to stay distinguishable to viewers with any of the common color vision deficiencies
(protanopia, deuteranopia, tritanopia); its black is not used, nor white: a black or white track
cannot be told from the rim around a track (`rim_color`), and on a dark map white tracks looked
like rims without a line (issue #103). A candidate is
left out while it lies within `MIN_DELTA_E` (CIEDE2000) of any color of the scale on display -- a
track in a color the map itself uses is lost wherever the map has that color: on the red-white-blue
significance scales no red or blue, on viridis no yellow and no green. Gray is never offered: it is
the color of tracks not yet counted and of the candidate tracks, which are kept apart from the
ranged channels' ones that way.

When there are more parents than colors, the colors repeat with the next line style
(`LINE_STYLES`): every (color, style) pair is used once before any repeats.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Okabe-Ito order, without its black (see the module docstring).
OKABE_ITO = (
    ("orange", (230, 159, 0)),
    ("sky blue", (86, 180, 233)),
    ("bluish green", (0, 158, 115)),
    ("yellow", (240, 228, 66)),
    ("blue", (0, 114, 178)),
    ("vermillion", (213, 94, 0)),
    ("reddish purple", (204, 121, 167)),
)
CANDIDATES = OKABE_ITO

# CIEDE2000 distance a track color keeps from every color of the scale. About 2 is the smallest
# difference seen side by side; 20 is a clearly different color, not a shade of the same one.
MIN_DELTA_E = 20.0

# Line styles in the order the colors repeat with. Dashed is the candidate tracks' style (stage A
# and B), so a ranged channel's track never takes it.
LINE_STYLES = ("solid", "dashdot", "dot", "dashdotdot")


@dataclass(frozen=True)
class TrackStyle:
    """How one parent's tracks are drawn: `color` and `rim` as RGB (0-255), `style` one of
    `LINE_STYLES`, `name` the candidate's name (for tooltips and tests)."""

    color: tuple[int, int, int]
    rim: tuple[int, int, int]
    style: str
    name: str


def srgb_to_lab(rgb) -> np.ndarray:
    """CIELAB (D65) of sRGB colors given as (..., 3) values 0-255."""
    c = np.asarray(rgb, dtype=float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e_2000(lab1, lab2) -> np.ndarray:
    """CIEDE2000 color difference between CIELAB colors (broadcasting over leading axes).
    Sharma, Wu & Dalal (2005), "The CIEDE2000 color-difference formula: implementation notes"."""
    lab1, lab2 = np.asarray(lab1, dtype=float), np.asarray(lab2, dtype=float)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(cbar7 / (cbar7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dlp, dcp = l2 - l1, c2p - c1p
    zero = (c1p * c2p) == 0
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0.0, dh)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lbar, cbarp = (l1 + l2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hbar = np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hbar = np.where(zero, hsum, hbar)
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))  # fmt: skip
    dtheta = 30 * np.exp(-(((hbar - 275) / 25) ** 2))
    cbarp7 = cbarp**7
    rc = 2 * np.sqrt(cbarp7 / (cbarp7 + 25.0**7))
    sl = 1 + 0.015 * (lbar - 50) ** 2 / np.sqrt(20 + (lbar - 50) ** 2)
    sc = 1 + 0.045 * cbarp
    sh = 1 + 0.015 * cbarp * t
    rt = -np.sin(np.radians(2 * dtheta)) * rc
    return np.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dcp / sc) * (dHp / sh))


def nearest_scale_distance(color, scale_colors) -> float:
    """The smallest CIEDE2000 distance between `color` (RGB) and any of `scale_colors` (n x 3 RGB)."""
    return float(np.min(delta_e_2000(srgb_to_lab(color)[None, :], srgb_to_lab(scale_colors))))


def track_colors(scale_colors, min_delta_e: float = MIN_DELTA_E) -> list[tuple[str, tuple[int, int, int]]]:
    """The candidates (name, RGB), in their order, that keep at least `min_delta_e` from every
    color of the scale. Never empty: if none does, the one farthest from the scale is returned."""
    scale = np.asarray(scale_colors, dtype=float).reshape(-1, 3)
    distances = [nearest_scale_distance(rgb, scale) for _name, rgb in CANDIDATES]
    kept = [cand for cand, d in zip(CANDIDATES, distances) if d >= min_delta_e]
    return kept or [CANDIDATES[int(np.argmax(distances))]]


def relative_luminance(rgb) -> float:
    """WCAG relative luminance of an RGB color (0-255)."""
    c = np.asarray(rgb, dtype=float) / 255.0
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(a, b) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


# How a track not counted yet looks: its color at this opacity on the map's ground (`blend`).
POSSIBLE_OPACITY = 0.6


def blend(color, ground, share: float) -> tuple[int, int, int]:
    """`color` laid over `ground` at opacity `share`, as one opaque RGB color."""
    return tuple(round(share * c + (1 - share) * g) for c, g in zip(color[:3], ground[:3]))


DARK_RIM = (0, 0, 0)
LIGHT_RIM = (255, 255, 255)


def rim_color(ground) -> tuple[int, int, int]:
    """The rim around a track on `ground` (RGB): dark on a light ground, light on a dark one --
    whichever of black and white has more contrast with it."""
    return max((DARK_RIM, LIGHT_RIM), key=lambda rim: contrast_ratio(rim, ground))


def track_styles(parents: Sequence, scale_colors, ground) -> dict:
    """A `TrackStyle` for each of `parents` (any hashable keys, in the order the colors are given
    out): colors of `track_colors(scale_colors)` in turn, a new line style each time they run out,
    and the rim for `ground`. Every (color, style) pair is distinct for up to
    len(colors) x len(LINE_STYLES) parents; beyond that they repeat."""
    colors = track_colors(scale_colors)
    rim = rim_color(ground)
    out = {}
    for k, parent in enumerate(parents):
        name, rgb = colors[k % len(colors)]
        style = LINE_STYLES[(k // len(colors)) % len(LINE_STYLES)]
        out[parent] = TrackStyle(color=tuple(int(v) for v in rgb), rim=rim, style=style, name=name)
    return out
