"""3D scalar-volume rendering scaffolding shared by more than one view (`pme_volume_view.py`,
`interface_view.py`): a `GLVolumeItem` that interpolates the scalar field and looks its color up
only afterwards, with a continuously adjustable nearest/linear blend; the helpers that turn a
scalar field into the two textures it reads; off-thread bounding-box computation; and
`GLVolumeScene`, the axis cross/labels/scale-bar chrome around the `GLViewWidget`. The axis
cross is a set of rods in the scene (`rod_mesh`, `RodItem`), depth-tested like the volume and as
thick as the export's line width (issue #67).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md) — everything below is either pure
rendering/colormap bookkeeping or a Qt/OpenGL workaround, never a computation that belongs in
`analysis/`.

On this machine, any `pyqtgraph.opengl` item whose `paint()` opens a `QPainter` directly on the
`GLViewWidget` mid-`paintGL` silently draws nothing — confirmed in isolation for both
`GLGradientLegendItem` and `GLTextItem` (see "Code conventions" in CONTRIBUTING.md). `GLVolumeScene`'s
axis labels and scale bar are therefore plain `QLabel`/`QFrame` overlays, reprojected by hand
(`project_to_widget`) from `GLViewWidget.projectionMatrix`/`viewMatrix` — pure matrix math over
`gl_view.opts`, no GL calls, so callable at any time, including from a plain `QTimer` — rather than
`GLTextItem`. `GLScatterPlotItem` and `GLMeshItem` (used by `interface_view.py` for isosurface
points and the fitted plane) draw with plain `glDrawArrays` calls, not a mid-`paintGL` `QPainter`,
so they are not affected by this and need no such workaround.

Color is looked up *after* interpolation, never interpolated itself. The 3D texture carries data,
not finished colors — `scalar_field_index`'s normalized index in the red channel and a validity
flag in the green one (`scalar_volume_texture`) — and the colormap reaches the GPU separately, as a
`COLOR_TABLE_SIZE`-entry lookup table (`color_table_rgba`). The fragment shader interpolates the
scalar and only then indexes that table. Interpolating finished RGBA instead, which is what
GL_LINEAR over a color-carrying texture does, averages two points on the colormap's curved path
through color space and so lands *beside* it, washing out the saturation wherever neighboring
voxels differ; the legacy application interpolates the value and looks the color up afterwards,
which is what this reproduces. Invalid (`NaN`) voxels are kept out of that interpolation by
normalized convolution — the scalar is stored premultiplied by a validity flag and divided by the
filtered flag again in the shader, so invalid neighbors enter with weight zero instead of a value
of zero, exactly as `lime_apt.analysis.interface.smooth_volume` does on the CPU — including its
re-application of the original mask afterwards, here as a discard of any fragment whose own voxel
is invalid. The drawn silhouette is therefore the same at every slider setting, and only the
shading inside it changes.

The interpolation slider (`AdjustableInterpolationVolumeItem`) is a continuous blend between
`GLVolumeItem`'s two built-in extremes rather than a choice of one or the other: GL_NEAREST's hard
voxel edges at 0%, full interpolation at 100%, both mixed per-fragment at everything in between
— now applied to the scalar, before the color lookup, rather than to the color. The interpolated end
is piecewise linear over *triangles* *within* a slice only, as in the legacy application: each
quadrilateral of four neighboring voxel centers is split along a diagonal, and a sample is
interpolated over the three corners of the triangle it falls in. The crease along that diagonal is
intended — it traces the voxel grid as a facet pattern, which a bilinear filter (axis-parallel
rectangles with a saddle surface inside) does not. Along the axis the slices are stacked on there is
no interpolation at all, the sample being snapped to the voxel center, which is where the legacy
application puts its own planes. That stacking axis follows the camera, so unlike the blend
strength (a compiled-in constant, see the class docstring) it is a real uniform, set per frame from
`getShaderProgram`, and it also selects which two axes span the triangles.
"""

from __future__ import annotations

import functools
import logging
import math
import os

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
import shiboken6
from OpenGL import GL
from OpenGL.GL import shaders
from pyqtgraph.opengl import shaders as pg_shaders

# Not re-exported from pyqtgraph.opengl's own __init__ — this reaches into
# GLVolumeItem's implementation module for its literal GLSL 1.30/ES 3.00
# vertex shader source, which AdjustableInterpolationVolumeItem (below)
# reuses unmodified alongside a replacement fragment shader. Like the scipy
# private-submodule fallbacks elsewhere, this is version-coupled to the
# pyqtgraph release pinned in this project (0.14.0 at the time of writing,
# `clipToView` and downsampling also fail on stepMode curves in that version) rather than public API.
# This is one of several places below that reach past GLVolumeItem's public
# API (SHADER_CORE here; getShaderProgram, _stack_axis and drawVolume's own
# half-texel nudge elsewhere in this module) — see docs/volume_rendering.md,
# section 3, for why each one is necessary and what breaks if pyqtgraph
# changes the internals it relies on.
from pyqtgraph.opengl.items.GLVolumeItem import SHADER_CORE
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QMatrix4x4,
    QOpenGLContext,
    QVector3D,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lime_apt.app import _diagnostics, _opengl
from lime_apt.app._busy import BusyThread
from lime_apt.app._layout_metrics import relayout_upwards
from lime_apt.app._number_fields import SpinBox
from lime_apt.app._plot_common import LIGHT, get_theme, theme_color
from lime_apt.app._plot_export import ExportSettings, GLAxisLine, GLScaleBar

# turbo first and default: the perceptually-more-uniform analog of the
# legacy application's `jet`, which users already read fluently (see
# EPOS/plot.m, case '3D Multiplicity').
COLORMAPS = ["turbo", "viridis", "plasma", "inferno", "magma"]
DEFAULT_COLORMAP = "turbo"

# Entries in the color table texture the fragment shader looks colors up in
# (see `color_table_rgba`). Matches the 0-255 range `scalar_field_index`
# quantizes the field to, so a scalar that lands exactly on an index
# reproduces that index's colormap entry exactly rather than a blend of two
# neighboring ones — see the texel-center mapping in
# `_SCALAR_FRAGMENT_SHADER`, which is written in terms of this constant.
COLOR_TABLE_SIZE = 256

# Texture unit the color table is bound to. Unit 0 stays the volume texture:
# `GLVolumeItem.paint` binds that one with a plain `glBindTexture` and no
# `glActiveTexture` of its own, i.e. to whichever unit happens to be active,
# so anything that selects another unit must put unit 0 back before returning
# into `paint` (see `AdjustableInterpolationVolumeItem._bind_color_table`).
_COLOR_TABLE_UNIT = 1

# A 3D texture this large risks failing to allocate outright (some GPUs cap
# a single dimension well below 2048, and integrated GPUs often lower
# still), and the two float64 numpy.histogramdd arrays computed on the way
# to it (16 bytes/voxel, transient but both live at once) get uncomfortably
# large well before that. These are deliberately conservative so a warning
# can fire before either limit is actually hit, not after.
LARGE_VOLUME_VOXELS = 20_000_000
LARGE_VOLUME_AXIS_VOXELS = 512

# How often the x/y/z axis-label overlays re-project onto the current
# camera (see the module docstring for why they're reprojected manually
# instead of via GLTextItem). Fast enough that dragging the view feels
# continuous, cheap enough (three 4x4 matrix multiplies) not to matter.
AXIS_LABEL_REPROJECT_MS = 50

# Target size of the scale bar as a fraction of the volume's own largest
# extent (see GLVolumeScene.reset_camera), before nice_round_length rounds
# it down to a clean number. A quarter of the view is long enough to read
# precisely without a ruler and short enough to leave room for the volume
# itself — the usual range (roughly a fifth to a third) for a
# microscopy-style scale bar.
SCALE_BAR_TARGET_FRACTION = 0.25

# Narrowest a 3D view may get: its splitter does not collapse it (see
# `InterfaceView`/`PmeVolumeView`), and a saved splitter state that would make it narrower is
# discarded (`_splitter_common.restore_splitter_state`). A 3D view dragged to zero width left
# nothing to see and divided by that width in its projection.
GL_VIEW_MIN_WIDTH = 150

# Pixel gap between the scale bar and the corner of the GLViewWidget it
# sits in.
SCALE_BAR_MARGIN_PX = 16

# Colors of the axis cross, on screen and in a plot export (`GLVolumeScene`'s rods): GLAxisItem's
# hues (x blue, y yellow, z green), opaque; on a light background darker, with a contrast of
# 7.7, 4.5 and 5.0 to 1 against white.
EXPORT_AXIS_COLORS = {
    LIGHT: {"x": (0, 70, 200), "y": (160, 110, 0), "z": (0, 130, 0)},
    "dark": {"x": (90, 130, 255), "y": (230, 230, 0), "z": (0, 220, 0)},
}


# Sides of the rods the axis cross is drawn with (`rod_mesh`): enough for a round look at a few
# pixels of thickness, few enough to rebuild every rod on a zoom.
ROD_SIDES = 8

# Draw order of the rods (`GLGraphicsItem.setDepthValue`; lower is drawn first): before the volume
# (depth value 0), so that the volume's slices are depth-tested against them -- a slice in front
# of a rod blends over it, one behind it is not drawn -- and the sample hides an axis where it
# lies in front of it.
ROD_DEPTH_VALUE = -2

# The grid on the back faces of the bounding box (issue #65): gray, half transparent, thinner
# than the axes (this fraction of the line width), drawn after the axes and before the volume.
GRID_LINE_FRACTION = 0.5
GRID_COLOR = (0.5, 0.5, 0.5, 0.45)
GRID_DEPTH_VALUE = -1


def grid_segments(bounds: tuple[float, float, float, float, float, float], spacing: float, back: dict[str, int]) -> np.ndarray:
    """The grid lines (n x 2 x 3, world coordinates) on the faces of the box `bounds` that `back`
    names (axis -> 0 for its lower face, 1 for its upper one): on each face lines along both of
    its directions, at the multiples of `spacing` within the box."""
    lo = np.array(bounds[0::2], dtype=float)
    hi = np.array(bounds[1::2], dtype=float)
    segments = []
    for k, axis in enumerate("xyz"):
        plane = hi[k] if back[axis] else lo[k]
        others = [j for j in range(3) if j != k]
        for a, b in (others, others[::-1]):
            # lines along b, at the multiples of the spacing along a
            first = math.ceil(lo[a] / spacing - 1e-9)
            last = math.floor(hi[a] / spacing + 1e-9)
            for n in range(first, last + 1):
                start = np.empty(3)
                start[k], start[a], start[b] = plane, n * spacing, lo[b]
                end = start.copy()
                end[b] = hi[b]
                segments.append((start, end))
    return np.array(segments, dtype=float).reshape(-1, 2, 3)


def rod_mesh(segments: np.ndarray, radius: float, sides: int = ROD_SIDES) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a rod (an open prism of `sides` faces, `radius` nm) along each of
    `segments` (n x 2 x 3, world coordinates), for one `GLMeshItem`.

    A rod, not a GL line: a line is 1 pixel wide whatever is asked (OpenGL core profiles allow no
    other width), and drawn as a mesh it takes part in the depth test like the volume (issue #67).
    """
    segments = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
    n = segments.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    # A segment of length zero (an axis or grid line of a sample without extent along it) has no
    # direction and draws nothing: left out, rather than a rod of NaN vertices (issue #77).
    segments = segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 0]
    n = segments.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    start, end = segments[:, 0], segments[:, 1]
    direction = end - start
    direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    # Two unit vectors perpendicular to each rod: cross it with the world axis it is least
    # parallel to.
    helper = np.eye(3)[np.argmin(np.abs(direction), axis=1)]
    u = np.cross(direction, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(direction, u)
    angles = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    ring = radius * (np.cos(angles)[None, :, None] * u[:, None, :] + np.sin(angles)[None, :, None] * v[:, None, :])
    vertices = np.concatenate([start[:, None, :] + ring, end[:, None, :] + ring], axis=1)  # n x 2*sides x 3
    k = np.arange(sides)
    k1 = (k + 1) % sides
    quad = np.concatenate([np.stack([k, k1, sides + k], axis=1), np.stack([k1, sides + k1, sides + k], axis=1)])
    faces = quad[None, :, :] + (2 * sides * np.arange(n))[:, None, None]
    return vertices.reshape(-1, 3).astype(np.float32), faces.reshape(-1, 3).astype(np.uint32)


class _ContextShaderProgram(pg_shaders.ShaderProgram):
    """A copy of one of pyqtgraph's shader programs, compiled for one GL context, and not entered
    into pyqtgraph's registry of programs (`ShaderProgram.names`)."""

    def __init__(self, source: pg_shaders.ShaderProgram) -> None:
        # Not ShaderProgram.__init__: it would enter the copy into pyqtgraph's registry.
        self.name = None
        self.shaders = source.shaders
        self.prog = None
        self.blockData = {}
        self.uniformData = dict(source.uniformData)


class ContextMeshItem(gl.GLMeshItem):
    """`GLMeshItem` with its shader programs compiled per GL context.

    pyqtgraph compiles each of its shader programs once and keeps the program for good
    (`ShaderProgram.prog`). A second GL view in a window of its own, with a GL context of its own,
    then uses a program of another context: `glGetAttribLocation` fails ("invalid value") and the
    item is not drawn (`GLAxisItem`, which draws through a `GLLinePlotItem`, has the same fault). Seen with the
    rods of the 3D views (issue #67) and the interface view's fitted plane (issue #77) in the tests,
    where every view is a window of its own. In the app all 3D views are in the main window and
    share a context; this costs one compile per context there.

    `GLMeshItem.paint` takes the faces' program from `shader()` and the edges' from pyqtgraph's
    module function `shaders.getShaderProgram(None)` directly, so `paint` answers that function
    with this item's programs for the current context while it runs (GL is drawn in the main
    thread, one item at a time).
    """

    def __init__(self, **kwds) -> None:
        super().__init__(**kwds)
        self._programs: dict[tuple[int, object], _ContextShaderProgram] = {}

    def _program(self, name):
        context = QOpenGLContext.currentContext()
        key = (id(context), name)
        program = self._programs.get(key)
        if program is None:
            if not any(k[0] == id(context) for k in self._programs):
                context.aboutToBeDestroyed.connect(self._forget_programs)
            program = _ContextShaderProgram(_PYQTGRAPH_SHADER_PROGRAM(name))
            self._programs[key] = program
        return program

    def shader(self):
        shader = self.opts["shader"]
        return shader if isinstance(shader, pg_shaders.ShaderProgram) else self._program(shader)

    def paint(self) -> None:
        pg_shaders.getShaderProgram = self._program
        try:
            super().paint()
        finally:
            pg_shaders.getShaderProgram = _PYQTGRAPH_SHADER_PROGRAM

    def _forget_programs(self) -> None:
        self._programs.clear()


# pyqtgraph's own lookup, which `ContextMeshItem.paint` stands in for while it draws.
_PYQTGRAPH_SHADER_PROGRAM = pg_shaders.getShaderProgram


class RodItem(ContextMeshItem):
    """An axis or grid rod of the 3D views (issue #67): a mesh with its programs per context."""


class _ProgramPerContext:
    """`getShaderProgram` for one item of a pyqtgraph class that compiles its program once and
    keeps it on the class (`GLScatterPlotItem`, `GLLinePlotItem`): compiled with the class' own
    code once per GL context, the class' cache left as it was (issue #77). Set as the item's
    instance attribute (`per_context_program`); it holds no reference to the item."""

    def __init__(self, klass) -> None:
        self._klass = klass
        self._programs: dict[int, object] = {}

    def __call__(self):
        context = QOpenGLContext.currentContext()
        key = id(context)
        program = self._programs.get(key)
        if program is None:
            cached = self._klass._shaderProgram
            self._klass._shaderProgram = None  # the class compiles only without a program of its own
            try:
                program = self._klass.getShaderProgram()
            finally:
                self._klass._shaderProgram = cached
            self._programs[key] = program
            # A bound method of a plain object: the context holds this object until it goes.
            context.aboutToBeDestroyed.connect(self._forget)
        return program

    def _forget(self) -> None:
        self._programs.clear()


def per_context_program(item, klass) -> None:
    """Make `item` (a `klass`, which keeps one program for every GL context) compile its shader
    program per context: an interface view in a window of its own drew its isosurface points and
    ROI box with another context's program, `glUseProgram` failed and they were not drawn."""
    item.getShaderProgram = _ProgramPerContext(klass)


def screen_line_width_px(widget: QWidget) -> float:
    """The export's line width (`ExportSettings.line_width_pt`) in pixels of `widget`: the rods of
    a 3D view are as thick on screen as they will be on paper (issue #67)."""
    return ExportSettings.load().line_width_pt * widget.logicalDpiX() / 72.0


def nice_round_length(value: float) -> float:
    """Round `value` down to the nearest 1/2/5 x 10^n, for a scale bar label that reads as a clean number.

    E.g. 37 -> 20, 4.2 -> 2, 850 -> 500. Rounding down rather than to the
    nearest such value guarantees the bar this length produces on screen
    never exceeds the target fraction of the volume's extent it was
    computed from (see SCALE_BAR_TARGET_FRACTION).
    """
    if not math.isfinite(value) or value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    for multiple in (5.0, 2.0, 1.0):
        candidate = multiple * 10**exponent
        if candidate <= value * (1 + 1e-9):
            return candidate
    return 10**exponent


def project_to_widget(
    gl_view: gl.GLViewWidget, pos: tuple[float, float, float]
) -> tuple[float, float] | None:
    """World-space `pos` -> `(x, y)` pixel coordinates within `gl_view`, without going through `paintGL`.

    `None` while `gl_view` has no area (width or height 0: a splitter dragged shut, a minimized
    window, a tab being built or torn down) -- there is no pixel to project onto, and both
    `GLViewWidget.projectionMatrix` and `OrthographicGLViewWidget.projectionMatrix` divide by
    the viewport's width and height.

    Mirrors `GLGraphicsItem.mvpMatrix` composed with the NDC-to-viewport
    step `GLTextItem.compute_projection` applies (see the module docstring
    for why this exists instead of just using `GLTextItem`).
    `GLViewWidget.projectionMatrix`/`viewMatrix` are pure matrix math over
    `gl_view.opts`, with no GL calls, so — unlike `GLGraphicsItem.mvpMatrix`,
    which reads matrices cached from the last `paintGL` — this can be
    called at any time, including from a plain `QTimer`.
    """
    viewport = gl_view.getViewport()
    if viewport[2] <= 0 or viewport[3] <= 0:
        return None
    rect = QRectF(gl_view.rect())
    ndc_to_viewport = QMatrix4x4()
    ndc_to_viewport.viewport(rect.left(), rect.bottom(), rect.width(), -rect.height())
    mvp = gl_view.projectionMatrix(viewport, viewport) * gl_view.viewMatrix()
    screen_point = (ndc_to_viewport * mvp).map(QVector3D(*pos))
    return screen_point.x(), screen_point.y()


def pixels_per_nm(gl_view: gl.GLViewWidget) -> float | None:
    """How many pixels of `gl_view` one nm spans across the screen at the current camera, or None
    while that cannot be measured (no area, a degenerate camera).

    Two world points 1 nm apart, at the camera's pivot (`opts['center']`) along the camera's
    current *right* direction, projected with `project_to_widget`. The right direction is
    recovered from `viewMatrix()`, which maps world space to eye space: its inverse maps eye space
    back, so applying it to the eye-space +X unit vector and to the eye-space origin and
    subtracting the two leaves a pure world-space direction. It projects as purely horizontal on
    screen because `GLViewWidget`'s orbit camera has only elevation and azimuth, no roll. Under
    the orthographic projection (`OrthographicGLViewWidget`) the result holds anywhere in the view,
    not only at the pivot.
    """
    if gl_view.width() <= 0 or gl_view.height() <= 0:
        return None
    inverse_view, invertible = gl_view.viewMatrix().inverted()
    if not invertible:
        return None
    eye = inverse_view.map(QVector3D(0.0, 0.0, 0.0))
    right = inverse_view.map(QVector3D(1.0, 0.0, 0.0)) - eye
    if right.length() == 0:
        return None
    right = right / right.length()
    center = gl_view.opts["center"]
    start = project_to_widget(gl_view, (center.x(), center.y(), center.z()))
    end = project_to_widget(gl_view, (center.x() + right.x(), center.y() + right.y(), center.z() + right.z()))
    if start is None or end is None:
        return None
    return math.hypot(end[0] - start[0], end[1] - start[1])


# The camera `GLVolumeScene.reset_camera` sets (issue #75): looking in from the positive x and z
# axes (elevation 45, azimuth 0, the legacy view([1,0,1])), pivot in the middle of the bounding box.
DEFAULT_ELEVATION = 45
DEFAULT_AZIMUTH = 0
# Free space between the sample and the view's edge, of the shorter side of the view.
FIT_MARGIN_FRACTION = 0.04
# Free pixels around an axis label or the scale bar inside the view.
FIT_LABEL_PAD_PX = 4


def box_corners(bounds: tuple[float, float, float, float, float, float]) -> list[tuple[float, float, float]]:
    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
    return [(x, y, z) for x in (x_lo, x_hi) for y in (y_lo, y_hi) for z in (z_lo, z_hi)]


def fit_distance(
    gl_view: gl.GLViewWidget,
    points: list[tuple[tuple[float, float, float], float, float]],
    scale_bar_nm: float = 0.0,
) -> float | None:
    """The camera distance (nm) at which every point lies inside `gl_view`, with the largest
    sample on screen; the camera (center, direction) is already set, its distance is not used.

    `points` are `(world position, half width px, half height px)`: the pixels the thing at that
    position needs around it (0 for a corner of the box, half the size of an axis label). The
    projection is orthographic: a point `nm` from the pivot lies `nm * s` pixels from the middle of
    the view, with `s = width / (2 * distance * tan(fov / 2))`; every point gives a limit for `s`.
    `scale_bar_nm`: the bar's length, which must fit the width at its margins. None while the view
    has no area."""
    width, height = gl_view.width(), gl_view.height()
    if width <= 0 or height <= 0:
        return None
    inverse_view, invertible = gl_view.viewMatrix().inverted()
    if not invertible:
        return None
    eye = inverse_view.map(QVector3D(0.0, 0.0, 0.0))
    right = inverse_view.map(QVector3D(1.0, 0.0, 0.0)) - eye
    up = inverse_view.map(QVector3D(0.0, 1.0, 0.0)) - eye
    center = gl_view.opts["center"]
    margin = FIT_MARGIN_FRACTION * min(width, height)
    limit = math.inf
    for position, pad_x, pad_y in points:
        offset = QVector3D(*position) - QVector3D(center.x(), center.y(), center.z())
        across = abs(QVector3D.dotProduct(offset, right) / right.length())
        vertical = abs(QVector3D.dotProduct(offset, up) / up.length())
        if across > 1e-9:
            limit = min(limit, max(width / 2 - margin - pad_x, 1.0) / across)
        if vertical > 1e-9:
            limit = min(limit, max(height / 2 - margin - pad_y, 1.0) / vertical)
    if scale_bar_nm > 0:
        limit = min(limit, max(width - 2 * SCALE_BAR_MARGIN_PX, 1.0) / scale_bar_nm)
    if not math.isfinite(limit):
        return None
    half_width_nm = width / (2.0 * limit)
    return half_width_nm / math.tan(0.5 * math.radians(gl_view.opts["fov"]))


class GLViewHolder(QStackedWidget):
    """A 3D view and, beside it as a second page, the notice that stands in its place without a
    usable OpenGL (issue #63). The 3D view is never shown then, so it never creates a context."""

    def __init__(self, gl_view: gl.GLViewWidget) -> None:
        super().__init__()
        self.gl_view = gl_view
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Only added as a page when it is needed: a second page would add its size hint (a long
        # text) to the holder's and change how the splitter shares its width.
        self.notice = QLabel(_opengl.NO_OPENGL_TEXT, self)
        self.notice.setWordWrap(True)
        self.notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.notice.setMargin(16)
        self.notice.hide()
        self.addWidget(gl_view)

    def sizeHint(self) -> QSize:
        # As the bare 3D view's (none, so the splitter shares its width by the stretch factors); a
        # stacked widget would say 0 x 0 and the splitter would give the rest to the other side.
        return self.gl_view.sizeHint() if self.currentWidget() is self.gl_view else super().sizeHint()

    def use_notice_without_opengl(self, entry) -> bool:
        """Show the notice instead of the 3D view and lock the export `entry` of its image if
        `_opengl.opengl_problem()` finds a problem; True then. Logged once, with the reason."""
        problem = _opengl.opengl_problem()
        if problem is None:
            return False
        _opengl.log_unavailable_once(problem)
        self.notice.setToolTip(problem)
        self.addWidget(self.notice)
        self.setCurrentWidget(self.notice)
        entry.disable(_opengl.NO_OPENGL_TEXT, host=self.notice)
        return True


# `LIME_DEBUG_INPUT=1` in the environment: `OrthographicGLViewWidget` logs every mouse and context
# menu event it gets, and the way it handles it (issue #129, the right button on Linux). Unset or
# any other value: nothing.
INPUT_DEBUG_VARIABLE = "LIME_DEBUG_INPUT"
_input_log = logging.getLogger("lime_apt.input")
_LOGGED_INPUT = {
    QEvent.Type.MouseButtonPress,
    QEvent.Type.MouseButtonRelease,
    QEvent.Type.MouseButtonDblClick,
    QEvent.Type.MouseMove,
    QEvent.Type.Wheel,
    QEvent.Type.ContextMenu,
}


def input_debug_enabled() -> bool:
    """Whether `LIME_DEBUG_INPUT` asks for the input log (read at each event, so a test can set it)."""
    return os.environ.get(INPUT_DEBUG_VARIABLE) == "1"


def describe_input_event(ev) -> str:
    """One line about a mouse or context menu event: its type, buttons, modifiers and device."""
    modifiers = ev.modifiers().name
    if isinstance(ev, QContextMenuEvent):
        return f"{ev.type().name} reason={ev.reason().name} pos=({ev.pos().x()},{ev.pos().y()}) modifiers={modifiers}"
    if isinstance(ev, QWheelEvent):
        delta = ev.angleDelta()
        return f"{ev.type().name} angle_delta=({delta.x()},{delta.y()}) buttons={ev.buttons().name} modifiers={modifiers}"
    device = ev.pointingDevice()
    kind = f"{device.type().name}/{device.pointerType().name} {device.name()!r}" if device is not None else "none"
    position = ev.position()
    return (
        f"{ev.type().name} button={ev.button().name} buttons={ev.buttons().name} modifiers={modifiers} "
        f"pos=({position.x():.0f},{position.y():.0f}) device={kind}"
    )


def _trace_input(what: str) -> None:
    """Log the way `OrthographicGLViewWidget` handles an event, when the input log is on."""
    if input_debug_enabled():
        _input_log.info("  -> %s", what)


def _base_move_way(ev) -> str:
    """What `GLViewWidget.mouseMoveEvent` does with `ev` (its own branches), for the input log."""
    buttons = ev.buttons()
    control = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
    if buttons == Qt.MouseButton.LeftButton:
        return "left drag: pan (Ctrl)" if control else "left drag: rotate"
    if buttons == Qt.MouseButton.MiddleButton:
        return "middle drag: pan in depth (Ctrl)" if control else "middle drag: pan"
    return "move: nothing"


class OrthographicGLViewWidget(gl.GLViewWidget):
    """`GLViewWidget` with an orthographic, rather than perspective, projection, matching the legacy application.

    **The mouse (issue #124).** A left drag rotates and the wheel zooms, as in `GLViewWidget`; a
    drag with the right button pans like one with the middle button (which stays). A right click
    without a drag (less than `QApplication.startDragDistance()`) still opens the context menu:
    the platform's own menu event, at the press (X11) or after the release (Windows), is held
    back, and the release sends one in its place when the button did not move. The view has no
    menu of its own, so Qt passes the event on to the parents, as before. A menu from the keyboard
    is passed on unchanged. `LIME_DEBUG_INPUT=1` logs each mouse and menu event and the way it
    takes (`describe_input_event`).

    Apart from that, only `projectionMatrix` is overridden — `pan`/`orbit`/`wheelEvent` and
    everything else about the camera read and write the same
    `opts['distance']`/`opts['fov']`/`opts['elevation']`/`opts['azimuth']`/
    `opts['center']` regardless of which matrix that state is eventually
    turned into, so rotating, zooming (both by camera distance and, on
    Ctrl+wheel, by field of view) and panning are unaffected by this class
    and need no changes of their own.

    Motivation: the legacy application's `FaceColor Interp` slices are
    stacked along the camera-facing axis (see
    `AdjustableInterpolationVolumeItem`'s class docstring and
    `_stack_axis`), each showing the same triangle-facet grid in the two
    remaining axes, at the same grid positions on every slice. Looked at
    face-on, those creases should sit at identical screen positions on every
    slice and reinforce each other once the slices are composited with
    translucency. Under a perspective projection they do not: a slice's
    projected size depends on its distance from the camera, so slices at
    different depths along the stack project the same in-plane grid at
    slightly different scales, and the creases drift apart with depth
    instead of lining up — the diagonal facet pattern this is meant to show
    smears out into noise rather than reinforcing. An orthographic
    projection has no such depth-dependent scale, so every slice's grid
    lands on the same pixels regardless of its position in the stack.

    The base class's own `projectionMatrix` computes its frustum's
    half-width at the *near clip plane*: `r = nearClip * tan(fov/2)`, an
    implementation detail of the perspective projection with no
    orthographic analog (an orthographic box's cross-section does not
    vary with depth at all, so there is no one clip plane whose half-width
    would be "the" half-width). This override instead computes the
    half-width at the camera's pivot (`opts['center']`, `opts['distance']`
    away from the camera) — geometrically, the half-width the perspective
    frustum would have at that same depth, i.e. what a perspective camera
    would show there. That choice is what keeps `distance` meaningful as
    zoom for an orthographic camera too: shrinking it (e.g. by scrolling)
    shrinks this half-width by exactly the same factor, so an object at the
    pivot grows on screen exactly as it would have under perspective, and
    `fov` still trades off field of view against apparent size the same way.
    Near/far clip planes are left at the base class's own
    `distance * 0.001`/`distance * 1000`, which already scales with the
    camera the same way regardless of the projection built from it.
    """

    # The right button since its press: where it was pressed (None: not pressed), and whether it
    # has moved by a drag's distance since (see the class docstring, "The mouse").
    _right_press: QPointF | None = None
    _right_dragged = False
    _menu_from_release = False

    def event(self, ev) -> bool:
        if ev.type() in _LOGGED_INPUT and input_debug_enabled():
            _input_log.info("%s: %s", type(self.parent()).__name__ if self.parent() is not None else "no parent", describe_input_event(ev))
            handled = super().event(ev)
            if ev.type() in (QEvent.Type.MouseButtonRelease, QEvent.Type.Wheel):
                _trace_input(self._camera_text())
            return handled
        return super().event(ev)

    def _camera_text(self) -> str:
        """The camera after a release or a wheel step, for the input log: pan moves the center,
        rotation the angles, zoom the distance."""
        center = self.opts["center"]
        return (
            f"camera center=({center.x():.2f},{center.y():.2f},{center.z():.2f}) distance={self.opts['distance']:.2f} "
            f"elevation={self.opts['elevation']:.1f} azimuth={self.opts['azimuth']:.1f}"
        )

    def mousePressEvent(self, ev) -> None:
        super().mousePressEvent(ev)
        if ev.button() == Qt.MouseButton.RightButton:
            self._right_press = ev.position()
            self._right_dragged = False
            _trace_input("right press: click or drag, decided by the movement")

    def mouseMoveEvent(self, ev) -> None:
        if ev.buttons() != Qt.MouseButton.RightButton or self._right_press is None:
            if input_debug_enabled():
                _trace_input(_base_move_way(ev))
            super().mouseMoveEvent(ev)
            return
        position = ev.position()
        if not self._right_dragged:
            if (position - self._right_press).manhattanLength() < QApplication.startDragDistance():
                _trace_input("right: still a click, nothing moves")
                return  # still a click: nothing moves
            self._right_dragged = True
            self.mousePos = self._right_press  # the pan starts at the press, nothing of the way is lost
        diff = position - self.mousePos
        self.mousePos = position
        _trace_input("right drag: pan")
        self.pan(diff.x(), diff.y(), 0, relative="view-upright")  # as GLViewWidget pans with the middle button

    def mouseReleaseEvent(self, ev) -> None:
        super().mouseReleaseEvent(ev)
        if ev.button() != Qt.MouseButton.RightButton or self._right_press is None:
            return
        dragged = self._right_dragged
        self._right_press = None
        self._right_dragged = False
        if dragged:
            _trace_input("right release after a drag: no menu")
            return
        menu = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, ev.position().toPoint(), ev.globalPosition().toPoint(), ev.modifiers())
        self._menu_from_release = True
        _trace_input("right release after a click: menu sent")
        try:
            QApplication.sendEvent(self, menu)
        finally:
            self._menu_from_release = False

    def contextMenuEvent(self, ev) -> None:
        if ev.reason() == QContextMenuEvent.Reason.Mouse and not self._menu_from_release:
            _trace_input("platform's menu from the mouse: held back, the release decides")
            ev.accept()  # the platform's, at the press or after the release: the release decides
            return
        _trace_input("menu passed on to the parent")
        super().contextMenuEvent(ev)  # QWidget's ignores it, so Qt passes it on to the parent

    def initializeGL(self) -> None:
        """pyqtgraph's, and a line in the trace (`_diagnostics`) when the context is created and when
        it is destroyed (with the widget, or when the widget moves to another window)."""
        super().initializeGL()
        name = type(self.parent()).__name__ if self.parent() is not None else "no parent"
        _diagnostics.step(f"OpenGL context created ({name})")
        context = self.context()
        if context is not None:
            # A partial of a text, not of `self`: nothing of the widget is held (see "Code conventions" in CONTRIBUTING.md).
            context.aboutToBeDestroyed.connect(functools.partial(_diagnostics.step, f"OpenGL context destroyed ({name})"))

    def projectionMatrix(self, region, viewport):
        x0, y0, w, h = viewport
        # Never divide by an empty viewport (a view squeezed to zero width or height): the
        # matrix for a 1-pixel view is harmless, since nothing is drawn into zero pixels anyway.
        w = max(w, 1)
        h = max(h, 1)
        dist = self.opts["distance"]
        fov = self.opts["fov"]
        near_clip = dist * 0.001
        far_clip = dist * 1000.0

        # Half-width/height of the view at the pivot, not at the near clip
        # plane (see the class docstring) — this is the only line that
        # differs from GLViewWidget.projectionMatrix's own `r = nearClip *
        # tan(0.5 * radians(fov))`.
        r = dist * math.tan(0.5 * math.radians(fov))
        t = r * h / w

        # Same region-within-viewport mapping as the base class, so a
        # sub-region render (GLViewWidget.itemsAt's picking pass) still
        # selects the matching slice of this box rather than always the
        # whole thing.
        left = r * ((region[0] - x0) * (2.0 / w) - 1)
        right = r * ((region[0] + region[2] - x0) * (2.0 / w) - 1)
        bottom = t * ((region[1] - y0) * (2.0 / h) - 1)
        top = t * ((region[1] + region[3] - y0) * (2.0 / h) - 1)

        tr = QMatrix4x4()
        tr.ortho(left, right, bottom, top, near_clip, far_clip)
        return tr


def voxel_grid_shape(
    bounds: tuple[float, float, float, float, float, float], bin_size: float
) -> tuple[int, int, int]:
    """Estimate the `(nx, ny, nz)` voxel grid shape a `bin_size`-nm cube grid would build for `bounds`.

    Mirrors both `lime_apt.analysis.multiplicity._cube_edges` and
    `lime_apt.analysis.interface._cube_edges` (bin count from the data's own
    extent, rounded up; the two are identical) without needing the ion
    arrays themselves — `bounds` is the dataset's cached `(x_lo, x_hi,
    y_lo, y_hi, z_lo, z_hi)` bounding box.
    """
    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
    return tuple(
        max(int(np.ceil((hi - lo) / bin_size)), 1)
        for lo, hi in ((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi))
    )


def get_colormap(name: str) -> pg.ColorMap:
    """`pg.colormap.get(name)`, falling back to matplotlib's copy of `name` if pyqtgraph has none bundled.

    pyqtgraph has shipped 'turbo' as a bundled colormap file since around
    0.12 (present for the pyqtgraph 0.14.0 pinned in this project's `.venv`
    at the time of writing), but `pyproject.toml` does not pin pyqtgraph's
    version, so an older install could lack the file — `pg.colormap.get`
    then raises `FileNotFoundError` rather than returning `None`. matplotlib
    is a core (non-`gui`-extra) dependency here and has shipped 'turbo'
    since 3.5, well below the `>=3.11.1` this project already requires, so
    it's a safe fallback source via pyqtgraph's own `source='matplotlib'`
    import path — the same mechanism `pg.colormap.getFromMatplotlib` uses.
    """
    try:
        return pg.colormap.get(name)
    except FileNotFoundError:
        return pg.colormap.get(name, source="matplotlib")


def scalar_field_index(
    field: np.ndarray, lo: float | None = None, hi: float | None = None
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Normalize a scalar field on a regular grid (e.g. `pme_volume`/`concentration`) to a `uint8` colormap index.

    `lo`/`hi` default to the finite data's own min/max when omitted (also
    returned either way, e.g. for a color bar's initial levels) — pass the
    color bar's current levels once the user has dragged them, so the index
    (and hence the rendered volume) always matches what the color bar shows
    rather than only ever the data's own range (issue #10, `pme_volume_view.py`).
    `idx` (0-255) is `field` linearly rescaled over `[lo, hi]` — independent
    of which colormap or opacity is applied to it, so a colormap or opacity
    change never needs to redo this step. Values
    outside `[lo, hi]` are clamped by `np.clip` to 0 or 255, i.e. shown as
    the color scale's border color, not wrapped or extrapolated. `valid`
    marks the non-`NaN` voxels (both `MultiplicityVolume.pme_volume` and
    `ConcentrationVolume.concentration` are `NaN` below their own
    `min_counts`); an invalid voxel's `idx` carries no measurement and is
    left at 0, which is also the value `scalar_volume_texture` needs there
    to keep such a voxel out of the shader's normalized convolution (it
    forces it rather than trusting this, see its docstring).
    """
    valid = np.isfinite(field)
    finite = field[valid]
    if lo is None:
        lo = float(finite.min()) if finite.size else 0.0
    if hi is None:
        hi = float(finite.max()) if finite.size else 1.0
    if hi <= lo:
        hi = lo + 1e-6

    norm = np.zeros_like(field, dtype=np.float64)
    norm[valid] = np.clip((field[valid] - lo) / (hi - lo), 0.0, 1.0)
    idx = (norm * 255).astype(np.uint8)
    return idx, valid, lo, hi


def scalar_volume_texture(idx: np.ndarray, valid: np.ndarray, alpha: int) -> np.ndarray:
    """Pack `scalar_field_index`'s output into the `(nx, ny, nz, 4)` `ubyte` *data* volume the shader reads.

    Red carries the normalized scalar (`idx`, 0-255), green the validity
    flag (255 for a finite voxel, 0 for a `NaN` one), alpha the flat opacity
    (`0-255`); blue is unused. No color anywhere — that is the whole point:
    the fragment shader's interpolation over this texture averages *field
    values* and *validity*, and it looks the color up only afterwards
    (see the module docstring and `_SCALAR_FRAGMENT_SHADER`).

    Red and alpha are *premultiplied by validity*, i.e. forced to 0 on a
    `NaN` voxel, and that is load-bearing rather than tidiness: it is what
    makes the filtered red and alpha the validity-weighted sums that the
    shader divides by the filtered green, the same normalized convolution
    `lime_apt.analysis.interface.smooth_volume` performs on the CPU. An invalid
    voxel must enter that average with weight zero; leaving a stale value in
    red would instead have it enter with full weight, biasing every
    neighboring fragment toward whatever that value happened to be. `idx`
    is already 0 there as `scalar_field_index` builds it, but this does not
    rely on the caller for an invariant the render correctness depends on.

    Green is a separate channel rather than something read off alpha
    because alpha is a user-set opacity that may legitimately be 0 or very
    close to it, which would make "invisible because the user turned the
    opacity down" indistinguishable from "invisible because the voxel holds
    no trustworthy value" — and would make the weight the shader divides by
    depend on the opacity slider.

    Cheap enough (one `uint8` array, three `np.where`s) to call from the GUI
    thread on every opacity change, unlike the analysis functions that build
    the scalar field itself.
    """
    data = np.zeros(idx.shape + (4,), dtype=np.ubyte)
    data[..., 0] = np.where(valid, idx, 0).astype(np.ubyte)
    data[..., 1] = np.where(valid, 255, 0).astype(np.ubyte)
    data[..., 3] = np.where(valid, alpha, 0).astype(np.ubyte)
    return data


def color_table_rgba(colormap_name: str) -> np.ndarray:
    """Build the `(1, COLOR_TABLE_SIZE, 4)` `ubyte` color table the fragment shader indexes with the interpolated scalar.

    A one-dimensional lookup table, stored as a one-row 2D texture rather
    than a `GL_TEXTURE_1D`: GLSL ES 3.00 has no `sampler1D` at all, and
    `AdjustableInterpolationVolumeItem`'s shader is compiled for both
    desktop GL and ES from one source (see `_custom_shader_supported`). The
    row shape is what `glTexImage2D` wants — height 1, width
    `COLOR_TABLE_SIZE`.

    Fully opaque: the volume's own opacity lives in the data texture's alpha
    channel (`scalar_volume_texture`), so multiplying it in again here would
    apply it twice.
    """
    lut = get_colormap(colormap_name).getLookupTable(0.0, 1.0, nPts=COLOR_TABLE_SIZE, alpha=False)
    table = np.zeros((1, COLOR_TABLE_SIZE, 4), dtype=np.ubyte)
    table[0, :, :3] = lut
    table[0, :, 3] = 255
    return table


def rgba_from_index(idx: np.ndarray, valid: np.ndarray, colormap_name: str, alpha: int) -> np.ndarray:
    """Build an `(nx, ny, nz, 4)` `ubyte` RGBA volume — colors baked in — from `scalar_field_index`'s output.

    The pre-color-lookup layout `scalar_volume_texture` replaces, kept for
    the one case that still needs it: the legacy-shader fallback in
    `AdjustableInterpolationVolumeItem._uploadData`, on a GL context too old
    for the replacement fragment shader, where there is no shader-side
    lookup to defer the colormap to and the texture has to carry finished
    colors. Interpolating those colors is exactly the artifact the rest of
    this module exists to avoid (see the module docstring), so this path is
    a degraded fallback, not an equivalent alternative.

    Purely a colormap lookup plus a constant alpha (`0-255`) broadcast over
    `valid` — no histogram, no normalization. NaN voxels (`~valid`) get
    alpha 0, i.e. invisible, regardless of `alpha`; every other voxel gets
    the same flat `alpha` — opacity encodes nothing but itself, the color
    already carries the field's value.
    """
    lut = get_colormap(colormap_name).getLookupTable(0.0, 1.0, nPts=COLOR_TABLE_SIZE, alpha=False)
    rgba = np.zeros(idx.shape + (4,), dtype=np.ubyte)
    rgba[..., :3] = lut[idx]
    rgba[..., 3] = np.where(valid, alpha, 0).astype(np.ubyte)
    return rgba


def percent_spin_box(value: int, minimum: int = 0):
    """A `[minimum, 100]` `QSpinBox` with a `%` suffix, fixed-width so typing a shorter/longer value can't reflow the row.

    Pairs with a same-range `QSlider` (see `sync_percent_controls`) so an
    opacity/interpolation control can be set by dragging or by typing an
    exact value. `QSpinBox.sizeHint` already accounts for the widest value
    its own range can show, not whatever value it currently holds, so
    retyping 9% as 100% does not by itself change its width — but nothing
    stops an enclosing layout from stretching it anyway, so `setFixedWidth`
    pins it to that same computed width explicitly, the same guarantee the
    old fixed-width value label made for the plain display it's replaced by.
    """
    spin = SpinBox()
    spin.setRange(minimum, 100)
    spin.setValue(value)
    spin.setSuffix("%")
    spin.setFixedWidth(spin.sizeHint().width())
    return spin


def sync_percent_controls(slider, spin, value: int) -> None:
    """Push `value` into whichever of `slider`/`spin` didn't just report it, without re-triggering either.

    A slider and the spin box next to it both connect their own
    `valueChanged` straight to the same handler, so this runs exactly once
    per real change no matter which of the two the user actually touched —
    dragging or typing both end up here with the new value. `blockSignals`
    is what keeps that from looping: without it, writing the new value into
    the *other* control would fire that control's own `valueChanged`
    straight back into the handler that called this in the first place. The
    `!=` check is only to skip that blocking dance on the control that
    already holds `value` (it reported it, or already matched); `setValue`
    would no-op there anyway, this just avoids the pointless block/unblock
    around it.
    """
    for widget in (slider, spin):
        if widget.value() != value:
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)


class FlowLayout(QLayout):
    """A left-to-right, top-to-bottom flow layout: items wrap onto a new line once the current
    line would otherwise run past the layout's own width, the way text wraps, instead of either
    overflowing (a plain `QHBoxLayout`, which has no notion of wrapping at all) or needing a
    horizontal scrollbar. Port of Qt's own "Flow Layout" C++ example to PySide6; nothing
    equivalent ships in `QtWidgets` itself.

    Used by `wrap_controls_row` below, which replaced an earlier `QScrollArea`-based version of
    that helper (see its own docstring for why): a `QScrollArea`'s fixed height, computed once
    from `sizeHint()` before any horizontal scrollbar was known to be needed, did not reserve
    room for that scrollbar appearing later at a narrower width -- confirmed directly, by
    rendering `InterfaceView` at 1100px: its fourth control row's own geometry was untouched
    (still fully inside the scroll area's viewport rect), but the scrollbar that appeared once
    two of the four rows no longer fit horizontally ate into that same fixed height from the
    inside, visibly clipping the bottom of the last row by the scrollbar's own thickness. A
    `FlowLayout` sidesteps the whole class of bug: there is never a horizontal scrollbar to
    reserve room for, because nothing needs to scroll -- a row's own `heightForWidth` grows by
    exactly one more line's height for however many rows of controls wrapping needs, and the
    parent layout above it (a plain `QVBoxLayout`) already handles a child whose height depends
    on its assigned width correctly.
    """

    def __init__(self, parent: QWidget | None = None, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._h_spacing = h_spacing
        self._v_spacing = v_spacing
        self._items: list = []
        self._wrapped_height = 0  # the height of the lines at the width laid out last (0: not laid out yet)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        height = self._do_layout(rect, test_only=False)
        # Not from a width below the widest item (a widget not laid out yet has 0 or the size it starts
        # with): there every item would stand on a line of its own.
        if height != self._wrapped_height and rect.width() >= self._widest():
            # The lines changed (a narrower or wider width, a control shown or hidden): every layout up
            # to the window asks for the new minimum (issue #153).
            self._wrapped_height = height
            self.invalidate()
            relayout_upwards(self.parentWidget())

    def _widest(self) -> int:
        left, _top, right, _bottom = self.getContentsMargins()
        widths = [item.minimumSize().width() for item in self._items if not item.isEmpty()]
        return max(widths, default=0) + left + right

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        """As wide as the widest item; as high as the lines are at the width the layout has (one line
        before it is laid out). Without the lines a page's minimum height counted one line of a row
        that wraps: at the window's minimum size Qt gave the row that, and the lines below the first
        were cut off or not shown at all (Multiplicity, Succession, Interface, 3D volume; issue
        #153). A parent `QVBoxLayout` asks for `heightForWidth` only when it has room to spare."""
        size = QSize()
        for item in self._items:
            if item.isEmpty():
                continue
            size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        size += QSize(left + right, top + bottom)
        if self._wrapped_height > size.height():
            size.setHeight(self._wrapped_height)
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        x, y = effective.x(), effective.y()
        line_height = 0

        for item in self._items:
            # A hidden control, or a group whose controls are all hidden (0 x 0), takes no room and no
            # spacing (issue #134): it added a second gap beside its neighbours, 12 px instead of 6
            # between two settings group headers.
            item_size = item.sizeHint()
            if item.isEmpty() or item_size.isEmpty():
                # Such a group is still a visible container: it gets an empty geometry, or it keeps
                # the size a widget starts with (640 x 480 at the row's top left) and takes the
                # clicks of the controls under it (issue #143).
                if not test_only and not item.isEmpty():
                    item.setGeometry(QRect(x, y, 0, 0))
                continue
            next_x = x + item_size.width() + self._h_spacing
            if next_x - self._h_spacing > effective.right() and line_height > 0:
                x = effective.x()
                y += line_height + self._v_spacing
                next_x = x + item_size.width() + self._h_spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(x, y, item_size.width(), item_size.height()))
            x = next_x
            line_height = max(line_height, item_size.height())

        return y + line_height - rect.y() + bottom


def wrap_controls_row(*rows: QHBoxLayout) -> QWidget:
    """Rebuild one or more already-populated control-row `QHBoxLayout`s as `FlowLayout` rows,
    stacked in a plain container -- each row wraps its own controls onto additional lines at a
    narrow width, instead of overflowing or needing a scrollbar.

    Both `PmeVolumeView` and `InterfaceView` pack a lot of controls (several
    labeled spin boxes, combo boxes and sliders) into one or two rows that
    never wrap. Added straight to the page's own `QVBoxLayout` as a plain
    `QHBoxLayout`, such a row's *minimum* width is the sum of every
    control's own minimum width — around 1900px for `PmeVolumeView`, more
    than the default window width — and `QWidget.minimumSizeHint` has no
    notion of "shrink below this by wrapping" on its own, so that number
    became the page's own minimum width too. Since `_CurrentPageSizeMixin`
    (`main_window.py`) makes the tab area's own minimum size track whichever
    page is currently visible, switching to such a page made the tab area,
    and with it the main window, jump to that width outright (issue #16) —
    even if the user had deliberately resized the window narrower.

    Each row's `FlowLayout` fixes that too, by a different mechanism than
    the `QScrollArea` this function used to wrap rows in: a `FlowLayout`'s
    own minimum width is just its single widest item, not the sum of every
    item, since it wraps rather than demands the room for one continuous
    line — no scroll area, and no separate accounting for one, needed.

    Each row is taken apart (`QLayout.takeAt`) and rebuilt as a `FlowLayout`
    on its own container widget; the emptied `QHBoxLayout` objects passed in
    are discarded. Spacer items (the trailing `addStretch()`) are dropped,
    since a `FlowLayout` already left-aligns wrapped items and has no use for
    one. An embedded layout (`row.addLayout(...)`) is kept as a whole, on a
    container widget of its own, so none of its controls can go missing.

    Before wrapping, the row's items are bundled into groups that always wrap
    as one unit (see `_group_row_items`), so a caption such as "Voxel size:"
    can never end up at the end of one line with its spin box at the start
    of the next.
    """
    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(6)

    for row in rows:
        row_widget = QWidget()
        flow = FlowLayout(row_widget)
        for group in _group_row_items(row):
            if len(group) == 1:
                flow.addWidget(group[0])
                continue
            group_widget = QWidget()
            group_layout = QHBoxLayout(group_widget)
            group_layout.setContentsMargins(0, 0, 0, 0)
            for widget in group:
                group_layout.addWidget(widget)
            flow.addWidget(group_widget)
        outer.addWidget(row_widget)

    return container


def _group_row_items(row: QHBoxLayout) -> list[list[QWidget]]:
    """Empty `row` and split its widgets into groups that must stay on one line together.

    Rules, applied in row order:

    - A `QLabel` whose text ends in ":" is a caption and starts a new group;
      the controls after it join that group ("Opacity:" + slider + spin box).
    - A `QCheckBox` also starts a new group, since a control right after it is
      the value the checkbox switches on ("Gaussian smoothing" + sigma).
    - A `QLabel` *not* ending in ":" is a connector ("to" between the lower
      and upper ROI bound) and joins the current group, so "x: 0 to 10"
      stays together.
    - A `QPushButton` stands alone and closes the current group.
    - Any other widget, or an embedded layout (wrapped in a container widget
      of its own), joins the current group, or stands alone if there is none.

    Spacer items are dropped (see `wrap_controls_row`).
    """
    groups: list[list[QWidget]] = []
    open_group: list[QWidget] | None = None
    while row.count():
        item = row.takeAt(0)
        widget = item.widget()
        layout = item.layout()
        if widget is None and layout is None:
            continue  # spacer
        if widget is None:
            layout.setParent(None)
            widget = QWidget()
            widget.setLayout(layout)
            layout.setContentsMargins(0, 0, 0, 0)

        is_caption = isinstance(widget, QLabel) and widget.text().endswith(":")
        if is_caption or isinstance(widget, QCheckBox):
            open_group = [widget]
            groups.append(open_group)
        elif isinstance(widget, QPushButton):
            groups.append([widget])
            open_group = None
        elif open_group is not None:
            open_group.append(widget)
        else:
            groups.append([widget])
    return groups


# Steps the interpolation slider's strength is rounded to before it becomes a
# cache/compile key in AdjustableInterpolationVolumeItem — see
# `_round_interpolation`. 0.05 means at most 21 distinct compiled programs
# (0%, 5%, ..., 100%) ever exist per view, however finely the slider itself
# reports intermediate values while being dragged.
_INTERPOLATION_STEP = 0.05


def _round_interpolation(value: float) -> float:
    """Clamp `value` to `[0, 1]` and round it to steps of `_INTERPOLATION_STEP`.

    The rounded value is used both as an `AdjustableInterpolationVolumeItem`
    dict key and as a literal in recompiled GLSL source, so it is rounded a
    second time to a fixed number of decimals here — without that, floating
    point noise from the division (e.g. `0.15000000000000002`) would make
    `dict` lookups miss the very entry it just inserted, defeating the cache.
    """
    clamped = min(1.0, max(0.0, value))
    return round(round(clamped / _INTERPOLATION_STEP) * _INTERPOLATION_STEP, 2)


# Fragment shader for AdjustableInterpolationVolumeItem. Reuses
# GLVolumeItem's own SHADER_CORE vertex shader unmodified (imported above)
# and replaces only its fragment shader, which normally samples the volume
# texture exactly once and writes what it finds there straight out as a
# color. This one reads *data* (see `scalar_volume_texture`) and does three
# things the base shader does not.
#
# 1. It interpolates within the slice over *triangles*, not bilinearly, the
#    way the legacy application's `FaceColor Interp` slices do. The four
#    voxel centers surrounding the fragment span one quadrilateral; a
#    diagonal splits it into two triangles, and the fragment is
#    interpolated linearly (barycentrically) over the three corners of the
#    triangle it lies in. Where bilinear filtering gives axis-parallel
#    rectangles with a hyperbolic (saddle) surface inside each cell, this
#    gives flat facets with a crease along the diagonal — that crease is
#    the intended effect: it traces the voxel grid and is the facet pattern
#    visible in the original.
#
#    The four corner values come from `texelFetch`, not from a filtered
#    `texture` call, because the triangle weights are formed here in the
#    shader; the hardware's bilinear weights cannot be reshaped into them.
#    `texelFetch` is undefined outside the texture, so `fetchVoxel` returns
#    all zeros there — exactly what the `GL_CLAMP_TO_BORDER` filter this
#    replaces read past the edge, i.e. an invalid voxel of weight zero.
#
#    The diagonal joins the (0,0) and (1,1) corners of each cell, in
#    ascending axis order (x before y before z) among the two axes that
#    remain once the stacking axis is removed — hence `u_stackAxis`. The
#    diagonal itself is symmetric under exchanging those two axes, so only
#    *which* diagonal matters, not which of the two axes is called first.
#    VERIFIED against the legacy application by angle, not by reading its
#    source (which does not document which diagonal `slice`'s `FaceColor
#    interp` splits its quadrilaterals along): a rendered image's dominant
#    edge direction, measured from its 2D power spectrum, sits on the grid's
#    own angle bisector in both applications — this shader's at 48 deg
#    (between its own grid-axis directions at 2 deg/92 deg) and the legacy
#    application's at 56 deg (between its own grid-axis directions at 12
#    deg/100 deg). Neither camera looks exactly straight down the grid, so
#    the grid axes themselves fall a few degrees short of 0 deg/90 deg in
#    each rendered image, and the two grid-axis readings are what the 48/56
#    deg figures are relative to, not the image's own x/y axes. That the
#    dominant edge sits on the bisector in both is what the (0,0)-(1,1)
#    choice below predicts; the other diagonal, (1,0)-(0,1), would have put
#    it on the *other* bisector, 90 deg away from this one's, instead.
#
#    The result is `mix`ed with the enclosing voxel's own value (a
#    `texture` sample at its center, where any filter returns the texel
#    itself) by `u_strength`, which spans the
#    GL_NEAREST-to-fully-interpolated range the base class's binary
#    `smooth` flag chooses between, continuously. At 0 the interpolation
#    branch is not entered at all, so that end renders exactly the
#    enclosing voxel's value.
#
#    The stacking axis is excluded from the interpolation because the
#    legacy application's planes lie exactly on the voxel centers, so
#    nothing is ever sampled between two of them. With sliceDensity=1 the
#    quads GLVolumeItem.drawVolume builds already sit there (its `tzVals`
#    is linspace(0.5/N, 1-0.5/N, N), the N voxel centers), so the corners
#    are simply fetched from the enclosing slice at any density.
#
# 2. It looks the color up *after* that interpolation, in u_colorTable,
#    instead of interpolating colors. See the module docstring for why.
#    The scalar-to-texel mapping targets texel *centers*: scalar 0 and 1
#    hit entries 0 and COLOR_TABLE_SIZE-1 exactly, so an un-interpolated
#    voxel reproduces its own colormap entry rather than a blend of two.
#
# 3. It handles NaN voxels by normalized convolution, the same way
#    `lime_apt.analysis.interface.smooth_volume` does on the CPU: the scalar
#    and the opacity are stored premultiplied by a 0/1 validity flag (see
#    `scalar_volume_texture`), so the interpolation accumulates both the
#    weighted values and the weight itself, and dividing the one by the
#    other averages over whichever corners are valid. The triangle weights
#    are applied to that validity exactly as bilinear weights were: a NaN
#    voxel contributes weight zero rather than a value of zero, which is
#    what keeps it from dragging its neighbors' color toward the bottom of
#    the scale.
#
#    The alternative — discarding any fragment whose stencil reaches a NaN
#    voxel — made the slider behave as a switch rather than a control: the
#    smallest setting above zero is already enough for an invalid neighbor
#    to pull the blended validity below any "fully valid" threshold, so the
#    whole boundary of the specimen dropped out in one step. With the
#    ratio, a boundary voxel keeps both its visibility and a meaningful
#    value, and the slider is continuous over its whole range.
#
#    What *is* discarded is a fragment whose own voxel is invalid, whatever
#    its neighbors contribute — `smooth_volume`'s re-application of the
#    original mask after convolving, for the same reason it gives: a ratio
#    is defined wherever any valid weight reaches, so without the mask the
#    drawn region dilates outward by the interpolation's reach at every
#    boundary, which would make the specimen's silhouette grow as the slider
#    is raised, a change in apparent geometry rather than in shading.
#    Gating on the voxel's own validity pins the silhouette to what 0%
#    draws, at every setting, and leaves the slider controlling only how
#    the values inside it are blended.
#
#    That silhouette guarantee needs one thing the bilinear filter got for
#    free. A valid own voxel held at least 0.25 of the bilinear weight
#    everywhere in its cell, so the summed valid weight could be compared
#    with a small threshold and never trip on a fragment that had to be
#    kept. Over triangles the own voxel's weight is not bounded below — it
#    tends to 0 along the diagonal, where two corners share the weight — so
#    a valid own voxel whose triangle neighbors are all invalid can carry
#    a valid weight arbitrarily close to zero. The ratio is still the own
#    voxel's value in that case (only it contributes), so instead of
#    discarding on a threshold the shader substitutes the own voxel when
#    the summed valid weight falls below `MIN_TRIANGLE_WEIGHT`, which
#    changes the value by at most that weight times the scale — far below
#    the 1/255 the texture itself is quantized to.
#
# `u_strength` is a compile-time `const`, not a `uniform`, for a reason
# that no longer applies to u_stackAxis/u_colorTable below: the value is
# substituted into the source text before compiling, and the whole program
# recompiled — via AdjustableInterpolationVolumeItem.getShaderProgram,
# which caches by the rounded strength — whenever it changes. Keeping it
# a constant lets the compiler fold the branch away at the 0.0 end and the
# mix away at the 1.0 end, which is where the slider spends most of its
# time; the uniforms below have to change every frame instead and are set
# from the same getShaderProgram (see `_set_uniforms`).
#
# textureSize and texelFetch need GLSL >=1.30 (desktop) or ES 3.00 (see
# https://registry.khronos.org/OpenGL-Refpages/gl4/html/textureSize.xhtml),
# which is exactly the condition GLVolumeItem.getShaderProgram already uses
# to choose SHADER_CORE over SHADER_LEGACY — so this shader is only ever
# used there; AdjustableInterpolationVolumeItem falls back to the
# unmodified base-class program (and its plain GL_NEAREST/GL_LINEAR filter
# switch over a color-carrying texture) whenever SHADER_LEGACY would
# otherwise apply.
_SCALAR_FRAGMENT_SHADER = """
#ifdef GL_ES
precision mediump float;
precision lowp sampler3D;
#endif
uniform sampler3D u_texture;
uniform sampler2D u_colorTable;
uniform int u_stackAxis;
in vec3 v_texcoord;
out vec4 fragColor;

const float u_strength = %STRENGTH%;
const float MIN_TRIANGLE_WEIGHT = %MIN_TRIANGLE_WEIGHT%;

// One voxel by integer index. Outside the texture this is all zeros —
// invalid, weight zero — which is what GL_CLAMP_TO_BORDER's filtered
// samples read there; texelFetch itself is undefined out of range.
vec4 fetchVoxel(ivec3 index, ivec3 size)
{
    if (any(lessThan(index, ivec3(0))) || any(greaterThanEqual(index, size))) {
        return vec4(0.0);
    }
    return texelFetch(u_texture, index, 0);
}

void main()
{
    ivec3 size = textureSize(u_texture, 0);
    vec3 texSize = vec3(size);
    vec3 voxelCenter = (floor(v_texcoord * texSize) + 0.5) / texSize;

    vec4 ownVoxel = texture(u_texture, voxelCenter);

    // The fragment's own voxel must itself be valid, however much valid
    // weight reaches it from its neighbors — the shader's equivalent of
    // smooth_volume re-applying the original mask after convolving. Green
    // is 0.0 or 1.0 exactly here (this samples a texel center), so the
    // midpoint is a robust test. Without it the drawn region creeps outward
    // into NaN space as the slider is raised; with it the silhouette is the
    // same at every setting.
    if (ownVoxel.g < 0.5) {
        discard;
    }

    vec4 sampled = ownVoxel;
    if (u_strength > 0.0) {
        // The two axes left once the stacking axis is removed, in ascending
        // order, as unit vectors: x/y for a z stack, x/z for y, y/z for x.
        int axisU = (u_stackAxis == 0) ? 1 : 0;
        int axisV = (u_stackAxis == 2) ? 1 : 2;
        ivec3 axes = ivec3(0, 1, 2);
        ivec3 unitS = ivec3(equal(axes, ivec3(u_stackAxis)));
        ivec3 unitU = ivec3(equal(axes, ivec3(axisU)));
        ivec3 unitV = ivec3(equal(axes, ivec3(axisV)));

        // Position in units of the voxel spacing with the voxel centers on
        // the integers, so the cell's lower corner is the floor and the
        // fraction is the position inside the cell.
        vec3 position = v_texcoord * texSize - 0.5;
        float posU = dot(position, vec3(unitU));
        float posV = dot(position, vec3(unitV));
        float cellU = floor(posU);
        float cellV = floor(posV);
        float fracU = posU - cellU;
        float fracV = posV - cellV;

        // Lower corner of the cell, on the enclosing slice: snapped on the
        // stacking axis, nothing interpolated across slices.
        ivec3 corner = ivec3(floor(v_texcoord * texSize)) * unitS
            + ivec3(cellU) * unitU + ivec3(cellV) * unitV;

        // The diagonal runs (0,0)-(1,1). Below it (fracU >= fracV) the
        // triangle is (0,0), (1,0), (1,1); above it, (0,0), (0,1), (1,1).
        // Both contain the (0,0) and (1,1) corners, with weights 1 - max
        // and min of the two fractions; the third corner is (1,0) or (0,1)
        // and takes the difference. The three weights sum to 1 and are
        // linear in (fracU, fracV) — the plane through the three corners.
        ivec3 third = (fracU >= fracV) ? unitU : unitV;
        vec4 triangle =
            (1.0 - max(fracU, fracV)) * fetchVoxel(corner, size)
            + abs(fracU - fracV) * fetchVoxel(corner + third, size)
            + min(fracU, fracV) * fetchVoxel(corner + unitU + unitV, size);

        // See the shader comment above: the own voxel's triangle weight can
        // approach 0, so a negligible valid weight falls back to the own
        // voxel instead of dividing by (or discarding on) it.
        if (triangle.g < MIN_TRIANGLE_WEIGHT) {
            triangle = ownVoxel;
        }
        sampled = mix(ownVoxel, triangle, u_strength);
    }

    // Normalized convolution. Red and alpha arrive already weighted by
    // validity (scalar_volume_texture zeroes them on an invalid voxel) and
    // green carries that weight, so dividing by it averages over the valid
    // corners alone, with the invalid ones contributing weight zero
    // instead of a value of zero. Never zero here: the own voxel is valid,
    // so `sampled.g` is at least MIN_TRIANGLE_WEIGHT at any strength.
    float scalar = sampled.r / sampled.g;
    float entry = (scalar * %TABLE_MAX% + 0.5) / %TABLE_SIZE%;
    fragColor = vec4(texture(u_colorTable, vec2(entry, 0.5)).rgb, sampled.a / sampled.g);
}
"""

# Summed valid weight below which the triangle interpolation defers to the
# fragment's own voxel (see `_SCALAR_FRAGMENT_SHADER`). Any value well under
# the 1/255 the volume texture is quantized to is invisible; this one keeps
# the division comfortably away from the precision limits of `mediump` on
# OpenGL ES.
MIN_TRIANGLE_WEIGHT = 1.0 / 1024.0


def fragment_shader_source(interpolation: float) -> str:
    """`_SCALAR_FRAGMENT_SHADER` with `interpolation` (already rounded, see `_round_interpolation`) and the table size compiled in."""
    return (
        _SCALAR_FRAGMENT_SHADER.replace("%STRENGTH%", f"{interpolation:.2f}")
        .replace("%MIN_TRIANGLE_WEIGHT%", f"{MIN_TRIANGLE_WEIGHT:.8f}")
        .replace("%TABLE_MAX%", f"{COLOR_TABLE_SIZE - 1:.1f}")
        .replace("%TABLE_SIZE%", f"{COLOR_TABLE_SIZE:.1f}")
    )


def compile_scalar_program(interpolation: float) -> int:
    """Compile and link the replacement program for `interpolation` (which is a shader constant) on the current GL context.

    `validate=False` is not optional here, and the base class gets away
    without it only because its shader has a single sampler:
    `glValidateProgram` checks a program against the GL state current at
    the time of the call, and PyOpenGL's `compileProgram` runs it
    straight after linking, before any uniform has been set — at which
    point both samplers still hold their default of texture unit 0, and
    "two active samplers of different types [`sampler3D` and
    `sampler2D`] ... refer to the same texture image unit" is precisely
    what validation rejects. The program is perfectly valid by the time
    it is ever drawn with, since `AdjustableInterpolationVolumeItem`'s
    `_set_uniforms` puts the color table on its own unit first; failing
    here would reject it over a state it is never used in. PyOpenGL skips
    its own `glDeleteShader` calls when validation is suppressed, so the
    two shader objects are released explicitly instead of leaking one pair
    per compiled strength.

    Module-level rather than a method so that a test can compile the very
    same program on a context of its own, without an item.
    """
    ctx = QOpenGLContext.currentContext()
    glsl_version = "#version 300 es\n" if ctx.isOpenGLES() else "#version 140\n"
    compiled = [
        shaders.compileShader([glsl_version, SHADER_CORE[GL.GL_VERTEX_SHADER]], GL.GL_VERTEX_SHADER),
        shaders.compileShader(
            [glsl_version, fragment_shader_source(interpolation)], GL.GL_FRAGMENT_SHADER
        ),
    ]
    program = shaders.compileProgram(*compiled, validate=False)
    GL.glBindAttribLocation(program, 0, "a_position")
    GL.glBindAttribLocation(program, 1, "a_texcoord")
    GL.glLinkProgram(program)
    for shader in compiled:
        GL.glDeleteShader(shader)
    return program


class AdjustableInterpolationVolumeItem(gl.GLVolumeItem):
    """`GLVolumeItem` that interpolates the scalar field and colors it afterwards, with an adjustable blend.

    See the module docstring for the motivating issue (#5,
    `pme_volume_view.py`) and for why the color lookup happens after the
    interpolation rather than before it; see `_SCALAR_FRAGMENT_SHADER` for
    the sampling itself.

    Unlike the base class this owns the scalar field (`set_volume`, taking
    `scalar_field_index`'s `idx`/`valid` arrays) and the colormap
    (`set_colormap`) and opacity (`set_alpha`) separately, instead of one
    finished RGBA array, because they now reach the GPU by different routes:
    `idx`/`valid`/alpha in the 3D texture, the colormap in a small color
    table beside it. Callers therefore use those three methods rather than
    `setData` directly. A colormap change is the cheap one — nothing but the
    `COLOR_TABLE_SIZE`-entry table is re-uploaded — while an opacity change
    or a new field re-uploads the volume texture.

    Texture *content* is packed in `_uploadData`, not in the setters, so a
    slider being dragged costs one pack per repaint rather than one per
    step; in between, `self.data` carries the right shape (which the base
    class's slice geometry and camera code need) with undefined content.

    This overrides `getShaderProgram`, which on the base class is a
    `@staticmethod` — but `GLVolumeItem.paint` still calls it as
    `self.getShaderProgram()`, so ordinary Python attribute lookup finds
    this subclass's plain instance method first and `paint` itself never
    needs to change. That matters beyond mere convenience: it is also where
    the per-frame uniforms are set (`_set_uniforms`) and the color table
    bound (`_bind_color_table`), which keeps everything this class needs
    from `paint` inside one method the base class already calls once per
    frame, rather than requiring `paint` to be reimplemented here. Uniforms
    belong to the program object and survive it being bound again, so
    setting them slightly before `paint`'s own `with program:` block is
    equivalent to setting them inside it.

    `set_interpolation` never triggers a re-upload since the strength lives
    entirely in the fragment shader, not in the texture data — only
    `self.update()`, a plain repaint request.
    """

    def __init__(
        self,
        shape=(1, 1, 1),
        sliceDensity=1,
        interpolation=0.0,
        colormap_name=DEFAULT_COLORMAP,
        alpha=255,
        glOptions="translucent",
        parentItem=None,
    ) -> None:
        self._interpolation = _round_interpolation(interpolation)
        self._programs: dict[float, int] = {}
        self._idx = np.zeros(tuple(shape), dtype=np.ubyte)
        self._valid = np.zeros(tuple(shape), dtype=bool)
        self._alpha = int(alpha)
        self._colormap_name = colormap_name
        self._color_table_texture = None
        self._color_table_dirty = True
        # Whether the last upload baked the colormap into the volume texture
        # (the legacy-shader fallback in _uploadData) rather than leaving it
        # to the color table. True until the first upload has answered the
        # question, so that a colormap change before then re-uploads rather
        # than assuming the cheap path applies — see set_colormap.
        self._colormap_baked_into_volume = True
        # The base class reads `self.smooth` only inside `_uploadData`, to
        # pick GL_LINEAR vs GL_NEAREST as the texture's min/mag filter —
        # nowhere else. The blend implemented here happens per-fragment in
        # the shader instead, which reads its corner values with texelFetch
        # (unaffected by the filter) and its own voxel at a texel center
        # (where either filter returns the texel itself), so the filter is
        # immaterial there; `smooth` is fixed True here and only
        # overridden right before upload, in `_uploadData`, for the
        # legacy-shader fallback where there is no shader-side blend to
        # fall back on.
        super().__init__(
            self._shaped_placeholder(),
            sliceDensity=sliceDensity,
            smooth=True,
            glOptions=glOptions,
            parentItem=parentItem,
        )

    def _shaped_placeholder(self) -> np.ndarray:
        """An `(nx, ny, nz, 4)` `ubyte` array with the current field's shape and deliberately undefined content.

        `GLVolumeItem` reads `self.data` for two unrelated things: its
        *shape* (slice geometry in `_uploadData`/`drawVolume`, the
        camera-facing axis in `paint`) and its *content* (what
        `glTexImage3D` uploads). Only the shape is needed before the upload
        itself, and `_uploadData` replaces `self.data` with real content the
        moment before it uploads, so nothing ever reads these bytes.
        """
        return np.empty(self._idx.shape + (4,), dtype=np.ubyte)

    def set_volume(self, idx: np.ndarray, valid: np.ndarray) -> None:
        """Show `scalar_field_index`'s `idx`/`valid` arrays, re-uploading the volume texture on the next repaint."""
        self._idx = idx
        self._valid = valid
        self.setData(self._shaped_placeholder())

    def set_alpha(self, alpha: int) -> None:
        """Set the flat per-voxel opacity (`0-255`), re-uploading the volume texture on the next repaint.

        The opacity lives in the volume texture's alpha channel in both
        layouts (`scalar_volume_texture`, `rgba_from_index`), so unlike a
        colormap change this cannot avoid the re-upload.
        """
        alpha = int(alpha)
        if alpha == self._alpha:
            return
        self._alpha = alpha
        self._needUpload = True
        self.update()

    def set_colormap(self, colormap_name: str) -> None:
        """Set the colormap the shader looks colors up in, normally without touching the volume texture at all.

        Only the `COLOR_TABLE_SIZE`-entry color table is re-uploaded (see
        `_bind_color_table`) — the volume texture carries no color. The
        exception is the legacy-shader fallback, where the colormap *is*
        baked into that texture and the whole volume has to go up again.
        """
        if colormap_name == self._colormap_name:
            return
        self._colormap_name = colormap_name
        self._color_table_dirty = True
        if self._colormap_baked_into_volume:
            self._needUpload = True
        self.update()

    def set_interpolation(self, interpolation: float) -> None:
        """Set the nearest/linear blend strength (`0.0`-`1.0`) and request a repaint — never a re-upload."""
        rounded = _round_interpolation(interpolation)
        if rounded == self._interpolation:
            return
        self._interpolation = rounded
        self.update()

    @staticmethod
    def _custom_shader_supported() -> bool:
        """Whether the current GL context is one where the base class would pick `SHADER_CORE` over `SHADER_LEGACY`.

        Deliberately mirrors `GLVolumeItem.getShaderProgram`'s own version
        check rather than picking an independent cutoff for `textureSize`:
        the two conditions are already identical (see
        `_SCALAR_FRAGMENT_SHADER`), so re-deriving a second cutoff
        here could only drift out of sync with the base class's.
        """
        ctx = QOpenGLContext.currentContext()
        if ctx is None:
            return False
        fmt = ctx.format()
        if ctx.isOpenGLES():
            return fmt.version() >= (3, 0)
        return fmt.version() >= (3, 1)

    def _uploadData(self) -> None:
        """Pack and upload the volume texture in whichever layout this context's shader can read.

        Called by `GLVolumeItem.paint` when something has marked the data
        dirty, which is the first point at which there is a current GL
        context to ask `_custom_shader_supported` — hence also the point at
        which the two layouts are chosen between, rather than in the setters.
        """
        supported = self._custom_shader_supported()
        self.smooth = True if supported else self._interpolation > 0.0
        self._colormap_baked_into_volume = not supported
        self.data = (
            scalar_volume_texture(self._idx, self._valid, self._alpha)
            if supported
            else rgba_from_index(self._idx, self._valid, self._colormap_name, self._alpha)
        )
        super()._uploadData()

    def getShaderProgram(self):
        if not self._custom_shader_supported():
            # No textureSize on this context (see _custom_shader_supported)
            # — fall back to GLVolumeItem's own program and its plain
            # GL_NEAREST/GL_LINEAR filter switch, set in _uploadData above,
            # over the color-carrying texture _uploadData builds instead.
            return super().getShaderProgram()

        program = self._programs.get(self._interpolation)
        if program is None:
            program = self._compile_program()
            self._programs[self._interpolation] = program

        # Both of these belong to paint(), which is deliberately not
        # reimplemented here (see the class docstring): paint calls this
        # method once per frame, and uniforms and texture bindings set here
        # are still in effect when it draws a few statements later.
        self._bind_color_table()
        self._set_uniforms(program)
        return program

    def _compile_program(self) -> int:
        """Compile and link the replacement program for the current blend strength (which is a shader constant); see `compile_scalar_program`."""
        return compile_scalar_program(self._interpolation)

    def _bind_color_table(self) -> None:
        """Bind the colormap lookup table to `_COLOR_TABLE_UNIT`, uploading it first if the colormap changed.

        Leaves unit 0 selected on the way out: `GLVolumeItem.paint` binds
        the volume texture right after `getShaderProgram` returns, with a
        plain `glBindTexture` and no `glActiveTexture` of its own, so it
        would otherwise land on whichever unit was left active here.

        The table stays bound on its own unit after the draw — there is no
        `paint` override to unbind it from — which is harmless, since every
        other item in these views samples from unit 0, and it is rebound
        from scratch on the next frame regardless.

        GL_LINEAR rather than GL_NEAREST: with `COLOR_TABLE_SIZE` entries
        the two are visually indistinguishable, and interpolating *within*
        the color table is interpolating along the colormap's own path
        through color space, which is exactly what this class is for —
        unlike interpolating between two arbitrary voxels' colors, which
        cuts across it.
        """
        if self._color_table_texture is None:
            self._color_table_texture = GL.glGenTextures(1)
            self._color_table_dirty = True

        GL.glActiveTexture(GL.GL_TEXTURE0 + _COLOR_TABLE_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._color_table_texture)
        if self._color_table_dirty:
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA,
                COLOR_TABLE_SIZE,
                1,
                0,
                GL.GL_RGBA,
                GL.GL_UNSIGNED_BYTE,
                color_table_rgba(self._colormap_name),
            )
            self._color_table_dirty = False
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def _set_uniforms(self, program: int) -> None:
        """Set the replacement shader's three uniforms on `program`, restoring whatever program was in use.

        `glUniform*` writes to the program currently in use, and
        `getShaderProgram` is called from `paint` a few statements *before*
        its `with program:` block, so the program has to be made current
        here and the previous one put back — uniform values themselves are
        per-program state and survive that, which is what lets this live
        outside `paint` at all (see the class docstring).
        """
        previous = int(np.ravel(GL.glGetIntegerv(GL.GL_CURRENT_PROGRAM))[0])
        GL.glUseProgram(program)
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_texture"), 0)
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_colorTable"), _COLOR_TABLE_UNIT)
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_stackAxis"), self._stack_axis())
        GL.glUseProgram(previous)

    def _stack_axis(self) -> int:
        """Which of the volume's three axes `GLVolumeItem.paint` is about to stack its slices along.

        Deliberately the same expression `paint` uses for its own `ax` —
        the camera's position in this item's local space, taken relative to
        the volume's center, largest component wins — rather than an
        independent derivation, so the axis the shader refuses to
        interpolate along cannot disagree with the axis the slice quads are
        actually drawn on. It follows the camera, changing whenever it
        crosses the diagonal between two axes, so this is recomputed per
        frame rather than cached; `GLGraphicsItem.modelViewMatrix` reads the
        matrix stack `GLViewWidget` maintains while painting, which is
        current here because `paint` is what called `getShaderProgram`.
        """
        cam_local = self.modelViewMatrix().inverted()[0].map(QVector3D())
        center = QVector3D(*[size / 2.0 for size in self.data.shape[:3]])
        cam = cam_local - center
        return int(np.argmax(np.abs([cam.x(), cam.y(), cam.z()])))


class BoundsWorker(BusyThread):
    """Computes a dataset's x/y/z bounding box off the GUI thread, once per dataset.

    Touches every ion (three `numpy.memmap`-backed field reads), so this is
    not a "fraction of a second" operation on the larger datasets this
    project targets (see CONTRIBUTING.md, "Code conventions") and must not run on the
    GUI thread, even though it is only a min/max.
    """

    finished_result = Signal(object)  # (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
    failed = Signal(str)

    def __init__(self, epos, parent=None) -> None:
        super().__init__(parent)
        self._epos = epos

    def run(self) -> None:
        try:
            bounds = (
                float(np.min(self._epos.x)),
                float(np.max(self._epos.x)),
                float(np.min(self._epos.y)),
                float(np.max(self._epos.y)),
                float(np.min(self._epos.z)),
                float(np.max(self._epos.z)),
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(bounds)


class _RunWhileShown(QObject):
    """Calls `on_show` whenever `widget` is shown and `on_hide` whenever it is hidden (closed,
    hidden itself, or hidden with a parent, e.g. a tab that is not shown). A child of `widget`,
    so it goes with it."""

    def __init__(self, widget: QWidget, on_show, on_hide) -> None:
        super().__init__(widget)
        self._on_show = on_show
        self._on_hide = on_hide
        widget.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Show:
            self._on_show()
        elif event.type() == QEvent.Type.Hide:
            self._on_hide()
        return False


class GLVolumeScene:
    """Axis cross, x/y/z axis labels and scale bar shared by every 3D scalar-volume view.

    One instance per `GLViewWidget` (`gl_view`, which the caller creates and
    adds to its own layout — this class only adds the axis rods (`RodItem`) and the
    label/scale-bar overlays to it). Call `reset_camera` once a dataset's
    bounds are known (and again if they change), `apply_theme` whenever the
    plot theme changes, and `set_show_axes` from a "Show axes" checkbox — the
    scale bar is shown exactly when the axis cross/labels are not, matching
    `pme_volume_view.PmeVolumeView`'s "Show axes" toggle.

    See the module docstring for why the labels and scale bar are `QLabel`/
    `QFrame` overlays reprojected by hand (`project_to_widget`) rather than
    `GLTextItem`, and why that reprojection has to be re-run periodically
    (`_timer`) rather than once: `GLViewWidget`'s camera can move (mouse
    drag/zoom) without emitting any signal this class could otherwise
    connect to instead.
    """

    def __init__(self, gl_view: gl.GLViewWidget) -> None:
        self._gl_view = gl_view
        # The axis cross: one rod per axis, in the scene, depth-tested like the volume and drawn
        # before it (issue #67). Its thickness is the export's line width, on screen at the screen's
        # resolution and in an export at the export's (`set_export_line_width`).
        self.axis_rods: dict[str, gl.GLMeshItem] = {}
        for axis in "xyz":
            rod = RodItem(smooth=False, drawFaces=True, drawEdges=False, computeNormals=False, glOptions="opaque")
            rod.setDepthValue(ROD_DEPTH_VALUE)
            rod.setVisible(False)  # until reset_camera gives it a place
            gl_view.addItem(rod)
            self.axis_rods[axis] = rod
        self._line_px = screen_line_width_px(gl_view)
        self._export_line_px: float | None = None
        self._rod_radius = 0.0
        # The grid on the back faces of the bounding box (issue #65): half-transparent gray rods,
        # depth-tested, after the axes and before the volume; which faces are at the back follows
        # the camera (`_update_rods`, also on the timer below).
        self.grid_rod = RodItem(smooth=False, drawFaces=True, drawEdges=False, computeNormals=False, glOptions="translucent")
        self.grid_rod.setColor(GRID_COLOR)
        self.grid_rod.setDepthValue(GRID_DEPTH_VALUE)
        self.grid_rod.setVisible(False)
        gl_view.addItem(self.grid_rod)
        self._show_grid = False
        self._bounds: tuple[float, float, float, float, float, float] | None = None
        self._grid_back: dict[str, int] | None = None
        self.grid_segments = np.zeros((0, 2, 3))
        self.grid_radius = 0.0

        self._axis_label_world_pos: dict[str, tuple[float, float, float]] = {}
        # The axis cross's corner and the far end of each axis (world coordinates), for the export.
        self._axis_origin: tuple[float, float, float] | None = None
        self._axis_ends: dict[str, tuple[float, float, float]] = {}
        self.x_label = QLabel("x (nm)", gl_view)
        self.y_label = QLabel("y (nm)", gl_view)
        self.z_label = QLabel("z (nm)", gl_view)
        # Hidden until reset_camera gives them a position: before that they
        # all sit at the widget's (0, 0) on top of each other, which reads as
        # one garbled "g (nm)" in the view's top-left corner.
        for label in (self.x_label, self.y_label, self.z_label):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.adjustSize()
            label.hide()

        # Scale bar shown instead of the axis cross/labels when "Show axes"
        # is unchecked. _scale_bar_length_nm is picked once per dataset in
        # reset_camera; update_scale_bar reprojects it onto the current
        # camera the same way _update_axis_label_positions does for the
        # axis labels, sharing the same timer.
        self._scale_bar_length_nm = 0.0
        self.scale_bar_bar = QFrame(gl_view)
        self.scale_bar_bar.setFrameShape(QFrame.Shape.HLine)
        self.scale_bar_bar.setFixedHeight(3)
        self.scale_bar_label = QLabel(gl_view)
        for widget in (self.scale_bar_bar, self.scale_bar_label):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            widget.hide()

        self._show_axes = True
        self._bounds_extent = 1.0
        self._fitted = None

        # Parented to gl_view (not left parentless) so it is destroyed
        # together with it: GLVolumeScene itself is a plain Python object,
        # not a QObject, so Qt has no receiver to auto-disconnect this
        # timer's `timeout` from when a view is torn down (unlike, say,
        # saxey_view.py's `QTimer.singleShot(0, self, self._square_view_box)`,
        # whose explicit receiver *is* a QWidget, so Qt drops the call once
        # it is deleted -- a bare bound method without the receiver argument
        # does not get that, confirmed directly). Without a parent, this timer kept firing after
        # dataset removal deleted gl_view and its label/scale-bar overlay
        # children, reaching into an already-destroyed C++ object on the
        # next tick and crashing ("Internal C++ object ... already
        # deleted"). Parenting stops it as part of gl_view's own
        # destruction; `_update_axis_label_positions`/`update_scale_bar`
        # additionally check `shiboken6.isValid` themselves, since a tick
        # can still land in the gap between `deleteLater()` being posted
        # and the deferred delete actually running (see main_window.py's
        # `_remove_dataset`, which also stops this timer immediately via
        # `stop()` rather than relying on that gap closing on its own).
        self._timer = QTimer(gl_view)
        self._timer.setInterval(AXIS_LABEL_REPROJECT_MS)
        self._timer.timeout.connect(self._refit_if_default)
        self._timer.timeout.connect(self._update_axis_label_positions)
        self._timer.timeout.connect(self.update_scale_bar)
        self._timer.timeout.connect(self._update_rods)
        # Runs only while gl_view is shown: hidden (a closed view, a tab not shown) there is
        # nothing to reproject. It used to run from here until gl_view was deleted, so a closed
        # view kept ticking (issue #42). `stop()` ends it for good.
        self._stopped = False
        self._visibility = _RunWhileShown(gl_view, self._on_view_shown, self._timer.stop)

    def _on_view_shown(self) -> None:
        if self._stopped:
            return
        self._line_px = screen_line_width_px(self._gl_view)
        self._refit_if_default()
        self._update_rods()
        self._update_axis_label_positions()
        self.update_scale_bar()
        self._timer.start()

    def stop(self) -> None:
        """Stop the axis-label/scale-bar reprojection timer immediately.

        Called from `main_window.py`'s `_remove_dataset` when a dataset is
        removed, alongside waiting for that dataset's other background
        workers to finish (`_stop_dataset_workers`): the timer being
        parented to `gl_view` (see `__init__`) already guarantees it cannot
        outlive the widget, but that guarantee only kicks in once `gl_view`
        is actually destroyed, which `deleteLater()` defers to the next
        event loop iteration — stopping it here closes that gap instead of
        relying on it.
        """
        self._stopped = True
        self._timer.stop()

    def reset_camera(self, bounds: tuple[float, float, float, float, float, float]) -> None:
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
        self._bounds = tuple(bounds)
        extent = max(x_hi - x_lo, y_hi - y_lo, z_hi - z_lo, 1.0)
        self._bounds_extent = extent
        self._scale_bar_length_nm = nice_round_length(extent * SCALE_BAR_TARGET_FRACTION)
        self.fit_camera()

        self._axis_origin = (x_lo, y_lo, z_lo)
        self._axis_ends = {"x": (x_hi, y_lo, z_lo), "y": (x_lo, y_hi, z_lo), "z": (x_lo, y_lo, z_hi)}
        self._rod_radius = 0.0  # rebuild the rods (and the grid, below) at their new place

        # Labels sit a little past each axis's far end so they don't overlap
        # the axis line itself; margin scales with the box so it looks right
        # at any dataset size.
        margin = extent * 0.04
        self._axis_label_world_pos = {
            "x": (x_hi + margin, y_lo, z_lo),
            "y": (x_lo, y_hi + margin, z_lo),
            "z": (x_lo, y_lo, z_hi + margin),
        }
        self._update_axis_label_positions()
        for label in (self.x_label, self.y_label, self.z_label):
            label.setVisible(self._show_axes)

        # Picked once per dataset, from the same extent the camera distance
        # and axis-label margin above already use, rather than continuously
        # from the current zoom — a scale bar that changes its own stated
        # length while the user zooms in and out would be more confusing
        # than helpful. update_scale_bar only ever changes how many
        # on-screen pixels this many nm currently spans.
        self.scale_bar_label.setText(f"{self._scale_bar_length_nm:g} nm")
        self.scale_bar_label.adjustSize()
        self.update_scale_bar()
        self._grid_back = None
        self._update_rods()

    def fit_camera(self) -> None:
        """Put the camera in its default place for the current size of the view: the direction and
        pivot of `DEFAULT_ELEVATION`/`DEFAULT_AZIMUTH` and the middle of the bounding box, at the
        distance where the whole box, the axis labels (with the axes) or the scale bar (without)
        lie inside the view with a small margin (`fit_distance`). The same for every 3D view."""
        if self._bounds is None:
            return
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = self._bounds
        center = pg.Vector((x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (z_lo + z_hi) / 2)
        extent = self._bounds_extent
        view = self._gl_view
        # Looking in from the positive x and z axes, as the legacy figure does: `GLViewWidget`'s euler
        # camera sits at distance * (cos(el) * cos(az), cos(el) * sin(az), sin(el)) from the pivot.
        view.setCameraPosition(pos=center, distance=extent * 2.2, elevation=DEFAULT_ELEVATION, azimuth=DEFAULT_AZIMUTH)
        points = [(corner, 0.0, 0.0) for corner in box_corners(self._bounds)]
        margin = extent * 0.04
        if self._show_axes:
            for axis, label in (("x", self.x_label), ("y", self.y_label), ("z", self.z_label)):
                pos = {"x": (x_hi + margin, y_lo, z_lo), "y": (x_lo, y_hi + margin, z_lo), "z": (x_lo, y_lo, z_hi + margin)}[axis]
                points.append((pos, label.width() / 2 + FIT_LABEL_PAD_PX, label.height() / 2 + FIT_LABEL_PAD_PX))
        distance = fit_distance(view, points, 0.0 if self._show_axes else self._scale_bar_length_nm)
        if distance is not None:
            view.setCameraPosition(distance=distance)
        self._fitted = (view.width(), view.height(), self._show_axes, self._camera_state())

    def _camera_state(self) -> tuple:
        opts = self._gl_view.opts
        return (*opts["center"], opts["distance"], opts["elevation"], opts["azimuth"])

    def _refit_if_default(self) -> None:
        """Fit the camera again when the view changed its size or the axes were toggled while the
        camera is still the default one (the user has not turned, panned or zoomed it)."""
        fitted = getattr(self, "_fitted", None)
        view = self._gl_view
        if fitted is None or not shiboken6.isValid(view):
            return
        width, height, axes, state = fitted
        if self._camera_state() != state:
            self._fitted = None  # moved by hand: it stays where the user put it
            return
        if (view.width(), view.height(), self._show_axes) != (width, height, axes):
            self.fit_camera()
            self._update_axis_label_positions()
            self.update_scale_bar()

    def _update_axis_label_positions(self) -> None:
        """Reproject the x/y/z axis labels onto the current camera.

        A no-op until `reset_camera` has populated `_axis_label_world_pos`
        for the first time (no dataset loaded yet); called both by `_timer`
        on its interval and directly after `reset_camera` so a freshly
        loaded dataset doesn't wait a tick.

        Also a no-op once `gl_view` (or a label) is gone on the Qt/C++ side
        — `shiboken6.isValid` catches the narrow window between a widget's
        `deleteLater()` being posted and actually processed, during which
        this timer (see `__init__`) can still tick once more (`stop()`
        closes most of that window but not a tick already in flight when it
        is called).
        """
        if not shiboken6.isValid(self._gl_view):
            return
        if self._gl_view.width() <= 0 or self._gl_view.height() <= 0:
            return  # nothing to place labels on; the next tick after a resize does it
        for axis, label in (("x", self.x_label), ("y", self.y_label), ("z", self.z_label)):
            world_pos = self._axis_label_world_pos.get(axis)
            if world_pos is None or not shiboken6.isValid(label):
                continue
            projected = project_to_widget(self._gl_view, world_pos)
            if projected is None:
                return
            x, y = projected
            label.move(round(x - label.width() / 2), round(y - label.height() / 2))

    def _rod_radius_for(self, line_px: float) -> float | None:
        """The radius (nm) a rod needs to be `line_px` pixels of the view thick, at least one
        pixel of the framebuffer; None while that cannot be measured."""
        per_nm = pixels_per_nm(self._gl_view)
        if per_nm is None or per_nm <= 0:
            return None
        ratio = self._gl_view.devicePixelRatioF() or 1.0
        return max(line_px, 1.0 / ratio) / 2.0 / per_nm

    @property
    def grid_spacing_nm(self) -> float:
        """The grid's spacing: the scale bar's length, a round number picked from the volume's
        extent (`reset_camera`), so the two agree when both are shown."""
        return self._scale_bar_length_nm

    @property
    def rod_radius(self) -> float:
        """The axis rods' radius (nm) at the current line width and zoom."""
        return self._rod_radius

    def _back_faces(self) -> dict[str, int] | None:
        """Per axis, which face of the bounding box is at the back from the current camera: 0 for
        the lower one (the camera is on the upper side), 1 for the upper one."""
        if self._bounds is None:
            return None
        position = self._gl_view.cameraPosition()
        center = self._gl_view.opts["center"]
        direction = (position.x() - center.x(), position.y() - center.y(), position.z() - center.z())
        return {axis: 0 if direction[k] >= 0 else 1 for k, axis in enumerate("xyz")}

    def _update_rods(self) -> None:
        """Rebuild the axis rods and the grid where their thickness no longer matches the line
        width at the current zoom (within 1 %) or the back faces changed with the camera, and
        show them while they are switched on."""
        if not shiboken6.isValid(self._gl_view):
            return
        has_axes = self._axis_origin is not None
        for rod in self.axis_rods.values():
            rod.setVisible(self._show_axes and has_axes)
        self.grid_rod.setVisible(self._show_grid and has_axes and self._scale_bar_length_nm > 0)
        if not has_axes:
            return
        line_px = self._export_line_px if self._export_line_px is not None else self._line_px
        radius = self._rod_radius_for(line_px)
        if radius is None:
            return
        thickness_changed = self._rod_radius <= 0 or abs(radius - self._rod_radius) > 0.01 * self._rod_radius
        if thickness_changed:
            self._rod_radius = radius
            for axis, rod in self.axis_rods.items():
                vertices, faces = rod_mesh(np.array([[self._axis_origin, self._axis_ends[axis]]]), radius)
                rod.setMeshData(vertexes=vertices, faces=faces)
        back = self._back_faces() if self._show_grid else None
        if back is not None and (thickness_changed or back != self._grid_back):
            self._grid_back = back
            self.grid_segments = grid_segments(self._bounds, self._scale_bar_length_nm, back)
            self.grid_radius = GRID_LINE_FRACTION * self._rod_radius
            vertices, faces = rod_mesh(self.grid_segments, self.grid_radius)
            self.grid_rod.setMeshData(vertexes=vertices, faces=faces)

    def set_show_grid(self, checked: bool) -> None:
        """Show or hide the grid on the back faces of the bounding box (issue #65)."""
        self._show_grid = checked
        self._grid_back = None
        self._update_rods()

    def set_export_line_width(self, line_px: float | None) -> None:
        """Draw the rods `line_px` pixels of the view thick (the plot export, issue #67: its line
        width at the scale of the export), or as on screen again with None. Takes effect at once,
        for the next frame read back."""
        self._export_line_px = line_px
        if line_px is None:
            self._line_px = screen_line_width_px(self._gl_view)
        self._update_rods()

    def set_show_axes(self, checked: bool) -> None:
        """Swap the axis cross/labels and the scale bar for each other."""
        self._show_axes = checked
        self._update_rods()
        has_positions = bool(self._axis_label_world_pos)
        for label in (self.x_label, self.y_label, self.z_label):
            label.setVisible(checked and has_positions)
        self.scale_bar_bar.setVisible(not checked)
        self.scale_bar_label.setVisible(not checked)
        self.update_scale_bar()

    def update_scale_bar(self) -> None:
        """Resize and reposition the scale bar to the current on-screen pixel length of `_scale_bar_length_nm`.

        A no-op while the axes are shown (nothing to draw) or before any
        dataset has set bounds (`_scale_bar_length_nm` is still its
        `__init__` placeholder of 0); called both by `_timer` on its
        interval and directly after `set_show_axes`/`reset_camera` so
        toggling the checkbox or loading a new dataset doesn't wait a tick
        to show the right thing.

        The bar's pixel length is measured, not assumed (`pixels_per_nm`), which is what makes
        it correct under an arbitrary camera rotation and zoom.
        """
        if self._show_axes or self._scale_bar_length_nm <= 0:
            return
        # See _update_axis_label_positions' docstring: the same gap between
        # deleteLater() and actual deletion applies here.
        if not (
            shiboken6.isValid(self._gl_view)
            and shiboken6.isValid(self.scale_bar_bar)
            and shiboken6.isValid(self.scale_bar_label)
        ):
            return
        per_nm = pixels_per_nm(self._gl_view)
        if per_nm is None:
            return  # no pixels to measure the bar in; the next tick after a resize does it
        pixel_length = max(round(per_nm * self._scale_bar_length_nm), 1)

        self.scale_bar_bar.setFixedWidth(pixel_length)
        bar_x = SCALE_BAR_MARGIN_PX
        bar_y = self._gl_view.height() - SCALE_BAR_MARGIN_PX - self.scale_bar_bar.height()
        self.scale_bar_bar.move(bar_x, bar_y)
        self.scale_bar_label.move(bar_x, bar_y - self.scale_bar_label.height())

    def export_axis_lines(self) -> list[GLAxisLine]:
        """The axis cross as lines in widget coordinates, with the label of each axis and its
        color, for the plot export (`_plot_export.register_gl_plot`), which places the labels
        beyond the lines' ends. The lines themselves are in the GL image (the rods). [] while
        the axes are hidden, before a dataset has placed them, or while the view has no area."""
        if not self._show_axes or self._axis_origin is None:
            return []
        origin = project_to_widget(self._gl_view, self._axis_origin)
        if origin is None:
            return []
        colors = EXPORT_AXIS_COLORS[LIGHT if get_theme() == LIGHT else "dark"]
        lines = []
        for axis, label in (("x", self.x_label), ("y", self.y_label), ("z", self.z_label)):
            end = project_to_widget(self._gl_view, self._axis_ends[axis])
            if end is None:
                return []
            lines.append(GLAxisLine(label, QPointF(*origin), QPointF(*end), QColor(*colors[axis])))
        return lines

    def overlay_widgets(self) -> list[QWidget]:
        """The widgets drawn on top of the GL view (the axis labels), for the plot export
        (`_plot_export.register_gl_plot`), which draws the visible ones on the GL image. Not the
        scale bar: the export places that itself (`export_scale_bar`)."""
        return [self.x_label, self.y_label, self.z_label]

    def export_scale_bar(self) -> GLScaleBar | None:
        """The scale bar for the plot export: its length in pixels of the GL view at the current
        camera and its text; None while it is not shown. The export draws it under the sample
        (issue #66), not in the view's corner where it sits on screen."""
        if self._show_axes or self._scale_bar_length_nm <= 0 or not self.scale_bar_bar.isVisible():
            return None
        per_nm = pixels_per_nm(self._gl_view)
        if per_nm is None:
            return None
        return GLScaleBar(per_nm * self._scale_bar_length_nm, self.scale_bar_label.text())

    def apply_theme(self) -> None:
        colors = EXPORT_AXIS_COLORS[LIGHT if get_theme() == LIGHT else "dark"]
        for axis, rod in self.axis_rods.items():
            rod.setColor(tuple(c / 255.0 for c in colors[axis]) + (1.0,))
        r, g, b = theme_color("foreground")
        style = f"color: rgb({r}, {g}, {b}); background: transparent;"
        for label in (self.x_label, self.y_label, self.z_label, self.scale_bar_label):
            label.setStyleSheet(style)
        self.scale_bar_bar.setStyleSheet(f"background: rgb({r}, {g}, {b}); border: none;")
