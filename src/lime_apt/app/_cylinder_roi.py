"""The cylinder ROI of the interface view in its 3D image (issue #127): what is drawn, and the geometry
of the mouse -- which pixel hits the cylinder, how a drag moves it or tilts its axis.

The cylinder itself and its profile are `lime_apt.analysis.cylinder`; this module draws it and turns
mouse positions into a new center or axis. No analysis here.

**Drawn** (`CylinderRoiItems`): the mantle as a translucent tube (far wall, then near wall, `_TubeItem`), its two rims, the axis from cap to
cap with an arrowhead at the + end (the direction the profile's position grows in), the center as a
point (position 0 of the profile), and one ring around the axis per crossing of the isosurface (the
interface markers). Selected, the rims are thicker and the tube and rims take the highlight color.
Every item compiles its programs per GL context (pyqtgraph keeps one compiled program per class, not per context).

**From a pixel to a ray** (`pixel_ray`): the inverse of what `_gl_volume_common.project_to_widget`
does -- the view, projection and viewport matrices of the GL view -- applied to the pixel at two
depths gives the line of world points that the pixel shows (in the orthographic view of the
interface analysis every such line has the camera's viewing direction).

**Hit** (`ray_hits_cylinder`): the ray and the closed cylinder have a point in common -- the interval
of the ray within the radius of the infinite cylinder, cut with the interval between the two caps.
A slack of a few pixels (in nm) widens both, so a thin cylinder can still be caught.

**Move** (`moved_center`): the drag's offset in the plane of the screen, as a world offset -- the
two pixels unprojected at the same depth. Parallel to the screen: the center's depth stays.

**Tilt** (`tilted_axis`): the axis turned about the center like a trackball: a horizontal drag turns
it about the screen's vertical, a vertical drag about the screen's horizontal, by
`TILT_DEGREES_PER_PIXEL` degrees per pixel of the drag from its start.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from PySide6.QtCore import QRectF
from PySide6.QtGui import QMatrix4x4, QVector3D

from lime_apt.analysis.cylinder import Cylinder
from lime_apt.app._direction_arrows import DirectionArrowItem
from lime_apt.app._gl_volume_common import ContextMeshItem, per_context_program

SIDES = 48  # of the tube and of each ring
TILT_DEGREES_PER_PIXEL = 0.4
PICK_SLACK_PX = 4.0  # a click this close to the cylinder still hits it
RIM_WIDTH = 1.5
RIM_WIDTH_SELECTED = 3.5
ARROW_SHARE = 0.18  # the arrowhead's length, of the cylinder's length (at most its diameter x 1.5)
MARKER_RING_SHARE = 0.45  # a marker ring's radius, of the cylinder's radius
# the items inside the tube are drawn this much earlier than the tube (in depth value; above the grid's -1)
INSIDE_DEPTH_OFFSET = 0.1


def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors normal to `axis` (a unit vector) and to each other."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def ring(center, axis, radius: float, sides: int = SIDES) -> np.ndarray:
    """`sides` points `(sides, 3)` on the circle of `radius` around `center`, normal to `axis`."""
    a = np.asarray(axis, dtype=np.float64)
    u, v = _basis(a)
    angle = 2 * np.pi * np.arange(sides) / sides
    return np.asarray(center, dtype=np.float64) + radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)


def ring_segments(center, axis, radius: float, sides: int = SIDES) -> np.ndarray:
    """The circle of `ring` as line segments `(2 * sides, 3)`, for `GLLinePlotItem(mode="lines")`."""
    points = ring(center, axis, radius, sides)
    return np.stack([points, np.roll(points, -1, axis=0)], axis=1).reshape(-1, 3)


def tube_mesh(cylinder: Cylinder, sides: int = SIDES) -> tuple[np.ndarray, np.ndarray]:
    """The mantle of `cylinder` as triangles: `(vertices, faces)`, float32 and int32."""
    axis = np.asarray(cylinder.axis)
    half = cylinder.length / 2 * axis
    low = ring(np.asarray(cylinder.center) - half, axis, cylinder.radius, sides)
    high = ring(np.asarray(cylinder.center) + half, axis, cylinder.radius, sides)
    k = np.arange(sides)
    n = (k + 1) % sides
    faces = np.concatenate([np.stack([k, n, sides + n], axis=1), np.stack([k, sides + n, sides + k], axis=1)])
    return np.vstack([low, high]).astype(np.float32), faces.astype(np.int32)


# -- from the screen to the world -----------------------------------------------------------------


def _screen_matrix(gl_view) -> QMatrix4x4 | None:
    """World -> widget pixels (and depth), as `_gl_volume_common.project_to_widget`; None without area."""
    viewport = gl_view.getViewport()
    if viewport[2] <= 0 or viewport[3] <= 0:
        return None
    rect = QRectF(gl_view.rect())
    ndc_to_viewport = QMatrix4x4()
    ndc_to_viewport.viewport(rect.left(), rect.bottom(), rect.width(), -rect.height())
    return ndc_to_viewport * gl_view.projectionMatrix(viewport, viewport) * gl_view.viewMatrix()


def project(gl_view, point) -> tuple[float, float, float] | None:
    """World `point` -> `(x, y, depth)`: widget pixels and the depth the pixel is unprojected at."""
    matrix = _screen_matrix(gl_view)
    if matrix is None:
        return None
    p = matrix.map(QVector3D(*(float(c) for c in point)))
    return p.x(), p.y(), p.z()


def unproject(gl_view, x: float, y: float, depth: float) -> np.ndarray | None:
    """The world point shown at pixel `(x, y)` at `depth` (as `project` gives it)."""
    matrix = _screen_matrix(gl_view)
    if matrix is None:
        return None
    inverse, invertible = matrix.inverted()
    if not invertible:
        return None
    p = inverse.map(QVector3D(float(x), float(y), float(depth)))
    return np.array([p.x(), p.y(), p.z()])


def pixel_ray(gl_view, x: float, y: float) -> tuple[np.ndarray, np.ndarray] | None:
    """`(origin, unit direction)` of the line of world points pixel `(x, y)` shows, pointing away
    from the camera; None while the view has no area."""
    near = unproject(gl_view, x, y, -1.0)
    far = unproject(gl_view, x, y, 1.0)
    if near is None or far is None:
        return None
    direction = far - near
    norm = float(np.linalg.norm(direction))
    if not norm > 0:
        return None
    return near, direction / norm


def camera_forward(gl_view) -> np.ndarray:
    """The unit vector the camera looks along (from the camera to its pivot)."""
    position = gl_view.cameraPosition()
    center = gl_view.opts["center"]
    forward = np.array([center.x() - position.x(), center.y() - position.y(), center.z() - position.z()])
    return forward / np.linalg.norm(forward)


def camera_right_up(gl_view) -> tuple[np.ndarray, np.ndarray]:
    """The world directions of the screen's right and up (the inverse of the view matrix)."""
    inverse, _ = gl_view.viewMatrix().inverted()
    origin = inverse.map(QVector3D(0, 0, 0))
    right = inverse.map(QVector3D(1, 0, 0)) - origin
    up = inverse.map(QVector3D(0, 1, 0)) - origin
    r = np.array([right.x(), right.y(), right.z()])
    u = np.array([up.x(), up.y(), up.z()])
    return r / np.linalg.norm(r), u / np.linalg.norm(u)


def ray_hits_cylinder(origin, direction, cylinder: Cylinder, slack: float = 0.0) -> bool:
    """Whether the ray from `origin` along `direction` (unit) meets the closed cylinder, widened by
    `slack` nm in radius and at both caps."""
    a = np.asarray(cylinder.axis)
    w = np.asarray(origin, dtype=np.float64) - np.asarray(cylinder.center)
    d = np.asarray(direction, dtype=np.float64)
    radius = cylinder.radius + slack
    half = cylinder.length / 2 + slack
    lo, hi = 0.0, math.inf  # the ray: s >= 0
    # between the caps: |w.a + s d.a| <= half
    wa, da = float(w @ a), float(d @ a)
    if abs(da) < 1e-12:
        if abs(wa) > half:
            return False
    else:
        s1, s2 = sorted(((-half - wa) / da, (half - wa) / da))
        lo, hi = max(lo, s1), min(hi, s2)
    # within the radius: |w_perp + s d_perp|^2 <= radius^2
    wp = w - wa * a
    dp = d - da * a
    qa, qb, qc = float(dp @ dp), 2 * float(wp @ dp), float(wp @ wp) - radius**2
    if qa < 1e-12:
        if qc > 0:
            return False
    else:
        disc = qb * qb - 4 * qa * qc
        if disc < 0:
            return False
        root = math.sqrt(disc)
        lo, hi = max(lo, (-qb - root) / (2 * qa)), min(hi, (-qb + root) / (2 * qa))
    return lo <= hi


def hits(gl_view, x: float, y: float, cylinder: Cylinder, slack_px: float = PICK_SLACK_PX) -> bool:
    """Whether pixel `(x, y)` of `gl_view` shows `cylinder` (or lies within `slack_px` of it)."""
    ray = pixel_ray(gl_view, x, y)
    if ray is None:
        return False
    slack = 0.0
    center = project(gl_view, cylinder.center)
    if center is not None:
        one_px = unproject(gl_view, center[0] + 1.0, center[1], center[2])
        here = unproject(gl_view, center[0], center[1], center[2])
        if one_px is not None and here is not None:
            slack = slack_px * float(np.linalg.norm(one_px - here))
    return ray_hits_cylinder(ray[0], ray[1], cylinder, slack)


def moved_center(gl_view, start_center, start_px: tuple[float, float], now_px: tuple[float, float]) -> np.ndarray | None:
    """Where a drag from `start_px` to `now_px` takes a center that was at `start_center`: moved by the
    drag in the plane of the screen through the center (its depth stays)."""
    center = project(gl_view, start_center)
    if center is None:
        return None
    a = unproject(gl_view, start_px[0], start_px[1], center[2])
    b = unproject(gl_view, now_px[0], now_px[1], center[2])
    if a is None or b is None:
        return None
    return np.asarray(start_center, dtype=np.float64) + (b - a)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix about the unit vector `axis` by `angle` (radians, right-handed)."""
    k = axis / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def tilted_axis(gl_view, start_axis, dx: float, dy: float) -> np.ndarray:
    """`start_axis` turned by a drag of `(dx, dy)` pixels (right, down): about the screen's vertical
    by `dx`, about its horizontal by `dy`, `TILT_DEGREES_PER_PIXEL` each -- the end of the axis
    follows the mouse, as on a trackball."""
    right, up = camera_right_up(gl_view)
    per_px = math.radians(TILT_DEGREES_PER_PIXEL)
    rotation = _rotation(right, dy * per_px) @ _rotation(up, dx * per_px)
    axis = rotation @ np.asarray(start_axis, dtype=np.float64)
    return axis / np.linalg.norm(axis)


# -- the items -------------------------------------------------------------------------------------


class _TubeItem(ContextMeshItem):
    """The translucent mantle, drawn evenly: first its far wall, then its near wall (issue #135).

    Drawn once, in the order of its triangles, with depth writing, a pixel got two layers where the
    far wall came first and only one where the near wall did -- stripes along the facets. The
    mantle's triangles are counterclockwise seen from outside (`tube_mesh`), so culling the front
    faces leaves the far wall and culling the back faces the near one."""

    _culled = GL.GL_BACK

    def setupGLState(self) -> None:
        super().setupGLState()  # `glOptions`, which turns culling off
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(self._culled)

    def paint(self) -> None:
        try:
            for self._culled in (GL.GL_FRONT, GL.GL_BACK):
                super().paint()
        finally:
            GL.glCullFace(GL.GL_BACK)  # OpenGL's default, for items that do not set their own
            GL.glDisable(GL.GL_CULL_FACE)


def _line_item() -> gl.GLLinePlotItem:
    item = gl.GLLinePlotItem(pos=np.zeros((2, 3), dtype=np.float32), mode="lines", antialias=True, glOptions="translucent")
    per_context_program(item, gl.GLLinePlotItem)
    return item


class CylinderRoiItems:
    """The GL items of the cylinder ROI in `gl_view` (see the module docstring). A plain object: the
    items belong to the GL view, which deletes them with itself; nothing here is connected to a signal."""

    def __init__(self, gl_view, depth_value: float) -> None:
        self._tube = _TubeItem(
            meshdata=gl.MeshData(vertexes=np.zeros((3, 3), dtype=np.float32), faces=np.array([[0, 1, 2]], dtype=np.int32)),
            smooth=False, shader=None, drawEdges=False, glOptions="translucent",
        )  # fmt: skip
        self._lines = _line_item()  # the rims and the axis
        self._markers = _line_item()  # the rings of the interface markers
        self._arrow = DirectionArrowItem()
        self._center = gl.GLScatterPlotItem(pos=np.zeros((1, 3), dtype=np.float32), size=9.0, pxMode=True, glOptions="translucent")
        per_context_program(self._center, gl.GLScatterPlotItem)
        self._items = (self._tube, self._lines, self._markers, self._arrow, self._center)
        for item in self._items:
            # pyqtgraph draws in the order of the depth values: the translucent tube writes the depth
            # buffer, so what lies inside it (axis, center point, marker rings) comes first, or the
            # tube hides it; the tube then blends over it
            item.setDepthValue(depth_value if item is self._tube else depth_value - INSIDE_DEPTH_OFFSET)
            item.setVisible(False)
            gl_view.addItem(item)
        self._visible = False
        self._marker_positions = np.zeros(0)
        self._cylinder: Cylinder | None = None
        self._selected = False
        self._color = (0.0, 0.45, 0.7)
        self._highlight = (0.9, 0.62, 0.0)
        self._marker_color = (0.84, 0.37, 0.0)

    def set_colors(self, color, highlight, marker) -> None:
        """RGB in 0..1: the cylinder's, when it is selected, and the interface markers'."""
        self._color, self._highlight, self._marker_color = tuple(color), tuple(highlight), tuple(marker)
        self._redraw()

    def set_cylinder(self, cylinder: Cylinder | None, selected: bool) -> None:
        self._cylinder = cylinder
        self._selected = selected
        self._redraw()

    def set_markers(self, positions) -> None:
        """The interface markers: positions along the axis (nm from the center)."""
        self._marker_positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        self._redraw()

    def set_visible(self, visible: bool) -> None:
        self._visible = visible
        self._redraw()

    def marker_positions(self) -> np.ndarray:
        return self._marker_positions.copy()

    def is_shown(self) -> bool:
        return self._visible and self._cylinder is not None

    def _redraw(self) -> None:
        cylinder = self._cylinder
        if not self._visible or cylinder is None:
            for item in self._items:
                item.setVisible(False)
            return
        r, g, b = self._highlight if self._selected else self._color
        axis = np.asarray(cylinder.axis)
        center = np.asarray(cylinder.center)
        half = cylinder.length / 2 * axis
        vertices, faces = tube_mesh(cylinder)
        self._tube.setMeshData(vertexes=vertices, faces=faces)
        self._tube.setColor((r, g, b, 0.28 if self._selected else 0.16))
        lines = np.vstack([
            ring_segments(center - half, axis, cylinder.radius),
            ring_segments(center + half, axis, cylinder.radius),
            [center - half, center + half],
        ])  # fmt: skip
        self._lines.setData(
            pos=lines.astype(np.float32), color=(r, g, b, 1.0), width=RIM_WIDTH_SELECTED if self._selected else RIM_WIDTH
        )
        arrow_length = min(ARROW_SHARE * cylinder.length, 3.0 * cylinder.radius)
        self._arrow.set_arrows((center + half)[None, :], axis[None, :], arrow_length)
        self._arrow.setColor((r, g, b, 1.0))
        self._arrow.set_wanted(True)
        self._center.setData(pos=center[None, :].astype(np.float32), color=(r, g, b, 1.0))
        rings = [ring_segments(center + t * axis, axis, MARKER_RING_SHARE * cylinder.radius + 0.0) for t in self._marker_positions]
        if rings:
            self._markers.setData(pos=np.vstack(rings).astype(np.float32), color=(*self._marker_color, 1.0), width=3.0)
        for item in (self._tube, self._lines, self._center):
            item.setVisible(True)
        self._markers.setVisible(bool(rings))
