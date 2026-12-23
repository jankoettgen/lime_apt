"""Direction arrows in the interface view's 3D image (issue #117).

The proxigram of the interface view is taken across a surface; which side is the positive one
(inside a feature of the isosurface mode, the side of the higher field in the plane mode) is not
visible in the image. A few small arrows show it: in the isosurface mode on the surfaces of the
selected features, pointing to the positive side (inside); in the plane mode one arrow along the
plane's normal at its centroid, towards the higher field.

This module only builds what is drawn: the triangles of a set of arrows (`arrow_mesh`), as one mesh,
and the item that draws it (`DirectionArrowItem`, a `ContextMeshItem` like every other GL item of
the interface view, with the depth value of the surfaces; every GL item here compiles its program per context). Where the
arrows are and which way they point is computed by `lime_apt.analysis.isosurface.direction_arrows`
(the isosurface mode) and read off `Plane.normal` (the plane mode).

Sizes are relative to the voxel: an arrow on a surface is `ARROW_LENGTH_VOXELS` voxels long, the
plane's one `PLANE_ARROW_LENGTH_VOXELS`; a shaft is `SHAFT_RADIUS` and a head `HEAD_RADIUS` of the
length wide, the head `HEAD_LENGTH` of it long.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl

from lime_apt.app._gl_volume_common import ContextMeshItem

ARROWS_PER_FEATURE = 4  # at most this many on the surface of one feature
ARROW_LENGTH_VOXELS = 3.0
PLANE_ARROW_LENGTH_VOXELS = 6.0
SHAFT_RADIUS = 0.06  # of the length
HEAD_RADIUS = 0.17
HEAD_LENGTH = 0.40
SIDES = 8  # of the shaft and of the head


def _template() -> tuple[np.ndarray, np.ndarray]:
    """One arrow of length 1 along +z from the origin: vertices `(n, 3)` and faces `(m, 3)`.

    Rings: A the shaft's base, B its end, C the head's base (wider), then the tip; a cap on A, the
    shaft's side between A and B, the step from the shaft to the head between B and C, the head's
    side between C and the tip."""
    angle = 2 * np.pi * np.arange(SIDES) / SIDES
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    neck = 1.0 - HEAD_LENGTH

    def at(radius, z):
        return np.column_stack([ring * radius, np.full(SIDES, z)])

    vertices = np.vstack([
        at(SHAFT_RADIUS, 0.0),  # A: 0..7
        at(SHAFT_RADIUS, neck),  # B: 8..15
        at(HEAD_RADIUS, neck),  # C: 16..23
        [[0.0, 0.0, 1.0]],  # tip: 24
        [[0.0, 0.0, 0.0]],  # centre of the cap: 25
    ])  # fmt: skip
    a, b, c, tip, centre = 0, SIDES, 2 * SIDES, 3 * SIDES, 3 * SIDES + 1
    faces = []
    for k in range(SIDES):
        n = (k + 1) % SIDES
        faces += [(a + k, a + n, b + n), (a + k, b + n, b + k)]  # the shaft
        faces += [(b + k, b + n, c + n), (b + k, c + n, c + k)]  # the step to the head
        faces += [(c + k, c + n, tip)]  # the head
        faces += [(centre, a + n, a + k)]  # the cap
    return vertices, np.asarray(faces, dtype=np.int32)


_TEMPLATE_VERTICES, _TEMPLATE_FACES = _template()


def _rotations_from_z(directions: np.ndarray) -> np.ndarray:
    """Rotation matrices `(n, 3, 3)` that turn +z into each unit vector of `directions`."""
    z = np.array([0.0, 0.0, 1.0])
    d = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    axis = np.cross(z, d)
    sin = np.linalg.norm(axis, axis=1)
    cos = d[:, 2]
    rotations = np.empty((d.shape[0], 3, 3))
    for i in range(d.shape[0]):
        if sin[i] < 1e-12:  # along +z or -z
            rotations[i] = np.eye(3) if cos[i] > 0 else np.diag([1.0, -1.0, -1.0])
            continue
        k = axis[i] / sin[i]
        cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rotations[i] = np.eye(3) + sin[i] * cross + (1 - cos[i]) * cross @ cross
    return rotations


def arrow_mesh(positions: np.ndarray, directions: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of one arrow per row of `positions` `(n, 3)` (its base, nm), along the matching
    row of `directions` (a vector of any length), `length` nm long: `(vertices, faces)` as `float32`
    and `int32` arrays, the arrows' indices offset in one mesh. An empty mesh for no arrows."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    n = positions.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    rotations = _rotations_from_z(directions)
    local = _TEMPLATE_VERTICES * length
    vertices = np.einsum("nij,vj->nvi", rotations, local) + positions[:, None, :]
    faces = _TEMPLATE_FACES[None, :, :] + (np.arange(n) * local.shape[0])[:, None, None]
    return vertices.reshape(-1, 3).astype(np.float32), faces.reshape(-1, 3).astype(np.int32)


def arrow_tips(positions: np.ndarray, directions: np.ndarray, length: float) -> np.ndarray:
    """Where the arrows of `arrow_mesh` end, `(n, 3)`."""
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    return np.asarray(positions, dtype=np.float64).reshape(-1, 3) + unit * length


class DirectionArrowItem(ContextMeshItem):
    """The arrows of the interface view's 3D image: one opaque mesh, flat-colored, which may be empty.

    `set_arrows` replaces them; `arrows()` gives back what is shown (positions, directions, length), so
    a test or a caller need not read the triangles back."""

    def __init__(self) -> None:
        super().__init__(
            meshdata=gl.MeshData(vertexes=np.zeros((3, 3), dtype=np.float32), faces=np.array([[0, 1, 2]], dtype=np.int32)),
            smooth=False, shader=None, drawEdges=False, glOptions="opaque",
        )  # fmt: skip
        self._positions = np.zeros((0, 3))
        self._directions = np.zeros((0, 3))
        self._length = 0.0
        self._wanted = False
        self.setVisible(False)

    def set_arrows(self, positions, directions, length: float) -> None:
        self._positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self._directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        self._length = float(length)
        vertices, faces = arrow_mesh(self._positions, self._directions, self._length)
        if faces.shape[0]:
            self.setMeshData(meshdata=gl.MeshData(vertexes=vertices, faces=faces))
        self.setVisible(self._wanted and self._positions.shape[0] > 0)

    def arrows(self) -> tuple[np.ndarray, np.ndarray, float]:
        return self._positions.copy(), self._directions.copy(), self._length

    def set_wanted(self, wanted: bool) -> None:
        """Whether the view wants the arrows drawn (the switch and the mode): drawn only if there are any."""
        self._wanted = wanted
        self.setVisible(wanted and self._positions.shape[0] > 0)
