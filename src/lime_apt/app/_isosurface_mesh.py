"""Marching cubes for the isosurface mode of the interface view (issue #109).

The only part of the isosurface mode that needs pyqtgraph (`pyqtgraph.functions.isosurface`,
Bourke's tables), so it lives in `app/` (pyqtgraph is not imported outside `app/`). What is done with
its output -- which triangles stay, which feature each belongs to, the coordinates in nm -- is
`lime_apt.analysis.isosurface.surface_mesh`, and the signed distance does not need the mesh at all.
"""

from __future__ import annotations

import numpy as np
from pyqtgraph.functions import isosurface

from lime_apt.analysis.isosurface import Grid, IsoMesh, fill_invalid, surface_mesh


def isosurface_mesh(
    field: np.ndarray,
    valid: np.ndarray,
    level: float,
    grid: Grid,
    labels: np.ndarray | None = None,
    return_filled: bool = False,
) -> IsoMesh | tuple[IsoMesh, np.ndarray]:
    """The isosurface of `field` at `level` on `grid`, without the surface the invalid voxels make
    up, its triangles labelled by feature (`labels` from `find_features`). Invalid voxels are filled
    first (`fill_invalid`): pyqtgraph turns a NaN corner into NaN vertices. pyqtgraph puts a voxel
    "below" where `field < level`, the same split as `side_mask`. With `return_filled` the filled field comes
    back too, `(mesh, filled)`, for what needs the field at the surface (`direction_arrows`)."""
    filled = np.ascontiguousarray(fill_invalid(field, valid), dtype=np.float64)
    vertices, faces = isosurface(filled, level)
    mesh = surface_mesh(vertices, faces, valid, grid, labels)
    return (mesh, filled) if return_filled else mesh
