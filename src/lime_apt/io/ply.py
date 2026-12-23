"""Binary PLY writer for the isosurface of the interface view (issue #109).

PLY ("Polygon File Format", Stanford) is read by ParaView, MeshLab, Blender and most other 3D
software. The file here: little-endian binary; one vertex per row as float32 x, y, z in nm; one
face per row as a list of three int32 vertex indices and an int32 `feature`, the number of the
feature the triangle belongs to (0: none). The settings the surface was computed with go into
`comment` lines of the header.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_FACE_DTYPE = np.dtype([("n", "u1"), ("i", "<i4", 3), ("feature", "<i4")])


def write_ply(
    path: str | Path, vertices: np.ndarray, faces: np.ndarray, face_label: np.ndarray | None = None, comments=()
) -> Path:
    """Write the triangle mesh `vertices` (`(nv, 3)`, nm) / `faces` (`(nf, 3)` vertex indices) with a
    feature number per face (`face_label`, 0 where None) to `path` (extension .ply); `comments`
    are single lines for the header. Returns the file written."""
    path = Path(path).with_suffix(".ply")
    vertices = np.asarray(vertices, dtype="<f4").reshape(-1, 3)
    faces = np.asarray(faces).reshape(-1, 3)
    for comment in comments:
        if "\n" in comment or "\r" in comment:
            raise ValueError("a PLY comment is a single line")
    lines = ["ply", "format binary_little_endian 1.0"]
    lines += [f"comment {comment}" for comment in comments]
    lines += [
        f"element vertex {vertices.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {faces.shape[0]}",
        "property list uchar int vertex_indices",
        "property int feature",
        "end_header",
    ]
    records = np.empty(faces.shape[0], dtype=_FACE_DTYPE)
    records["n"] = 3
    records["i"] = faces
    records["feature"] = 0 if face_label is None else np.asarray(face_label)
    with open(path, "wb") as f:
        f.write("".join(line + "\n" for line in lines).encode("ascii"))
        f.write(np.ascontiguousarray(vertices).tobytes())
        f.write(records.tobytes())
    return path
