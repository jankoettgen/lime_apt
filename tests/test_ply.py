"""Binary PLY of the isosurface (issue #109, `lime_apt.io.ply`): read back byte by byte."""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.io.ply import write_ply

FACE_DTYPE = np.dtype([("n", "u1"), ("i", "<i4", 3), ("feature", "<i4")])


def _read(path):
    raw = path.read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    return header.decode("ascii"), body


def test_ply_round_trip_with_feature_labels_and_comments(tmp_path):
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.5]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    path = write_ply(tmp_path / "surface", vertices, faces, np.array([3, 5]), comments=["threshold = 0.5", "side = above"])
    assert path.suffix == ".ply"
    header, body = _read(path)
    lines = header.splitlines()
    assert lines[:2] == ["ply", "format binary_little_endian 1.0"]
    assert "comment threshold = 0.5" in lines and "comment side = above" in lines
    assert "element vertex 4" in lines and "element face 2" in lines
    assert lines[-2:] == ["property list uchar int vertex_indices", "property int feature"]
    v = np.frombuffer(body[: 4 * 12], dtype="<f4").reshape(4, 3)
    np.testing.assert_allclose(v, vertices)
    f = np.frombuffer(body[4 * 12 :], dtype=FACE_DTYPE)
    assert (f["n"] == 3).all()
    np.testing.assert_array_equal(f["i"], faces)
    np.testing.assert_array_equal(f["feature"], [3, 5])


def test_ply_without_labels_writes_zero_and_rejects_a_line_break_in_a_comment(tmp_path):
    vertices = np.zeros((3, 3))
    faces = np.array([[0, 1, 2]])
    path = write_ply(tmp_path / "a.ply", vertices, faces)
    _, body = _read(path)
    assert np.frombuffer(body[36:], dtype=FACE_DTYPE)["feature"].tolist() == [0]
    with pytest.raises(ValueError):
        write_ply(tmp_path / "b.ply", vertices, faces, comments=["two\nlines"])


def test_empty_mesh_is_a_valid_file(tmp_path):
    path = write_ply(tmp_path / "empty.ply", np.zeros((0, 3)), np.zeros((0, 3), int))
    header, body = _read(path)
    assert "element vertex 0" in header and "element face 0" in header and body == b""
