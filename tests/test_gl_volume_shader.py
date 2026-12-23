"""Tests for the scalar-volume fragment shader in `lime_apt.app._gl_volume_common`.

Renders one slice of a small synthetic volume through the *real* shader source and vertex shader
(`compile_scalar_program`) into an offscreen framebuffer, and reads the pixels back, so what is
checked is the GLSL itself — the triangle weights, the axis selection from `u_stackAxis`, the
normalized convolution over invalid voxels — not a re-implementation of it. Each pixel center is
given the texture coordinate `((column + 0.5) / width, (row + 0.5) / height)` in the slice's two
axes, so `pixels_per_voxel` pixels span one voxel and the sample position of every pixel is known
exactly. The color table is the identity (`R = table index`), so the red channel reads back the
interpolated scalar as `round(255 * scalar)`.

Skipped when PySide6 is not installed or no OpenGL context can be created. A shader that fails to
compile is *not* skipped: that is exactly what these tests exist to catch.
"""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenGL")

PIXELS_PER_VOXEL = 16
SQUARE = (PIXELS_PER_VOXEL, PIXELS_PER_VOXEL)
# 8-bit output, an 8-bit texture and a filtered color-table lookup: the red channel is
# `round(255 * scalar)` to within a level or so.
TOLERANCE = 2


@pytest.fixture(scope="module")
def gl_context():
    """An offscreen desktop-GL context made current for the whole module, or a skip if none can be created."""
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()
    context = QOpenGLContext()
    context.setFormat(fmt)
    if not context.create() or not surface.isValid() or not context.makeCurrent(surface):
        pytest.skip("no OpenGL context available")
    if context.isOpenGLES() or context.format().version() < (3, 1):
        pytest.skip("needs desktop OpenGL >= 3.1, the condition for the custom shader")

    yield context

    context.doneCurrent()


def _identity_color_table() -> np.ndarray:
    from lime_apt.app._gl_volume_common import COLOR_TABLE_SIZE

    table = np.zeros((1, COLOR_TABLE_SIZE, 4), dtype=np.ubyte)
    table[0, :, 0] = np.arange(COLOR_TABLE_SIZE)
    table[0, :, 3] = 255
    return table


def render_slice(idx, valid, stack_axis, slice_index, strength, color_table=None, pixels_per_voxel=SQUARE):
    """Draw slice `slice_index` (along `stack_axis`) of the volume; returns an `(rows, columns, 4)` `uint8` image.

    Row 0 is the lowest value of the slice's second axis, column 0 the lowest of its first (the two
    axes left after removing `stack_axis`, in ascending order) — the same order the shader uses.
    Pixels the shader discards keep the clear color, all zeros. `pixels_per_voxel` is the
    `(along the first axis, along the second axis)` raster; it need not be square.
    """
    from OpenGL import GL
    from PySide6.QtOpenGL import QOpenGLFramebufferObject

    from lime_apt.app._gl_volume_common import (
        _COLOR_TABLE_UNIT,
        COLOR_TABLE_SIZE,
        compile_scalar_program,
        scalar_volume_texture,
    )

    axis_u, axis_v = [a for a in range(3) if a != stack_axis]
    width = idx.shape[axis_u] * pixels_per_voxel[0]
    height = idx.shape[axis_v] * pixels_per_voxel[1]
    color_table = _identity_color_table() if color_table is None else color_table

    volume_texture, table_texture = GL.glGenTextures(2)
    data = scalar_volume_texture(idx, valid, 255)
    GL.glActiveTexture(GL.GL_TEXTURE0)
    GL.glBindTexture(GL.GL_TEXTURE_3D, volume_texture)
    # Same parameters as `GLVolumeItem._uploadData`.
    for name in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
        GL.glTexParameteri(GL.GL_TEXTURE_3D, name, GL.GL_LINEAR)
    for name in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
        GL.glTexParameteri(GL.GL_TEXTURE_3D, name, GL.GL_CLAMP_TO_BORDER)
    GL.glTexImage3D(
        GL.GL_TEXTURE_3D, 0, GL.GL_RGBA, *data.shape[:3], 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
        np.ascontiguousarray(data.transpose((2, 1, 0, 3))),
    )
    GL.glActiveTexture(GL.GL_TEXTURE0 + _COLOR_TABLE_UNIT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, table_texture)
    for name in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_LINEAR)
    for name in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_CLAMP_TO_EDGE)
    GL.glTexImage2D(
        GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, COLOR_TABLE_SIZE, 1, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
        color_table,
    )
    GL.glActiveTexture(GL.GL_TEXTURE0)

    # One quad over the whole slice, at the slice's own voxel center along the stacking axis, as
    # `GLVolumeItem.drawVolume`'s quads sit.
    corners = []
    for x, y, u, v in ((-1, -1, 0, 0), (1, -1, 1, 0), (-1, 1, 0, 1), (1, 1, 1, 1)):
        texcoord = [0.0, 0.0, 0.0]
        texcoord[axis_u], texcoord[axis_v] = u, v
        texcoord[stack_axis] = (slice_index + 0.5) / idx.shape[stack_axis]
        corners.append([x, y, 0.0, 1.0, *texcoord])
    vertices = np.array(corners, dtype=np.float32)

    vao = GL.glGenVertexArrays(1)
    vbo = GL.glGenBuffers(1)
    GL.glBindVertexArray(vao)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)
    stride = 7 * 4
    GL.glVertexAttribPointer(0, 4, GL.GL_FLOAT, False, stride, None)
    GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, False, stride, GL.GLvoidp(4 * 4))
    GL.glEnableVertexAttribArray(0)
    GL.glEnableVertexAttribArray(1)

    program = compile_scalar_program(strength)
    fbo = QOpenGLFramebufferObject(width, height)
    try:
        fbo.bind()
        GL.glViewport(0, 0, width, height)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glUseProgram(program)
        GL.glUniformMatrix4fv(
            GL.glGetUniformLocation(program, "u_mvp"), 1, False, np.eye(4, dtype=np.float32)
        )
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_texture"), 0)
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_colorTable"), _COLOR_TABLE_UNIT)
        GL.glUniform1i(GL.glGetUniformLocation(program, "u_stackAxis"), stack_axis)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        pixels = GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        assert GL.glGetError() == GL.GL_NO_ERROR
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4).copy()
    finally:
        fbo.release()
        GL.glUseProgram(0)
        GL.glDeleteProgram(program)
        GL.glBindVertexArray(0)
        GL.glDeleteBuffers(1, [vbo])
        GL.glDeleteVertexArrays(1, [vao])
        GL.glDeleteTextures([volume_texture, table_texture])
    return image


def embed(plane_idx, plane_valid, stack_axis):
    """A two-slice volume whose slices are both the 2D `plane_*` arrays, with `stack_axis` as the stacking axis.

    `plane[i, j]` runs along the lower of the two remaining axes (`i`) and the higher (`j`), the
    order `render_slice` documents.
    """
    idx = np.stack([plane_idx, plane_idx], axis=stack_axis)
    valid = np.stack([plane_valid, plane_valid], axis=stack_axis)
    return idx, valid


def sample_grid(shape, pixels_per_voxel=SQUARE):
    """Per-pixel `(position_u, position_v)` in voxel-spacing units, voxel centers on the integers."""
    columns = (np.arange(shape[0] * pixels_per_voxel[0]) + 0.5) / pixels_per_voxel[0] - 0.5
    rows = (np.arange(shape[1] * pixels_per_voxel[1]) + 0.5) / pixels_per_voxel[1] - 0.5
    return np.meshgrid(columns, rows)  # each (rows, columns)


def reference_render(plane_idx, plane_valid, strength):
    """CPU model of the shader for one slice: `(scalar * 255, drawn)`, each `(rows, columns)`.

    Triangle interpolation over the diagonal joining each cell's (0, 0) and (1, 1) corners, with
    normalized convolution over the validity flag, zero outside the volume and a discard wherever
    the pixel's own voxel is invalid.
    """
    from lime_apt.app._gl_volume_common import MIN_TRIANGLE_WEIGHT

    n_u, n_v = plane_idx.shape
    pos_u, pos_v = sample_grid((n_u, n_v))
    own_i = np.floor(pos_u + 0.5).astype(int)
    own_j = np.floor(pos_v + 0.5).astype(int)

    # Zero border of one voxel: outside the volume counts as an invalid voxel. Index offset 1.
    valid_float = plane_valid.astype(float)
    weight = np.pad(valid_float, 1)
    value = np.pad(np.where(plane_valid, plane_idx / 255.0, 0.0), 1)

    base_i = np.floor(pos_u).astype(int)
    base_j = np.floor(pos_v).astype(int)
    frac_u = pos_u - base_i
    frac_v = pos_v - base_j

    # Corner (0, 0) with weight 1 - max, corner (1, 1) with weight min, and the third corner,
    # (1, 0) below the diagonal or (0, 1) above it, with the difference.
    below = frac_u >= frac_v
    corners = [
        (1.0 - np.maximum(frac_u, frac_v), 0, 0),
        (np.abs(frac_u - frac_v), np.where(below, 1, 0), np.where(below, 0, 1)),
        (np.minimum(frac_u, frac_v), 1, 1),
    ]
    tri_value = np.zeros_like(pos_u)
    tri_weight = np.zeros_like(pos_u)
    for w, di, dj in corners:
        tri_value += w * value[base_i + di + 1, base_j + dj + 1]
        tri_weight += w * weight[base_i + di + 1, base_j + dj + 1]

    own_value = np.where(plane_valid, plane_idx / 255.0, 0.0)[own_i, own_j]
    own_weight = valid_float[own_i, own_j]
    use_own = tri_weight < MIN_TRIANGLE_WEIGHT
    tri_value = np.where(use_own, own_value, tri_value)
    tri_weight = np.where(use_own, own_weight, tri_weight)

    mixed_value = (1 - strength) * own_value + strength * tri_value
    mixed_weight = (1 - strength) * own_weight + strength * tri_weight
    drawn = own_weight > 0.5
    scalar = np.where(drawn, mixed_value / np.where(mixed_weight > 0, mixed_weight, 1.0), 0.0)
    return scalar * 255.0, drawn


def random_plane(seed, shape=(7, 6), invalid_fraction=0.25):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 256, size=shape).astype(np.ubyte)
    valid = rng.random(shape) >= invalid_fraction
    valid[0, 0] = valid[-1, -1] = True  # a valid voxel in two opposite corners of the volume
    return idx, valid


@pytest.mark.parametrize("stack_axis", [0, 1, 2])
def test_strength_zero_renders_every_voxel_flat_and_hides_invalid_ones(gl_context, stack_axis):
    """At 0% nothing is interpolated: every pixel shows its own voxel's value and invalid voxels are
    not drawn — the image the shader produced before the triangle interpolation existed."""
    plane_idx, plane_valid = random_plane(seed=1)
    idx, valid = embed(plane_idx, plane_valid, stack_axis)

    image = render_slice(idx, valid, stack_axis, slice_index=1, strength=0.0)

    own = np.kron(plane_idx, np.ones((PIXELS_PER_VOXEL, PIXELS_PER_VOXEL), dtype=np.ubyte)).T
    drawn = np.kron(plane_valid, np.ones((PIXELS_PER_VOXEL, PIXELS_PER_VOXEL), dtype=bool)).T
    assert np.array_equal(image[..., 3] > 0, drawn)
    assert np.array_equal(image[..., 0][drawn], own[drawn])


def test_visible_pixel_count_is_the_same_over_the_whole_slider_range(gl_context):
    """The silhouette must not change with the slider: the same pixels are drawn at every one of the
    21 strengths (0%, 5%, ..., 100%) — exactly those whose own voxel is valid. Fields with many
    invalid voxels put the diagonal next to invalid corners; the pixels where the own voxel's
    triangle weight is nearly zero are covered separately, by the test below."""
    from lime_apt.app._gl_volume_common import _INTERPOLATION_STEP, _round_interpolation

    plane_idx, plane_valid = random_plane(seed=2, invalid_fraction=0.5)
    idx, valid = embed(plane_idx, plane_valid, 2)
    expected = np.kron(plane_valid, np.ones((PIXELS_PER_VOXEL, PIXELS_PER_VOXEL), dtype=bool)).T

    strengths = [_round_interpolation(step * _INTERPOLATION_STEP) for step in range(21)]
    assert strengths[0] == 0.0 and strengths[-1] == 1.0
    for strength in strengths:
        image = render_slice(idx, valid, 2, slice_index=1, strength=strength)
        assert np.array_equal(image[..., 3] > 0, expected), f"strength {strength}"


def test_valid_voxel_whose_triangle_weight_is_nearly_zero_is_still_drawn_at_full_strength(gl_context):
    """One valid voxel in a field of invalid ones. For the pixels whose own voxel is that one and
    which sit next to the cell diagonal, the voxel is the triangle's third corner, weighted
    `|fu - fv|`, and the triangle's whole valid weight shrinks to that. Every pixel of the voxel
    must nevertheless stay visible at 100% and show its own value: a valid own voxel is never
    discarded, however small its triangle weight (which the old bilinear filter could not get
    below 0.25, so a fixed weight threshold used to be safe).

    Such pixels need a fine raster. A pixel center is never on a voxel boundary, so on the
    own-voxel side `fu` is at least half a pixel below 0.5 and `fv` at least half a pixel above,
    and `fv - fu` is at least about one pixel's width — 1/16 on the raster the other tests use,
    far above the shader's threshold. Hence about 1030 pixels per voxel here. The test asserts
    that the smallest weight really is below `MIN_TRIANGLE_WEIGHT` (in 1-D, from the raster
    itself) instead of trusting the arithmetic, so it cannot silently stop covering the case."""
    from lime_apt.app._gl_volume_common import MIN_TRIANGLE_WEIGHT

    raster = (1031, 1033)
    plane_idx = np.full((2, 2), 77, dtype=np.ubyte)
    plane_valid = np.zeros((2, 2), dtype=bool)
    plane_valid[0, 1] = True  # the (0, 1) corner of the cell spanned by all four voxel centers
    idx, valid = embed(plane_idx, plane_valid, 2)

    columns = (np.arange(raster[0]) + 0.5) / raster[0] - 0.5  # fu of voxel 0's pixels
    rows = (np.arange(raster[1], 2 * raster[1]) + 0.5) / raster[1] - 0.5  # fv of voxel 1's pixels
    assert columns.max() < 0.5 <= rows.min()
    assert rows.min() - columns.max() < MIN_TRIANGLE_WEIGHT

    image = render_slice(idx, valid, 2, slice_index=1, strength=1.0, pixels_per_voxel=raster)

    expected = np.zeros(image.shape[:2], dtype=bool)
    expected[raster[1] :, : raster[0]] = True  # rows are the second axis, columns the first
    assert np.array_equal(image[..., 3] > 0, expected)
    assert np.abs(image[..., 0].astype(int) - 77)[expected].max() <= TOLERANCE


@pytest.mark.parametrize("stack_axis", [0, 1, 2])
@pytest.mark.parametrize("strength", [0.5, 1.0])
def test_interpolation_matches_the_triangle_reference_with_invalid_voxels_and_borders(
    gl_context, stack_axis, strength
):
    """The rendered scalar equals a CPU triangle interpolation with normalized convolution over the
    whole slice — invalid voxels at weight zero, the volume's outer border likewise — for every
    stacking axis, i.e. the in-plane axes are picked correctly from `u_stackAxis`."""
    plane_idx, plane_valid = random_plane(seed=3)
    idx, valid = embed(plane_idx, plane_valid, stack_axis)

    image = render_slice(idx, valid, stack_axis, slice_index=0, strength=strength)

    expected, drawn = reference_render(plane_idx, plane_valid, strength)
    assert np.array_equal(image[..., 3] > 0, drawn)
    assert np.abs(image[..., 0].astype(float) - expected)[drawn].max() <= TOLERANCE


def _fit_plane(fu, fv, values):
    """Least-squares `values ~ a*fu + b*fv + c`; returns `((a, b, c), max residual)`."""
    design = np.column_stack([fu, fv, np.ones_like(fu)])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coefficients, np.abs(design @ coefficients - values).max()


@pytest.mark.parametrize("stack_axis", [0, 1, 2])
def test_diagonal_ridge_interpolates_as_two_planar_triangles_with_a_crease(gl_context, stack_axis):
    """A field that is 0 on the diagonal and 255 on both sides of it (`|i - j|`, clipped) makes each
    cell along the diagonal a saddle: corners (0,0) and (1,1) at 0, (1,0) and (0,1) at 255.

    Triangle interpolation over the (0,0)-(1,1) diagonal gives `255 * |fu - fv|` there: two flat
    triangles meeting in a crease that runs along the diagonal at 0. Bilinear interpolation would
    give the hyperbolic paraboloid `255 * (fu + fv - 2 fu fv)` — a smooth surface that is 127.5 at
    the cell center rather than 0. Checked as: the render matches the first, is nowhere near the
    second, is exactly planar in each half with opposite slopes across the diagonal, and is not
    planar over the whole cell."""
    n = 6
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    plane_idx = np.where(np.abs(i - j) >= 1, 255, 0).astype(np.ubyte)
    plane_valid = np.ones((n, n), dtype=bool)
    idx, valid = embed(plane_idx, plane_valid, stack_axis)

    image = render_slice(idx, valid, stack_axis, slice_index=0, strength=1.0)

    # The cell spanned by the voxel centers (2, 2), (3, 2), (2, 3), (3, 3).
    lo = round(2.5 * PIXELS_PER_VOXEL - 0.5)
    cell = np.s_[lo : lo + PIXELS_PER_VOXEL, lo : lo + PIXELS_PER_VOXEL]
    pos_u, pos_v = sample_grid((n, n))
    fu = (pos_u[cell] - 2).ravel()  # columns run along the first in-plane axis
    fv = (pos_v[cell] - 2).ravel()
    rendered = image[..., 0][cell].astype(float).ravel()

    triangle = 255 * np.abs(fu - fv)
    bilinear = 255 * (fu + fv - 2 * fu * fv)
    assert np.abs(rendered - triangle).max() <= TOLERANCE
    assert np.abs(rendered - bilinear).max() > 100  # e.g. 0 vs 127.5 at the center

    margin = 0.05
    for half, (slope_u, slope_v) in (
        (fu > fv + margin, (255, -255)),
        (fv > fu + margin, (-255, 255)),
    ):
        (a, b, c), residual = _fit_plane(fu[half], fv[half], rendered[half])
        assert residual <= TOLERANCE
        assert abs(a - slope_u) < 5 and abs(b - slope_v) < 5 and abs(c) < 5

    _, whole_residual = _fit_plane(fu, fv, rendered)
    assert whole_residual > 50  # one plane cannot follow the crease

    # On the crease itself the surface is at 0, where the bilinear surface would still be near 127.
    on_diagonal = np.abs(fu - fv) < 0.02
    assert rendered[on_diagonal].max() <= 2 * TOLERANCE + 255 * 0.02
