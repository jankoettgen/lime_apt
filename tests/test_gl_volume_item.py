"""Tests of `AdjustableInterpolationVolumeItem` *as the application uses it*: the real item inside a
real `GLViewWidget`, drawn by `GLVolumeItem.paint` with its own slice geometry, texture coordinates,
camera and item transform, and read back from the widget's framebuffer.

`test_gl_volume_shader.py` renders the fragment shader on a quad whose texture coordinates the test
sets itself, so it cannot see a disagreement between what the test assumes and what the item really
feeds the shader — which axis the slices are stacked along, how `v_texcoord`'s components map onto the
texture's axes, where the voxel centers end up on screen. These tests close that gap. For each of the
three camera axes they check

* which axis the shader is told is the stacking axis, against the axis `GLVolumeItem` actually
  stacked its slices along (recovered independently, from the offset of the `glDrawArrays` call), and
* the visible plane's pixels: a known field whose four corner values around one cell are all
  different is read back at 0% and at 100%, along the cell's anti-diagonal, where the nearest,
  bilinear and triangle interpolations give three different curves.

Field values are recovered from the rendered colors by nearest match in the colormap table, so the
tests do not depend on any rendering detail beyond "opaque slice, known colormap".

Skipped when PySide6 or pyqtgraph is missing or no OpenGL context can be created.
"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("OpenGL")

from gui_helpers import show_at
from test_app import _close_widget

N = 12  # voxels per axis
BIN_SIZE = 2.0  # the views scale the item by the voxel size and translate it to the data's corner
ORIGIN = (5.0, -3.0, 7.0)
# stacking axis -> camera placement that looks straight down that axis at the volume
CAMERAS = {
    2: {"elevation": 90, "azimuth": -90},  # top view
    0: {"elevation": 0, "azimuth": 0},
    1: {"elevation": 0, "azimuth": 90},
}


class _DrawRecorder:
    """Stands in for the `GL` module inside `pyqtgraph.opengl.items.GLVolumeItem`, noting each `glDrawArrays` offset."""

    def __init__(self, real):
        self._real = real
        self.offsets = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def glDrawArrays(self, mode, first, count):
        self.offsets.append(first)
        return self._real.glDrawArrays(mode, first, count)


def _scene_field(stack_axis):
    """`(idx, (a, b))`: a volume constant along `stack_axis` whose values around the cell at `(c, c)` differ.

    In the two remaining axes `(a, b)`, ascending: `1.0` where `a - b >= 1`, `0.5` where `b - a >= 1`,
    `0` on the diagonal. The cell spanned by voxels `(c, c)`, `(c+1, c)`, `(c, c+1)`, `(c+1, c+1)`
    then has corners 0, 1.0, 0.5, 0 — a saddle that is not symmetric under swapping the axes, so a
    transposed mapping shows up as well as a missing interpolation.
    """
    axis_a, axis_b = [ax for ax in range(3) if ax != stack_axis]
    grid = np.meshgrid(*[np.arange(N)] * 3, indexing="ij")
    difference = grid[axis_a] - grid[axis_b]
    values = np.where(difference >= 1, 1.0, np.where(difference <= -1, 0.5, 0.0))
    return np.round(values * 255).astype(np.ubyte), (axis_a, axis_b)


def _colour_to_scalar(colour, table):
    """Nearest colormap entry of one RGB `colour`, as a scalar in `[0, 1]`."""
    palette = table[0, :, :3].astype(float)
    distance = ((palette - np.asarray(colour, dtype=float)) ** 2).sum(axis=1)
    return distance.argmin() / (len(palette) - 1)


@pytest.fixture(params=["perspective", "orthographic"])
def gl_scene(request, monkeypatch):
    """A shown `GLViewWidget` (or `OrthographicGLViewWidget`) holding one `AdjustableInterpolationVolumeItem`, plus the helpers to drive it.

    Parametrized over both projections: the shader/geometry behaviour this
    module tests (which axis the slices stack along, the triangle-facet
    interpolation within a slice) is independent of the projection matrix,
    and should stay that way when `OrthographicGLViewWidget` replaces the
    base class — see its docstring in `_gl_volume_common.py`.
    """
    import pyqtgraph as pg
    import pyqtgraph.opengl as gl
    import pyqtgraph.opengl.items.GLVolumeItem as volume_module
    from OpenGL import GL
    from PySide6.QtGui import QVector3D
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import (
        AdjustableInterpolationVolumeItem,
        OrthographicGLViewWidget,
        color_table_rgba,
        project_to_widget,
    )

    app = QApplication.instance() or QApplication([])
    recorder = _DrawRecorder(GL)
    monkeypatch.setattr(volume_module, "GL", recorder)

    widget_cls = gl.GLViewWidget if request.param == "perspective" else OrthographicGLViewWidget
    view = widget_cls()
    try:
        view.setBackgroundColor((0, 0, 0, 255))
        item = AdjustableInterpolationVolumeItem(sliceDensity=1, interpolation=0.0)
        transform = pg.Transform3D()
        transform.translate(*ORIGIN)
        transform.scale(BIN_SIZE, BIN_SIZE, BIN_SIZE)
        item.setTransform(transform)
        view.addItem(item)
        show_at(view, 600, 600)

        stacked_axes_told_to_shader = []
        real_stack_axis = item._stack_axis

        def spy():
            axis = real_stack_axis()
            stacked_axes_told_to_shader.append(axis)
            return axis

        monkeypatch.setattr(item, "_stack_axis", spy)
        table = color_table_rgba("turbo")

        class Scene:
            def sample(self, rgb, x, y):
                """The scalar shown at the point `(x, y)` of a rendered `rgb` image, in device pixels
                with the origin at the image's top left corner: pixel `i` covers `[i, i + 1)`, so
                the point lies in pixel `floor`, not in the nearest pixel centre's neighbour (rounding
                took the pixel beside it for a point in the right half of a pixel, 0.94 instead of 1.0
                at a voxel's centre at a device pixel ratio of 1.15)."""
                return _colour_to_scalar(rgb[math.floor(y), math.floor(x)], table)

            def look_down(self, axis, idx):
                item.set_volume(idx, np.ones(idx.shape, dtype=bool))
                centre = transform.map(QVector3D(*[N / 2] * 3))
                view.setCameraPosition(
                    pos=centre, distance=2.2 * N * BIN_SIZE, **CAMERAS[axis]
                )

            def render(self, strength):
                item.set_interpolation(strength)
                recorder.offsets.clear()
                stacked_axes_told_to_shader.clear()
                for _ in range(4):
                    app.processEvents()
                image = view.grabFramebuffer()
                rgb = np.frombuffer(image.constBits(), np.uint8).reshape(
                    image.height(), image.width(), 4
                )[..., :3]  # BGRA memory order: reorder below
                rgb = rgb[..., ::-1].copy()
                self.pixel_ratio = image.width() / view.width()
                drawn = {
                    key for key, (offset, _) in item.lists.items() if offset in set(recorder.offsets)
                }
                return rgb, set(stacked_axes_told_to_shader), drawn

            def pixel_of_voxel_centre(self, axes, index, stack_axis, front_slice):
                """Screen pixel of the center of voxel `index` (in `axes`) on the front slice.

                The item's slice quads run over `0..N` in position but only over `0.5/N .. 1-0.5/N` in
                texture coordinates, so voxel `i`'s center sits at `i * N / (N - 1)`, not `i + 0.5`.
                """
                local = [0.0, 0.0, 0.0]
                for axis, i in zip(axes, index):
                    local[axis] = i * N / (N - 1)
                local[stack_axis] = front_slice * N / (N - 1)
                world = transform.map(QVector3D(*local))
                x, y = project_to_widget(view, (world.x(), world.y(), world.z()))
                return x * self.pixel_ratio, y * self.pixel_ratio

        yield Scene()

    finally:
        _close_widget(view)


def _triangle(t):
    """Value along the anti-diagonal `(c+1, c) -> (c, c+1)` for corners 0 (c,c), 1.0, 0.5, 0 (c+1,c+1)."""
    return np.where(t <= 0.5, 1.0 - 2.0 * t, 0.5 * (2.0 * t - 1.0))


def _bilinear(t):
    return (1.0 - t) ** 2 + 0.5 * t**2


@pytest.mark.parametrize("stack_axis", [2, 0, 1])
def test_real_item_interpolates_over_triangles_in_the_visible_plane(gl_scene, stack_axis):
    """The shader must be told the axis `GLVolumeItem` really stacks along, and the plane that
    axis leaves must show triangle interpolation — the anti-diagonal of the cell around the
    center of the volume runs from 1.0 through a crease at 0 to 0.5, not flat (nearest) and not
    along the bilinear curve through 0.375."""
    idx, (axis_a, axis_b) = _scene_field(stack_axis)
    gl_scene.look_down(stack_axis, idx)

    nearest, told_0, drawn_0 = gl_scene.render(0.0)
    full, told_100, drawn_100 = gl_scene.render(1.0)

    # Which axis the shader is told, against which axis the slices are really stacked along.
    assert {axis for axis, _ in drawn_0} == {stack_axis}, "camera does not look down the intended axis"
    assert {axis for axis, _ in drawn_100} == {stack_axis}
    assert told_0 == told_100 == {stack_axis}

    # The camera is on the positive or the negative side; the front slice is the last one drawn.
    direction = next(iter(drawn_100))[1]
    front = N - 1 if direction == 1 else 0
    c = N // 2 - 1
    centre = lambda a, b: gl_scene.pixel_of_voxel_centre((axis_a, axis_b), (a, b), stack_axis, front)

    # Calibration: at a voxel's own center every interpolation returns that voxel's value, so the
    # projection used below is checked against the field before it is used for anything else.
    for image in (nearest, full):
        for (a, b), expected in {(c, c): 0.0, (c + 1, c): 1.0, (c, c + 1): 0.5, (c + 1, c + 1): 0.0}.items():
            x, y = centre(a, b)
            assert abs(gl_scene.sample(image, x, y) - expected) < 0.06, (a, b)

    (x0, y0), (x1, y1) = centre(c + 1, c), centre(c, c + 1)
    t = np.linspace(0.0, 1.0, 21)
    on_antidiagonal = lambda image: np.array(
        [gl_scene.sample(image, x0 + s * (x1 - x0), y0 + s * (y1 - y0)) for s in t]
    )

    # 100%: the triangle curve, with its crease at 0 in the middle.
    profile = on_antidiagonal(full)
    assert np.abs(profile - _triangle(t)).max() < 0.12
    assert profile[10] < 0.1  # the crease; bilinear would be 0.375 here
    assert abs(profile[10] - _bilinear(np.array(0.5))) > 0.25

    # 0%: nothing interpolated, a step from one voxel's value to the other's.
    steps = on_antidiagonal(nearest)
    assert np.abs(steps[:8] - 1.0).max() < 0.06 and np.abs(steps[13:] - 0.5).max() < 0.06

    # Along the other diagonal both corners are 0, so the crease runs there at 0 the whole way.
    (dx0, dy0), (dx1, dy1) = centre(c, c), centre(c + 1, c + 1)
    valley = [gl_scene.sample(full, dx0 + s * (dx1 - dx0), dy0 + s * (dy1 - dy0)) for s in t]
    assert max(valley) < 0.1


# --- Discard-path hypothesis: do isolated invalid voxels punch axis-aligned holes? -------------
#
# Decides whether the shader's per-fragment discard on an invalid own voxel (`ownVoxel.g < 0.5` in
# `_SCALAR_FRAGMENT_SHADER`) drags edge energy from the diagonal facet crease towards the grid axes
# -- MATLAB's `slice` drops a whole quad on any NaN corner instead, never an isolated single-voxel
# hole. Uses i.i.d. per-voxel noise (matching the real PME field's own counting statistics) rather
# than a smooth field, and is self-calibrating: the same noise is sampled three ways in pure NumPy
# (nearest, bilinear, the shader's own triangle weights) as a reference for what an ideal
# implementation of each scheme should measure, so the GL render is judged against those three, not
# a fixed number. Full reasoning, the field-design dead end this superseded, and the measured
# result are in `docs/volume_rendering.md`, section 4.
#
# Two things to know before trusting a number out of this test:
#
# - Colormap choice changes what the metric reads by roughly a factor of 3 (rainbow colormaps
#   compress it, grayscale does not) -- not a shader defect, and grayscale is not "more correct",
#   just a different operating point. See `docs/volume_rendering.md`, section 5, for the numbers.
# - This metric's own run-to-run variance (~2.7x between largest and smallest reading on a known-
#   clean reference) is larger than most differences one would want to show with it. Never conclude
#   a defect from one reading -- measure the spread under known-correct conditions first.
_NOISE_N = 48
_NOISE_VIEW_SIZE = 512
_NOISE_OUT_SHAPE = (400, 400)  # NumPy reference image size — independent of any GL framebuffer


def _noise_volume(seed):
    """`(idx, valid, noise2d)`: `_NOISE_N`x`_NOISE_N` i.i.d. uniform noise in `[0, 1]` (`noise2d`),
    broadcast constant along z into an `_NOISE_N**3` volume (`idx`, quantized to 0-255) with every
    voxel valid. Constant along the stacking axis so that an orthographic top-down render composites
    every slice in perfect registration, and any per-pixel structure in the final image is either
    the facet/hole pattern within one slice or a genuine rendering artifact — never a registration
    mismatch between slices."""
    noise2d = np.random.default_rng(seed).random((_NOISE_N, _NOISE_N))
    idx2d = np.round(noise2d * 255).astype(np.ubyte)
    idx3d = np.broadcast_to(idx2d[:, :, None], (_NOISE_N, _NOISE_N, _NOISE_N)).copy()
    valid = np.ones((_NOISE_N, _NOISE_N, _NOISE_N), dtype=bool)
    return idx3d, valid, noise2d


def _sample_reference(noise2d, px_per_voxel, out_shape, mode):
    """Pure-NumPy `(H, W)` image sampling `noise2d` on the grid whose corners are voxel centers,
    `px_per_voxel` screen pixels apart — `mode` one of `"nearest"`, `"bilinear"`, `"triangle"`, the
    last using the fragment shader's own weights (`w00 = 1 - max(fu, fv)`, `w11 = min(fu, fv)`,
    `woff = |fu - fv|`, third corner `(1, 0)` for `fu >= fv` else `(0, 1)` — see
    `_SCALAR_FRAGMENT_SHADER`'s `triangle` computation, which this mirrors exactly but in Python
    over the continuous field rather than in GLSL over the quantized texture)."""
    h, w = out_shape
    n = noise2d.shape[0]
    u = np.clip(np.arange(w) / px_per_voxel, 0.0, n - 1 - 1e-9)  # voxel-space x, one per column
    v = np.clip(np.arange(h) / px_per_voxel, 0.0, n - 1 - 1e-9)  # voxel-space y, one per row
    i0 = np.floor(u).astype(int)[None, :]
    j0 = np.floor(v).astype(int)[:, None]
    fu = (u - np.floor(u))[None, :]
    fv = (v - np.floor(v))[:, None]

    def fetch(ii, jj):
        return noise2d[np.clip(ii, 0, n - 1), np.clip(jj, 0, n - 1)]

    if mode == "nearest":
        return fetch(np.round(u).astype(int)[None, :], np.round(v).astype(int)[:, None]) + np.zeros((h, w))
    if mode == "bilinear":
        c00, c10, c01, c11 = fetch(i0, j0), fetch(i0 + 1, j0), fetch(i0, j0 + 1), fetch(i0 + 1, j0 + 1)
        return c00 * (1 - fu) * (1 - fv) + c10 * fu * (1 - fv) + c01 * (1 - fu) * fv + c11 * fu * fv
    if mode == "triangle":
        c00, c11 = fetch(i0, j0), fetch(i0 + 1, j0 + 1)
        third = np.where(fu >= fv, fetch(i0 + 1, j0), fetch(i0, j0 + 1))
        w00 = 1.0 - np.maximum(fu, fv)
        w11 = np.minimum(fu, fv)
        woff = np.abs(fu - fv)
        return w00 * c00 + woff * third + w11 * c11
    raise ValueError(mode)


def _edge_metric(img, period_px, axis_a=0.0, axis_b=90.0):
    """`(D/A, asymmetry)` for `img`'s edge content in the ring band around its own `period_px`
    spatial period. `D/A` is the stronger diagonal bin's energy over the mean of the two axis
    bins'; `asymmetry` is the stronger diagonal over the weaker one — the more discriminating
    figure, since a diagonal-symmetric artifact (e.g. isotropic noise) moves `D/A` without moving
    `asymmetry`, while a genuine single-diagonal facet crease moves both. An edge running at angle
    `d` shows up as a spatial-frequency *wavevector* at `d + 90` (perpendicular to the edge), which
    is why `edge()` below looks up `bin_energy` at `(d + 90) % 180` rather than at `d` itself."""
    img = img - img.mean()
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(img * win))) ** 2
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx, fy = np.meshgrid(fx, fy)
    radius = np.hypot(fx, fy)
    angle = np.degrees(np.arctan2(fy, fx)) % 180.0
    f0 = 1.0 / period_px
    ring = (radius >= 0.6 * f0) & (radius <= 1.4 * f0)

    def bin_energy(center, width=6.0):
        lo = (center - width / 2) % 180.0
        hi = (center + width / 2) % 180.0
        sel = (angle >= lo) & (angle < hi) if lo < hi else (angle >= lo) | (angle < hi)
        return power[ring & sel].sum()

    def edge(d):
        return bin_energy((d + 90) % 180)

    b1 = (axis_a + axis_b) / 2.0
    b2 = (b1 + 90) % 180
    e1, e2 = edge(b1), edge(b2)
    axes_energy = (edge(axis_a) + edge(axis_b)) / 2.0
    return max(e1, e2) / axes_energy, max(e1, e2) / max(min(e1, e2), 1e-30)


def _render_noise_volume(
    widget_cls, idx, valid, colormap_name, view_size=_NOISE_VIEW_SIZE, interpolation=1.0, crop_to_volume=False
):
    """Render `idx`/`valid` top-down (looking straight down z, the stacking axis) at `interpolation`
    (default 100%) and default (10%) opacity, `_NOISE_N` slices deep — matching the application's
    own defaults. Returns the grayscale image and `px_per_voxel`/grid-axis angles measured from the
    actual projection (never assumed), the same way `project_to_widget` is used elsewhere in this
    module and in `_gl_volume_common.GLVolumeScene`. `view_size` trades off against `px_per_voxel`
    (linearly, all else equal) — some measurements need more pixels per voxel than others.
    `crop_to_volume` excludes the black background around the volume before returning the image
    (see `_volume_bbox_crop` and the interpolation-slider-loss module comment below for why this
    matters for anything doing a `_step_modulation`-style periodic measurement)."""
    import pyqtgraph as pg
    from PySide6.QtGui import QVector3D
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import (
        AdjustableInterpolationVolumeItem,
        project_to_widget,
    )

    app = QApplication.instance() or QApplication([])

    view = widget_cls()
    try:
        view.setBackgroundColor((0, 0, 0, 255))
        view.resize(view_size, view_size)

        item = AdjustableInterpolationVolumeItem(
            sliceDensity=1, interpolation=interpolation, colormap_name=colormap_name
        )
        transform = pg.Transform3D()
        item.setTransform(transform)
        item.set_volume(idx, valid)
        item.set_alpha(round(10 / 100 * 255))  # DEFAULT_OPACITY_PERCENT, pme_volume_view.py
        view.addItem(item)

        def local_to_screen(local):
            world = transform.map(QVector3D(*local))
            return np.array(project_to_widget(view, (world.x(), world.y(), world.z()))) * pixel_ratio

        n = _NOISE_N
        view.setCameraPosition(
            pos=transform.map(QVector3D(n / 2, n / 2, n / 2)),
            distance=2.2 * n,
            elevation=90,
            azimuth=-90,
        )

        for _ in range(4):
            app.processEvents()
        image = view.grabFramebuffer()
        rgb = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., :3]
        rgb = rgb[..., ::-1].astype(np.float64)
        pixel_ratio = image.width() / view.width()
        gray = rgb.mean(axis=2)

        # px_per_voxel and the two grid-axis angles, measured from a step of 1 voxel index along x and
        # along y respectively, each projected from the same base point — never assumed from geometry.
        mid = n / 2
        origin = local_to_screen([mid * n / (n - 1)] * 2 + [mid * n / (n - 1)])
        along_x = local_to_screen([(mid + 1) * n / (n - 1), mid * n / (n - 1), mid * n / (n - 1)])
        along_y = local_to_screen([mid * n / (n - 1), (mid + 1) * n / (n - 1), mid * n / (n - 1)])
        step_x = along_x - origin
        step_y = along_y - origin
        px_per_voxel = float((np.hypot(*step_x) + np.hypot(*step_y)) / 2)
        axis_angle_x = math.degrees(math.atan2(step_x[1], step_x[0])) % 180.0
        axis_angle_y = math.degrees(math.atan2(step_y[1], step_y[0])) % 180.0

        if crop_to_volume:
            gray = _volume_bbox_crop(gray, local_to_screen, n)

    finally:
        _close_widget(view)
    return gray, px_per_voxel, axis_angle_x, axis_angle_y


# --- Interpolation-slider-to-shader loss: is 100% on the slider really u_strength == 1.0? -------
#
# Decides whether the interpolation slider actually reaches full triangle interpolation at 100%,
# via `_step_modulation` (given, unmodified in its logic — see `_step_modulation_curve`, its
# factored-out core): hard voxel edges make brightness differences peak periodically at the voxel
# period, continuous interpolation does not, so that periodic peaking ("depth") distinguishes them.
# Calibration (i.i.d. noise, scalar-level mix, 22 px/voxel): u_strength 1.00->1.12, 0.90->1.97,
# 0.80->2.93, 0.00->12.2 — full table, derivation and the reported real-application symptom this
# was written to investigate are in `docs/volume_rendering.md`, section 5.
#
# CROPPING TO THE VOLUME'S OWN BOUNDING BOX IS LOAD-BEARING, NOT COSMETIC (`_volume_bbox_crop`): a
# single hard edge where the volume meets its black background is not periodic by itself, but the
# phase folding does not know that and inflates the reading regardless. The same clean render at
# u_strength == 1.0 reads ~2.4 uncropped (indistinguishable from a real, large shortfall) and ~1.03
# cropped (matching the ideal reference) — see `docs/volume_rendering.md`, section 5. Skip the crop and this metric reports a large, convincing,
# entirely spurious defect on a shader doing exactly what it should.
#
# An un-nudge of `GLVolumeItem.drawVolume`'s texture-coordinate offset was investigated as a fix and
# rejected — its apparent confirmation was this same background-crop artifact under another name,
# not a real effect. See `docs/volume_rendering.md`, section 4, before revisiting it.
#
# None of this means the shader has no defect — only that this synthetic i.i.d.-noise setup, once
# properly cropped, does not reproduce the shortfall reported on real data. The test below therefore
# guards the shader's own computation path, not that still-open real-data discrepancy.
# `_step_modulation_curve` reports the full depth-vs-period curve, not just the best period, because
# a flat curve and a peak at 1x vs. 2x the voxel period mean different things when that real-data
# pattern eventually needs classifying.
_STEP_MOD_VIEW_SIZE = 1313  # ~22 px/voxel on _NOISE_N=48 at device pixel ratio 2, matching the calibration curve above
_STEP_MOD_PX_PER_VOXEL = 22.0  # the scale the depths above are calibrated at
_STEP_MOD_PERIODS = np.arange(10.0, 46.0, 0.2)  # the task's own candidate-period range


def _step_mod_view_size() -> int:
    """`_STEP_MOD_VIEW_SIZE` for this screen's device pixel ratio, so that a voxel is ~22 device pixels
    wide wherever the test runs. `grabFramebuffer` renders the unshown views at the screen's ratio:
    1313 points are 2626 pixels at ratio 2 (the development machine, where the calibration was
    measured), but only 1313 at ratio 1 (a 100 % screen, the virtual X server of the Linux workflow),
    11 px per voxel, where the 0% reading is 6.1 (hardware OpenGL) or 6.3 (Mesa llvmpipe) instead of
    12.2 -- the scale, not the renderer (issue #146)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return round(_STEP_MOD_VIEW_SIZE * 2 / app.primaryScreen().devicePixelRatio())


def _step_modulation_curve(L, periods=_STEP_MOD_PERIODS, nphase=24):
    """`(periods, depths)`: `_step_modulation`'s max/mean peaking ("depth") at *every* candidate
    period, not just the best one — see the module comment above for why the shape of this curve,
    not only its peak, is needed to classify a measured pattern."""
    d = np.abs(np.diff(L, axis=1))
    x = np.arange(d.shape[1]) + 0.5
    depths = np.full(len(periods), np.nan)
    for k, p in enumerate(periods):
        ph = ((x % p) / p * nphase).astype(int) % nphase
        prof = np.array(
            [d[:, ph == j].mean() if (ph == j).any() else np.nan for j in range(nphase)]
        )
        if np.isnan(prof).any():
            continue
        depths[k] = prof.max() / prof.mean()
    return periods, depths


def _step_modulation(L, periods=_STEP_MOD_PERIODS, nphase=24):
    """`(period, depth)`: the candidate `periods` whose horizontal edge differences peak most
    strongly when binned by phase within that period, and how strongly (`max/mean` of the binned
    profile) — see the module comment above for what a given depth means. Unmodified in its logic
    from the task's own definition; factored to share `_step_modulation_curve`'s scan rather than
    duplicating it."""
    periods, depths = _step_modulation_curve(L, periods, nphase)
    valid = ~np.isnan(depths)
    if not valid.any():
        return None, 0.0
    best = int(np.nanargmax(depths))
    return float(periods[best]), float(depths[best])


def _volume_bbox_crop(gray, local_to_screen, n, margin=2):
    """`gray` cropped to the top-down volume's own rendered footprint (voxel 0 to `n - 1` in both
    in-plane axes), excluding the surrounding black background entirely — see the module comment
    above for why this crop is load-bearing rather than cosmetic. `local_to_screen` is the same
    kind of `project_to_widget`-based closure `_render_noise_volume` builds internally; `margin`
    pixels are trimmed further inward as a safety margin against the silhouette's own antialiasing."""
    origin = local_to_screen([0.0, 0.0, n / 2])
    far = local_to_screen([(n - 1) * n / (n - 1), (n - 1) * n / (n - 1), n / 2])
    row_lo, row_hi = sorted((round(origin[1]), round(far[1])))
    col_lo, col_hi = sorted((round(origin[0]), round(far[0])))
    return gray[row_lo + margin : row_hi - margin, col_lo + margin : col_hi - margin]


def _render_pme_volume_view_at_interpolations(idx, valid, colormap_name, view_size, interpolation_percents):
    """Render `idx`/`valid` through the *real* `PmeVolumeView`, driving its actual interpolation
    slider via Qt (`setValue`, which fires the same `valueChanged` signal a user's drag would)
    rather than calling `set_interpolation` on the item directly — everything else (camera,
    transform, colormap, opacity, `_NOISE_N`-deep stack) pinned to match `_render_noise_volume`
    exactly, so the *only* variable between the two is which code path set the interpolation.

    Renders every value in `interpolation_percents` from *one* `PmeVolumeView`/`GLViewWidget`
    instance rather than one per value: `GLAxisItem`'s line-plot shader program is cached at the
    class level in pyqtgraph, and a second `PmeVolumeView` (with its own `GLAxisItem`) whose GL
    context outlives the first's caused a caught-but-noisy `GLError` on the cached, now-stale
    program handle. Harmless to this measurement (the volume layer still renders correctly), but
    avoided rather than tolerated. Returns `{percent: (cropped_image, px_per_voxel)}`, the image
    already cropped to the volume's own bounding box (see `_volume_bbox_crop`)."""
    import pyqtgraph as pg
    from PySide6.QtGui import QVector3D
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import project_to_widget
    from lime_apt.app.pme_volume_view import PmeVolumeView

    app = QApplication.instance() or QApplication([])

    view = PmeVolumeView()
    try:
        view._gl_view.setBackgroundColor((0, 0, 0, 255))
        # setFixedSize, not resize: _gl_view sits in PmeVolumeView's own layout (Expanding size
        # policy, shared with a splitter), which overrides a plain resize() once the parent is shown
        # and laid out. setFixedSize pins both the minimum and maximum size, which the layout must
        # respect, guaranteeing the same pixel size (and hence px_per_voxel) as _render_noise_volume's
        # standalone widget for a fair comparison.
        view._gl_view.setFixedSize(view_size, view_size)

        transform = pg.Transform3D()  # identity, matching _render_noise_volume's convention
        view._volume_item.setTransform(transform)
        view._volume_item.set_volume(idx, valid)
        view._volume_item.set_colormap(colormap_name)
        view._volume_item.set_alpha(round(10 / 100 * 255))  # DEFAULT_OPACITY_PERCENT

        n = _NOISE_N
        view._gl_view.setCameraPosition(
            pos=transform.map(QVector3D(n / 2, n / 2, n / 2)), distance=2.2 * n, elevation=90, azimuth=-90
        )
        # Not shown, like `_render_noise_volume`'s widget: `grabFramebuffer` renders either way. A
        # shown window renders at the device pixel ratio of its native window, and in phases where
        # new windows got 96 dpi that was 1, not 2: the image half as wide (1313 px), 11 instead of
        # 22 px per voxel, and the 0% reading 6.1 instead of 12.0 (issue #87).

        def local_to_screen(local):
            world = transform.map(QVector3D(*local))
            return np.array(project_to_widget(view._gl_view, (world.x(), world.y(), world.z()))) * pixel_ratio

        results = {}
        for percent in interpolation_percents:
            view._interpolation_slider.setValue(percent)  # the real control, driven as a user would
            for _ in range(4):
                app.processEvents()
            image = view._gl_view.grabFramebuffer()
            rgb = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., :3]
            rgb = rgb[..., ::-1].astype(np.float64)
            pixel_ratio = image.width() / view._gl_view.width()
            gray = rgb.mean(axis=2)
            px_per_voxel = float(
                np.hypot(*(local_to_screen([1 * n / (n - 1), 0, n / 2]) - local_to_screen([0, 0, n / 2])))
            )
            results[percent] = (_volume_bbox_crop(gray, local_to_screen, n), px_per_voxel)

    finally:
        _close_widget(view)
    return results


def test_interpolation_slider_at_maximum_matches_direct_api_call_and_stays_under_the_hard_edge_floor():
    """Regression guard for the shader's own computation path (see the module comment above for
    what this does and does not rule out): `set_interpolation(1.0)` called directly on the item and
    the real `PmeVolumeView`'s own interpolation slider driven to its maximum via Qt must agree, and
    both must stay close to the ideal reference (~1.08) rather than reading like a hard-edge
    render. 1.4 leaves comfortable headroom above the ~1.03-1.12 both paths and the calibration
    curve actually give at 100%, while sitting far below the ~1.7-2.9 range that 90-85% strength
    reads as — tight enough to catch a real regression, per the task. The 0%-interpolation reading
    is a floor check: it must stay near the calibration's ~12.2, or the crop/measurement itself has
    gone blind rather than the shader having improved. Run with `-s` to see the full depth-vs-period
    curves (see `_step_modulation_curve`)."""
    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    idx, valid, _ = _noise_volume(seed=0)
    view_size = _step_mod_view_size()

    direct_100, direct_px, _, _ = _render_noise_volume(
        OrthographicGLViewWidget, idx, valid, "gray", view_size=view_size, interpolation=1.0,
        crop_to_volume=True,
    )
    direct_0, _, _, _ = _render_noise_volume(
        OrthographicGLViewWidget, idx, valid, "gray", view_size=view_size, interpolation=0.0,
        crop_to_volume=True,
    )
    slider_results = _render_pme_volume_view_at_interpolations(idx, valid, "gray", view_size, [100, 0])
    slider_100, slider_px = slider_results[100]
    slider_0, _ = slider_results[0]

    periods = _STEP_MOD_PERIODS
    _, slider_curve_100 = _step_modulation_curve(slider_100, periods)
    _, slider_curve_0 = _step_modulation_curve(slider_0, periods)
    direct_period, direct_depth = _step_modulation(direct_100)
    slider_period, slider_depth = _step_modulation(slider_100)
    direct_zero_period, direct_zero_depth = _step_modulation(direct_0)
    slider_zero_period, slider_zero_depth = _step_modulation(slider_0)

    print(f"\npx_per_voxel: direct={direct_px:.3f} slider={slider_px:.3f}\n")
    # The depths are calibrated at ~22 px per voxel; at another scale they mean something else.
    assert abs(slider_px - direct_px) < 0.5, f"px per voxel: direct {direct_px:.3f}, slider {slider_px:.3f}"
    assert abs(direct_px - _STEP_MOD_PX_PER_VOXEL) < 1.0, (
        f"{direct_px:.3f} px per voxel, the depths are calibrated at {_STEP_MOD_PX_PER_VOXEL:.0f} (view {view_size} points)"
    )

    def _marker(p):
        if abs(p - slider_px) < 1.0:
            return "  <-- ~1x voxel period"
        if abs(p - 2 * slider_px) < 1.0:
            return "  <-- ~2x voxel period"
        return ""

    print("depth-vs-period curve (real slider, cropped to volume bbox) -- 100% vs 0%:")
    print("(flat means no periodic hard edges anywhere in range; a peak at 1x means a per-voxel")
    print(" defect, a peak at 2x means some coarser two-voxel-scale structure instead)")
    for p, dep100, dep0 in zip(periods[::10], slider_curve_100[::10], slider_curve_0[::10]):
        print(f"  period={p:6.2f}px  depth(100%)={dep100:6.3f}  depth(0%)={dep0:6.3f}{_marker(p)}")

    print(f"\ndirect API   100%: depth={direct_depth:.3f}  period={direct_period:.2f}px")
    print(f"real slider  100%: depth={slider_depth:.3f}  period={slider_period:.2f}px")
    print(f"direct API     0%: depth={direct_zero_depth:.3f}  period={direct_zero_period:.2f}px")
    print(f"real slider    0%: depth={slider_zero_depth:.3f}  period={slider_zero_period:.2f}px")

    for label, depth in [("direct API", direct_depth), ("real slider", slider_depth)]:
        assert depth < 1.4, f"{label}: depth {depth:.3f} at 100% interpolation reads like a hard-edge render"
    for label, depth in [("direct API", direct_zero_depth), ("real slider", slider_zero_depth)]:
        assert 8.0 < depth < 20.0, (
            f"{label}: depth {depth:.3f} at 0% interpolation is far from the ~12.2 calibration floor "
            "-- the crop/measurement itself may have gone blind"
        )


def test_discard_hypothesis_diagonal_to_axis_edge_energy_ratio():
    """Decides the discard-path hypothesis empirically (see the module docstring above): does an
    isolated invalid voxel's axis-aligned discard hole measurably drag the shader's edge content
    away from the diagonal facet crease and towards the grid axes, on i.i.d. per-voxel noise (the
    real PME field's own statistics)? Self-calibrating — the GL render is judged against this same
    noise field's own pure-NumPy nearest/bilinear/triangle references, not against externally
    supplied numbers — with a plausibility gate on those references before any GL rendering runs at
    all. Run with `-s` to see the reported table."""

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    _, _, noise2d = _noise_volume(seed=0)

    # px_per_voxel only depends on the camera/viewport, not on the field, so it can be measured
    # once from a throwaway render before building the NumPy references that need it.
    probe_idx, probe_valid, _ = _noise_volume(seed=1)
    _, px_per_voxel, axis_angle_x, axis_angle_y = _render_noise_volume(
        OrthographicGLViewWidget, probe_idx, probe_valid, "turbo"
    )

    rows = []
    for mode in ("nearest", "bilinear", "triangle"):
        img = _sample_reference(noise2d, px_per_voxel, _NOISE_OUT_SHAPE, mode)
        da, asym = _edge_metric(img, px_per_voxel, axis_angle_x, axis_angle_y)
        rows.append((f"NumPy {mode}", da, asym))

    # Plausibility gate (per the task): nearest/bilinear should sit close together at a modest
    # asymmetry, and the triangle reference must clear this by a wide margin, or the reference
    # implementation/metric itself is suspect and no GL measurement below can be trusted.
    triangle_asymmetry = rows[2][2]
    assert triangle_asymmetry > 10.0, (
        f"NumPy triangle reference asymmetry ({triangle_asymmetry:.2f}) does not clear the "
        "plausibility bar (>10) -- fix the reference/metric before trusting any GL measurement."
    )

    seed = 0
    clean_idx, clean_valid, _ = _noise_volume(seed)
    rng = np.random.default_rng(seed + 100)
    holed_valid = clean_valid & (rng.random(clean_valid.shape) >= 0.10)

    for label, idx, valid in [("GL clean", clean_idx, clean_valid), ("GL holed (10% invalid)", clean_idx, holed_valid)]:
        for colormap_name in ("turbo", "gray"):
            gray, vp, ax, ay = _render_noise_volume(OrthographicGLViewWidget, idx, valid, colormap_name)
            da, asym = _edge_metric(gray, vp, ax, ay)
            rows.append((f"{label} ({colormap_name})", da, asym))

    print(f"\npx_per_voxel={px_per_voxel:.3f}  grid axes {axis_angle_x:.1f}/{axis_angle_y:.1f} deg\n")
    print(f"{'':30s} {'D/A':>10s} {'asymmetry':>10s}")
    for name, da, asym in rows:
        print(f"{name:30s} {da:10.3f} {asym:10.3f}")

    for name, da, asym in rows:
        assert math.isfinite(da) and math.isfinite(asym), name
