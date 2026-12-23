# Volume rendering: deviations from the pyqtgraph default

This document describes why and how LIME deviates from the default behavior of
`pyqtgraph.opengl.GLVolumeItem` for the 3D display of scalar fields (3D PME
view, interface analysis). The aim of the deviations is to reproduce the
display of the legacy application EPOSA (MATLAB, `slice` with
`FaceColor interp`). The associated issue is #5.

Everything that follows concerns exclusively the *display*. The calculated
quantities — local PME, concentrations, proxigrams — are unaffected by it.

The short summary for someone who works with the evaluation results rather
than with the renderer itself is in docs/user_guide.md#volume-3d-rendering.

## 1. Starting point

`GLVolumeItem` draws a volume as a stack of textured quadrilaterals along the
axis that best matches the viewing direction. The 3D texture contains
finished RGBA, and the base class leaves the interpolation between voxels to
the hardware (`GL_LINEAR`). Both properties are wrong for our purpose:

- **Averaging finished RGBA is not the same as averaging the value.**
  A colormap is a curved path through RGB space. The mean of two colors lies
  on the chord between them, not on the path, and thus systematically closer
  to the axis of the color space — the colors desaturate. Measured in a
  concrete case: the mean of the colors at the indices 0 and 255 of the
  colormap *turbo* gives (85, 11, 31), whereas the color at the averaged
  index 128 corresponds to (165, 252, 59).

- **Hardware interpolation is bilinear, EPOSA interpolates in triangles.**
  MATLAB's `slice` with `FaceColor interp` splits every quadrilateral of the
  grid into two triangles and interpolates linearly within each triangle.
  This produces a crease along the diagonal that is visible in the original
  image and absent with bilinear interpolation.

It was also measured how EPOSA proceeds along the stacking axis: `numel(h)`
returns 243 and 127 planes, respectively, for the corresponding number of
voxels, so exactly one plane per voxel, on the voxel centers. **MATLAB does
not interpolate along the stacking axis** and does not resample the field via
`interp3` either. LIME does the same; the interpolation acts exclusively
within the respective slice plane.

## 2. The four changes

### 2.1 Color assignment after the interpolation

The 3D texture no longer contains colors but the scalar value:

| Channel | Content |
|---|---|
| R | normalized index 0–255, premultiplied with the validity |
| G | validity flag, 255 or 0 |
| A | opacity, 0 for invalid voxels |

The colormap exists as a texture of its own (`color_table_rgba`), as a row of
the shape `(1, COLOR_TABLE_SIZE, 4)`. It is uploaded as a 2D texture and not
as a 1D texture, because GLSL ES 3.00 has no `sampler1D`.

The fragment shader interpolates the scalar value and looks up the color only
afterwards. The premultiplication with the validity and the subsequent
division by the filtered validity flag is a normalized convolution — the same
scheme that `analysis/interface.py::smooth_volume` also uses. Without it, voxels
at the edge of the valid region would be pulled toward zero.

The lookup position in the color table is placed on texel centers
(`entry = (scalar * TABLE_MAX + 0.5) / TABLE_SIZE`, with `TABLE_MAX =
COLOR_TABLE_SIZE - 1`), so that the first and last entry are not halved.

**Evidenced by:** a single plane drawn in MATLAB at full opacity with
`colormap(ax, jet(8))`. 97.7 % of the colored pixels lie exactly on one of
the eight palette colors, the median distance is 0. The legacy application
thus interpolates in index space and colors afterwards.

### 2.2 Triangle interpolation instead of bilinear

The shader samples twice — once snapped to the voxel center, once in the
plane — and mixes both with `u_strength`. At `u_strength = 0` the pure
nearest display results, at 1 the full interpolation.

The weights within a cell, with `fu`, `fv` as fractions and the split along
the diagonal (0,0)–(1,1):

```
w00  = 1 - max(fu, fv)          corner (0,0)
w11  = min(fu, fv)              corner (1,1)
woff = |fu - fv|                third corner: (1,0) if fu > fv, else (0,1)
```

Two details that produced errors on the first attempt:

- **`MIN_TRIANGLE_WEIGHT`.** Bilinear weights have a minimum value of 0.25 at
  the cell center; triangle weights tend to zero along the diagonal. The
  discard threshold of 1/255 used before would have discarded valid pixels
  exactly where the crease lies — a seam at the place where a crease belongs.
  Below the threshold the value of the own voxel is therefore fallen back on.

- **Own-voxel gate.** Before anything else the shader checks the validity of
  the own voxel (`ownVoxel.g < 0.5 → discard`). Without it the silhouette
  moves with the interpolation strength, because interpolated edge fragments
  partly survive and partly do not. With the gate the visible area stays
  constant over all 21 slider steps (measured 60 900 px).

**Direction of the diagonal, verified instead of guessed:** in both
applications the dominant edge direction in the rendered image lies on the
bisector of the respective own voxel grid. LIME: 48° with grid axes 2° and
92° (bisector 47°). EPOSA: 56° with grid axes 12° and 100° (bisector 57°).
Both views put y to the right and x downward, so it is the same data
diagonal. The other diagonal would have put the edge on the respective other
bisector, 90° away.

### 2.3 Orthographic projection

`GLViewWidget` projects in perspective with an opening angle of 60°. MATLAB
axes are orthographic by default. For a stack of translucent layers the
difference is not cosmetic: at 125 nm depth and about 275 nm camera distance
the depth range extends from around 213 to 337 nm, so the rearmost layer is
projected about 58 % finer than the foremost. The crease edges of the
individual layers then no longer lie on top of each other and blur.

`OrthographicGLViewWidget` overrides exclusively `projectionMatrix`. Decisive
is to compute the half width at the pivot point and not at the near clip
plane like the base class:

```python
r = dist * math.tan(0.5 * math.radians(fov))
```

Only this way does `distance` remain effective as zoom, and Ctrl-wheel via
`fov` as well. Panning, rotating and wheel zoom do not touch
`projectionMatrix` and are therefore unchanged.

**Effect, measured:** the asymmetry between diagonal and anti-diagonal rises
from 9.0 to 16.5. That is less than originally expected — see section 5 on the
spread of this measured value.

### 2.4 Fixed color range 0 to 1 as the default

No shader change, but the last visible deviation. LIME scaled the colormap
automatically to the minimum and maximum of the data. With PME values between
about 0.55 and 0.79 a narrow range is thereby stretched over the whole scale
and produces roughly four times as much color contrast as EPOSA, which pins
its color axis to 0 to 1.

Measured on the same dataset, PME values calculated back from the color, from
the center of the specimen outward:

| | Center | | | | Edge | Span |
|---|---|---|---|---|---|---|
| EPOSA | 0.745 | 0.773 | 0.784 | 0.761 | 0.725 | 0.06 |
| LIME (automatic) | 0.788 | 0.757 | 0.698 | 0.608 | 0.549 | 0.24 |

The default is now the fixed range 0 to 1, the automatic scaling remains as an
option. Both operating modes make sense: fixed for figures and for comparing
different datasets, automatic for recognizing fine structure within one
dataset.

## 3. Coupling to pyqtgraph internals

The implementation accesses non-public parts in several places. Each of
these places potentially breaks with a pyqtgraph update, and partly silently.

- **`SHADER_CORE`** is imported privately from
  `pyqtgraph.opengl.items.GLVolumeItem`.
- **`getShaderProgram`** is a `@staticmethod` in the base class but is called
  there as `self.getShaderProgram()`; overriding it as an instance method
  therefore works but is not guaranteed. The same method binds the color table
  to unit 1 and sets the uniforms.
- **`_stack_axis()`** reproduces the expression for `ax` from
  `GLVolumeItem.paint`. If the base class deviates from it, LIME stacks along
  a different axis than it draws.
- **`compileProgram(..., validate=False)`** is necessary because PyOpenGL
  validates immediately after linking, that is, before the uniforms are set
  and while `sampler3D` and `sampler2D` both point to unit 0. Since PyOpenGL
  does not clean up the shaders itself when validation is suppressed, they are
  explicitly released via `glDeleteShader`.
- **The half-texel offset** in `drawVolume` (texture coordinates
  `[0.5/N, 1-0.5/N]` over the position range `[0, N]`) is deliberately left
  untouched, see section 4.

## 4. Examined and discarded

These explanations were investigated and refuted. They are recorded here so
that they are not taken up again.

- **Un-nudging the texture coordinates.** The half-texel offset of the base
  class is meant for hardware-side, continuous filtering, while our shader
  computes `floor(v_texcoord * texSize)`. The resulting scale deviation of
  (N−1)/N is real, but a smooth linear rescaling of a continuous coordinate
  and cannot produce a hard edge. The apparent confirmation was a measurement
  artifact, see section 5.

- **`discard` at invalid single voxels.** The assumption that every invalid
  voxel in the interior punches an axis-parallel hole and thereby shifts the
  edge energy from the diagonal to the axes is true but small: 10 % randomly
  invalid voxels lower the asymmetry from 53.5 to 47.3, so by about 11 %.

- **Blurring through the stacking.** The opposite is the case. 60 layers with
  independent noise at 10 % opacity raise the asymmetry from 33.6 to 71.9,
  because the crease edges in every layer lie at the same grid position and
  add up, while the noise averages out.

## 5. Measurement procedures and their pitfalls

Two procedures were developed to check the display against the legacy
application. Both have pitfalls that were expensive.

**Edge-direction asymmetry.** Energy in the annular band around the voxel
period, angular distribution, ratio of the stronger to the weaker diagonal.
Reference values on pure voxel noise: nearest 1.8, bilinear 2.2, pure
triangle 33.6.

- The colormap compresses this measure by about a factor of three, with *jet*
  as with *turbo*: the same ideal triangle render gives 35.6 as a scalar, 35.7
  through grayscale unchanged, 6.9 through turbo with averaging of the RGB
  channels and 10.7 with channel-wise summation of the power spectra.
  Grayscale is not the more correct measurement but a different operating
  point.
- **The spread of the estimator is larger than most of the differences one
  would like to show with it.** Twelve runs of ideal triangle interpolation,
  stacked and colormapped like a real recording, give values between 7.5 and
  20.5 with a median of 14 — a factor of 2.7 from the noise alone. From a
  single measurement no defect may be concluded with this procedure.

**Edge modulation.** Hard voxel edges make the brightness jumps peak
periodically, a continuous interpolation does not. What is measured is the
ratio of maximum to mean of the differences sorted by phase. This measure is
tight — spread below ±0.08 over eight runs — and readable from a single
image. Characteristic curve at 22 px/voxel:

| `u_strength` | 1.00 | 0.95 | 0.90 | 0.85 | 0.80 | 0.00 |
|---|---|---|---|---|---|---|
| Modulation | 1.12 | 1.48 | 1.97 | 2.46 | 2.93 | 12.2 |

The characteristic curve is insensitive to opacity and layer count. Two
conditions must be observed, however:

- **Crop to the volume.** A single hard edge against the background is not
  periodic by itself, but through the phase folding falls into one bin and
  inflates the result. The same render gives 2.43 uncropped and 1.03 cropped.
  The 2.43 read on the characteristic curve as `u_strength ≈ 0.88` — a
  convincing but completely spurious defect finding.
- **Do not measure on scaled images.** A non-integer rescaling, for example
  when assembling a comparison image, produces a beat pattern with hard pixel
  edges. The same recording gave raw a flat curve (median 1.11, maximum 1.27)
  and, after scaling by the factor 1.17, a maximum of 2.15.

Both lessons are also in "Code conventions" of `CONTRIBUTING.md`.

## 6. Safeguards

- `tests/test_gl_volume_shader.py` renders the shipped shader source text on a
  quadrilateral with set texture coordinates and compares against a pure NumPy
  reference of the same triangle weights. Mutation-checked against several
  deliberately wrong variants.
- `tests/test_gl_volume_item.py` renders the real item in a real
  `GLViewWidget`, drawn by `GLVolumeItem.paint`, and reads out the
  framebuffer. Checked are the stacking axis against the axis actually drawn,
  the projection onto voxel centers, the triangle profile along the
  anti-diagonal, and both under perspective as well as orthographic
  projection.
- Regression bound: at maximum interpolation the edge modulation must be below
  1.4, at 0 % about 12. The second value is a blindness check of the
  measurement procedure itself.

## 7. Acceptance

On an alloy dataset in voltage mode: the crystallographic poles and zone lines
appear in position, color and sharpness as in the reference display. On a
chalcogenide specimen the edge modulation curves of both applications are flat — LIME
with median 1.06 and maximum 1.12, EPOSA with 1.19 and 1.38 —, which means
neither of the two shows hard voxel edges.
