"""3D local PME view: `multiplicity_volume` as a semi-transparent volume via
`pyqtgraph.opengl`, plus `multiplicity_profile` as a 1D curve beside it.

Runs the 3D PME kernel (`lime_apt.analysis.pme3d.compute_pme3d`, issue #147: the voxel counts and
PME of `multiplicity_volume`) and `multiplicity_profile` on a `QThread` (see "Code conventions" in
CONTRIBUTING.md); this module only calls those functions and displays their result, no analysis
logic of its own.

"Ions" (issue #82) restricts the volume and the profile to one species or to the unranged ions
(`multiplicity_counts`' `species`, docs/user_guide.md#volume-3d-local-pme); the
species assignment is kept in a `LastResult` like the voxel counts, and both keys hold the
selection. A selection without ions shows a notice (`_on_no_ions`) instead of a volume.

The section "PME histogram" (issue #152, `pme_histogram_panel.py`) shows the histogram of the valid
voxels' values: the very array of the result shown (`MultiplicityVolume.pme_volume` with the result's
`valid` mask), not a second computation; the worker makes the histogram of the bin width in force with
the volume (`voxel_value_histogram`), the panel only a changed bin width.

"Display: 2D" (issue #76) shows the pooled local PME along a projection instead
(`multiplicity_map_counts`, `PmeMapWorker`, the `ProjectionControl` shared with the field view):
an image on equal scales with a color bar and "Color min"/"max" fields of its own, in place of the
3D view, whose color bar leaves the plots beside it meanwhile; the profile then pools per slice of
the map (`multiplicity_map_profile`). Its pixel counts live in the dataset's `ResultCache`,
touched only on the GUI thread: the view looks them up before it starts the worker and stores
what the worker counted when the result arrives.

Voxel size and minimum occupancy (`min_counts`) are user-adjustable; voxels
below the minimum occupancy are `NaN` in `MultiplicityVolume.pme_volume`
(see its docstring) and rendered fully transparent, so a voxel with too few
ions to trust simply does not appear rather than showing a misleading
color. Voxel size also determines how many voxels the grid has — a size
much smaller than the specimen warps the voxel count up as the cube of the
ratio, which can make the computation slow, exhaust memory building the
`numpy.histogramdd` arrays, or exceed the GPU's maximum 3D texture size
outright; `_update_warning` estimates the voxel count from the dataset's
own bounding box (fetched once per dataset by `BoundsWorker`, itself off
the GUI thread since it touches every ion) and warns before that happens.

Opacity, the color scale (turbo/viridis/plasma/inferno/magma) and the color
bar's own draggable level markers are all adjustable, but none of them
recomputes `multiplicity_volume`: `PmeVolumeWorker` stops at a
colormap-index array (`_pme_index`, from `_gl_volume_common.scalar_field_index`),
and the volume item turns that into the actual GPU textures cheaply
enough to redo directly on the GUI thread whenever any of them changes (see
`PmeVolumeView._rebuild_volume_texture` for opacity/color scale and
`_on_levels_changed` for the level markers, which additionally re-runs
`_pme_index` itself — cheap unlike `multiplicity_volume` — since moving
them changes what counts as the normalization range, not just the color
lookup). The color scale is chosen only via the color-scale combo box; the
color bar is a `RangeColorBarItem` on a linear scale limited to 0..1 with a
`ColorLevelsControl` (issue #64): its handles sit exactly at the bounds, each
moves its own bound only, the fields "Color min"/"max" set them by number, a
click moves the nearer bound, and a double-click (or "Reset color range to
auto" in its context menu) goes back to the default range below. Its
colormap-picker popup stays off (`colorMapMenu=False`) so it cannot silently
pick a colormap the combo box doesn't know about (issue #10). See
`_reset_color_bar_levels`.

The color range those reset to (the "auto" range of the color levels) is one of two things, chosen by the
"Fix range to 0-1" checkbox (`_fixed_range_checkbox`, checked by default):
either the fixed `[0, 1]` local PME itself is bounded to, matching the
legacy application (which nails its own color axis to 0-1) and making
figures from different datasets directly comparable at a glance, or this
dataset's own finite PME min/max, which spreads the color scale over
whatever range this dataset actually shows — better for seeing subtle
variation within one dataset, at the cost of that cross-dataset
comparability. Checking the box, like the reset actions above, only
re-normalizes the already-computed result (`_on_fixed_range_toggled`); a
later recompute (`_recompute`) picks the current checkbox state up on its
own by passing it to a fresh `PmeVolumeWorker`, which is where it applies
before `multiplicity_volume`'s result is ever seen by `_pme_index` at all,
the same as the very first computation for a newly loaded dataset.

The rest of the 3D scene matches the legacy application's `plot '3D
Multiplicity'` case (`EPOS/plot.m`, EPOSA, the legacy MATLAB application):
turbo as the default color scale —
the perceptually more uniform analog of the legacy `jet` that users are
already used to — an initial camera direction equivalent to the legacy
`view([1,0,1])` (from the positive x and z axes, see
`_gl_volume_common.GLVolumeScene.reset_camera`), axis labels at the ends of
the axis cross, and an interpolation slider whose 100% end mirrors the
legacy `FaceColor Interp` slice rendering (see `_on_interpolation_changed`
and `AdjustableInterpolationVolumeItem`), and an orthographic (not
perspective) projection matching the legacy application's own, via
`_gl_volume_common.OrthographicGLViewWidget` — see its docstring for why.
`GLViewWidget`'s camera has no separate per-axis scale factor to begin with
(see `GLViewWidget.projectionMatrix`, which `OrthographicGLViewWidget`
overrides but not in a way that changes this), so the legacy `axis equal`
holds automatically here as long as nothing applies non-uniform scaling to
an item — true throughout this view, since voxels are cubic and the volume
and axis transforms use one scale factor for x, y and z alike.

The axis cross, its x/y/z labels and the "Show axes" scale bar are all
owned by `_gl_volume_common.GLVolumeScene` — a `QLabel`/`QFrame`-overlay
workaround for the same `paintGL`/`QPainter` issue documented there (a `QPainter` opened in
`paint()` mid-`paintGL` can draw nothing), shared with `interface_view.py`'s own
3D scene rather than reimplemented here.

The interpolation slider (issue #5) is a continuous blend between
`GLVolumeItem`'s two built-in extremes rather than a choice of one or the
other: GL_NEAREST's hard voxel edges at 0%, GL_LINEAR's often too-aggressive
smoothing at 100%, and both mixed per-fragment at everything in between.
`GLVolumeItem` has no hook for that — its fragment shader always samples the
texture exactly once, and its only variable is the texture's own min/mag
filter (`smooth`), which is binary and applies before the shader ever runs.
`_gl_volume_common.AdjustableInterpolationVolumeItem` replaces the shader
instead — see its docstring for the sampling trick and why the blend
strength is compiled into the shader as a constant instead of a uniform.
That replacement shader is also what keeps the color scale faithful: it
interpolates the local PME value and looks the color up afterwards, the way
the legacy application does, rather than interpolating finished colors (see
`_gl_volume_common`'s module docstring). Within a slice that interpolation
is piecewise linear over triangles, as in the legacy application — each
square of four neighboring voxels is split along a diagonal — not bilinear;
across slices there is none, since the legacy application's planes lie
exactly on the voxel centers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.depth import DepthDirection, depth_direction, profile_over_depth
from lime_apt.analysis.multiplicity import (
    MultiplicityMap,
    MultiplicityMapCounts,
    MultiplicityProfile,
    MultiplicityVolume,
    VoxelHistogram,
    molecular_ion_counts,
    molecular_ion_map_counts,
    multiplicity_map_counts,
    multiplicity_map_from_counts,
    multiplicity_map_profile,
    multiplicity_profile,
    multiplicity_volume_from_counts,
    voxel_value_histogram,
)
from lime_apt.analysis.pme3d import (
    DEFAULT_MIN_OCCUPANCY,
    DEFAULT_VOXEL_SIZE,
    Pme3dParams,
    compute_pme3d,
    ion_type_from_species_index,
    pme3d_from_counts,
    positions_from_columns,
    species_mask_from_indices,
)
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._color_levels_common import (
    LINEAR,
    ColorLevelsControl,
    RangeColorBarItem,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import (
    COLORMAPS,
    DEFAULT_COLORMAP,
    GL_VIEW_MIN_WIDTH,
    LARGE_VOLUME_AXIS_VOXELS,
    LARGE_VOLUME_VOXELS,
    AdjustableInterpolationVolumeItem,
    BoundsWorker,
    GLViewHolder,
    GLVolumeScene,
    OrthographicGLViewWidget,
    get_colormap,
    percent_spin_box,
    rgba_from_index,
    scalar_field_index,
    sync_percent_controls,
    voxel_grid_shape,
)
from lime_apt.app._layout_metrics import page_layout, panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_common import (
    ZOOM_TIP,
    DepthAxisItem,
    add_map_hint,
    map_hint_text,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    set_depth_axis_label,
    set_map_hint,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import (
    EXPORT_TEXT_ROLE,
    control_parameters,
    register_gl_plot,
    register_plot,
)
from lime_apt.app._projection_control import EXPLANATION as PROJECTION_EXPLANATION
from lime_apt.app._projection_control import ProjectionControl
from lime_apt.app._restart_run import RestartOnChangeMixin
from lime_apt.app._result_cache import (
    IdentityKey,
    LastResult,
    compact_species,
    result_cache_of,
    species_assignment_key,
)
from lime_apt.app._settings_group import (
    Part,
    SettingsPanel,
    differs,
    parts,
    setting_part,
)
from lime_apt.app._splitter_common import PLACEHOLDER_SIZE, track_layout, was_laid_out
from lime_apt.app._tooltips import show_tooltip
from lime_apt.app._view_settings import ViewSettings
from lime_apt.app.pme_histogram_panel import PmeHistogramPanel
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import SIDE, Projection
from lime_apt.io.rrng import assign_species

DEFAULT_BIN_SIZE = DEFAULT_VOXEL_SIZE  # the 3D PME kernel's defaults (`Pme3dParams`)

# The display (issue #76): the 3D volume (the default) or the 2D map of a projection.
DISPLAY_3D = "3d"
DISPLAY_2D = "2d"
# The profile axis of the 2D map: 0 horizontal, 1 vertical (z in a side view).
DEFAULT_MAP_AXIS = 1
# The split between image and plots per display, as long as none has been dragged: the 2D map and
# the profile half and half; in 3D the split Qt gives from the stretch factors (the image about a
# quarter of the width: 334 of 1273 px measured at a 1300 px view), and that proportion where the
# view started in 2D and so never had it. Each display keeps the split it was dragged to
# (`display_splits`).
DEFAULT_SPLIT = {DISPLAY_2D: (1, 1), DISPLAY_3D: (1, 3)}

# The ions the PME is computed for (issue #82): the item data of the "Ions" combo, a species by
# its name (as in the export parameters).
# The quantity of the voxels (issue #122): the local PME, or PMI, the probability of molecular ions
# (the Composition tab's PMI of the ions in a voxel). The item data of the "Quantity" combo.
QUANTITY_PME = "pme"
QUANTITY_PMI = "pmi"
ALL_IONS = "all"
UNRANGED = "unranged"
_SPECIES_PREFIX = "species:"
DEFAULT_MIN_COUNTS = DEFAULT_MIN_OCCUPANCY
HISTOGRAM_NEEDS_3D = "The histogram is of the voxels of the 3D volume: choose Display 3D."
DEFAULT_AXIS = 2  # z
Z_AXIS = 2  # the profile along it is drawn over the depth (`lime_apt.analysis.depth`)

_AXIS_ITEMS = [("x", 0), ("y", 1), ("z", 2)]

# Volume rendering composites voxels front-to-back along the view ray ("over"
# blending): after N slices of equal per-voxel alpha a, the accumulated
# opacity is 1-(1-a)^N, not a. A value that looks nicely translucent for a
# handful of voxels therefore looks solid for the hundred-plus a typical
# bounding box is voxels deep at the default bin size — a *fixed* alpha
# cannot look right at every depth. DEFAULT_OPACITY_PERCENT (out of the
# slider's 1-100 range, i.e. alpha 26/255) is picked low enough that a path
# of about half a dozen voxels — solving 1-(1-a)^6=0.5 for a — comes out
# half transparent; deeper volumes still read as solid, which is what the
# slider is for.
DEFAULT_OPACITY_PERCENT = 10

# Matches the legacy application, which always renders its cutting planes
# with FaceColor Interp — never the raw, un-interpolated voxel grid — see
# AdjustableInterpolationVolumeItem and the "Interpolation" tooltip below.
# 100% smooths the display, hiding the actual voxel resolution; the slider
# can still be pulled to 0% to see the raw voxel grid.
DEFAULT_INTERPOLATION_PERCENT = 100

# Backward-compatible aliases: existing tests import these three by their
# old, PME-specific names from this module; the implementations now live in
# `_gl_volume_common` (shared with `interface_view.py`), since none of the
# three actually compute anything specific to PME.
_pme_index = scalar_field_index
_rgba_from_index = rgba_from_index
_voxel_grid_shape = voxel_grid_shape


@dataclass
class _PmeVolumeResult:
    """`idx`/`valid`/`lo`/`hi` are `_pme_index(volume.pme_volume)`'s output at whatever `lo`/`hi` currently apply.

    `volume` is kept around (not just its derived `idx`) so that
    `PmeVolumeView._on_levels_changed` can call `_pme_index` again with new
    `lo`/`hi` — the color bar's current levels — without recomputing
    `multiplicity_volume` itself (issue #10); `idx`/`lo`/`hi` are then
    overwritten in place with that call's result.
    """

    volume: MultiplicityVolume
    idx: np.ndarray
    valid: np.ndarray
    lo: float
    hi: float
    profile: MultiplicityProfile
    depth_direction: DepthDirection | None = None  # for a profile along z: which way z points
    quantity: str = QUANTITY_PME  # what `volume.pme_volume` holds: the PME or the PMI (issue #122)
    histogram: VoxelHistogram | None = None  # of `volume.pme_volume[valid]`, at the bin width the worker was given (issue #152)
    fixed_range: bool = True  # "Fix range to 0-1" as the worker computed `lo`/`hi` with (issue #157)


class PmeVolumeWorker(CancellableBusyThread):
    """Computes a `MultiplicityVolume`, its colormap index and a `MultiplicityProfile` off the GUI thread.

    Stops short of building the GPU textures themselves — that's
    `AdjustableInterpolationVolumeItem`, cheap enough to redo on the GUI
    thread whenever opacity or the colormap changes (see
    `PmeVolumeView._rebuild_volume_texture`), so it isn't worth another
    background round-trip and, more importantly, would otherwise apply
    whatever colormap/opacity were selected when the worker *started*
    rather than whatever the user has selected by the time it *finishes*.

    The PME is the 3D PME kernel's (`lime_apt.analysis.pme3d`, issue #147): `compute_pme3d` counts
    the voxels, `pme3d_from_counts` finishes counts kept from before. The voxel counts come from
    `volume_cache`, the view's `LastResult`, when it holds them under `volume_key`
    (`PmeVolumeView._volume_key`: dataset, range file, voxel size -- all they depend on), and are
    counted and stored there otherwise (issue #68): another minimum occupancy or profile axis does
    not count the ions again.

    `request_cancel()` stops the counting before its next block (`cancelled` is emitted instead of a
    result); a computation canceled at any point emits no result and stores no counts
    (`_restart_run`).

    `species` restricts the PME to the ions of those species indices (issue #82; -1 the unranged
    ions; None: all ions, the computation without a selection), passed to the kernel as `ion_type`
    and `species_mask` (`ion_type_from_species_index`, `species_mask_from_indices`). Their assignment
    (`assign_species` of `m_n` over `ranges`) comes from `species_cache`, the view's `LastResult`,
    under `species_key` when it holds it, and is assigned and stored there otherwise: another
    selection, voxel size or minimum occupancy does not assign the species again. A selection
    without a single ion emits `no_ions` instead of a result.

    `quantity` PMI (issue #122) counts `molecular_ion_counts` instead: the ranged ions and those of
    a molecular species per voxel, from the species assignment of `m_n` over `ranges` (cached like
    that of a selection; `species` is not used). Without a ranged ion it emits `no_ions`.
    """

    finished_result = Signal(object)  # _PmeVolumeResult
    failed = Signal(str)
    no_ions = Signal()

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        mult: np.ndarray,
        bin_size: float,
        min_counts: int,
        axis: int,
        fixed_range: bool = True,
        parent=None,
        *,
        volume_cache: LastResult | None = None,
        volume_key=None,
        species: tuple[int, ...] | None = None,
        m_n: np.ndarray | None = None,
        ranges=None,
        species_cache: LastResult | None = None,
        species_key=None,
        quantity: str = QUANTITY_PME,
        histogram_bin_width: float | None = None,
    ) -> None:
        super().__init__(parent)
        self._quantity = quantity
        self._histogram_bin_width = histogram_bin_width
        self._volume_cache = volume_cache
        self._volume_key = volume_key
        self._x = x
        self._y = y
        self._z = z
        self._mult = mult
        self._bin_size = bin_size
        self._min_counts = min_counts
        self._axis = axis
        self._fixed_range = fixed_range
        self._species = species
        self._m_n = m_n
        self._ranges = ranges
        self._species_cache = species_cache
        self._species_key = species_key

    def _species_index(self) -> np.ndarray:
        cache = self._species_cache
        species_index = cache.get(self._species_key) if cache is not None else None
        if species_index is None:
            species_index = compact_species(
                assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=self.cancel_event),
                len(self._ranges.species_names),
            )
            if cache is not None:
                cache.put(self._species_key, species_index)
        return species_index

    def _pme_counts(self, counts):
        """The kernel's result for the PME: counted (`compute_pme3d`), or from `counts` kept from
        before (`pme3d_from_counts`)."""
        params = Pme3dParams(voxel_size=self._bin_size, min_occupancy=self._min_counts)
        species_mask = None if self._species is None else species_mask_from_indices(self._species)
        if counts is not None:
            return pme3d_from_counts(counts, params, species_mask)
        ion_type = None
        if species_mask is not None:
            ion_type = ion_type_from_species_index(self._species_index(), len(self._ranges.species_names))
        positions = positions_from_columns(self._x, self._y, self._z)
        return compute_pme3d(positions, self._mult, ion_type, species_mask, params, cancel=self.cancel_event)

    def run(self) -> None:
        cache = self._volume_cache
        try:
            counts = cache.get(self._volume_key) if cache is not None else None
            counted = counts is None
            pme = None
            if counted and self._quantity == QUANTITY_PMI:
                counts = molecular_ion_counts(
                    self._x, self._y, self._z, self._species_index(), self._ranges.n_atoms, self._bin_size,
                    cancel=self.cancel_event,
                )
            elif self._quantity != QUANTITY_PMI:
                pme = self._pme_counts(counts)
                counts = pme.counts()
            if not counts.count_volume.any():  # a selection without ions: nothing to show
                if self.cancel_event.is_set():
                    self.cancelled.emit()
                    return
                if counted and cache is not None:
                    cache.put(self._volume_key, counts)
                self.no_ions.emit()
                return
            volume = multiplicity_volume_from_counts(counts, self._min_counts) if pme is None else pme.volume()
            lo, hi = (0.0, 1.0) if self._fixed_range else (None, None)
            idx, valid, lo, hi = _pme_index(volume.pme_volume, lo, hi)
            profile = multiplicity_profile(volume, self._axis)
            direction = depth_direction(self._z) if self._axis == Z_AXIS else None
            # The histogram of the voxel values (issue #152) is of this very array and mask; made here, off the
            # GUI thread, so that a volume of millions of voxels does not hold the window up when it arrives.
            histogram = (
                None
                if self._histogram_bin_width is None
                else voxel_value_histogram(volume.pme_volume, self._histogram_bin_width, valid)
            )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():  # asked to stop after the last block: nothing is kept
            self.cancelled.emit()
            return
        if counted and cache is not None:
            cache.put(self._volume_key, counts)
        self.finished_result.emit(
            _PmeVolumeResult(volume, idx, valid, lo, hi, profile, direction, self._quantity, histogram, self._fixed_range)
        )


@dataclass
class _PmeMapResult:
    """The 2D map of local PME (issues #72, #76): the pooled map, its pixel counts (stored by the
    view in the dataset's `ResultCache` under its worker's `key`, on the GUI thread), the pooled
    profile along `axis` (0 horizontal, 1 vertical) and, for a profile along z, which way z points."""

    the_map: MultiplicityMap
    counts: MultiplicityMapCounts
    profile: MultiplicityProfile
    axis: int
    lo: float | None
    hi: float | None
    depth_direction: DepthDirection | None = None
    quantity: str = QUANTITY_PME
    fixed_range: bool = True  # "Fix range to 0-1" as the worker computed `lo`/`hi` with (issue #157)


class PmeMapWorker(CancellableBusyThread):
    """Computes the 2D map of local PME along a projection off the GUI thread (issues #72, #76):
    `multiplicity_map_counts` -- or, given `counts` (from the dataset's `ResultCache`, which only
    the GUI thread touches), nothing --, then `multiplicity_map_from_counts` and the pooled profile.
    The species assignment of a selection comes from `species_cache` as for `PmeVolumeWorker`. A
    cancel stops the counting before its next block; nothing is emitted then. A selection without
    a single ion emits `no_ions`."""

    finished_result = Signal(object)  # _PmeMapResult
    failed = Signal(str)
    no_ions = Signal()

    def __init__(
        self, x, y, z, mult, bin_size: float, min_counts: int, projection: Projection, axis: int,
        fixed_range: bool, key: tuple, parent=None, *, counts: MultiplicityMapCounts | None = None,
        species: tuple[int, ...] | None = None, m_n=None, ranges=None, species_cache: LastResult | None = None,
        species_key=None, quantity: str = QUANTITY_PME,
    ) -> None:  # fmt: skip
        super().__init__(parent)
        self._quantity = quantity
        self._x, self._y, self._z, self._mult = x, y, z, mult
        self._bin_size = bin_size
        self._min_counts = min_counts
        self._projection = projection
        self._axis = axis
        self._fixed_range = fixed_range
        self.key = key  # of the counts in the dataset's ResultCache
        self.counts = counts
        self._species = species
        self._m_n = m_n
        self._ranges = ranges
        self._species_cache = species_cache
        self._species_key = species_key

    def _species_index(self) -> np.ndarray:
        cache = self._species_cache
        species_index = cache.get(self._species_key) if cache is not None else None
        if species_index is None:
            species_index = compact_species(
                assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=self.cancel_event),
                len(self._ranges.species_names),
            )
            if cache is not None:
                cache.put(self._species_key, species_index)
        return species_index

    def run(self) -> None:
        try:
            counts = self.counts
            if counts is None and self._quantity == QUANTITY_PMI:
                counts = molecular_ion_map_counts(
                    self._x, self._y, self._z, self._species_index(), self._ranges.n_atoms, self._bin_size,
                    self._projection, cancel=self.cancel_event,
                )
            elif counts is None:
                selection = {}
                if self._species is not None:
                    selection = {"species_index": self._species_index(), "species": self._species}
                counts = multiplicity_map_counts(
                    self._x, self._y, self._z, self._mult, self._bin_size, self._projection,
                    cancel=self.cancel_event, **selection,
                )  # fmt: skip
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            if not counts.count_map.any():
                self.counts = counts
                self.no_ions.emit()
                return
            the_map = multiplicity_map_from_counts(counts, self._min_counts)
            profile = multiplicity_map_profile(counts, self._axis, self._min_counts)
            vertical_z = self._projection.view == SIDE and self._axis == 1
            direction = depth_direction(self._z) if vertical_z else None
            lo, hi = (0.0, 1.0) if self._fixed_range else _finite_range(the_map.pme_map)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit(
            _PmeMapResult(the_map, counts, profile, self._axis, lo, hi, direction, self._quantity, self._fixed_range)
        )


def _fraction_column(quantity: str) -> str:
    """The name of the value column of the map and the profile in a data export: a fraction, 0-1."""
    return "PMI fraction" if quantity == QUANTITY_PMI else "PME fraction"


def _finite_range(values: np.ndarray) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    return (float(finite.min()), float(finite.max())) if finite.size else (None, None)


class PmeVolumeView(ComputeWhenShownMixin, RestartOnChangeMixin, QWidget):
    """3D local-PME volume for one dataset: rotatable/zoomable `GLVolumeItem`, color scale, and a 1D profile.

    Voxel size and minimum occupancy control `multiplicity_volume`; the
    profile axis controls `multiplicity_profile` on the same volume. A
    warning appears above the plots if the chosen voxel size would build a
    very large voxel grid (see `LARGE_VOLUME_VOXELS`). Opacity, the color
    scale and the color bar's own draggable level markers only restyle the
    cached result (`_rebuild_volume_texture`, `_on_levels_changed`) and never
    trigger any of the above. The controls stay usable while the volume is computed: a change
    cancels the computation and starts it again with the new values, and the status bar offers
    Cancel (`_restart_run`).
    """

    EXPORT_VIEW_TITLE = "3D volume"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_restart_run()

        self._dataset = None
        self._bounds: tuple[float, float, float, float, float, float] | None = None
        self._bounds_worker: BoundsWorker | None = None
        self._worker: PmeVolumeWorker | None = None
        self._last_result: _PmeVolumeResult | None = None
        # The voxel counts of the last computation (issue #68): minimum occupancy and profile
        # axis do not count the ions again (`PmeVolumeWorker`, `_volume_key`).
        self._volume_cache = LastResult()
        # The species assignment for a selection of ions (issue #82): another selection does not
        # assign the species again (`PmeVolumeWorker`, `_species_key`).
        self._species_cache = LastResult()
        self._profile_axis = DEFAULT_AXIS  # the axis the result on show was computed along
        # Guards against a feedback loop between this view and the color
        # bar's own sigLevelsChanged: _rebuild_volume_texture calls
        # setLevels to sync the bar to a freshly computed result, and
        # _on_levels_changed must not treat that as a fresh user drag and
        # recompute all over again. See both methods.
        self._updating_color_bar_levels = False

        self._quantity_combo = QComboBox()
        self._quantity_combo.addItem("PME", userData=QUANTITY_PME)
        self._quantity_combo.addItem("PMI", userData=QUANTITY_PMI)
        self._quantity_combo.currentIndexChanged.connect(self._on_quantity_changed)

        self._ions_combo = QComboBox()
        self._ions_combo.addItem("All ions", userData=ALL_IONS)
        self._ions_combo.setToolTip(
            "Which ions the local PME is computed for. \"All ions\": every ion. A species: the "
            "fraction of that species' ions in a voxel that lie in a multiple event, each ion "
            "counting with the size of its whole event, whatever the other ions of the event are. "
            "\"Unranged\": the same for the ions in no range of the range file -- including those "
            "of a species deselected in the species list. Ions in ranges of several species "
            "(ambiguous) count under \"All ions\" only. The minimum occupancy then counts the "
            "selected ions of a voxel. The voxel grid stays that of all ions. Needs a range file."
        )
        self._ions_combo.currentIndexChanged.connect(self._on_ions_changed)
        self._ions_tooltip = self._ions_combo.toolTip()
        self._update_quantity_tooltips()

        self._bin_size_spin = DoubleSpinBox()
        self._bin_size_spin.setDecimals(2)
        self._bin_size_spin.setRange(0.05, 1000.0)
        self._bin_size_spin.setSingleStep(0.5)
        self._bin_size_spin.setValue(DEFAULT_BIN_SIZE)
        self._bin_size_spin.setSuffix(" nm")
        self._bin_size_spin.setToolTip("Edge length of the cubic voxels the volume is divided into.")
        self._bin_size_spin.setKeyboardTracking(False)
        self._bin_size_spin.valueChanged.connect(self._update_warning)
        self._bin_size_spin.valueChanged.connect(self._recompute)

        self._min_counts_spin = SpinBox()
        self._min_counts_spin.setRange(1, 1_000_000)
        self._min_counts_spin.setSuffix(" ions")
        self._min_counts_spin.setValue(DEFAULT_MIN_COUNTS)
        self._min_counts_spin.setToolTip(
            "Minimum ion count a voxel needs to be colored at all; voxels below it are transparent."
        )
        self._min_counts_spin.setKeyboardTracking(False)
        self._min_counts_spin.valueChanged.connect(self._recompute)

        self._axis_combo = QComboBox()
        for label, axis in _AXIS_ITEMS:
            self._axis_combo.addItem(label, userData=axis)
        self._axis_combo.setCurrentIndex(DEFAULT_AXIS)
        self._axis_combo.setToolTip("Axis the 1D profile is shown along, averaged over the other two.")
        self._axis_combo.currentIndexChanged.connect(self._recompute)

        # 3D volume or 2D map (issue #76); the map's projection with the controls of the field view.
        self._last_map: _PmeMapResult | None = None
        self._map_hover: tuple[int, int] | None = None
        self._controls_enabled = True
        self._display_combo = QComboBox(self)
        self._display_combo.addItem("3D", userData=DISPLAY_3D)
        self._display_combo.addItem("2D", userData=DISPLAY_2D)
        self._display_combo.setToolTip(
            "3D: the local PME of every voxel as a volume. 2D: the local PME projected along the "
            "direction set by \"View\" -- per pixel the selected ions of multiple events over all "
            "selected ions, both summed along the line of sight (pooled, not a mean of voxel PMEs). "
            "Pixel size = voxel size; the minimum occupancy counts the summed ions of a pixel."
        )
        self._display_combo.currentIndexChanged.connect(self._on_display_changed)
        self._projection = ProjectionControl(self)
        self._projection.changed.connect(self._on_projection_changed)
        self._map_axis_combo = QComboBox(self)
        self._map_axis_combo.addItem("horizontal", userData=0)
        self._map_axis_combo.addItem("vertical", userData=1)
        self._map_axis_combo.setCurrentIndex(DEFAULT_MAP_AXIS)
        self._map_axis_combo.setToolTip(
            "Axis of the 2D map the profile runs along. Each point is the pooled PME of a slice "
            "across it: its selected ions of multiple events over all its selected ions, summed over "
            "the other axis; the minimum occupancy applies to the slice's sum. The 3D profile averages "
            "voxel PMEs instead (every filled voxel counting the same), so the two differ where the "
            "PME varies with the occupancy, e.g. at the edge of the specimen."
        )
        self._map_axis_combo.currentIndexChanged.connect(self._recompute)
        self._update_map_axis_items()
        # both profile axis combos behind one caption, only the one of the display shown
        self._axis_box = QWidget(self)
        axis_layout = QHBoxLayout(self._axis_box)
        axis_layout.setContentsMargins(0, 0, 0, 0)
        axis_layout.addWidget(self._axis_combo)
        axis_layout.addWidget(self._map_axis_combo)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(1, 100)
        self._opacity_slider.setValue(DEFAULT_OPACITY_PERCENT)
        self._opacity_slider.setFixedWidth(100)
        self._opacity_slider.setToolTip(
            "Opacity of each visible voxel. Volume rendering accumulates opacity along the "
            "view ray, so a deep volume looks solid well below 100% — this does not "
            "recompute anything, just redraws the existing result."
        )
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)

        self._opacity_spin = percent_spin_box(DEFAULT_OPACITY_PERCENT, minimum=1)
        self._opacity_spin.setToolTip(self._opacity_slider.toolTip())
        self._opacity_spin.valueChanged.connect(self._on_opacity_changed)

        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems(COLORMAPS)
        self._colormap_combo.setCurrentText(DEFAULT_COLORMAP)
        self._colormap_combo.setToolTip(
            "Color scale for both the color bar and the volume; does not recompute anything."
        )
        self._colormap_combo.currentTextChanged.connect(self._on_colormap_changed)

        # "Fix range to 0-1" is a choice per quantity: the PME is bounded to 0-1 and is fixed there by
        # default, the PMI usually lies near 1, where 0-1 shows little contrast, so it starts automatic.
        # The checkbox shows the choice of the quantity shown (`_sync_fixed_range_checkbox`).
        self._fixed_by_quantity = {QUANTITY_PME: True, QUANTITY_PMI: False}
        self._fixed_range_checkbox = QCheckBox("Fix range to 0–1")
        self._fixed_range_checkbox.setChecked(True)
        self._fixed_range_checkbox.setToolTip(
            "Chosen separately for the PME (checked by default) and the PMI (unchecked by default: the PMI "
            "usually lies near 1, where 0-1 shows little contrast); the box shows the choice of the "
            "quantity shown.\n\n"
            "Color range 0-1 (checked) makes local PME "
            "figures from different datasets directly comparable by eye; unchecked, the "
            "range instead auto-scales to this dataset's own PME min/max, which can make "
            "subtle variation within one dataset easier to see at the cost of that "
            "comparability. Either way, the color bar's own level markers can still be "
            "dragged afterward, and double-clicking it (or its \"Reset color range to "
            "auto\" menu entry) resets to whichever of the two this checkbox currently "
            "selects, not always to the data's own range."
        )
        self._fixed_range_checkbox.toggled.connect(self._on_fixed_range_toggled)

        self._interpolation_slider = QSlider(Qt.Orientation.Horizontal)
        self._interpolation_slider.setRange(0, 100)
        self._interpolation_slider.setValue(DEFAULT_INTERPOLATION_PERCENT)
        self._interpolation_slider.setFixedWidth(100)
        self._interpolation_slider.setToolTip(
            "Blend between sharp voxel boundaries (0%) and full interpolation between "
            "neighboring voxels (100%): hard edges alone often look too "
            "blocky and full interpolation alone often too smooth, so this lets the render "
            "sit anywhere in between. 100% matches the legacy application's slice rendering "
            "(it draws the volume's cutting planes with FaceColor Interp), which users may "
            "already be used to. What is interpolated is the local PME value, with its color "
            "looked up only afterwards — interpolating the colors instead would wash out the "
            "saturation — and only within each drawn slice, never between two of them, since "
            "the legacy application's planes lie exactly on the voxel centers. Within a slice "
            "every square of four neighboring voxels is split along a diagonal into two "
            "triangles and interpolated linearly over each, as in the legacy application, so "
            "a faint diagonal facet pattern that follows the voxel grid is expected here, "
            "not a rendering artifact. Voxels below "
            "\"Minimum occupancy\" are left out of the average entirely rather than counted "
            "as a value of zero, so a voxel at the edge of the specimen keeps a meaningful "
            "color instead of being dragged toward the bottom of the color scale. Affects "
            "only how the volume is drawn, never the underlying data or the voxel values "
            "themselves — moving it does not recompute anything."
        )
        self._interpolation_slider.valueChanged.connect(self._on_interpolation_changed)

        self._interpolation_spin = percent_spin_box(DEFAULT_INTERPOLATION_PERCENT)
        self._interpolation_spin.setToolTip(self._interpolation_slider.toolTip())
        self._interpolation_spin.valueChanged.connect(self._on_interpolation_changed)

        self._show_axes_checkbox = QCheckBox("Show axes")
        self._show_axes_checkbox.setChecked(True)
        self._show_axes_checkbox.setToolTip(
            "Hide the axis cross and its x/y/z labels, showing a scale bar instead — "
            "for a publication figure, where a full coordinate frame is usually "
            "unwanted but a sense of scale still is. The scale bar's length in "
            "nanometers is chosen from the volume's own extent and its length on "
            "screen tracks rotation and zoom, so it stays accurate."
        )
        self._show_axes_checkbox.toggled.connect(self._on_show_axes_toggled)

        self._grid_checkbox = QCheckBox("Grid")
        self._grid_checkbox.setChecked(False)
        self._grid_checkbox.setToolTip(
            "Gray lines on the three back faces of the volume's bounding box, which follow the "
            "camera as it turns. Spaced by a round length chosen from the volume's size -- the "
            "length the scale bar shows when it is on. The sample hides the lines where it lies in "
            "front of them; they are in the export, thinner than the axes."
        )
        self._grid_checkbox.toggled.connect(self._on_grid_toggled)

        self._reset_view_button = QPushButton("Reset view")
        self._reset_view_button.setToolTip(
            "Reset the 3D camera (rotation, pan and zoom) to its initial framing of the "
            "dataset — unlike the color bar's own \"reset\" (see its tooltip), there is no "
            "mouse gesture that does this, since dragging/scrolling in the 3D view always "
            "rotates, pans or zooms rather than resetting."
        )
        self._reset_view_button.clicked.connect(self._reset_camera_view)

        # The histogram of the voxel values (issue #152): a collapsible section below the plots.
        self._histogram_panel = PmeHistogramPanel(type(self).__name__, self)

        # The settings changed most often stay in one row; the others sit in collapsible groups below
        # it (issue #113, `_settings_group`), closed until opened. The panel is made at the end, after
        # the color fields have joined the rows.
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Quantity:"))
        controls.addWidget(self._quantity_combo)
        controls.addWidget(QLabel("Ions:"))
        controls.addWidget(self._ions_combo)
        controls.addWidget(QLabel("Display:"))
        controls.addWidget(self._display_combo)
        controls.addWidget(QLabel("Voxel size:"))
        controls.addWidget(self._bin_size_spin)
        controls.addWidget(QLabel("Minimum occupancy:"))
        controls.addWidget(self._min_counts_spin)
        controls.addWidget(self._reset_view_button)
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color scale:"))
        color_row.addWidget(self._colormap_combo)
        color_row.addWidget(self._fixed_range_checkbox)
        render_row = QHBoxLayout()
        render_row.addWidget(QLabel("Opacity:"))
        render_row.addWidget(self._opacity_slider)
        render_row.addWidget(self._opacity_spin)
        render_row.addWidget(QLabel("Interpolation:"))
        render_row.addWidget(self._interpolation_slider)
        render_row.addWidget(self._interpolation_spin)
        render_row.addWidget(self._show_axes_checkbox)
        render_row.addWidget(self._grid_checkbox)
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Profile axis:"))
        profile_row.addWidget(self._axis_box)
        self._projection.add_to(profile_row)

        # Remembered across sessions (`_view_settings`): every setting of the row, the quantity (PME or PMI,
        # issue #122) included; the class name and the other keys are those of the former 3D PME tab, so
        # what it stored stays valid. Not the camera,
        # the color range or the ion selection, which depends on the dataset's range file: every
        # dataset starts with "All ions" (`_populate_ions_combo`).
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("quantity", self._quantity_combo), ("voxel_size", self._bin_size_spin), ("min_occupancy", self._min_counts_spin),
            ("profile_axis", self._axis_combo), ("opacity", self._opacity_spin),
            ("colormap", self._colormap_combo),
            ("interpolation", self._interpolation_spin), ("show_axes", self._show_axes_checkbox),
            ("grid", self._grid_checkbox), ("display", self._display_combo),
            ("profile_axis_2d", self._map_axis_combo),
            ("histogram_bin_width", self._histogram_panel.bin_width_spin()),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        for quantity, key in ((QUANTITY_PME, "fix_range"), (QUANTITY_PMI, "fix_range_pmi")):
            self._register_fixed_range(quantity, key)
        self._projection.register(self._view_settings)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation(
            "Local PME or PMI on a 3D voxel grid, with a 1D profile along the chosen axis.",
            "The voxels show one of two quantities, chosen by \"Quantity\". PME, the probability of "
            "multiple events: the fraction of ions with multiplicity > 1 in the voxel (the default). "
            "PMI, the probability of molecular ions: of the ranged ions in the voxel, the fraction whose "
            "species is molecular (more than one atom) -- the Composition tab's PMI, restricted to the "
            "ions of the voxel, so the voxels add up to its value for the whole tip. Unranged ions and "
            "ions in ranges of several species are in neither the numerator nor the denominator, so the "
            "PMI needs a range file (without one \"Quantity\" is grayed out and the PME shown), and "
            "\"Ions\" does not apply to it. The minimum occupancy then counts the ranged ions of a "
            "voxel, a voxel with fewer is transparent. Grid, minimum occupancy, smoothing, 3D and 2D "
            "display, color bar and export work the same for both; the numbers are counts of ions, not "
            "corrected for the detection efficiency of the instrument.\n\n"
            "Local PME (probability of multiple events, the fraction of ions with "
            "multiplicity > 1) on a grid of cubic voxels. Drag to rotate, right-drag to pan, "
            "scroll to zoom. Voxels with fewer ions than the minimum occupancy are "
            "shown fully transparent rather than colored, since their PME "
            "estimate is unreliable. Opacity and color scale only restyle the "
            "current result. Interpolation smooths the display and hides the "
            "actual voxel resolution — set it to 0% to see the raw voxel grid. "
            "The panel on the right averages the same "
            "quantity over the two axes other than the one chosen, into a 1D "
            "profile. \"Ions\" restricts both to one species or to the unranged "
            "ions: the PME is then the fraction of the selected ions that lie in "
            "a multiple event, with the size of their whole event. The minimum occupancy then counts "
            "the selected ions, so a rare species leaves many voxels empty. "
            "Ambiguous ions (in ranges of several species) are neither unranged "
            "nor of a species; a deselected species' ions are unranged.\n\n"
            "Display 2D shows the local PME projected onto a plane instead: per pixel (of the voxel "
            "size) the selected ions of multiple events over all selected ions, both summed along the "
            "line of sight -- the pooled PME of every ion behind that pixel, not a mean of voxel PMEs. "
            "The minimum occupancy counts those summed ions. Top (x–y) and the side views at 0° and 90° "
            "hold exactly the ions of the voxel columns behind each pixel. The profile then follows the "
            "map: the pooled PME of each slice across the chosen axis of the map, with the minimum "
            "occupancy on the slice's sum. That is not the 3D profile, which averages the voxel PMEs "
            "unweighted: there a sparsely filled voxel at the specimen's edge counts as much as a full "
            "one, so the two profiles differ where the PME changes with the occupancy. The field view "
            "has the same projection controls; its top and side maps of the same pixel size share "
            "these pixels.\n\n"
            "The section \"PME histogram\" below the plots (closed at first) counts the valid voxels of the 3D "
            "volume by their value: x is the PME (or PMI) from 0 to 1, y the number of voxels per bin. Valid "
            "voxels are those that meet the minimum occupancy, the others have no value and are left out; each "
            "counts once, whatever its number of ions. The values are exactly those the volume shows, from the "
            "same result, and the line under the plot gives their number, mean and median. One narrow peak "
            "means a uniform specimen, several peaks regions of different behavior. It is empty in the 2D "
            "display. The distribution over ions is the Multiplicity tab's.\n\n" + PROJECTION_EXPLANATION
        )
        self._explanation_label.set_code_reference("3D volume")

        self._warning_label = QLabel()
        self._warning_label.setWordWrap(True)
        self._warning_label.setStyleSheet("color: #b45309; font-weight: bold;")
        self._warning_label.setVisible(False)

        # A selection without ions (issue #82): said so in place of a result, not as an error.
        self._notice_label = QLabel()
        self._notice_label.setWordWrap(True)
        self._notice_label.setVisible(False)

        self._error_banner = ErrorBanner()

        self._gl_view = OrthographicGLViewWidget()
        self._gl_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Axis cross, x/y/z labels and "Show axes" scale bar — see
        # _gl_volume_common.GLVolumeScene for why these are QLabel/QFrame
        # overlays rather than GLTextItem/GLGradientLegendItem.
        self._scene = GLVolumeScene(self._gl_view)
        # interpolation starts at DEFAULT_INTERPOLATION_PERCENT / 100 (100%,
        # matching the legacy application's own FaceColor Interp rendering)
        # in sync with self._interpolation_slider's own default.
        # _on_interpolation_changed adjusts this later without ever reaching
        # this constructor again. sliceDensity is fixed at 1 (one slice per
        # voxel) — there is no control for it, unlike interpolation.
        self._volume_item = AdjustableInterpolationVolumeItem(
            sliceDensity=1,
            interpolation=DEFAULT_INTERPOLATION_PERCENT / 100,
            colormap_name=DEFAULT_COLORMAP,
        )
        self._gl_view.addItem(self._volume_item)

        # A GLGradientLegendItem (an overlay drawn straight into the GL
        # view) would be the natural fit for the color scale here, but its
        # paint() — a QPainter opened on the GL widget mid-paintGL —
        # silently produces no visible output on this machine's Qt/driver
        # combination (no exception, just nothing drawn; confirmed in
        # isolation). A standalone 2D pg.GraphicsLayoutWidget next to the
        # GL view avoids that path — the same kind of widget saxey_view's
        # pg.ColorBarItem already uses successfully.
        #
        # The color bar and the profile plot are two PlotItems in *one*
        # GraphicsLayoutWidget rather than two separate widgets: with two
        # separate GraphicsView-based widgets both sitting next to the
        # GLViewWidget, the second one silently stopped repainting after a
        # background/theme change — confirmed with QScreen.grabWindow, so
        # not just a screenshot artifact — while a single shared widget
        # for both restyles correctly. Root cause not fully pinned down
        # (something in how Qt composites more than one native-promoted
        # QGraphicsView sibling around a QOpenGLWidget); this sidesteps it.
        self._plots_widget = pg.GraphicsLayoutWidget()
        self._plots_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # The same bar as the 2D views (`RangeColorBarItem`), on a linear scale: its handles sit exactly
        # at the bounds, each moves its own bound only (the lower never above the upper), and the
        # fields "Color min"/"max" beside the other controls set them by number. Local PME is a
        # fraction of ions with multiplicity > 1 and cannot leave [0, 1]: the bounds are limited to it
        # (issue #10). The ColorBarItem's own colormap-picker popup stays off (`colorMapMenu=False`):
        # the color scale is chosen only via `self._colormap_combo` above (issue #10).
        self._color_bar = RangeColorBarItem(colorMap=get_colormap(DEFAULT_COLORMAP), label="local PME", colorMapMenu=False)
        self._plots_widget.addItem(self._color_bar, row=0, col=0)
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.set_scale(LINEAR, decimals=2)
        self._color_levels.set_limits(0.0, 1.0)
        self._color_levels.add_to(color_row, symmetric_field=False)
        self._update_auto_text()
        # Dragged levels have to reach the volume (issue #10): re-applied to _last_result through
        # `_on_levels_changed`, live while a handle is dragged and after every other change.
        self._color_levels.levels_changed.connect(self._on_levels_changed)
        self._color_bar.handle_moved.connect(self._on_levels_changed)
        self._color_bar.setToolTip(
            "Drag a handle to move that end of the color scale; each moves its own end only. Click on "
            "the bar to move the nearer end there. Double-click (or the context menu) to reset to 0-1, "
            "or to this dataset's own PME min/max, according to the \"Fix range to 0-1\" checkbox "
            "above. The fields \"Color min\"/\"max\" above set the same ends by number."
        )
        self._profile_plot = self._plots_widget.addPlot(row=0, col=1, axisItems={"bottom": DepthAxisItem("bottom")})
        self._profile_plot.getAxis("left").enableAutoSIPrefix(False)
        self._profile_plot.setToolTip(ZOOM_TIP)
        reset_on_double_click(self._profile_plot.getViewBox(), self._profile_plot.getViewBox().autoRange)
        pan_with_right_drag(self._profile_plot.getViewBox())
        self._profile_curve = self._profile_plot.plot(
            [0.0, 1.0],
            [0.0],
            stepMode="center",
            antialias=False,
        )
        # The 2D map (issue #76): an image on equal scales (1 nm across = 1 nm up) with its own color
        # bar and "Color min"/"max" fields, shown in place of the 3D view; the 3D bar leaves the
        # plots beside it meanwhile (`_apply_display_mode`), the profile stays.
        self._map_plot = pg.PlotWidget(self)
        self._map_plot.setAspectLocked(True)
        self._map_plot.setMenuEnabled(False)
        self._map_plot.hideButtons()
        for name in ("bottom", "left"):
            self._map_plot.getAxis(name).enableAutoSIPrefix(False)
        self._map_plot.setToolTip(ZOOM_TIP)
        reset_on_double_click(self._map_plot.getViewBox(), self._reset_map_range)
        pan_with_right_drag(self._map_plot.getViewBox())
        self._map_image = pg.ImageItem()
        self._map_plot.addItem(self._map_image)
        self._map_hint = add_map_hint(self._map_plot)
        self._map_bar =RangeColorBarItem(colorMap=get_colormap(DEFAULT_COLORMAP), label="local PME", colorMapMenu=False)
        self._map_bar.setImageItem(self._map_image, insert_in=self._map_plot.getPlotItem())
        self._map_levels = ColorLevelsControl(self._map_bar, self)
        self._map_levels.set_scale(LINEAR, decimals=2)
        self._map_levels.set_limits(0.0, 1.0)
        self._map_levels.add_to(color_row, symmetric_field=False)
        self._map_levels.set_fields_visible(False)
        self._map_bar.setToolTip(self._color_bar.toolTip())
        self._map_bin_label = QLabel("Hover over a pixel for its numbers.", self)
        self._map_bin_label.setWordWrap(True)
        self._map_plot.scene().sigMouseMoved.connect(self._on_map_mouse_moved)
        self._map_box = QWidget(self)
        map_layout = QVBoxLayout(self._map_box)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.addWidget(self._map_plot, 1)
        map_layout.addWidget(self._map_bin_label)

        self._update_profile_axis_label()
        self._update_quantity_labels()

        splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        # The 3D view cannot be dragged shut (see GL_VIEW_MIN_WIDTH).
        splitter.setChildrenCollapsible(False)
        self._gl_view.setMinimumWidth(GL_VIEW_MIN_WIDTH)
        splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._gl_holder = GLViewHolder(self._gl_view)
        self._image_stack = QStackedWidget(self)
        self._image_stack.addWidget(self._gl_holder)
        self._image_stack.addWidget(self._map_box)
        splitter.addWidget(self._image_stack)
        splitter.addWidget(self._plots_widget)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 2)
        self._splitter = splitter
        track_layout(splitter)
        self._split_sizes: dict[str, list[int]] = {}  # display -> the sizes it was left at
        self._split_display: str | None = None  # the display the splitter's sizes belong to

        layout = page_layout(self)
        self._build_settings_panel(controls, color_row, render_row, profile_row)
        layout.addWidget(self._settings_panel)
        layout.addWidget(self._warning_label)
        layout.addWidget(self._notice_label)
        layout.addWidget(self._error_banner)
        layout.addWidget(self._explanation_label)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._histogram_panel)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        gl_entry = register_gl_plot(
            self,
            self._gl_view,
            "3D image",
            color_bar=self._color_bar,
            overlays=self._scene.overlay_widgets,
            axis_lines=self._scene.export_axis_lines,
            scale_bar=self._scene.export_scale_bar,
            line_width=self._scene.set_export_line_width,
        )
        # Without a usable OpenGL the image gives way to a notice; the rest of the view works as before.
        self._gl_holder.use_notice_without_opengl(gl_entry)
        # The names say what the plots are, not their quantity: each shows the PME or the PMI (issue #122),
        # which the parameters record ("Quantity"); "PME map" named a map of the PMI too (issue #118).
        register_plot(self, self._plots_widget, "Profile", item=self._profile_plot)
        # equal scales in the export too: the plot area has the aspect of the map's range
        register_plot(self, self._map_plot, "2D map", square=True, aspect_locked=True)
        # The plot of the voxel values: its own settings in the export, the 3D view's result (issue #152).
        register_plot(
            self, self._histogram_panel.plot_widget(), "Histogram", parameters=self.histogram_parameters,
            restyle=self._histogram_panel._apply_theme,
        )  # fmt: skip
        self._map_levels.levels_changed.connect(self._on_map_levels_changed)
        self._map_bar.handle_moved.connect(self._on_map_levels_changed)
        self._apply_display_mode()
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """The settings that determine the 3D image, the 2D map and the profile (issue #27,
        `_plot_export`). The 2D map (issue #76) names its projection and pixel size instead of
        the 3D view's rendering settings."""
        pmi = self._quantity() == QUANTITY_PMI
        quantity = {"Quantity": self._quantity_combo.itemText(self._quantity_combo.findData(self._quantity()))}
        ions = [] if pmi else [("Ions", self._ions_combo)]  # the ion selection does not apply to the PMI
        if self._display() == DISPLAY_2D:
            parameters = quantity | control_parameters([*ions, ("Display", self._display_combo)])
            parameters.update(self._projection.parameters())
            parameters.update(control_parameters([
                ("Pixel size", self._bin_size_spin),  # the voxel size
                ("Minimum occupancy", self._min_counts_spin),
                ("Profile axis", self._map_axis_combo),
                ("Color scale", self._colormap_combo),
                ("Fix range to 0–1", self._fixed_range_checkbox),
            ]))  # fmt: skip
            if pmi:
                parameters["PMI fraction per pixel"] = "pooled: ranged ions of molecular species / ranged ions, summed along the line of sight"
            else:
                parameters["PME fraction per pixel"] = "pooled: selected ions of multiple events / selected ions, summed along the line of sight"
            return parameters
        parameters = quantity | control_parameters([
            *ions,
            ("Display", self._display_combo),
            ("Voxel size", self._bin_size_spin),
            ("Minimum occupancy", self._min_counts_spin),
            ("Profile axis", self._axis_combo),
            ("Opacity", self._opacity_spin),
            ("Color scale", self._colormap_combo),
            ("Fix range to 0–1", self._fixed_range_checkbox),
            ("Interpolation", self._interpolation_spin),
            ("Show axes", self._show_axes_checkbox),
            ("Grid", self._grid_checkbox),
        ])
        if pmi:
            parameters["PMI fraction per voxel"] = "ranged ions of molecular species / ranged ions; unranged and ambiguous ions in neither"
        return parameters

    def histogram_parameters(self) -> dict:
        """The settings that determine the histogram of the voxel values (issue #152, `_plot_export`):
        what the voxels hold, the ion selection, the grid and the bin width. The histogram is of the 3D
        volume, whatever the display; it is not offered in the 2D display."""
        pmi = self._quantity() == QUANTITY_PMI
        parameters = {"Quantity": self._quantity_combo.itemText(self._quantity_combo.findData(self._quantity()))}
        parameters.update(control_parameters([
            *([] if pmi else [("Ions", self._ions_combo)]),  # the ion selection does not apply to the PMI
            ("Voxel size", self._bin_size_spin),
            ("Minimum occupancy", self._min_counts_spin),
            ("Histogram bin width", self._histogram_panel.bin_width_spin()),
        ]))  # fmt: skip
        parameters["voxels"] = "valid voxels only (those that meet the minimum occupancy), each counted once"
        return parameters

    def _apply_theme(self, *_args) -> None:
        self._gl_view.setBackgroundColor(theme_color("background"))
        self._plots_widget.setBackground(theme_color("background"))
        restyle_axes(self._color_bar)
        restyle_axes(self._profile_plot)
        self._profile_curve.setPen(pg.mkPen(theme_color("accent"), width=1))
        self._scene.apply_theme()
        self._map_plot.setBackground(theme_color("background"))
        restyle_axes(self._map_plot.getPlotItem())
        restyle_axes(self._map_bar)
        self._render_map_hint()  # its text color

    def _alpha_byte(self) -> int:
        return round(self._opacity_slider.value() / 100 * 255)

    def _on_opacity_changed(self, value: int) -> None:
        sync_percent_controls(self._opacity_slider, self._opacity_spin, value)
        self._rebuild_volume_texture()

    def _on_interpolation_changed(self, value: int) -> None:
        """Redraw the volume at a new nearest/linear blend, without touching `multiplicity_volume` or its result.

        This never calls `setData`: the blend strength lives in
        `AdjustableInterpolationVolumeItem`'s fragment shader, not in the
        texture data or in a GL attribute `_uploadData` only reads on
        upload, so `set_interpolation` only needs to request a repaint (see
        its docstring).
        """
        sync_percent_controls(self._interpolation_slider, self._interpolation_spin, value)
        self._volume_item.set_interpolation(value / 100)

    def _on_colormap_changed(self, _name: str) -> None:
        self._rebuild_volume_texture()
        self._map_bar.setColorMap(get_colormap(self._colormap_combo.currentText()))

    def _rebuild_volume_texture(self) -> None:
        """Recolor the volume and color bar from the cached `_last_result` — no recomputation.

        Called after a real recompute (`_on_result`) and whenever the
        opacity slider or color scale combo changes; none of those touch
        `multiplicity_volume`/`multiplicity_profile`, only the volume item's
        own textures, rebuilt from the `idx`/`valid` arrays already cached
        on `result`. Each of the three setters skips the work its own value
        did not change (see `AdjustableInterpolationVolumeItem`), so a color
        scale change in particular costs nothing but the 256-entry color
        table.

        The color bar's levels are not touched here: they follow `result.lo`/`hi` through
        `_sync_color_levels` (a new result, a reset) and `_on_levels_changed` (the user).
        """
        if self._last_result is None:
            return
        result = self._last_result
        colormap_name = self._colormap_combo.currentText()
        self._volume_item.set_colormap(colormap_name)
        self._volume_item.set_alpha(self._alpha_byte())
        self._volume_item.set_volume(result.idx, result.valid)
        self._color_bar.setColorMap(get_colormap(colormap_name))

    def _on_levels_changed(self, *_args) -> None:
        """Renormalize and redraw the volume from the color bar's current levels — no recomputation.

        Connected to the color levels' `levels_changed` and the bar's `handle_moved`, which fire while the
        user drags a level marker (see issue #10: until this handler
        existed, dragging the bar changed only the bar, never the volume it
        was supposedly labeling). `_updating_color_bar_levels` skips this
        when the levels changed because `_rebuild_volume_texture` itself
        just called `setLevels` — that reflects a result already rendered
        with those exact levels, so re-entering here would at best redo the
        same work and at worst recurse into `_rebuild_volume_texture` again.

        Reuses `result.volume.pme_volume` (never re-running
        `multiplicity_volume`) to rebuild `idx` over the new `[lo, hi]` via
        `_pme_index`, overwriting the cached `idx`/`lo`/`hi` on `result` so
        a later opacity or colormap change (`_rebuild_volume_texture`)
        keeps using this range rather than snapping back to the data's own.
        `valid` cannot change with `lo`/`hi` (it only depends on which
        voxels are `NaN`), but is recomputed alongside for symmetry with
        `PmeVolumeWorker.run`, which builds all four the same way.
        """
        if self._updating_color_bar_levels or self._last_result is None:
            return
        result = self._last_result
        lo, hi = self._color_levels.levels()
        result.idx, result.valid, result.lo, result.hi = _pme_index(result.volume.pme_volume, lo, hi)
        self._volume_item.set_colormap(self._colormap_combo.currentText())
        self._volume_item.set_alpha(self._alpha_byte())
        self._volume_item.set_volume(result.idx, result.valid)

    def _default_range(self) -> tuple[float, float] | tuple[None, None]:
        """`(0.0, 1.0)` if "Fix range to 0-1" is checked, else `(None, None)` (auto, the data's own min/max)."""
        return (0.0, 1.0) if self._fixed_range_checkbox.isChecked() else (None, None)

    def _reset_color_bar_levels(self) -> None:
        """Reset the color bar's levels — and hence the volume's color mapping — to the current default range.

        Undoes whatever levels the user has since dragged the color bar's
        markers to (`_on_levels_changed`): reruns `_pme_index` on the raw
        `result.volume.pme_volume` with `_default_range()` — 0-1, or the
        finite data's own min/max if "Fix range to 0-1" is unchecked — then
        redraws via `_rebuild_volume_texture` — which also re-syncs the
        color bar's own displayed levels to match (see its docstring).
        Reachable from the color bar's context menu entry and from
        double-clicking it (see `__init__`), the same two ways every other
        view's plot offers a reset.
        """
        if self._last_result is None:
            return
        result = self._last_result
        result.idx, result.valid, result.lo, result.hi = _pme_index(result.volume.pme_volume, *self._default_range())
        self._sync_color_levels()
        self._rebuild_volume_texture()

    def _sync_color_levels(self) -> None:
        """Make the cached result's range the color levels' "auto" range and drop the bounds the user set
        (a new result, a reset). Not a user change: `_on_levels_changed` stays out of it."""
        self._updating_color_bar_levels = True
        try:
            self._color_levels.reset_to_auto()
            self._color_levels.set_auto_levels(self._last_result.lo, self._last_result.hi)
        finally:
            self._updating_color_bar_levels = False

    def _update_auto_text(self) -> None:
        """What "auto" means for the color levels: 0 to 1 with "Fix range to 0-1", else the data's range."""
        self._color_levels.set_auto_text(
            "0 to 1, \"Fix range to 0-1\"" if self._fixed_range_checkbox.isChecked() else "the minimum and maximum of the data"
        )
        # A fixed range is labelled at both ends (0 and 1), the other labels give way to them
        self._color_bar.set_required_ticks((0.0, 1.0) if self._fixed_range_checkbox.isChecked() else None)

    def _register_fixed_range(self, quantity: str, key: str) -> None:
        """Remember the "Fix range" choice of `quantity` under `key` (the PME's is the key the 3D PME
        tab stored, so what it stored stays valid)."""

        def apply(value) -> None:
            self._fixed_by_quantity[quantity] = bool(value)
            self._sync_fixed_range_checkbox()

        self._view_settings.add_value(
            key,
            lambda: self._fixed_by_quantity[quantity],
            apply,
            lambda value: None if isinstance(value, bool) else "not a boolean",
            [self._fixed_range_checkbox.toggled],
            controls=[self._fixed_range_checkbox],
        )

    def _sync_fixed_range_checkbox(self) -> None:
        """Show the choice of the quantity shown in the checkbox, without it acting as a user's toggle."""
        wanted = self._fixed_by_quantity[self._quantity()]
        if self._fixed_range_checkbox.isChecked() != wanted:
            self._fixed_range_checkbox.blockSignals(True)
            try:
                self._fixed_range_checkbox.setChecked(wanted)
            finally:
                self._fixed_range_checkbox.blockSignals(False)
        self._update_auto_text()

    def _on_fixed_range_toggled(self, checked: bool) -> None:
        """Re-apply `_default_range()` to the already-computed result — never recomputes `multiplicity_volume`.

        Mirrors `_reset_color_bar_levels` exactly (indeed just delegates to
        it): flipping this checkbox is itself a request to reset to
        whichever default it now selects, the same as double-clicking the
        color bar or using its context-menu entry, just triggered from the
        checkbox instead. A later recompute (`_recompute`) picks up the new
        setting on its own via `PmeVolumeWorker`'s own `fixed_range`
        argument, so this only needs to handle the *existing* result.
        """
        self._fixed_by_quantity[self._quantity()] = bool(checked)
        self._update_auto_text()
        self._reset_color_bar_levels()
        if self._last_map is not None:
            self._reset_map_levels()

    def _reset_map_levels(self) -> None:
        """The 2D map's counterpart of `_reset_color_bar_levels`: its color levels back to the range
        "Fix range to 0-1" now gives -- 0 to 1, or the finite map's own minimum and maximum -- and
        that range noted on the map result (`lo`/`hi`, as the worker computes them)."""
        result = self._last_map
        fixed = self._fixed_range_checkbox.isChecked()
        result.lo, result.hi = (0.0, 1.0) if fixed else _finite_range(result.the_map.pme_map)
        self._map_levels.reset_to_auto()
        self._map_levels.set_auto_levels(*((result.lo, result.hi) if result.lo is not None else (0.0, 1.0)))
        self._on_map_levels_changed()

    def set_dataset(self, dataset) -> None:
        """Give the view its dataset. A view gets exactly one dataset: for another dataset the
        application builds new views (`MainWindow._on_dataset_loaded`, also when the same file is
        loaded again), and calls this once, right after building the view and before it is shown
        or computes anything (issue #155).

        Do not call it again with another dataset on a view in use. The restart logic
        (`_restart_run`) tells computations apart by their settings, not by their dataset: a
        request for the new dataset with the settings of a computation still running for the old
        one would be taken for that computation and dropped, and its result shown."""
        self._dataset = dataset
        self._volume_cache.clear()
        self._species_cache.clear()
        self._clear_result()
        self._bounds = None
        self._warning_label.setVisible(False)
        self._error_banner.clear()
        self._populate_ions_combo()
        self._set_controls_enabled(False)
        self._sync_fixed_range_checkbox()  # without a range file the PME is shown, with its choice
        if self._shown_or_deferred("_start_bounds"):
            self._start_bounds()

    def _populate_ions_combo(self) -> None:
        """"All ions", every species of the range file, "Unranged" -- or "All ions" alone without
        a range file. The species are those of the file, deselected ones included (they keep
        their place; a deselected one has no ions, `_on_no_ions` says why). "All ions" is chosen:
        the selection is not remembered, it depends on the dataset."""
        combo = self._ions_combo
        ranges = self._dataset.ranges if self._dataset is not None else None
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("All ions", userData=ALL_IONS)
            if ranges is not None:
                for name in ranges.species_names:
                    combo.addItem(display_species_name(name), userData=_SPECIES_PREFIX + name)
                    combo.setItemData(combo.count() - 1, name, EXPORT_TEXT_ROLE)  # export metadata keeps the plain name
                combo.addItem("Unranged", userData=UNRANGED)
        finally:
            combo.blockSignals(False)
        self._update_quantity_labels()
        self._update_quantity_tooltips()

    def _start_bounds(self) -> None:
        """The dataset's bounding box, then (`_on_bounds`) the volume: from the first showing."""
        self._bounds_worker = BoundsWorker(self._dataset.epos, self)
        self._bounds_worker.finished_result.connect(self._on_bounds)
        self._bounds_worker.failed.connect(self._on_failed)
        self._bounds_worker.start()

    def _set_controls_enabled(self, enabled: bool) -> None:
        self._controls_enabled = enabled
        for widget in (self._bin_size_spin, self._min_counts_spin, self._axis_combo, self._display_combo, self._map_axis_combo):
            widget.setEnabled(enabled)
        self._projection.set_enabled(enabled and self._display() == DISPLAY_2D)
        has_ranges = self._has_ranges()
        self._quantity_combo.setEnabled(enabled and has_ranges)
        self._ions_combo.setEnabled(enabled and has_ranges and self._quantity() == QUANTITY_PME)
        self._update_quantity_tooltips()

    def _on_bounds(self, bounds: tuple[float, float, float, float, float, float]) -> None:
        self._bounds = bounds
        self._scene.reset_camera(bounds)
        self._update_warning()
        self._set_controls_enabled(True)
        self._recompute()

    def _on_show_axes_toggled(self, checked: bool) -> None:
        self._scene.set_show_axes(checked)

    def _on_grid_toggled(self, checked: bool) -> None:
        self._scene.set_show_grid(checked)

    def _reset_camera_view(self) -> None:
        if self._bounds is not None:
            self._scene.reset_camera(self._bounds)

    def _update_warning(self) -> None:
        if self._bounds is None:
            self._warning_label.setVisible(False)
            return

        bin_size = self._bin_size_spin.value()
        nx, ny, nz = _voxel_grid_shape(self._bounds, bin_size)
        n_voxels = nx * ny * nz
        too_large = n_voxels > LARGE_VOLUME_VOXELS or max(nx, ny, nz) > LARGE_VOLUME_AXIS_VOXELS

        if too_large:
            self._warning_label.setText(
                f"Voxel size {bin_size:g} nm gives an estimated {nx}×{ny}×{nz} = "
                f"{format_number(n_voxels, grouped=True)} voxel grid. This may be slow to compute, use a lot "
                "of memory, or fail to fit in a GPU texture. Consider a larger voxel size."
            )
        self._warning_label.setVisible(too_large)

    def _update_profile_axis_label(self) -> None:
        if self._display() == DISPLAY_2D:
            projection = self._projection.projection()
            axis = self._map_axis_combo.currentData()
            if projection.view == SIDE and axis == 1:
                set_depth_axis_label(self._profile_plot)  # z of a side view: over the depth
                return
            label = projection.axis_labels()[axis].removesuffix(" (nm)")
            self._profile_plot.setLabel("bottom", label, units="nm")
            return
        if self._axis_combo.currentData() == Z_AXIS:
            # Along z the profile runs over the depth: from the top of the reconstruction (the
            # first ions, 0 nm) at the left downward (`profile_over_depth`).
            set_depth_axis_label(self._profile_plot)
            return
        label = self._axis_combo.currentText() or "x"
        self._profile_plot.setLabel("bottom", label, units="nm")

    def _settings_snapshot(self) -> dict:
        """The computed settings (`_restart_run`): what the counts depend on beside the grid
        (`_selection_key`, the key of the volume and map caches: the ion selection of the PME with
        the species assignment it depends on, or for the PMI the assignment alone, which the PMI
        always depends on -- issue #156), voxel size, minimum occupancy, profile axis, display and
        projection. "ions" is the ion selection as the combo has it, for `_apply_settings` to set it
        back after Cancel; it adds nothing to the comparison (grayed out for the PMI, and in the
        selection key for the PME)."""
        return {
            "selection": self._selection_key(),
            "ions": self._selection(),
            "quantity": self._quantity_combo.currentData(),
            "bin_size": self._bin_size_spin.value(),
            "min_counts": self._min_counts_spin.value(),
            "axis": self._axis_combo.currentIndex(),
            "display": self._display(),
            "projection": (self._projection.view(), self._projection.theta()),
            "map_axis": self._map_axis_combo.currentIndex(),
        }

    def _apply_settings(self, snapshot: dict) -> None:
        index = self._ions_combo.findData(snapshot["ions"])
        if index >= 0:
            self._ions_combo.setCurrentIndex(index)
        self._quantity_combo.setCurrentIndex(self._quantity_combo.findData(snapshot["quantity"]))
        self._bin_size_spin.setValue(snapshot["bin_size"])
        self._min_counts_spin.setValue(snapshot["min_counts"])
        self._axis_combo.setCurrentIndex(snapshot["axis"])
        self._display_combo.setCurrentIndex(self._display_combo.findData(snapshot["display"]))
        self._projection.set_choice(*snapshot["projection"])
        self._update_map_axis_items()
        self._map_axis_combo.setCurrentIndex(snapshot["map_axis"])
        self._apply_display_mode()
        if snapshot["display"] == DISPLAY_2D:
            self._profile_axis = ("map", self._projection.view(), self._map_axis_combo.currentData())
        else:
            self._profile_axis = self._axis_combo.currentData()  # the axis of the result on show
        self._update_profile_axis_label()
        self._update_quantity_labels()

    # --- 3D or 2D (issue #76) -------------------------------------------------------------------

    def _display(self) -> str:
        return self._display_combo.currentData() or DISPLAY_3D

    def _on_display_changed(self, _index: int) -> None:
        self._apply_display_mode()
        self._recompute()

    def _on_projection_changed(self) -> None:
        self._update_map_axis_items()
        if self._display() == DISPLAY_2D:
            self._recompute()

    def _update_map_axis_items(self) -> None:
        """The profile axes of the 2D map, named for the view: x, y (top) or u, z (side)."""
        projection = self._projection.projection()
        horizontal, vertical = projection.axis_names()
        self._map_axis_combo.setItemText(0, horizontal)
        self._map_axis_combo.setItemText(1, vertical)

    def _apply_display_mode(self) -> None:
        """Show the 3D view or the 2D map, the controls that apply to it, its color bar and fields."""
        two_d = self._display() == DISPLAY_2D
        self._image_stack.setCurrentWidget(self._map_box if two_d else self._gl_holder)
        self._apply_split(self._display())
        layout = self._plots_widget.ci
        in_layout = self._color_bar in layout.items
        if two_d and in_layout:
            layout.removeItem(self._color_bar)
        elif not two_d and not in_layout:
            layout.addItem(self._color_bar, row=0, col=0)
        self._color_levels.set_fields_visible(not two_d)
        self._map_levels.set_fields_visible(two_d)
        self._projection.set_enabled(two_d and self._controls_enabled)
        self._axis_combo.setVisible(not two_d)
        self._map_axis_combo.setVisible(two_d)
        for widget in (
            self._opacity_slider, self._opacity_spin, self._interpolation_slider, self._interpolation_spin,
            self._show_axes_checkbox, self._grid_checkbox, self._reset_view_button,
        ):  # fmt: skip
            widget.setEnabled(not two_d)
        self._update_profile_axis_label()
        if two_d:  # the voxels of the volume are not the pixels of the map (issue #152)
            self._histogram_panel.show_nothing(HISTOGRAM_NEEDS_3D)

    def _apply_split(self, display: str) -> None:
        """Give the splitter the split of `display`: the one it was left at, else `DEFAULT_SPLIT`;
        keep the split of the display left. The first display of a view in 3D keeps Qt's split
        (as before #76)."""
        if display == self._split_display:
            return
        previous, self._split_display = self._split_display, display
        if previous is not None and was_laid_out(self._splitter):
            self._split_sizes[previous] = self._splitter.sizes()
        sizes = self._split_sizes.get(display)
        if sizes is None:
            if previous is None and display == DISPLAY_3D:
                return
            first, second = DEFAULT_SPLIT[display]
            # Before the first layout the sizes are 0: Qt then grows small sizes by the stretch
            # factors but shrinks large ones in proportion (measured), so it gets large ones.
            total = sum(self._splitter.sizes()) if was_laid_out(self._splitter) else 10_000
            sizes = [round(total * first / (first + second))]
            sizes.append(total - sizes[0])
        self._splitter.setSizes(sizes)

    def display_splits(self) -> str:
        """The split of each display that has one, JSON (display -> pane sizes), the shown one as
        it is now; empty if the splitter was never laid out. Saved by the main window beside the
        splitter's state (`restore_display_splits`)."""
        splits = dict(self._split_sizes)
        if was_laid_out(self._splitter) and self._split_display is not None:
            splits[self._split_display] = self._splitter.sizes()
        return json.dumps(splits, sort_keys=True) if splits else ""

    def restore_display_splits(self, text) -> None:
        """Take the splits `display_splits` saved; give the splitter the one of the display shown.
        Anything else than two sizes per display, each above 0 and below a placeholder's, is left
        out (see `_splitter_common`)."""
        try:
            stored = json.loads(text) if isinstance(text, str) and text else {}
        except ValueError:
            return
        if not isinstance(stored, dict):
            return
        for display, sizes in stored.items():
            if (
                display in DEFAULT_SPLIT
                and isinstance(sizes, list)
                and len(sizes) == self._splitter.count()
                and all(isinstance(s, int) and 0 < s < PLACEHOLDER_SIZE for s in sizes)
            ):
                self._split_sizes[display] = sizes
        if self._split_display in self._split_sizes:
            self._splitter.setSizes(self._split_sizes[self._split_display])

    def split_sizes(self) -> list[int]:
        """The pane sizes of image and plots (for tests and scripts)."""
        return self._splitter.sizes()

    # --- settings groups (issue #113) -------------------------------------------------------

    def _build_settings_panel(self, main_row, color_row, render_row, profile_row) -> None:
        """The row of the settings changed most often, and the collapsible groups of the others."""
        self._settings_panel = SettingsPanel(type(self).__name__, self)
        self._settings_panel.set_main_row(main_row)
        self._settings_panel.follow(self._view_settings)
        self._settings_panel.add_group(
            "color", "Color", self._color_summary, [color_row],
            help_text="The color scale and its range, for the volume, the map and the color bar.",
            watch=[self._colormap_combo, self._fixed_range_checkbox, self._quantity_combo,
                   self._color_levels.levels_changed, self._map_levels.levels_changed],
        )  # fmt: skip
        self._settings_panel.add_group(
            "rendering", "3D rendering", self._rendering_summary, [render_row],
            help_text="How the 3D volume is drawn: opacity, interpolation, axes and grid. Not used in the 2D display.",
            watch=[self._opacity_spin, self._interpolation_spin, self._show_axes_checkbox, self._grid_checkbox],
        )  # fmt: skip
        self._settings_panel.add_group(
            "profile", "Profile and map", self._profile_summary, [profile_row],
            help_text="The axis the profile runs along, and the direction of view of the 2D map.",
            watch=[self._axis_combo, self._map_axis_combo, self._display_combo,
                   self._projection.view_combo, self._projection.theta_spin],
        )  # fmt: skip

    def settings_groups(self):
        """The collapsible settings groups, in the order shown."""
        return self._settings_panel.groups()

    def _color_summary(self) -> list[Part]:
        settings = self._view_settings
        parts = [
            Part(self._colormap_combo.currentText(), differs(settings, "colormap")),
            Part(
                "range fixed to 0–1" if self._fixed_range_checkbox.isChecked() else "range from the data",
                differs(settings, "fix_range_pmi" if self._quantity() == QUANTITY_PMI else "fix_range"),
            ),
        ]
        if not (self._color_levels.is_auto() and self._map_levels.is_auto()):
            parts.append(Part("color range set", True))
        return parts

    def _rendering_summary(self) -> list[Part]:
        settings = self._view_settings
        return [
            Part(f"opacity {self._opacity_spin.text()}", differs(settings, "opacity")),
            Part(f"interpolation {self._interpolation_spin.text()}", differs(settings, "interpolation")),
            Part("axes shown" if self._show_axes_checkbox.isChecked() else "axes hidden", differs(settings, "show_axes")),
            Part("grid" if self._grid_checkbox.isChecked() else "no grid", differs(settings, "grid")),
        ]

    def _profile_summary(self) -> list[Part]:
        settings = self._view_settings
        two_d = self._display() == DISPLAY_2D
        side = self._projection.view() == SIDE
        view = self._projection.view_combo.currentText() + (f" {self._projection.theta_spin.text()}" if side else "")
        # What belongs to the display not shown has no effect now, but a chosen value is not hidden.
        return parts(
            setting_part(settings, "profile_axis", f"profile axis {self._axis_combo.currentText()}", active=not two_d),
            setting_part(settings, "profile_axis_2d", f"profile {self._map_axis_combo.currentText()}", active=two_d),
            setting_part(settings, ("projection_view", "projection_theta") if side else "projection_view",
                         f"view {view}", active=two_d),
            None if side else setting_part(
                settings, "projection_theta", f"θ {self._projection.theta_spin.text()}", active=False
            ),
        )  # fmt: skip

    def display_hidden_controls(self) -> tuple[QWidget, ...]:
        """The controls of the control row hidden in the current display: the color fields of the
        image not shown (the 3D view's in 2D, the map's in 3D)."""
        levels = self._color_levels if self._display() == DISPLAY_2D else self._map_levels
        return levels.field_widgets(symmetric_field=False)

    def _on_map_result(self, result: _PmeMapResult) -> None:
        cache = result_cache_of(self._dataset)
        worker = self._worker
        if cache is not None and worker is not None and worker.counts is None:
            cache.put(worker.key, result.counts)  # counted now: kept for the next switch
        self._last_map = result
        self._note_result_shown()
        self._notice_label.setVisible(False)
        self._histogram_panel.show_nothing(HISTOGRAM_NEEDS_3D)
        the_map = result.the_map
        h, v = the_map.h_edges, the_map.v_edges
        horizontal, vertical = the_map.projection.axis_labels()
        self._map_plot.setLabel("bottom", horizontal)
        self._map_plot.setLabel("left", vertical)
        self._map_image.setImage(the_map.pme_map, autoLevels=False)
        rect = QRectF(float(h[0]), float(v[0]), float(h[-1] - h[0]), float(v[-1] - v[0]))
        self._map_image.setRect(rect)
        self._render_map_hint()
        if result.quantity == QUANTITY_PMI:
            columns = {"ranged ions": the_map.count_map, "ranged ions of molecular species": the_map.multi_map}
        else:
            columns = {"selected ions": the_map.count_map, "selected ions in multiple events": the_map.multi_map}
        annotate_export(self._map_image, columns=columns, y_name=_fraction_column(result.quantity))
        self._map_bar.setColorMap(get_colormap(self._colormap_combo.currentText()))
        if result.fixed_range != self._fixed_range_checkbox.isChecked():
            # "Fix range to 0-1" was switched while the map was computed (issue #157): the range of
            # the check box as it is now, set as the check box sets it
            self._reset_map_levels()
        else:
            self._map_levels.reset_to_auto()
            lo, hi = (result.lo, result.hi) if result.lo is not None else (0.0, 1.0)
            self._map_levels.set_auto_levels(lo, hi)
            self._on_map_levels_changed()
        self._reset_map_range()
        self._map_bin_label.setText("Hover over a pixel for its numbers.")

        edges, values = result.profile.edges, result.profile.profile
        tip = ZOOM_TIP
        if result.depth_direction is not None:
            edges, values = profile_over_depth(edges, values, direction=result.depth_direction)
            tip += "\n" + result.depth_direction.describe()
        self._profile_plot.setToolTip(tip)
        self._profile_curve.setData(edges, values, stepMode="center")
        annotate_export(self._profile_curve, y_name=_fraction_column(result.quantity))

    def _on_map_no_ions(self) -> None:
        cache = result_cache_of(self._dataset)
        worker = self._worker
        if cache is not None and worker is not None and worker.counts is not None:
            cache.put(worker.key, worker.counts)
        self._last_map = None
        self._map_image.clear()
        set_map_hint(self._map_hint, None)
        self._on_no_ions()

    def _render_map_hint(self) -> None:
        """A map in which no pixel reaches the minimum occupancy says so, rather than standing
        there as an empty area."""
        if self._last_map is None:
            set_map_hint(self._map_hint, None)
            return
        the_map = self._last_map.the_map
        h, v = the_map.h_edges, the_map.v_edges
        text = None
        if not np.isfinite(the_map.pme_map).any():
            ions = "ranged" if self._last_map.quantity == QUANTITY_PMI else "selected"
            text = f"No pixel reaches {the_map.min_counts} {ions} ions.\nTry a larger pixel size or a lower minimum occupancy."
        set_map_hint(self._map_hint, text, QRectF(float(h[0]), float(v[0]), float(h[-1] - h[0]), float(v[-1] - v[0])))

    def map_hint(self) -> str:
        """The hint on the 2D map, empty while none is shown (for tests and scripts)."""
        return map_hint_text(self._map_hint)

    def _reset_map_range(self) -> None:
        """The whole map, on equal scales (`setRange` before limits)."""
        if self._last_map is None:
            return
        h, v = self._last_map.the_map.h_edges, self._last_map.the_map.v_edges
        self._map_plot.getViewBox().setRange(xRange=(float(h[0]), float(h[-1])), yRange=(float(v[0]), float(v[-1])), padding=0.02)

    def _on_map_levels_changed(self, *_args) -> None:
        self._map_image.setLevels(self._map_levels.levels())

    def map_pixel_at(self, x: float, y: float) -> tuple[int, int] | None:
        """The (horizontal, vertical) index of the 2D map's pixel at the plot position (x, y) nm."""
        if self._last_map is None:
            return None
        h, v = self._last_map.the_map.h_edges, self._last_map.the_map.v_edges
        if not (h[0] <= x <= h[-1] and v[0] <= y <= v[-1]):
            return None
        ih = min(int(np.searchsorted(h, x, side="right")) - 1, h.size - 2)
        iv = min(int(np.searchsorted(v, y, side="right")) - 1, v.size - 2)
        return ih, iv

    def map_pixel_text(self, ih: int, iv: int) -> str:
        """The numbers of pixel (ih, iv) of the 2D map: its summed ion counts and pooled PME."""
        the_map = self._last_map.the_map
        h, v = the_map.h_edges, the_map.v_edges
        names = the_map.projection.axis_names()
        count, multi = the_map.count_map[ih, iv], the_map.multi_map[ih, iv]
        pmi = self._last_map.quantity == QUANTITY_PMI
        what = "ranged" if pmi else "selected"
        where = f"{names[0]} {h[ih]:g}…{h[ih + 1]:g} nm, {names[1]} {v[iv]:g}…{v[iv + 1]:g} nm"
        if pmi:
            head = f"{where}: {count:.0f} ranged ions along the line of sight, {multi:.0f} of them of a molecular species."
        else:
            head = f"{where}: {count:.0f} selected ions along the line of sight, {multi:.0f} of them in multiple events."
        if count == 0:
            return f"{head}\nEmpty: no {what} ion behind this pixel."
        if count < the_map.min_counts:
            return f"{head}\nFewer ions than the minimum occupancy ({the_map.min_counts}): not drawn."
        return f"{head}\n{'PMI' if pmi else 'Local PME'} {multi / count:.4f} (pooled)."

    def _on_map_mouse_moved(self, scene_pos) -> None:
        view_box = self._map_plot.getViewBox()
        pixel = None
        if view_box.sceneBoundingRect().contains(scene_pos):
            point = view_box.mapSceneToView(scene_pos)
            pixel = self.map_pixel_at(point.x(), point.y())
        if pixel == self._map_hover:
            return
        self._map_hover = pixel
        if pixel is None:
            self._map_bin_label.setText("Hover over a pixel for its numbers.")
            QToolTip.hideText()
            return
        text = self.map_pixel_text(*pixel)
        self._map_bin_label.setText(text)
        show_tooltip(QCursor.pos(), text, self._map_plot)

    def _selection(self) -> str:
        """The item data of the chosen ions: `ALL_IONS`, `UNRANGED` or a species."""
        return self._ions_combo.currentData() or ALL_IONS

    def _ions_key(self) -> tuple:
        """The ion selection as the "Ions" combo has it, and for anything but all ions the species
        assignment (`species_assignment_key` of `effective_ranges`: another range file, or a species
        (de)selected in the species list, is another key)."""
        selection = self._selection()
        if selection == ALL_IONS:
            return (ALL_IONS,)
        return (selection, species_assignment_key(getattr(self._dataset, "effective_ranges", None)))

    def _selection_key(self) -> tuple:
        """What the counts depend on beside the grid: the ion selection of the PME, or for the PMI
        (issue #122; every ranged ion, no selection) the species assignment alone."""
        if self._quantity() == QUANTITY_PMI:
            return (QUANTITY_PMI, species_assignment_key(getattr(self._dataset, "effective_ranges", None)))
        return self._ions_key()

    def _has_ranges(self) -> bool:
        return self._dataset is not None and self._dataset.ranges is not None

    def _quantity(self) -> str:
        """The quantity shown (issue #122): what the "Quantity" combo says, but the PME without a
        range file, which the PMI cannot be determined without. The combo keeps its choice then
        (grayed out), so the next dataset with a range file shows it again."""
        if self._quantity_combo.currentData() == QUANTITY_PMI and self._has_ranges():
            return QUANTITY_PMI
        return QUANTITY_PME

    def _on_quantity_changed(self, _index: int) -> None:
        self._ions_combo.setEnabled(self._controls_enabled and self._has_ranges() and self._quantity() == QUANTITY_PME)
        self._sync_fixed_range_checkbox()
        self._update_quantity_labels()
        self._update_quantity_tooltips()
        self._recompute()

    def _update_quantity_tooltips(self) -> None:
        """What the "Quantity" and "Ions" combos say; both name the reason they are grayed out."""
        text = (
            "What the voxels show. PME: the probability of multiple events, the fraction of the ions in a "
            "voxel with multiplicity > 1. PMI: the probability of molecular ions, the fraction of the "
            "ranged ions in a voxel whose species has more than one atom -- the Composition tab's PMI "
            "for the ions of the voxel, so the voxels add up to its value for the whole tip. Unranged "
            "ions and ions in ranges of several species count in neither the numerator nor the "
            "denominator; the minimum occupancy counts the ranged ions of a voxel. Grid, smoothing, 3D "
            "or 2D display, color scale and export are the same for both."
        )
        if not self._has_ranges():
            text += "\n\nGrayed out: the PMI needs a range file (it is the share of ranged ions). The PME is shown."
        self._quantity_combo.setToolTip(text)
        ions = self._ions_tooltip
        if self._quantity() == QUANTITY_PMI:
            ions += "\n\nGrayed out for the PMI, which is always that of all ranged ions."
        self._ions_combo.setToolTip(ions)

    def _selected_species(self) -> tuple[int, ...] | None:
        """The species indices `multiplicity_counts` selects: None for all ions, (-1,) unranged;
        None for the PMI, which has no ion selection."""
        if self._quantity() == QUANTITY_PMI:
            return None
        selection = self._selection()
        if selection == ALL_IONS:
            return None
        if selection == UNRANGED:
            return (-1,)
        return (list(self._dataset.ranges.species_names).index(selection[len(_SPECIES_PREFIX):]),)

    def _quantity_label(self) -> str:
        """"local PME", with the selection named for anything but all ions; "PMI"."""
        if self._quantity() == QUANTITY_PMI:
            return "PMI"
        selection = self._selection()
        return "local PME" if selection == ALL_IONS else f"local PME, {self._ions_combo.currentText()}"

    def _update_quantity_labels(self) -> None:
        label = self._quantity_label()
        self._color_bar.getAxis("left").setLabel(label)
        self._map_bar.getAxis("left").setLabel(label)
        self._profile_plot.setLabel("left", label)
        self._histogram_panel.set_quantity("PMI" if self._quantity() == QUANTITY_PMI else "PME")

    def _on_ions_changed(self, _index: int) -> None:
        self._update_quantity_labels()
        self._recompute()

    def refresh_species_selection(self) -> None:
        """Recompute after a species was (de)selected in the species list (`main_window.py`):
        that changes which ions are unranged, and leaves a deselected species without ions. All
        ions do not depend on it."""
        if self._selection() != ALL_IONS or self._quantity() == QUANTITY_PMI:
            self._recompute()

    def _recompute(self) -> None:
        if self._restoring:
            return
        if self._dataset is None or self._bounds is None or not self._shown_or_deferred("_recompute"):
            return
        if self._restart_if_running("_recompute"):
            return  # canceled; starts again with the values in force once it has stopped

        self._error_banner.clear()
        self._update_profile_axis_label()

        epos = self._dataset.epos
        selection = self._selection_arguments()
        if self._display() == DISPLAY_2D:
            self._start_map(selection)
            return
        axis = self._axis_combo.currentData()
        self._profile_axis = axis  # the axis of the result that arrives
        self._worker = PmeVolumeWorker(
            epos.x,
            epos.y,
            epos.z,
            epos.mult,
            self._bin_size_spin.value(),
            self._min_counts_spin.value(),
            axis,
            self._fixed_range_checkbox.isChecked(),
            self,
            volume_cache=self._volume_cache,
            volume_key=self._volume_key(),
            histogram_bin_width=self._histogram_panel.bin_width(),
            **selection,
        )
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.no_ions.connect(self._on_no_ions)
        self._start_run("_recompute", self._worker)

    def _selection_arguments(self) -> dict:
        """The worker arguments of the ion selection: none for all ions."""
        ranges = self._dataset.effective_ranges
        if self._quantity() == QUANTITY_PMI:  # every ranged ion: the assignment, no selection
            return {
                "quantity": QUANTITY_PMI,
                "m_n": self._dataset.epos.m_n,
                "ranges": ranges,
                "species_cache": self._species_cache,
                "species_key": (IdentityKey(self._dataset), species_assignment_key(ranges)),
            }
        species = self._selected_species()
        if species is None:
            return {}
        return {
            "species": species,
            "m_n": self._dataset.epos.m_n,
            "ranges": ranges,
            "species_cache": self._species_cache,
            "species_key": (IdentityKey(self._dataset), species_assignment_key(ranges)),
        }

    def _start_map(self, selection: dict) -> None:
        """The 2D map (issue #76): its pixel counts from the dataset's `ResultCache` if computed
        before (another display, view, minimum occupancy or profile axis counts nothing again),
        else counted by the worker."""
        epos = self._dataset.epos
        projection = self._projection.projection()
        key = self._map_key()
        cache = result_cache_of(self._dataset)
        counts = cache.get(key) if cache is not None else None
        axis = self._map_axis_combo.currentData()
        self._profile_axis = ("map", projection.view, axis)  # the axis of the result that arrives
        self._worker = PmeMapWorker(
            epos.x, epos.y, epos.z, epos.mult, self._bin_size_spin.value(), self._min_counts_spin.value(),
            projection, axis, self._fixed_range_checkbox.isChecked(), key, self, counts=counts, **selection,
        )  # fmt: skip
        self._worker.finished_result.connect(self._on_map_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.no_ions.connect(self._on_map_no_ions)
        self._start_run("_recompute", self._worker)

    def _map_key(self) -> tuple:
        """What the 2D map's pixel counts depend on: the dataset and its range file, the pixel
        (voxel) size, the ion selection and the projection (view and θ) -- not the minimum
        occupancy or the profile axis. Kept in the dataset's `ResultCache`."""
        return (
            "pme-map", IdentityKey(self._dataset.ranges), float(self._bin_size_spin.value()),
            self._selection_key(), self._projection.projection().key,
        )  # fmt: skip

    def _volume_key(self) -> tuple:
        """What the voxel counts depend on (`PmeVolumeWorker`): the dataset and its loaded range
        file (by identity), the voxel size and the ion selection (`_selection_key`) -- not the
        minimum occupancy or the profile axis."""
        return (
            IdentityKey(self._dataset), IdentityKey(self._dataset.ranges), float(self._bin_size_spin.value()),
            self._selection_key(),
        )  # fmt: skip

    def _on_no_ions(self) -> None:
        """A selection without a single ion: said so in place of the volume and the profile."""
        self._last_result = None
        self._note_result_shown()
        self._volume_item.setVisible(False)
        self._profile_curve.clear()
        self._histogram_panel.show_nothing()
        if self._quantity() == QUANTITY_PMI:
            self._notice_label.setText(
                "No ranged ions in this dataset, so there is no PMI to show. The ranges of the loaded "
                "range file contain no ion, or every species is deselected in the species list."
            )
            self._notice_label.setVisible(True)
            return
        name = self._ions_combo.currentText()
        plain = self._ions_combo.currentData(EXPORT_TEXT_ROLE) or name  # the key `disabled_species` holds
        text = f"No ions in \"{name}\" in this dataset, so there is no local PME to show."
        disabled = getattr(self._dataset, "disabled_species", ()) or ()
        if self._selection() != UNRANGED and plain in disabled:
            text += f" {name} is deselected in the species list: its ions count as unranged."
        self._notice_label.setText(text + " Choose other ions above.")
        self._notice_label.setVisible(True)

    def _on_result(self, result: _PmeVolumeResult) -> None:
        self._last_result = result
        self._note_result_shown()
        self._notice_label.setVisible(False)
        self._volume_item.setVisible(True)
        volume = result.volume
        bin_size = float(volume.x_edges[1] - volume.x_edges[0])

        transform = pg.Transform3D()
        transform.translate(float(volume.x_edges[0]), float(volume.y_edges[0]), float(volume.z_edges[0]))
        transform.scale(bin_size, bin_size, bin_size)
        self._volume_item.setTransform(transform)
        if result.fixed_range != self._fixed_range_checkbox.isChecked():
            # "Fix range to 0-1" was switched while the volume was computed (issue #157): the range of
            # the check box as it is now, set as the check box sets it (`_on_fixed_range_toggled`)
            self._reset_color_bar_levels()
        else:
            self._sync_color_levels()
            self._rebuild_volume_texture()
        # The histogram of the voxel values: of the very array and mask the volume item was just given.
        self._histogram_panel.show_values(volume.pme_volume, result.valid, result.histogram)

        profile = result.profile
        edges, values = profile.edges, profile.profile
        tip = ZOOM_TIP
        if self._profile_axis == Z_AXIS and result.depth_direction is not None:
            edges, values = profile_over_depth(edges, values, direction=result.depth_direction)
            tip += "\n" + result.depth_direction.describe()
        self._profile_plot.setToolTip(tip)
        self._profile_curve.setData(edges, values, stepMode="center")
        annotate_export(self._profile_curve, y_name=_fraction_column(self._quantity()))

    def _clear_result(self) -> None:
        """Remove the result on display -- volume, profile and 2D map --: nothing of another
        dataset, and nothing older under the banner of a failed computation (issue #137,
        `_shown_result`)."""
        self._forget_shown_result()
        self._last_result = None
        self._volume_item.setVisible(False)
        self._volume_item.set_volume(np.zeros((1, 1, 1), dtype=np.ubyte), np.zeros((1, 1, 1), dtype=bool))
        self._profile_curve.clear()
        self._histogram_panel.show_nothing()
        self._last_map = None
        self._map_hover = None
        self._map_image.clear()
        set_map_hint(self._map_hint, None)
        self._notice_label.setVisible(False)

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute 3D volume", message)
