"""Interface analysis view: a scalar volume, its isosurface points, a best-fit plane, and a proxigram.

Implements the planar approximation of an interface (a fitted plane instead
of a mesh): the scalar *field*
is either a target species' local concentration
(`lime_apt.analysis.interface.concentration_volume`) or the local PME
(`lime_apt.analysis.multiplicity.multiplicity_volume`), optionally
Gaussian-smoothed (`lime_apt.analysis.interface.smooth_volume`), on a regular
grid of cubic voxels. A user-chosen threshold selects an isosurface through
that field (`lime_apt.analysis.interface.isosurface_points`), and a plane is
fit through the resulting points (`lime_apt.analysis.interface.fit_plane`) —
step one. Step two, once that plane exists, is a proxigram: separately
chosen *proxigram quantities* (issue #148) — the local PME, the concentration
of any ranged ions, the atomic composition of any elements, decomposed from
the ions as in the Composition tab — independent of the field above, plotted
against signed distance to the plane in one pass over the ions
(`lime_apt.analysis.proxigram_quantities.quantity_proxigrams`; the local-PME
curve is `lime_apt.analysis.multiplicity.multiplicity_proxigram`'s, an ion's
`lime_apt.analysis.interface.concentration_proxigram`'s, bit for bit; the
local-PME case corresponds to EPOSA's `dataEvaluation
'MultiplicityProxigram'` (legacy MATLAB application)), with error bars over
events next to the 3D view: the PME in an upper plot, the ions and elements
in at.% in a lower one, sharing the distance axis (see `_show_proxigram`,
`_proxigram_quantities` and the "Proxigram" controls below).

The field and the proxigram quantities are deliberately decoupled (issue
#33) rather than the proxigram always matching the field: the field
defines *where* the interface is (via the isosurface/plane fit), and the
proxigram quantities are *what* is measured across it, and the combination
that actually matters for a multiple-event analysis tool is defining the interface
chemically — a concentration isosurface — and then plotting local PME
across it, which a field-linked proxigram could never show. `InterfaceWorker`
runs the field/isosurface/plane/proxigram pipeline together on a `QThread`
(see "Code conventions" in CONTRIBUTING.md) whenever the field or anything
upstream of the plane fit changes; `ProxigramWorker` recomputes only the
proxigram, against the already-fitted plane, whenever just the proxigram
quantity, its bin width/max distance, or (only when the field itself does
not already need it) the target species changes — see both workers' own
docstrings for the full trigger split. Neither this module nor either
worker adds analysis logic of its own; both only call functions from
`analysis/` and display their result.

This is a single-interface tool: `fit_plane`'s SVD has no way to notice
that its input points come from more than one physical interface (a layered
thin-film specimen with several boundaries) or from a curved/faceted one —
it will average them into one plane that describes none of them. "Restrict
to region" (see `_roi_checkbox`) can narrow the isosurface/plane fit to one
interface's neighborhood (`concentration_volume`/`multiplicity_volume`
both take a `roi`), but for a multi-interface specimen, `rms_distance`
(shown alongside the plane parameters) is still the signal to watch: large
relative to the voxel size means the fit is not meaningful, restricted or
not. The proxigram is deliberately *not* restricted to that same region —
see `InterfaceWorker.run`'s docstring for why — only to the "Maximum distance"
slab around the plane, which is its own, purpose-built way of excluding
whatever is too far from the interface to be relevant.

The 3D scene reuses `_gl_volume_common` (the same scaffolding
`pme_volume_view.PmeVolumeView` uses): a `GLVolumeItem` for the scalar
field, `GLVolumeScene` for the axis cross/labels and scale bar, the same
colormap-index/RGBA-texture split so opacity and colormap changes restyle
the cached result rather than recomputing, and the same color bar with a
"Fix range to 0-1" checkbox (`_fixed_range_checkbox`, checked by default)
choosing between the legacy application's fixed `[0, 1]` (both local PME
and concentration are fractions naturally bounded to it, and datasets
become directly comparable) and this dataset's own field min/max — see
`pme_volume_view.py`'s module docstring for the full reasoning, which
applies here unchanged. Two more `pyqtgraph.opengl`
items are layered on top, specific to this view: `GLScatterPlotItem` for the
isosurface points and `GLMeshItem` for the fitted plane (a single quad,
sized from the isosurface points' own extent — see `_plane_quad_vertices`).
Neither opens a `QPainter` inside `paint()` (confirmed by reading their
source, not just by extrapolating from the axis-label/scale-bar
`GLTextItem`/`GLGradientLegendItem` failure described under "pyqtgraph and OpenGL" in "Code conventions" of CONTRIBUTING.md —
they draw with plain `glDrawArrays` calls), so they are unaffected by that
quirk and need no QLabel-overlay workaround.

Every control upstream of, or including, the plane fit (field kind, voxel
size, minimum occupancy, smoothing, threshold, "Restrict to region" and its
six bounds, and target species *when the field itself is concentration*)
triggers a recompute via `InterfaceWorker` when changed, the same as
`PmeVolumeView`'s voxel size and minimum occupancy. The expensive part of
it, counting every ion into the voxels, runs again only when what the
counts depend on changes (field, voxel size, region, and for a
concentration field the species assignment and target species); minimum
occupancy, smoothing and threshold reuse the counts of the last computation
(`InterfaceView._volume_key`, issue #68), so they cost the smoothing,
isosurface, plane fit and proxigram only.

Everything downstream of the plane fit — the proxigram quantities, their bin
width and max distance, and the species selection when an ion or element is
among the quantities — instead goes through `ProxigramWorker`, which reuses the
already-fitted plane rather than triggering `InterfaceWorker`'s full
recompute (see both workers' own docstrings): unlike the bin-width/max-
distance precedent this view otherwise mirrors, decoupling the proxigram
quantity from the field (issue #33) specifically requires never
recomputing the isosurface/plane fit just because the proxigram alone
changed, so the same lightweight path was extended to bin width and max
distance too rather than leaving three near-identical proxigram controls
on two different, inconsistent recompute paths. Only genuinely
display-only changes (opacity, colormap, interpolation, the color bar's
own level markers, and the proxigram's own "Minimum ions per bin" — see
`_on_proxigram_min_ions_changed`) skip recomputation entirely.

**Margin to the specimen's surface (issue #111).** "Margin to surface" is one control for both modes.
In the plane mode `InterfaceWorker` takes the field from `isosurface_field`, as the isosurface mode
does: the voxels within the margin are NaN before the smoothing, so no isosurface point and no plane
fit rests on them, and the proxigram takes only the ions in the voxels that count (`_ion_mask`, from
`InterfaceResult.valid_region`; `ProxigramWorker` gets the same mask, so a proxigram-only recompute
leaves the same ions out). With a margin of 0 no mask is made and the computation is that of before the
margin existed, bit for bit.

**Isosurface mode (issue #109).** "Mode: Isosurface" replaces the plane by the surface at the
threshold, split into features (`lime_apt.analysis.isosurface`, docs/user_guide.md#interface-isosurface-mode).
`IsoFeatureWorker` takes the place of `InterfaceWorker` -- same voxel counts and cache (switching
modes counts nothing again), then the field with its own sigma and the margin to the specimen's
surface (one setting of both modes, see below), the features, the surface (`_isosurface_mesh`, pyqtgraph's marching cubes; the analysis
layer has no mesh) and the proxigram of all features. `IsoProxigramWorker` takes the place of
`ProxigramWorker` for everything downstream of the features: the selection in the feature table,
the proxigram quantities and bins, "Leave out ions at cut edges", "One curve per feature". Both run
through `_restart_run` under the same method names (`_recompute`, `_recompute_proxigram`); the
feature table's selection is part of the settings snapshot, and the table is disabled while a full
computation runs, since its rows belong to the result on display. The plane mode's workers and
results are untouched (`tests/test_interface_isosurface.py` checks them bit for bit against the
code before). The settings of one mode alone compute only in that mode. Each feature is one
`ContextMeshItem`; the surface exports as PLY (`lime_apt.io.ply`), the feature table as CSV
(`_plot_data.export_table`).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QPointF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFontMetricsF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.cylinder import (
    Cylinder,
    angles_from_axis,
    axis_crossings,
)
from lime_apt.analysis.interface import (
    Plane,
    concentration_counts,
    fit_plane,
    isosurface_points,
    orient_plane_towards_higher_field,
)
from lime_apt.analysis.isosurface import (
    DirectionArrows,
    Grid,
    IsoFeature,
    IsoMesh,
    SignedDistance,
    carry_selection,
    direction_arrows,
    feature_quantity_proxigrams,
    find_features,
    isosurface_field,
    valid_ion_mask,
)
from lime_apt.analysis.multiplicity import (
    multiplicity_counts,
)
from lime_apt.analysis.proxigram_quantities import (
    ELEMENT,
    PME,
    decomposition_of,
    quantity_proxigrams,
)
from lime_apt.app import _cylinder_roi
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._color_levels_common import (
    LINEAR,
    ColorLevelsControl,
    RangeColorBarItem,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._direction_arrows import (
    ARROW_LENGTH_VOXELS,
    ARROWS_PER_FEATURE,
    PLANE_ARROW_LENGTH_VOXELS,
    DirectionArrowItem,
)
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
    ContextMeshItem,
    GLViewHolder,
    GLVolumeScene,
    OrthographicGLViewWidget,
    get_colormap,
    per_context_program,
    percent_spin_box,
    scalar_field_index,
    sync_percent_controls,
    voxel_grid_shape,
)
from lime_apt.app._isosurface_mesh import isosurface_mesh
from lime_apt.app._layout_metrics import page_layout, panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_common import (
    FittedLabelMixin,
    WrappingTitlePlotItem,
    ZoomAxisItem,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    set_rubber_band_color,
    species_color,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import (
    EXPORT_TEXT_ROLE,
    control_parameters,
    last_export_dir,
    lime_version,
    open_table_export,
    register_gl_plot,
    register_plot,
    remember_export_dir,
    source_sections,
)
from lime_apt.app._proxigram_quantities import (
    ELEMENTS_KEY,
    IONS_KEY,
    PME_KEY,
    TARGET_KEY,
    ProxigramCurves,
    QuantityButton,
    ShownQuantity,
    default_selection,
    describe,
    quantities_table,
    selection_problem,
    shown_bins,
    shown_quantities,
)
from lime_apt.app._restart_run import RestartOnChangeMixin
from lime_apt.app._result_cache import IdentityKey, LastResult, species_assignment_key
from lime_apt.app._settings_common import make_settings
from lime_apt.app._settings_group import (
    Part,
    SettingsPanel,
    differs,
    parts,
    setting_part,
)
from lime_apt.app._shown_result import export_refusal, shows_result_of_its_dataset
from lime_apt.app._splitter_common import TableBelowPlot, TableRoom
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._table_sort import SORT_ARROWS, NumberItem
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import Cancelled
from lime_apt.io.ply import write_ply
from lime_apt.io.rrng import RrngData, assign_species
from lime_apt.viz.track_palette import OKABE_ITO

log = logging.getLogger(__name__)

DEFAULT_BIN_SIZE = 2.0
# A voxel's local PME can only take a handful of discrete values (k/n for
# its actual ion count n) at low occupancy, and the isosurface then follows
# jumps between those discrete values — noise, not the physical interface —
# rather than a genuine PME gradient. 30 is in the "a few dozen ions" range
# where that stops dominating (see _min_counts_spin's tooltip).
DEFAULT_MIN_COUNTS = 30
# Smoothing is on by default, at a width comparable to the field's own
# shot-noise floor, not a cosmetic choice — see docs/user_guide.md#interface-why-smooth
# ("Why smoothing before the plane fit is necessary") for the noise-vs-signal argument
# this default is chosen against, and smooth_volume's docstring for the
# same point at the function it configures.
DEFAULT_SIGMA = 8.0
DEFAULT_SMOOTH = True
DEFAULT_THRESHOLD = 0.75

# See pme_volume_view.py's DEFAULT_OPACITY_PERCENT/DEFAULT_INTERPOLATION_PERCENT
# for the reasoning (front-to-back "over" blending making a fixed opacity
# look different at every volume depth, and 100% matching the legacy
# application's own FaceColor Interp rendering) — identical here since both
# views render the same kind of GLVolumeItem, kept equal deliberately.
DEFAULT_OPACITY_PERCENT = 10
DEFAULT_INTERPOLATION_PERCENT = 100

# Matches multiplicity_proxigram's own default bin width (used when it is
# called with bins=None) — the legacy application's own default, see its
# docstring — kept as the starting point here even though this view always
# builds its own explicit edges (see InterfaceWorker.run), since the two
# would otherwise silently drift apart for no reason.
DEFAULT_PROXIGRAM_BIN_WIDTH = 0.5
# Distance considered on each side of the fitted plane, i.e. the total
# proxigram slab is twice this. Keeps the proxigram focused on the
# interface's immediate neighborhood by default rather than the whole
# specimen depth; adjustable per dataset like every other control here.
DEFAULT_PROXIGRAM_MAX_DISTANCE = 20.0
# Same reasoning and same default as correlations_view.py's own
# min-ions-per-bin filter for its PME-vs-field profile: a low-count bin has
# both an unreliable estimate and a needlessly wide error bar.
DEFAULT_PROXIGRAM_MIN_IONS_PER_BIN = 100

_FIELD_CONCENTRATION = "concentration"
# The proxigram's hint when no quantity is chosen (issue #148).
NO_QUANTITY_NOTE = "No proxigram quantity chosen: choose one or more in \"Proxigram quantities\"."

# A PLY header is ASCII (issue #142): the characters LIME writes, spelled out. Any other one (in a
# file's name) becomes "?".
_PLY_ASCII = str.maketrans({"θ": "theta", "φ": "phi", "°": "deg", "ε": "epsilon", "→": "->", "−": "-", "–": "-", "³": "^3"})
_FIELD_PME = "pme"

# Local PME needs no range file and is meaningful for every dataset, unlike
# concentration (see _update_concentration_option_availability) — the safer
# default for both the field and the (independent, see the module
# docstring) proxigram's quantities (issue #148: `_proxigram_quantities`).
DEFAULT_FIELD_KIND = _FIELD_PME
# The proxigram's only quantity by default: the local PME (`_proxigram_quantities.DEFAULT_SELECTION`).
PME_ONLY = shown_quantities(default_selection(), (), ())
# The key under which the single "Proxigram quantity" was remembered before issue #148.
_LEGACY_QUANTITY_KEY = "proxigram_quantity"

# The two modes (issue #109): one plane through the crossings at the threshold, or the isosurface
# itself, split into features.
_MODE_PLANE = "plane"
_MODE_ISOSURFACE = "isosurface"
DEFAULT_MODE = _MODE_PLANE
# Smoothing moves a curved surface inwards by about sigma^2 times its mean curvature (sigma^2 / R for
# a sphere; docs/user_guide.md#interface-isosurface-mode): the plane mode's 8 nm would shrink a feature of 12 nm
# radius by about 5 nm. One voxel (2 nm) keeps that below half a nanometre there.
DEFAULT_ISO_SIGMA = 2.0
# Distance to the specimen's surface within which voxels do not count: the PME of the outer shell
# can differ from the inside, and the isosurface would wrap the specimen (docs/user_guide.md#interface-isosurface-mode).
DEFAULT_MARGIN = 4.0

# The proxigram axis of the plane mode: the plane's normal points to the higher side of the field (issue #110).
PLANE_AXIS_LABEL = "distance to plane (+: higher field)"
# The height a proxigram plot keeps in isosurface mode before the feature table gets more than two rows.
PROXIGRAM_HEIGHT = 200
DEFAULT_ISO_MIN_FEATURE_VOXELS = 10
DEFAULT_ISO_SIDE = "above"
# At most this many features get a proxigram curve of their own ("One curve per feature").
MAX_FEATURE_CURVES = 6
# Below this share of the specimen's voxels being valid, the view says so (minimum occupancy, margin).
VALID_SHARE_HINT = 0.10
# Draw order of the feature surfaces (`GLGraphicsItem.setDepthValue`): before the volume (0), like
# the axis rods (`_gl_volume_common.ROD_DEPTH_VALUE`). The volume's slices write depth: drawn after
# it, the surfaces failed the depth test everywhere inside its box. Drawn before, the slices behind
# a surface are left out and those in front blend over it.
FEATURE_DEPTH_VALUE = -0.5

# What the profile beside the 3D image is taken along (issue #127): across the isosurface (the
# proxigram of the plane or isosurface mode, as before), or along the axis of a cylinder placed by hand.
_PROFILE_PROXIGRAM = "proxigram"
_PROFILE_CYLINDER = "cylinder"
DEFAULT_PROFILE = _PROFILE_PROXIGRAM
CYLINDER_AXIS_LABEL = "position along cylinder axis (0: center)"
# The cylinder before a dataset is known; once it is, it starts in the middle of the dataset's box,
# along z, `CYLINDER_START_RADIUS_SHARE` of the narrower side wide and `CYLINDER_START_LENGTH_SHARE`
# of the box's height long, so that it lies inside the volume.
DEFAULT_CYLINDER_RADIUS = 5.0
DEFAULT_CYLINDER_LENGTH = 20.0
CYLINDER_START_RADIUS_SHARE = 0.15
CYLINDER_START_LENGTH_SHARE = 0.6
# After a change in the cylinder's fields, the profile is computed once the fields have been still for this long.
CYLINDER_DEBOUNCE_MS = 300
# The interface markers in the profile plot and the 3D image (Okabe-Ito vermillion), and the selected
# cylinder (Okabe-Ito orange).
MARKER_COLOR = (213, 94, 0)
SELECTED_CYLINDER_COLOR = (230, 159, 0)
_CYLINDER_KEYS = ("cylinder_x", "cylinder_y", "cylinder_z", "cylinder_radius", "cylinder_length", "cylinder_theta", "cylinder_phi")

# The columns of the isosurface mode's feature table; the last one's header names the field. The
# headers are short (the table has about 400 px in the right column at a 1400 px window and shows
# every column without a horizontal scroll bar); what they leave out is in their tooltips.
_FEATURE_HEADERS = ["No.", "Voxels", "Vol. (nm³)", "Ions", "x", "y", "z", "Edge", "inside"]
_FEATURE_HEADER_TIPS = [
    "The feature's number (1 the largest).",
    "How many voxels the feature has.",
    "The feature's volume in nm³ (its voxels times the volume of one voxel).",
    "The ions in the feature's voxels (those the field was counted from).",
    "x of the feature's centroid in nm (ion-weighted).",
    "y of the feature's centroid in nm (ion-weighted).",
    "z of the feature's centroid in nm (ion-weighted).",
    "\"cut\": the feature touches the edge of the region that counts, so its surface is cut off there.",
    "The field of the feature as a whole: all its ions together, not the mean of its voxels.",
]
# The sorted column's header carries an arrow (`_table_sort.SORT_ARROWS`), shared with the
# co-evaporation table (issue #119): Qt's own sort indicator reserves room in every header (about
# 25 px each, 225 px for nine columns), which was what made the table scroll sideways.
_SORT_ARROWS = SORT_ARROWS


def _lost_selection_text(count: int) -> str:
    """The hint for `count` selected features the last computation did not find again ("" for none)."""
    if count == 0:
        return ""
    return f"{count} selected feature{'s' if count != 1 else ''} no longer found"


_NumberItem = NumberItem  # the cell class of the feature table, shared with the co-evaporation table


# Two triangles covering the quad `_plane_quad_vertices` returns, in the
# same vertex order (lo,lo / hi,lo / hi,hi / lo,hi around the quad).
_PLANE_QUAD_FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _plane_quad_vertices(plane: Plane, points: np.ndarray, margin: float = 0.1) -> np.ndarray:
    """Four corners of a quad spanning `points`' extent on `plane`, for display as a `GLMeshItem`.

    `fit_plane` only returns the plane itself (a centroid and a normal),
    with no notion of "how big" to draw it — a quad has to be sized from
    something, and the isosurface points it was fit through are the only
    data available that isn't just the whole volume's bounding box (which
    would draw a huge plane dwarfing the interface it approximates).

    An arbitrary orthonormal in-plane basis `(u, v)` is built from
    `plane.normal` via a cross product against whichever world axis is
    *not* nearly parallel to it (`x` unless `|normal.x| > 0.9`, then `y`) —
    a plane fit has no preferred in-plane rotation to begin with, so any
    such basis is as good as any other for drawing purposes. `points` are
    projected onto `(u, v)` to get their own extent along each axis, and
    the quad is that extent expanded by `margin` (a fraction of the extent)
    on every side, so the isosurface points don't sit exactly on the
    plane's drawn edge.
    """
    normal = np.asarray(plane.normal, dtype=np.float64)
    reference = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, reference)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    relative = np.asarray(points, dtype=np.float64) - plane.centroid
    u_coord = relative @ u
    v_coord = relative @ v

    u_lo, u_hi = float(u_coord.min()), float(u_coord.max())
    v_lo, v_hi = float(v_coord.min()), float(v_coord.max())
    u_pad = (u_hi - u_lo) * margin or 1.0
    v_pad = (v_hi - v_lo) * margin or 1.0
    u_lo, u_hi = u_lo - u_pad, u_hi + u_pad
    v_lo, v_hi = v_lo - v_pad, v_hi + v_pad

    corners = ((u_lo, v_lo), (u_hi, v_lo), (u_hi, v_hi), (u_lo, v_hi))
    return np.array([plane.centroid + uu * u + vv * v for uu, vv in corners])


def _axis_counts_text(axis_counts: np.ndarray) -> str:
    """Format `isosurface_points`' per-axis crossing counts as "x: N (P%), y: N (P%), z: N (P%)".

    See `isosurface_points`' docstring for what the split means: lopsided
    towards one axis for a well-resolved planar interface, near-even across
    all three when isotropic noise dominates instead.
    """
    total = int(axis_counts.sum())
    if total == 0:
        return "x: 0, y: 0, z: 0"
    labels = ("x", "y", "z")
    return ", ".join(
        f"{label}: {count} ({100 * count / total:.0f}%)"
        for label, count in zip(labels, (int(c) for c in axis_counts))
    )


@dataclass
class InterfaceResult:
    """Everything one `InterfaceWorker` run produces: the scalar field, its display index, points, plane and proxigram.

    `field` is the (possibly smoothed) scalar field itself — kept around,
    not just `idx`/`valid`, so `InterfaceView._on_levels_changed` can
    renormalize over new color-bar levels without recomputing the volume
    (the same reason `pme_volume_view._PmeVolumeResult` keeps its own
    `volume`). `axis_counts` is `isosurface_points`' own per-axis crossing
    count (x, y, z, in that order) — see its docstring for what an even
    three-way split versus a lopsided one indicates. `plane` is `None` when
    fewer than 3 isosurface points were found — too few to fit a meaningful
    plane through; `proxigram` is `None` under the same condition, since it
    needs `plane` as an input (see `InterfaceWorker.run`), and when no
    quantity is chosen. `proxigram` holds the curve of every quantity
    chosen at the time (`ProxigramCurves`, issue #148), whose
    `edges`/`fraction`/`n_ions`/`fraction_err` are those of the first; a
    later `ProxigramWorker` run overwrites this field in place without
    touching anything upstream of it (see `InterfaceView._on_proxigram_result`).
    `valid_region` is the voxels that count when a margin to the specimen's surface was set (issue
    #111; `isosurface_field`), else None -- every voxel and ion counts then; `ion_mask()` is the
    function that picks the ions of those voxels for a proxigram.

    `level` is the threshold the isosurface points were taken at (where the cylinder's axis crosses
    the isosurface, issue #127). With a cylinder ROI (`InterfaceWorker(cylinder=...)`) the result has
    the cylinder's profile in `cylinder_profile` and no proxigram.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    bin_size: float
    field: np.ndarray
    idx: np.ndarray
    valid: np.ndarray
    lo: float
    hi: float
    points: np.ndarray
    axis_counts: np.ndarray
    plane: Plane | None
    proxigram: ProxigramCurves | None
    valid_region: np.ndarray | None = None
    level: float | None = None
    cylinder_profile: CylinderProfile | None = None
    fixed_range: bool = True  # "Fix range to 0-1" as the worker computed `lo`/`hi` with (issue #157)

    def ion_mask(self):
        """The ions the proxigram takes into account (`_ion_mask`), from this result's margin."""
        return _ion_mask((self.x_edges, self.y_edges, self.z_edges), self.valid_region)


@dataclass
class CylinderProfile:
    """The profile along a cylinder ROI's axis (issue #127): the `cylinder` it was taken in and the
    profile itself, of every quantity of the proxigram (`ProxigramCurves`, so it is shown like one)."""

    cylinder: Cylinder
    profile: ProxigramCurves


def _show_in_layout(item, shown: bool) -> None:
    """Show or hide `item` of the proxigram's stacked layout. A hidden item keeps its minimum height
    in a `QGraphicsGridLayout`; with nothing chosen for it, its row now takes no height (the panel
    above the isosurface mode's feature table is short)."""
    item.setVisible(shown)
    item.setMinimumHeight(-1 if shown else 0)  # -1: the item's own minimum again
    item.setMaximumHeight(-1 if shown else 0)


def _hide_title(plot) -> None:
    """Hide `plot`'s title, its text with it: `PlotItem.setTitle(None)` only hides the label, whose
    text would still count for the plot's minimum width (`LabelItem.updateMin`)."""
    plot.titleLabel.setText("")
    plot.setTitle(None)


class _ValueAxisItem(ZoomAxisItem):
    """The y axis of a proxigram plot, which may be low (two plots stacked above the feature table,
    #146): on a short axis only every k-th major tick, so that the numbers do not overlap."""

    _SHORT_AXIS_PX = 150

    def tickValues(self, minVal, maxVal, size):
        levels = super().tickValues(minVal, maxVal, size)
        span = abs(maxVal - minVal)
        if size >= self._SHORT_AXIS_PX or not levels or span <= 0 or self.logMode:
            return levels
        font = self.style["tickFont"] or QApplication.font()
        line = QFontMetricsF(font).height()
        spacing, values = levels[0]
        step = max(1, math.ceil(line * span / (spacing * size)))
        return [(spacing * step, list(values)[::step])]


class _DistanceAxisItem(FittedLabelMixin, ZoomAxisItem):
    """The proxigram's distance axis: zoomed by a drag, its label whole in a narrow panel."""


def _concentration_axis_label(quantities) -> str:
    """The y label of the ions' and elements' plot, short enough for the lower of two stacked
    plots: one ion's own ("Sb concentration", as the proxigram of one concentration was labelled
    before issue #148), else what they are (the legend names them)."""
    if len(quantities) == 1 and quantities[0].kind != ELEMENT:
        return quantities[0].description
    kinds = {q.kind for q in quantities}
    if kinds == {ELEMENT}:
        return "composition" if len(quantities) > 1 else f"{quantities[0].name} composition"
    return "concentration" if ELEMENT not in kinds else "ions, elements"


def _needs_species_index(quantities) -> bool:
    """Whether any of the proxigram's `quantities` (`ShownQuantity`) is an ion or element."""
    return any(q.kind != PME for q in quantities)


def _decomposition(ranges, quantities):
    """The decomposition of the species into their elements when an element is among `quantities`
    (the Composition tab's, `decomposition_of`), else None."""
    return decomposition_of(ranges.species_composition) if any(q.kind == ELEMENT for q in quantities) else None


def _build_cylinder_profile(x, y, z, mult, species_index, ranges, quantities, cylinder, bin_width, event, cancel=None):
    """The profile of the proxigram's `quantities` (`ShownQuantity`, issue #148) along `cylinder`'s
    axis, in bins of `bin_width` (the proxigram's bin width) -- shared by the three workers that
    compute it; None without a quantity. The ions are those inside the cylinder: neither the margin
    to the surface nor the region restricts them (the cylinder is the selection). `species_index`
    and `ranges` as for `_build_proxigram`."""
    if not quantities:
        return None
    curves = quantity_proxigrams(
        x, y, z, mult, species_index, [q.quantity for q in quantities], None, cylinder.profile_edges(bin_width),
        event=event, decomposition=_decomposition(ranges, quantities), ion_mask=cylinder.contains,
        position=cylinder.position, cancel=cancel,
    )  # fmt: skip
    return CylinderProfile(cylinder, ProxigramCurves(tuple(quantities), tuple(curves)))


def _ion_mask(edges, valid_region):
    """`valid_ion_mask` of the voxels that count -- or None without a margin (`valid_region` None),
    when every ion counts, as before the margin existed (issue #111)."""
    return None if valid_region is None else valid_ion_mask(Grid(tuple(edges)), valid_region)


def _proxigram_edges(bin_width: float, max_distance: float) -> np.ndarray:
    """Symmetric edges of `bin_width` covering at least `[-max_distance, +max_distance]`.

    Same "round the bin count up, not the edge" convention as `analysis/
    interface.py`'s/`analysis/multiplicity.py`'s own `_cube_edges`, so the
    requested distance is always fully covered rather than truncated by a
    fractional last bin.
    """
    n_bins = max(int(np.ceil(2 * max_distance / bin_width)), 1)
    return -max_distance + np.arange(n_bins + 1) * bin_width


def _build_proxigram(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mult: np.ndarray,
    species_index: np.ndarray | None,
    ranges: RrngData | None,
    quantities: tuple[ShownQuantity, ...],
    plane: Plane,
    bin_width: float,
    max_distance: float,
    event: np.ndarray,
    cancel=None,
    ion_mask=None,
) -> ProxigramCurves | None:
    """The proxigram of every one of `quantities` (issue #148) against `plane`, in one pass over the
    ions (`quantity_proxigrams`) — shared by both workers; None without a quantity.

    `ion_mask` (`_ion_mask`, issue #111) leaves out the ions in the voxels near the specimen's surface.

    `species_index` must already be `assign_species`'s output when an ion or
    element is among `quantities` (each caller computes it itself, since
    `InterfaceWorker` and `ProxigramWorker` never run at the same time —
    see both workers' own docstrings for why neither shares it with the
    other); it is ignored otherwise. `ranges` (the ranges `species_index`
    comes from) give an element's decomposition. `cancel` is checked before every block.
    """
    if not quantities:
        return None
    edges = _proxigram_edges(bin_width, max_distance)
    curves = quantity_proxigrams(
        x, y, z, mult, species_index, [q.quantity for q in quantities], plane, edges, event=event,
        decomposition=_decomposition(ranges, quantities), ion_mask=ion_mask, cancel=cancel,
    )  # fmt: skip
    return ProxigramCurves(tuple(quantities), tuple(curves))


class InterfaceWorker(CancellableBusyThread):
    """Builds the scalar volume, its colormap index, isosurface points, best-fit plane and proxigram, off the GUI thread.

    Combines what `pme_volume_view.PmeVolumeWorker` and
    `composition_view.CompositionWorker` each do separately: species
    assignment (`assign_species`, when either the field or the proxigram
    quantity is concentration, and only here rather than on the GUI thread
    beforehand — it touches every ion) followed by the volume build, plus
    the isosurface/plane-fit/proxigram steps on top. All of it scales with
    either the ion count (species assignment, the two `numpy.histogramdd`
    calls inside `concentration_volume`/`multiplicity_volume`, the
    proxigram's own per-ion distance and histogram) or the voxel count
    (smoothing, isosurface extraction, the plane fit's SVD) — both
    potentially large on the datasets this project targets (see CONTRIBUTING.md, "Code conventions") — so all of it belongs together in one background run.
    Triggered by the field, voxel size, minimum occupancy, smoothing,
    threshold and ROI — everything upstream of, or including, the plane
    fit (see the module docstring). The proxigram quantities and their bin
    width/max distance instead go through `ProxigramWorker`, which
    reuses this worker's own plane rather than re-fitting one — see its
    docstring for exactly why. The proxigram step here specifically *depends on* the
    plane fit's result (it bins its quantities against signed distance to
    that exact plane), so it could not run any earlier in this same method
    regardless of which worker owns it.

    The voxel counts (`multiplicity_counts`/`concentration_counts`, the ion-count-heavy part of the
    field) come from `volume_cache`, the view's `LastResult`, when it holds them under
    `volume_key` -- the key holds everything they depend on (`_volume_key`: dataset, range file,
    field, voxel size, ROI and, for concentration, the species assignment and target), not the
    minimum occupancy, smoothing or threshold -- and are counted and stored there otherwise (issue
    #68). `assign_species` runs only when something computed here needs it.

    `margin` (nm, default 0: as before) leaves out the voxels near the specimen's surface (issue #111,
    `lime_apt.analysis.isosurface.valid_region`), and with it the ions in them from the proxigram; the
    result keeps the voxels that count as `valid_region` (None without a margin).

    `request_cancel()` stops the counting or the proxigram before its next block (`cancelled` is
    emitted instead of a result); a computation canceled at any point emits no result and stores
    no counts (`_restart_run`).

    `cylinder` (issue #127, default None: as before): the profile along that cylinder ROI's axis is
    computed in place of the proxigram (`InterfaceResult.cylinder_profile`), with the proxigram's
    quantity and bin width; the field, isosurface points and plane are computed as without it.

    `roi`, when not `None`, is passed straight through to
    `concentration_volume`/`multiplicity_volume`, which drop ions outside
    it before building the grid (see `roi`'s docstring on either). Since
    `isosurface_points` and `fit_plane` both work only from that already
    ROI-restricted volume and its edges, restricting the field this way
    also restricts the isosurface points and the plane fit through them,
    with no separate ROI handling needed for either step (issue: ROI
    restriction for the interface view).

    The proxigram, by contrast, always runs over the dataset's full,
    un-ROI-restricted per-ion arrays — deliberately: `roi` exists to
    isolate one interface's neighborhood from a layered specimen's other
    interfaces for the *plane fit*, a fit that has no way to notice which
    points belong to which interface on its own. Once that plane exists,
    though, "how far is this ion from *this* plane" is well-defined for
    every ion in the dataset regardless of the box the isosurface was
    extracted from — restricting the proxigram to the same box as well
    would arbitrarily cut it off at that box's edge even where the box is
    narrower than the requested `proxigram_max_distance`, for no reason
    tied to the proxigram's own purpose. `proxigram_max_distance` is the
    tool for narrowing *this* step's scope, independent of `roi`.
    """

    finished_result = Signal(object)  # InterfaceResult
    failed = Signal(str)

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        field_kind: str,
        m_n: np.ndarray | None,
        ranges: RrngData | None,
        target_species: int,
        mult: np.ndarray,
        bin_size: float,
        min_counts: int,
        smooth_sigma: float | None,
        threshold: float,
        roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None,
        proxigram_quantities: tuple[ShownQuantity, ...],
        proxigram_bin_width: float,
        proxigram_max_distance: float,
        fixed_range: bool = True,
        parent=None,
        *,
        event: np.ndarray,
        volume_cache: LastResult | None = None,
        volume_key=None,
        margin: float = 0.0,
        cylinder: Cylinder | None = None,
    ) -> None:
        super().__init__(parent)
        self._volume_cache = volume_cache
        self._volume_key = volume_key
        self._margin = margin
        self._cylinder = cylinder
        self._x = x
        self._y = y
        self._z = z
        self._field_kind = field_kind
        self._m_n = m_n
        self._ranges = ranges
        self._target_species = target_species
        self._mult = mult
        self._bin_size = bin_size
        self._min_counts = min_counts
        self._smooth_sigma = smooth_sigma
        self._threshold = threshold
        self._roi = roi
        self._proxigram_quantities = tuple(proxigram_quantities)
        self._proxigram_bin_width = proxigram_bin_width
        self._proxigram_max_distance = proxigram_max_distance
        self._fixed_range = fixed_range
        self._event = event

    def run(self) -> None:
        cancel = self.cancel_event
        cache = self._volume_cache
        try:
            # Computed at most once and reused for whichever of the field/proxigram actually
            # needs it -- assign_species touches every ion; with the field's counts cached, a
            # concentration field needs it no more.
            species_index = None

            def species():
                nonlocal species_index
                if species_index is None:
                    species_index = assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=cancel)
                return species_index

            concentration = self._field_kind == _FIELD_CONCENTRATION
            counts = cache.get(self._volume_key) if cache is not None else None
            counted = counts is None
            if counted:
                if concentration:
                    counts = concentration_counts(
                        self._x, self._y, self._z, species(), self._target_species, self._bin_size, roi=self._roi,
                        cancel=cancel,
                    )  # fmt: skip
                else:
                    counts = multiplicity_counts(
                        self._x, self._y, self._z, self._mult, self._bin_size, roi=self._roi, cancel=cancel
                    )
            # The isosurface mode's field (`isosurface_field`): the ratio of the counts, NaN below the
            # minimum occupancy and, with a margin, within it of the specimen's surface (issue #111),
            # then smoothed. Without a margin it is the field the plane mode always had, bit for bit.
            field, valid_region = isosurface_field(
                _numerator_volume(counts), counts.count_volume, self._min_counts, self._bin_size, self._smooth_sigma,
                self._margin,
            )  # fmt: skip
            edges = (counts.x_edges, counts.y_edges, counts.z_edges)

            lo, hi = (0.0, 1.0) if self._fixed_range else (None, None)
            idx, valid, lo, hi = scalar_field_index(field, lo, hi)
            points, axis_counts = isosurface_points(field, *edges, self._threshold)
            plane = fit_plane(points) if points.shape[0] >= 3 else None
            if plane is not None:  # the normal points to the higher side of the field (issue #110)
                plane = orient_plane_towards_higher_field(plane, field, *edges)

            proxigram = None
            cylinder_profile = None
            valid_region = valid_region if self._margin > 0 else None  # no margin: every ion counts
            if self._cylinder is not None:  # the profile along the cylinder in place of the proxigram (issue #127)
                if cancel.is_set():
                    raise Cancelled()
                cylinder_profile = _build_cylinder_profile(
                    self._x, self._y, self._z, self._mult,
                    species() if _needs_species_index(self._proxigram_quantities) else None,
                    self._ranges, self._proxigram_quantities, self._cylinder, self._proxigram_bin_width,
                    self._event, cancel,
                )  # fmt: skip
            elif plane is not None:
                if cancel.is_set():
                    raise Cancelled()
                proxigram = _build_proxigram(
                    self._x,
                    self._y,
                    self._z,
                    self._mult,
                    species() if _needs_species_index(self._proxigram_quantities) else None,
                    self._ranges,
                    self._proxigram_quantities,
                    plane,
                    self._proxigram_bin_width,
                    self._proxigram_max_distance,
                    self._event,
                    cancel,
                    ion_mask=_ion_mask(edges, valid_region),
                )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if cancel.is_set():  # asked to stop after the last block: nothing is kept
            self.cancelled.emit()
            return
        if counted and cache is not None:
            cache.put(self._volume_key, counts)
        self.finished_result.emit(
            InterfaceResult(
                *edges,
                self._bin_size,
                field,
                idx,
                valid,
                lo,
                hi,
                points,
                axis_counts,
                plane,
                proxigram,
                valid_region,
                self._threshold,
                cylinder_profile,
                self._fixed_range,
            )
        )


class ProxigramWorker(CancellableBusyThread):
    """Recomputes only the proxigram, against an already-fitted plane, off the GUI thread.

    Used whenever the proxigram quantities, their bin width or max distance
    change, or the species selection changes while an ion or element is
    among the quantities and the field is not a concentration (else
    `InterfaceView._recompute` runs the full `InterfaceWorker` instead, which
    brings a fresh plane and a fresh proxigram together — see
    `InterfaceView.refresh_species_selection`). None of these affect the
    field, the isosurface points or the plane fit, so routing them through
    `InterfaceWorker` would recompute a `numpy.histogramdd` volume,
    re-extract an isosurface and re-fit a plane by SVD for no reason other
    than to end up with the exact plane already on hand — the situation
    the module docstring explicitly calls out as worth a second worker for.

    Deliberately does *not* share its `species_index` with `InterfaceWorker`
    (each computes its own, when needed): the two never run at the same
    time (a computation starts only once the one before it has finished,
    `_restart_run`), so nothing would actually be
    saved by caching it on `InterfaceResult`, and doing so would add a
    field to that dataclass whose validity depends on *which* worker wrote
    it last — a correctness hazard for a saving of one `assign_species`
    call, which is cheap next to the histogramming either worker also does.

    Canceled like `InterfaceWorker`: no result once `request_cancel()` was called.
    """

    finished_result = Signal(object)  # ProxigramCurves | None
    failed = Signal(str)

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        mult: np.ndarray,
        m_n: np.ndarray | None,
        ranges: RrngData | None,
        quantities: tuple[ShownQuantity, ...],
        plane: Plane,
        bin_width: float,
        max_distance: float,
        parent=None,
        *,
        event: np.ndarray,
        ion_mask=None,
    ) -> None:
        super().__init__(parent)
        self._ion_mask = ion_mask
        self._x = x
        self._y = y
        self._z = z
        self._mult = mult
        self._m_n = m_n
        self._ranges = ranges
        self._quantities = tuple(quantities)
        self._plane = plane
        self._bin_width = bin_width
        self._max_distance = max_distance
        self._event = event

    def run(self) -> None:
        try:
            species_index = (
                assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=self.cancel_event)
                if _needs_species_index(self._quantities)
                else None
            )
            proxigram = _build_proxigram(
                self._x,
                self._y,
                self._z,
                self._mult,
                species_index,
                self._ranges,
                self._quantities,
                self._plane,
                self._bin_width,
                self._max_distance,
                self._event,
                self.cancel_event,
                ion_mask=self._ion_mask,
            )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit(proxigram)


@dataclass
class IsoProxigrams:
    """The proxigram(s) of a selection of features (isosurface mode, issue #109): `union` -- over the
    distance to the nearest selected surface -- and, with "One curve per feature" and two to
    `MAX_FEATURE_CURVES` features selected, `per_feature` (label -> proxigram over the distance to
    that feature's surface alone; with a single quantity only, issue #148). Each is a
    `ProxigramCurves`, of every quantity of the proxigram. `note` says why there is no union curve or
    no per-feature curves (no quantity or no feature selected, no surface in the valid region, too
    many features, several quantities), or is empty."""

    union: ProxigramCurves | None
    per_feature: dict[int, ProxigramCurves]
    note: str = ""


@dataclass
class IsoResult:
    """Everything one `IsoFeatureWorker` run produces (isosurface mode, issue #109).

    `field`/`idx`/`valid`/`lo`/`hi` as in `InterfaceResult` (the volume shown, its color index and
    which voxels are drawn); `valid_region` the voxels whose field counts (`isosurface_field`),
    `grid`/`level`/`side` the surface's grid, threshold and side, `labels` the feature of every voxel
    (0: none), `features` (`IsoFeature`, largest first), `mesh` the surface (`IsoMesh`, triangles
    labelled by feature). `n_specimen_voxels` counts the voxels with at least one ion, `selection`
    the features the proxigrams were computed for, `proxigrams` those (`IsoProxigrams`; a later
    `IsoProxigramWorker` run replaces it and `selection`). `lost_selection` the numbers of features
    that were selected in the result before and have no counterpart in this one (`carry_selection`).
    `arrows` the direction arrows on the features' surfaces (`direction_arrows`, issue #117).
    `cylinder_profile` the profile along a cylinder ROI (issue #127), computed in place of the
    proxigrams (which are then empty) when the worker had a cylinder."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    bin_size: float
    field: np.ndarray
    idx: np.ndarray
    valid: np.ndarray
    lo: float
    hi: float
    valid_region: np.ndarray
    grid: Grid
    level: float
    side: str
    labels: np.ndarray
    features: list[IsoFeature]
    mesh: IsoMesh
    n_specimen_voxels: int
    selection: tuple[int, ...]
    proxigrams: IsoProxigrams
    lost_selection: tuple[int, ...] = ()
    arrows: DirectionArrows | None = None
    cylinder_profile: CylinderProfile | None = None
    fixed_range: bool = True  # "Fix range to 0-1" as the worker computed `lo`/`hi` with (issue #157)


def _build_iso_proxigrams(
    x, y, z, mult, species_index, ranges, quantities, result_parts, selection, bin_width, max_distance,
    exclude_cut, per_feature, event, cancel=None,
) -> IsoProxigrams:  # fmt: skip
    """The proxigram(s) of `selection` (feature labels) -- shared by both isosurface workers.

    `result_parts` is `(field, valid_region, level, grid, labels, side)` of the features' result.
    The union curve measures the distance to the nearest selected surface; with `per_feature` and
    two to `MAX_FEATURE_CURVES` features selected, every selected feature also gets a curve of its
    own (`lime_apt.analysis.isosurface`, one signed distance each) -- with a single quantity only
    (issue #148: with several, each would need a plot of its own). `species_index` and `ranges` as
    for `_build_proxigram`."""
    field, valid, level, grid, labels, side = result_parts
    edges = _proxigram_edges(bin_width, max_distance)
    selection = tuple(selection)
    quantities = tuple(quantities)
    if not quantities:
        return IsoProxigrams(None, {}, NO_QUANTITY_NOTE)
    if not selection:
        return IsoProxigrams(None, {}, "No feature selected: select one or more in the table below.")

    def build(selected):
        return SignedDistance.build(field, valid, level, grid, labels, selected, side, cancel=cancel)

    try:
        union_distance = build(selection)
    except ValueError:  # `SignedDistance.build`: no crossing between two valid voxels
        return IsoProxigrams(None, {}, "The selected features have no surface inside the valid region: no distance to measure.")
    distances, labelled, note = [union_distance], [], ""
    if per_feature and len(selection) > 1 and len(quantities) > 1:
        note = "One curve per feature with a single quantity only; showing the selection as one curve per quantity."
    elif per_feature and len(selection) > MAX_FEATURE_CURVES:
        note = f"One curve per feature for at most {MAX_FEATURE_CURVES} selected features; showing the selection as one curve."
    elif per_feature and len(selection) > 1:
        for label in selection:
            try:
                distances.append(build([label]))
            except ValueError:
                continue  # a feature without a surface of its own in the valid region: no curve
            labelled.append(label)
    # One pass over the ions fills the union curve and every feature's curve (issue #109) of every
    # quantity (issue #148): each is bit for bit what a pass of its own gives, the ions are read once.
    curves = feature_quantity_proxigrams(
        distances, x, y, z, mult, species_index, [q.quantity for q in quantities], edges, event=event,
        decomposition=_decomposition(ranges, quantities), exclude_cut=exclude_cut, cancel=cancel,
    )  # fmt: skip
    proxigrams = [ProxigramCurves(quantities, tuple(c)) for c in curves]
    return IsoProxigrams(proxigrams[0], dict(zip(labelled, proxigrams[1:], strict=True)), note)


def _field_counts(x, y, z, field_kind, species, target_species, mult, bin_size, roi, cancel):
    """The voxel counts of the field (`concentration_counts`/`multiplicity_counts`) and the numerator
    volume of its ratio (the target species' ions, or the ions of multiple events)."""
    if field_kind == _FIELD_CONCENTRATION:
        counts = concentration_counts(x, y, z, species(), target_species, bin_size, roi=roi, cancel=cancel)
    else:
        counts = multiplicity_counts(x, y, z, mult, bin_size, roi=roi, cancel=cancel)
    return counts


def _numerator_volume(counts) -> np.ndarray:
    return counts.target_volume if hasattr(counts, "target_volume") else counts.multi_volume


class IsoFeatureWorker(CancellableBusyThread):
    """The isosurface mode's full computation (issue #109), off the GUI thread: the field, the valid
    region, the features, the surface and the proxigram of all features.

    The voxel counts come from `volume_cache` under `volume_key` like `InterfaceWorker`'s -- the same
    counts, so switching between the modes counts nothing again -- and are counted and stored
    otherwise. Then `lime_apt.analysis.isosurface`: `isosurface_field` (minimum occupancy, margin,
    smoothing), `find_features`, the surface (`_isosurface_mesh.isosurface_mesh`, pyqtgraph's
    marching cubes) and the proxigram of every feature found (`_build_iso_proxigrams`). Canceled like
    `InterfaceWorker`: `cancel` is checked between the steps and the blocks, a canceled run emits
    nothing and stores no counts. `roi` restricts the field like the plane mode's; the proxigram
    takes the ions of the valid voxels of the field's grid.

    `previous` -- `(labels, grid, features, selection)` of the result on display -- carries the
    selection over (`lime_apt.analysis.isosurface.carry_selection`): the features that stand for the
    selected ones are selected in the result and their proxigram is the one computed here. None:
    every feature is selected.
    """

    finished_result = Signal(object)  # IsoResult
    failed = Signal(str)

    def __init__(
        self, x, y, z, field_kind, m_n, ranges, target_species, mult, bin_size, min_counts, smooth_sigma, threshold,
        side, margin, min_feature_voxels, roi, proxigram_quantities, proxigram_bin_width, proxigram_max_distance,
        exclude_cut, per_feature, fixed_range=True, parent=None, *, event, volume_cache=None, volume_key=None,
        previous=None, cylinder=None,
    ) -> None:  # fmt: skip
        super().__init__(parent)
        self._previous = previous
        self._cylinder = cylinder
        self._x, self._y, self._z = x, y, z
        self._field_kind = field_kind
        self._m_n = m_n
        self._ranges = ranges
        self._target_species = target_species
        self._mult = mult
        self._bin_size = bin_size
        self._min_counts = min_counts
        self._smooth_sigma = smooth_sigma
        self._threshold = threshold
        self._side = side
        self._margin = margin
        self._min_feature_voxels = min_feature_voxels
        self._roi = roi
        self._proxigram_quantities = tuple(proxigram_quantities)
        self._proxigram_bin_width = proxigram_bin_width
        self._proxigram_max_distance = proxigram_max_distance
        self._exclude_cut = exclude_cut
        self._per_feature = per_feature
        self._fixed_range = fixed_range
        self._event = event
        self._volume_cache = volume_cache
        self._volume_key = volume_key

    def run(self) -> None:
        cancel = self.cancel_event
        cache = self._volume_cache
        try:
            species_index = None

            def species():
                nonlocal species_index
                if species_index is None:
                    species_index = assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=cancel)
                return species_index

            counts = cache.get(self._volume_key) if cache is not None else None
            counted = counts is None
            if counted:
                counts = _field_counts(
                    self._x, self._y, self._z, self._field_kind, species, self._target_species, self._mult,
                    self._bin_size, self._roi, cancel,
                )  # fmt: skip
            if cancel.is_set():
                raise Cancelled()
            numerator = _numerator_volume(counts)
            field, valid_region = isosurface_field(
                numerator, counts.count_volume, self._min_counts, self._bin_size, self._smooth_sigma, self._margin
            )
            lo, hi = (0.0, 1.0) if self._fixed_range else (None, None)
            idx, valid, lo, hi = scalar_field_index(field, lo, hi)
            grid = Grid((counts.x_edges, counts.y_edges, counts.z_edges))
            labels, features = find_features(
                field, valid_region, self._threshold, grid, counts.count_volume, self._side, self._min_feature_voxels,
                numerator_volume=numerator, cancel=cancel,
            )  # fmt: skip
            if cancel.is_set():
                raise Cancelled()
            mesh, filled = isosurface_mesh(field, valid_region, self._threshold, grid, labels=labels, return_filled=True)
            arrows = direction_arrows(mesh, filled, grid, self._side, features, ARROWS_PER_FEATURE)
            if self._previous is None:
                selection, lost = tuple(f.label for f in features), ()
            else:
                old_labels, old_grid, old_features, old_selection = self._previous
                carried = carry_selection(old_labels, old_grid, old_features, old_selection, labels, grid)
                selection, lost = carried.selected, carried.lost
            if cancel.is_set():
                raise Cancelled()
            cylinder_profile = None
            if self._cylinder is not None:  # the profile along the cylinder in place of the proxigrams (issue #127)
                proxigrams = IsoProxigrams(None, {}, "")
                cylinder_profile = _build_cylinder_profile(
                    self._x, self._y, self._z, self._mult,
                    species() if _needs_species_index(self._proxigram_quantities) else None,
                    self._ranges, self._proxigram_quantities, self._cylinder, self._proxigram_bin_width,
                    self._event, cancel,
                )  # fmt: skip
            else:
                proxigrams = _build_iso_proxigrams(
                    self._x, self._y, self._z, self._mult,
                    species() if _needs_species_index(self._proxigram_quantities) and selection else None,
                    self._ranges, self._proxigram_quantities,
                    (field, valid_region, self._threshold, grid, labels, self._side), selection,
                    self._proxigram_bin_width, self._proxigram_max_distance, self._exclude_cut, self._per_feature,
                    self._event, cancel,
                )  # fmt: skip
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if cancel.is_set():  # asked to stop after the last block: nothing is kept
            self.cancelled.emit()
            return
        if counted and cache is not None:
            cache.put(self._volume_key, counts)
        result = IsoResult(
            counts.x_edges, counts.y_edges, counts.z_edges, self._bin_size, field, idx, valid, lo, hi,
            valid_region, grid, self._threshold, self._side, labels, features, mesh,
            int(np.count_nonzero(counts.count_volume)), selection, proxigrams, lost, arrows, cylinder_profile,
            self._fixed_range,
        )  # fmt: skip
        self.finished_result.emit(result)


class IsoProxigramWorker(CancellableBusyThread):
    """Recomputes only the isosurface mode's proxigram(s), for the features shown, off the GUI thread
    (issue #109): when the selection, the proxigram's quantities, its bins, "Leave out ions at cut
    edges" or "One curve per feature" change -- none of which changes the field, the features or the
    surface. Canceled like `IsoFeatureWorker`."""

    finished_result = Signal(object)  # (selection, IsoProxigrams)
    failed = Signal(str)

    def __init__(
        self, x, y, z, mult, m_n, ranges, quantities, result_parts, selection, bin_width, max_distance,
        exclude_cut, per_feature, parent=None, *, event,
    ) -> None:  # fmt: skip
        super().__init__(parent)
        self._x, self._y, self._z = x, y, z
        self._mult = mult
        self._m_n = m_n
        self._ranges = ranges
        self._quantities = tuple(quantities)
        self._result_parts = result_parts
        self._selection = tuple(selection)
        self._bin_width = bin_width
        self._max_distance = max_distance
        self._exclude_cut = exclude_cut
        self._per_feature = per_feature
        self._event = event

    def run(self) -> None:
        cancel = self.cancel_event
        try:
            species_index = (
                assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=cancel)
                if _needs_species_index(self._quantities) and self._selection
                else None
            )
            proxigrams = _build_iso_proxigrams(
                self._x, self._y, self._z, self._mult, species_index, self._ranges, self._quantities,
                self._result_parts, self._selection, self._bin_width, self._max_distance, self._exclude_cut,
                self._per_feature, self._event, cancel,
            )  # fmt: skip
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if cancel.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((self._selection, proxigrams))


class CylinderProfileWorker(CancellableBusyThread):
    """Recomputes only the profile along a cylinder ROI (issue #127), off the GUI thread: when the
    cylinder, the quantities, its bin width or (for an ion or element) the species selection changes --
    none of which changes the field or the isosurface. The profile needs nothing of the full result
    (the cylinder is the selection), so it can run before there is one. Canceled like the other
    workers: no result once `request_cancel()` was called."""

    finished_result = Signal(object)  # CylinderProfile | None (no quantity)
    failed = Signal(str)

    def __init__(
        self, x, y, z, mult, m_n, ranges, quantities, cylinder, bin_width, parent=None, *, event,
    ) -> None:  # fmt: skip
        super().__init__(parent)
        self._x, self._y, self._z = x, y, z
        self._mult = mult
        self._m_n = m_n
        self._ranges = ranges
        self._quantities = tuple(quantities)
        self._cylinder = cylinder
        self._bin_width = bin_width
        self._event = event

    def run(self) -> None:
        cancel = self.cancel_event
        try:
            species_index = (
                assign_species(self._m_n, self._ranges, on_overlap="mark", cancel=cancel)
                if _needs_species_index(self._quantities)
                else None
            )
            result = _build_cylinder_profile(
                self._x, self._y, self._z, self._mult, species_index, self._ranges, self._quantities,
                self._cylinder, self._bin_width, self._event, cancel,
            )  # fmt: skip
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if cancel.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit(result)


class InterfaceView(ComputeWhenShownMixin, RestartOnChangeMixin, QWidget):
    """Interface analysis for one dataset: scalar volume, isosurface points, a fitted plane and a proxigram, in 3D + 1D.

    See the module docstring for the analysis pipeline and "Code conventions" in
    CONTRIBUTING.md ("pyqtgraph and OpenGL") for the 3D-rendering quirks this view's scene
    (`_gl_volume_common.GLVolumeScene`, plus the isosurface-point and plane
    overlays) works around.

    The controls stay usable while a computation runs: a change cancels it and starts the
    computation it needs with the new values, and the status bar offers Cancel (`_restart_run`).
    """

    EXPORT_VIEW_TITLE = "Interface analysis"
    # a full computation includes the proxigram: a proxigram change during it restarts it
    _RESTART_ORDER = ("_recompute_proxigram", "_recompute")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_restart_run()

        self._dataset = None
        self._bounds: tuple[float, float, float, float, float, float] | None = None
        self._bounds_worker: BoundsWorker | None = None
        self._worker: InterfaceWorker | None = None
        self._proxigram_worker: ProxigramWorker | None = None
        # The isosurface mode (issue #109): its workers, one mesh item per feature shown, the curves
        # of "One curve per feature", and the proxigrams on display (re-sliced by "Minimum ions per bin").
        self._iso_worker: IsoFeatureWorker | None = None
        self._iso_proxigram_worker: IsoProxigramWorker | None = None
        self._cylinder_worker: CylinderProfileWorker | None = None
        self._feature_items: dict[int, ContextMeshItem] = {}
        self._feature_curves: list[tuple[pg.PlotDataItem, pg.ErrorBarItem]] = []
        # The ions' and elements' curves of the lower plot (issue #148), drawn anew with every result.
        self._concentration_curves: list[tuple[pg.PlotDataItem, pg.ErrorBarItem]] = []
        self._last_concentration_y_max: float | None = None
        self._proxigram_series: str | None = None  # the proxigram curve's series in a data export
        self._last_iso_proxigrams: IsoProxigrams | None = None
        self._selection_updating = False  # the table's selection is being set from code
        self._valid_share_text = ""  # the isosurface mode's hint: too few voxels count
        self._lost_selection_text = ""  # its hint: selected features that the last computation did not find
        self._carry_base: IsoResult | None = None  # the features whose selection the next computation carries
        # The field's voxel counts of the last computation (issue #68): minimum occupancy,
        # smoothing and threshold do not count the ions again (`InterfaceWorker`, `_volume_key`).
        self._volume_cache = LastResult()
        self._last_result: InterfaceResult | None = None
        # Same feedback-loop guard as PmeVolumeView — see its docstring and
        # _on_levels_changed below.
        self._updating_color_bar_levels = False
        # Set by _position_proxigram, read back by _reset_proxigram_zoom —
        # same "remember the last data-derived range so double-click can
        # return to it" pattern as correlations_view.py's own
        # _last_profile_edges/_last_profile_y_max.
        self._last_proxigram_edges: np.ndarray | None = None
        self._last_proxigram_y_max: float | None = None
        # Kept so _on_proxigram_min_ions_changed can re-slice by the new
        # threshold without recomputing (n_ions per bin is already known)
        # — same reasoning as correlations_view.py's own
        # _last_profile_result for its PME-vs-field profile.
        self._last_proxigram_result: ProxigramCurves | None = None

        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Plane", userData=_MODE_PLANE)
        self._mode_combo.addItem("Isosurface", userData=_MODE_ISOSURFACE)
        self._mode_combo.setCurrentIndex(self._mode_combo.findData(DEFAULT_MODE))
        self._mode_combo.setToolTip(
            "Plane: one plane is fitted through the points where the field crosses the threshold, "
            "and the proxigram is taken normal to it -- for one flat phase or grain boundary. "
            "Isosurface: the surface at the threshold itself, split into connected features "
            "(regions above or below the threshold), with a proxigram over the distance to the "
            "surface of the selected features -- for clusters, diffuse regions or several boundaries."
        )
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self._field_combo = QComboBox()
        self._field_combo.addItem("Concentration", userData=_FIELD_CONCENTRATION)
        self._field_combo.addItem("Local PME", userData=_FIELD_PME)
        self._field_combo.setCurrentIndex(self._field_combo.findData(DEFAULT_FIELD_KIND))
        self._field_combo.setToolTip(
            "Scalar field the isosurface is drawn through, i.e. what defines where the "
            "interface is: a target species' local concentration, or the local PME "
            "(fraction of ions with multiplicity > 1, as in the 3D PME volume view). "
            "Concentration needs a range file. Independent of \"Proxigram quantities\" below "
            "— the two are independent, which makes it possible to "
            "define the interface chemically (a concentration isosurface) and then look at "
            "PME across it, one of the more useful combinations for a multiple-event analysis tool."
        )
        self._field_combo.currentIndexChanged.connect(self._on_field_kind_changed)

        # The proxigram's quantities (issue #148): any of the local PME, ranged ions and elements,
        # chosen in a menu (`_proxigram_quantities`); independent of the field and its target species.
        # A change re-slices only the proxigram against the plane or surface already found.
        self._resolving_target_ion = False
        self._quantity_button = QuantityButton()
        self._quantity_button.changed.connect(self._on_proxigram_quantity_changed)
        # From a single "Proxigram quantity" of "Concentration" remembered before issue #148: the
        # target species' ion is chosen once the dataset's species are known (`_resolve_target_ion`).

        self._species_combo = QComboBox()
        self._species_combo.setToolTip(
            "Target species of a concentration field (\"Field: Concentration\"); enabled then. The "
            "proxigram's ions are chosen in \"Proxigram quantities\", independently of it."
        )
        self._species_combo.currentIndexChanged.connect(self._on_target_species_changed)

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
            "Minimum ranged-ion count a voxel needs for its field value to be trusted; "
            "voxels below it are NaN and excluded from both the volume and the isosurface. "
            "For local PME specifically, a voxel with only a few ions can only take a few "
            "discrete PME values (k/n), so the isosurface ends up following jumps between "
            "those discrete values — noise, not the actual interface — instead of a genuine "
            "PME gradient. This needs a few dozen ions per voxel before it becomes a reliable "
            "number."
        )
        self._min_counts_spin.setKeyboardTracking(False)
        self._min_counts_spin.valueChanged.connect(self._recompute)

        self._smooth_checkbox = QCheckBox("Smooth")
        self._smooth_checkbox.setChecked(DEFAULT_SMOOTH)
        self._smooth_checkbox.setToolTip(
            "Gaussian-smooth the field before extracting the isosurface "
            "— reduces voxel-grid noise in the isosurface points and the plane fit through "
            "them. On by default: at typical voxel occupancy, local-PME shot noise between "
            "neighboring voxels is close to an order of magnitude larger than the field's "
            "actual change across a real interface, so without smoothing the isosurface — "
            "and the plane fit through it — mostly follows that noise rather than the "
            "interface (see the user guide: Interface, \"Why smoothing before the plane fit is necessary\")."
        )
        self._smooth_checkbox.toggled.connect(self._on_smooth_toggled)

        self._sigma_spin = DoubleSpinBox()
        self._sigma_spin.setDecimals(2)
        self._sigma_spin.setRange(0.05, 1000.0)
        self._sigma_spin.setSingleStep(0.5)
        self._sigma_spin.setValue(DEFAULT_SIGMA)
        self._sigma_spin.setSuffix(" nm")
        self._sigma_spin.setEnabled(DEFAULT_SMOOTH)
        self._sigma_spin.setToolTip("Gaussian smoothing sigma, in nm (converted to voxels internally).")
        self._sigma_spin.setKeyboardTracking(False)
        self._sigma_spin.valueChanged.connect(self._on_plane_sigma_changed)

        # The isosurface mode's own sigma (issue #109): smoothing shrinks a curved surface by about
        # sigma^2 / R, so it starts at one voxel rather than the plane mode's 8 nm. Shown in place
        # of `_sigma_spin` in that mode.
        self._iso_sigma_spin = DoubleSpinBox()
        self._iso_sigma_spin.setDecimals(2)
        self._iso_sigma_spin.setRange(0.05, 1000.0)
        self._iso_sigma_spin.setSingleStep(0.5)
        self._iso_sigma_spin.setValue(DEFAULT_ISO_SIGMA)
        self._iso_sigma_spin.setSuffix(" nm")
        self._iso_sigma_spin.setToolTip(
            "Gaussian smoothing sigma of the isosurface mode, in nm. Smoothing moves a curved surface "
            "inwards by about sigma squared over its radius: a feature of 12 nm radius by about "
            "0.3 nm at 2 nm, by about 1.3 nm at 4 nm. Without smoothing, voxel noise makes many small "
            "features (see \"Minimum feature size\")."
        )
        self._iso_sigma_spin.setKeyboardTracking(False)
        self._iso_sigma_spin.setVisible(False)
        self._iso_sigma_spin.valueChanged.connect(self._on_iso_setting_changed)

        self._side_combo = QComboBox()
        self._side_combo.addItem("Above threshold", userData="above")
        self._side_combo.addItem("Below threshold", userData="below")
        self._side_combo.setCurrentIndex(self._side_combo.findData(DEFAULT_ISO_SIDE))
        self._side_combo.setToolTip(
            "Which side of the threshold the features are: regions of a field at or above it (e.g. "
            "an enrichment), or below it (a depletion). The proxigram's distance is positive inside "
            "the selected features either way."
        )
        self._side_combo.currentIndexChanged.connect(self._on_iso_setting_changed)

        self._margin_spin = DoubleSpinBox()
        self._margin_spin.setDecimals(1)
        self._margin_spin.setRange(0.0, 1000.0)
        self._margin_spin.setSingleStep(1.0)
        self._margin_spin.setValue(DEFAULT_MARGIN)
        self._margin_spin.setSuffix(" nm")
        self._margin_spin.setToolTip(
            "Voxels this close to the specimen's surface do not count, in both modes (0: all count). "
            "The local PME of the outer shell of a specimen can differ from its inside. In the plane mode such voxels are left out of "
            "the isosurface points and the ions in them out of the proxigram, which otherwise has a "
            "lower plateau than the inside; in the isosurface mode, without a margin the surface can "
            "wrap the specimen and the proxigram measures the distance to its side. The surface is "
            "\"outside\" the voxels below the minimum occupancy that reach the edge of the grid; holes "
            "inside the specimen keep no margin. With a restricted region, ions outside it are not "
            "affected (their voxels are not known)."
        )
        self._margin_spin.setKeyboardTracking(False)
        self._margin_spin.valueChanged.connect(self._on_margin_changed)

        self._min_feature_spin = SpinBox()
        self._min_feature_spin.setRange(1, 1_000_000_000)
        self._min_feature_spin.setValue(DEFAULT_ISO_MIN_FEATURE_VOXELS)
        self._min_feature_spin.setSuffix(" voxels")
        self._min_feature_spin.setToolTip(
            "Features of fewer voxels than this are left out (no surface, not in the list): small "
            "regions across the threshold are mostly voxel noise, the more so without smoothing."
        )
        self._min_feature_spin.setKeyboardTracking(False)
        self._min_feature_spin.valueChanged.connect(self._on_iso_setting_changed)

        self._exclude_cut_checkbox = QCheckBox("Leave out ions at cut edges")
        self._exclude_cut_checkbox.setChecked(False)
        self._exclude_cut_checkbox.setToolTip(
            "Leave out of the proxigram the ions whose nearest surface point is probably on an edge "
            "where the surface is cut off (by the specimen's edge, the margin or the region): their "
            "distance runs to that edge, not across the surface. In a narrow specimen this can be "
            "a large share of the ions."
        )
        self._exclude_cut_checkbox.toggled.connect(self._on_iso_proxigram_setting_changed)

        self._curve_per_feature_checkbox = QCheckBox("One curve per feature")
        self._curve_per_feature_checkbox.setChecked(False)
        self._curve_per_feature_checkbox.setToolTip(
            "Besides the proxigram of the selection (the distance to the nearest selected surface), "
            f"one curve per selected feature, over the distance to its own surface; for at most "
            f"{MAX_FEATURE_CURVES} selected features. Each curve has the color of its feature."
        )
        self._curve_per_feature_checkbox.toggled.connect(self._on_iso_proxigram_setting_changed)

        self._threshold_spin = DoubleSpinBox()
        self._threshold_spin.setDecimals(3)
        self._threshold_spin.setRange(0.0, 1.0)
        self._threshold_spin.setSingleStep(0.01)
        self._threshold_spin.setValue(DEFAULT_THRESHOLD)
        self._threshold_spin.setToolTip(
            "Isosurface level: the field value the isosurface points (and the plane fit "
            "through them) are extracted at. Both fields are fractions in [0, 1]."
        )
        self._threshold_spin.setKeyboardTracking(False)
        self._threshold_spin.valueChanged.connect(self._recompute)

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

        self._fixed_range_checkbox = QCheckBox("Fix range to 0–1")
        self._fixed_range_checkbox.setChecked(True)
        self._fixed_range_checkbox.setToolTip(
            "Color range 0-1 (checked, matching the legacy application) makes figures from "
            "different datasets directly comparable by eye, for both local PME and "
            "concentration — both are fractions naturally bounded to [0, 1]. Unchecked, the "
            "range instead auto-scales to this dataset's own field min/max, which can make "
            "subtle variation within one dataset easier to see at the cost of that "
            "comparability."
        )
        self._fixed_range_checkbox.toggled.connect(self._on_fixed_range_toggled)

        self._interpolation_slider = QSlider(Qt.Orientation.Horizontal)
        self._interpolation_slider.setRange(0, 100)
        self._interpolation_slider.setValue(DEFAULT_INTERPOLATION_PERCENT)
        self._interpolation_slider.setFixedWidth(100)
        self._interpolation_slider.setToolTip(
            "Blend between sharp voxel boundaries (0%) and full interpolation between "
            "neighboring voxels (100%). What is "
            "interpolated is the field value, with its color looked up only afterwards, and "
            "only within each drawn slice, never between two of them; within a slice every "
            "square of four neighboring voxels is split along a diagonal into two triangles, "
            "so a faint diagonal facet pattern that follows the voxel grid is expected, not a "
            "rendering artifact; voxels below "
            "\"Minimum occupancy\" are left out of the average rather than counted as a "
            "value of zero, so a voxel at the edge of the specimen keeps a meaningful color. "
            "Affects only how the volume is drawn, never the underlying data — moving it "
            "does not recompute anything."
        )
        self._interpolation_slider.valueChanged.connect(self._on_interpolation_changed)

        self._interpolation_spin = percent_spin_box(DEFAULT_INTERPOLATION_PERCENT)
        self._interpolation_spin.setToolTip(self._interpolation_slider.toolTip())
        self._interpolation_spin.valueChanged.connect(self._on_interpolation_changed)

        # Isosurface mode only: the volume of the field can lie over the surfaces as a veil, so it can be
        # switched off there; on by default (issue #109). The plane mode always shows it.
        self._show_volume_checkbox = QCheckBox("Show PME volume")
        self._show_volume_checkbox.setChecked(True)
        self._show_volume_checkbox.setToolTip(
            "Isosurface mode: draw the volume of the field (local PME, or the concentration) behind the "
            "surfaces. On by default. The volume can veil the surfaces: switch it off to see them more "
            "clearly (the surfaces and the proxigram say what it would show). Opacity, color scale and "
            "range, color bar and interpolation act on this volume only. The plane mode always shows it."
        )
        self._show_volume_checkbox.toggled.connect(self._on_show_volume_toggled)

        self._show_direction_checkbox = QCheckBox("Show direction")
        self._show_direction_checkbox.setChecked(True)
        self._show_direction_checkbox.setToolTip(
            "Small arrows in the 3D image that point to the positive side of the proxigram's distance. "
            "Isosurface mode: a few on the surface of each selected feature, pointing inside. Plane mode: "
            "one along the plane's normal, from its centroid towards the higher field. The arrows are part "
            "of the exported 3D image."
        )
        self._show_direction_checkbox.toggled.connect(self._on_show_direction_toggled)

        self._show_axes_checkbox = QCheckBox("Show axes")
        self._show_axes_checkbox.setChecked(True)
        self._show_axes_checkbox.setToolTip(
            "Hide the axis cross and its x/y/z labels, showing a scale bar instead."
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
            "dataset — unlike the color bar's or the proxigram's own \"reset\" (see their "
            "tooltips), there is no mouse gesture that does this, since dragging/scrolling "
            "in the 3D view always rotates, pans or zooms rather than resetting."
        )
        self._reset_view_button.clicked.connect(self._reset_camera_view)

        # ROI bounds default to a wide, dataset-agnostic range until
        # set_dataset/_on_bounds fills them in with the actual extent (see
        # _on_bounds) — the spin boxes exist and are wired up before any
        # dataset is loaded, so they need *some* range from construction.
        self._roi_spins: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        for axis in ("x", "y", "z"):
            lo_spin = DoubleSpinBox()
            hi_spin = DoubleSpinBox()
            for spin in (lo_spin, hi_spin):
                spin.setDecimals(2)
                spin.setRange(-1_000_000.0, 1_000_000.0)
                spin.setSingleStep(1.0)
                spin.setSuffix(" nm")
                spin.setKeyboardTracking(False)
                spin.setEnabled(False)
                spin.valueChanged.connect(self._on_roi_bounds_changed)
            lo_spin.setToolTip(f"Lower {axis} bound of the region the analysis is restricted to.")
            hi_spin.setToolTip(f"Upper {axis} bound of the region the analysis is restricted to.")
            self._roi_spins[axis] = (lo_spin, hi_spin)

        self._roi_checkbox = QCheckBox("Restrict to region")
        self._roi_checkbox.setToolTip(
            "Restrict the scalar field — and therefore the isosurface points and the plane "
            "fit through them — to a cuboid region, rather than the whole dataset. Useful for "
            "a layered specimen with more than one interface (the plane fit has no way to notice "
            "several interfaces in its input and would average them into one meaningless "
            "plane) or to cut away a beveled or oddly reconstructed tip surface. The chosen "
            "region is drawn as a wireframe box so its position can be judged against the "
            "isosurface points and the plane."
        )
        self._roi_checkbox.toggled.connect(self._on_roi_toggled)

        self._proxigram_bin_width_spin = DoubleSpinBox()
        self._proxigram_bin_width_spin.setDecimals(2)
        self._proxigram_bin_width_spin.setRange(0.01, 1000.0)
        self._proxigram_bin_width_spin.setSingleStep(0.1)
        self._proxigram_bin_width_spin.setValue(DEFAULT_PROXIGRAM_BIN_WIDTH)
        self._proxigram_bin_width_spin.setSuffix(" nm")
        self._proxigram_bin_width_spin.setKeyboardTracking(False)
        self._proxigram_bin_width_spin.setToolTip(
            "Width of each distance bin in the proxigram (step two below), binned by signed "
            "distance to the fitted plane. Re-slices only the proxigram against the "
            "already-fitted plane, like \"Proxigram quantities\" — never rebuilds the field, "
            "the isosurface or the plane fit."
        )
        self._proxigram_bin_width_spin.valueChanged.connect(self._recompute_proxigram)

        self._proxigram_max_distance_spin = DoubleSpinBox()
        self._proxigram_max_distance_spin.setDecimals(1)
        self._proxigram_max_distance_spin.setRange(0.1, 1_000_000.0)
        self._proxigram_max_distance_spin.setSingleStep(5.0)
        self._proxigram_max_distance_spin.setValue(DEFAULT_PROXIGRAM_MAX_DISTANCE)
        self._proxigram_max_distance_spin.setSuffix(" nm")
        self._proxigram_max_distance_spin.setKeyboardTracking(False)
        self._proxigram_max_distance_spin.setToolTip(
            "Maximum distance from the fitted plane considered on each side for the proxigram "
            "— the whole slab is twice this. Independent of \"Restrict to region\": narrowing "
            "that box narrows which points the plane itself is fit through, not how far the "
            "proxigram looks once the plane exists. Re-slices only the proxigram, like "
            "\"Proxigram quantities\" and \"Proxigram bin width\" — never rebuilds the field, "
            "the isosurface or the plane fit."
        )
        self._proxigram_max_distance_spin.valueChanged.connect(self._on_max_distance_changed)

        self._proxigram_min_ions_spin = SpinBox()
        self._proxigram_min_ions_spin.setRange(1, 1_000_000)
        self._proxigram_min_ions_spin.setValue(DEFAULT_PROXIGRAM_MIN_IONS_PER_BIN)
        self._proxigram_min_ions_spin.setKeyboardTracking(False)
        self._proxigram_min_ions_spin.setToolTip(
            "Bins with fewer ions than this are left out of the proxigram: their estimate "
            "and error bar are unreliable at low count. Purely a display filter — re-slices the "
            "already computed proxigram rather than recomputing it."
        )
        self._proxigram_min_ions_spin.valueChanged.connect(self._on_proxigram_min_ions_changed)

        # The cylinder ROI (issue #127): a profile along the axis of a cylinder placed by hand, in place
        # of the proxigram across the isosurface. Its fields, the mouse in the 3D image (`eventFilter`)
        # and the two buttons set the same cylinder; the profile is computed once the fields have been
        # still for `CYLINDER_DEBOUNCE_MS`, or when a drag ends -- never on every mouse move.
        self._profile_combo = QComboBox()
        self._profile_combo.addItem("Isosurface proxigram", userData=_PROFILE_PROXIGRAM)
        self._profile_combo.addItem("Cylinder ROI (manual)", userData=_PROFILE_CYLINDER)
        self._profile_combo.setCurrentIndex(self._profile_combo.findData(DEFAULT_PROFILE))
        self._profile_combo.setToolTip(
            "What the profile beside the 3D image is taken along. Isosurface proxigram: across the "
            "interface the mode finds (the distance to the fitted plane, or to the selected features' "
            "surface). Cylinder ROI: along the axis of a cylinder you place in the 3D image -- only the "
            "ions inside the cylinder, binned by their position along its axis, 0 at its center. Same "
            "quantity, bin width, error bars and export as the proxigram."
        )
        self._profile_combo.currentIndexChanged.connect(self._on_profile_changed)

        def cylinder_spin(decimals, lo, hi, step, value, suffix, tip):
            spin = DoubleSpinBox()
            spin.setDecimals(decimals)
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            spin.setToolTip(tip)
            spin.valueChanged.connect(self._on_cylinder_field_changed)
            return spin

        center_tip = (
            "{} of the cylinder's center in nm: position 0 of its profile. Kept within the dataset's "
            "bounding box. Drag the selected cylinder in the 3D image to move it in the plane of the screen."
        )
        self._cylinder_center_spins = tuple(
            cylinder_spin(2, -1_000_000.0, 1_000_000.0, 1.0, 0.0, " nm", center_tip.format(axis)) for axis in "xyz"
        )
        self._cylinder_radius_spin = cylinder_spin(
            2, 0.1, 100_000.0, 0.5, DEFAULT_CYLINDER_RADIUS, " nm",
            "Radius of the cylinder in nm: only the ions within it from the axis are in the profile. "
            "A wide cylinder has more ions per bin (smaller error bars), but smears a boundary that is not "
            "normal to its axis over its width.",
        )  # fmt: skip
        self._cylinder_length_spin = cylinder_spin(
            2, 0.1, 1_000_000.0, 1.0, DEFAULT_CYLINDER_LENGTH, " nm",
            "Length of the cylinder in nm: its profile runs from minus to plus half of it.",
        )  # fmt: skip
        self._cylinder_theta_spin = cylinder_spin(
            1, 0.0, 180.0, 5.0, 0.0, "°",
            "Direction of the axis: polar angle θ from +z in degrees (0: along +z, 180: along -z). The "
            "profile's position grows in the axis' direction (the arrowhead in the 3D image). Ctrl+drag "
            "the selected cylinder to tilt it.",
        )  # fmt: skip
        self._cylinder_phi_spin = cylinder_spin(
            1, -180.0, 180.0, 5.0, 0.0, "°",
            "Direction of the axis: azimuth φ in degrees, from +x towards +y. Has no effect along z "
            "(θ 0 or 180).",
        )  # fmt: skip
        self._cylinder_phi_spin.setWrapping(True)
        self._axis_z_button = QPushButton("Axis along z")
        self._axis_z_button.setToolTip("Turn the cylinder's axis to +z (θ = 0), about its center.")
        self._axis_z_button.clicked.connect(self._on_axis_along_z)
        self._axis_view_button = QPushButton("Axis along view")
        self._axis_view_button.setToolTip(
            "Turn the cylinder's axis to the direction the 3D image is looked at (into the screen), about "
            "its center: a cylinder seen end-on."
        )
        self._axis_view_button.clicked.connect(self._on_axis_along_view)
        self._axis_normal_button = QPushButton("Axis along plane normal")
        self._axis_normal_button.clicked.connect(self._on_axis_along_plane_normal)
        self._plane_dataset = None  # the dataset the plane result on display was computed from
        self._show_markers_checkbox = QCheckBox("Show interface markers")
        self._show_markers_checkbox.setChecked(True)
        self._show_markers_checkbox.setToolTip(
            "Where the cylinder's axis crosses the isosurface on display (the threshold of the field; in "
            "the isosurface mode only the surfaces of features that are drawn), within its length: a dashed "
            "line with its position in the profile, a ring on the axis in the 3D image. Also in the export. "
            "No isosurface or no crossing: no marker."
        )
        self._show_markers_checkbox.toggled.connect(self._on_show_markers_toggled)
        self._cylinder_timer = QTimer(self)  # owned by the view, goes with it (see "Code conventions" in CONTRIBUTING.md)
        self._cylinder_timer.setSingleShot(True)
        self._cylinder_timer.setInterval(CYLINDER_DEBOUNCE_MS)
        self._cylinder_timer.timeout.connect(self._on_cylinder_timer)
        self._cylinder_updating = False  # several fields set at once: one update afterwards
        self._cylinder_selected = False
        self._cylinder_press: tuple[QPointF, bool] | None = None  # a left press in the 3D image, and whether it hit
        self._cylinder_drag: str | None = None  # "move" or "tilt" while the selected cylinder is dragged
        self._cylinder_drag_moved = False
        self._cylinder_drag_start: tuple[np.ndarray, np.ndarray, float] | None = None  # center, axis, phi
        self._cylinder_markers = np.zeros(0)  # where the axis crosses the isosurface on display
        self._marker_lines: list[pg.InfiniteLine] = []

        # The settings changed most often stay in one row; the others sit in collapsible groups below
        # it (issue #113, `_settings_group`), closed until opened; the isosurface mode's own group
        # exists only in that mode. The panel is made below, after the color fields have joined the rows.
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Mode:"))
        controls.addWidget(self._mode_combo)
        controls.addWidget(QLabel("Profile:"))
        controls.addWidget(self._profile_combo)
        controls.addWidget(QLabel("Field:"))
        controls.addWidget(self._field_combo)
        controls.addWidget(QLabel("Target species:"))
        controls.addWidget(self._species_combo)
        controls.addWidget(QLabel("Voxel size:"))
        controls.addWidget(self._bin_size_spin)
        controls.addWidget(QLabel("Threshold:"))
        controls.addWidget(self._threshold_spin)
        controls.addWidget(self._reset_view_button)
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Minimum occupancy:"))
        grid_row.addWidget(self._min_counts_spin)
        grid_row.addWidget(self._smooth_checkbox)
        grid_row.addWidget(self._sigma_spin)
        grid_row.addWidget(self._iso_sigma_spin)

        # Remembered across sessions (`_view_settings`): the method and display settings. Not the
        # target species, the region (its bounds come from the dataset), the fitted plane or the
        # camera.
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("field", self._field_combo),
            ("voxel_size", self._bin_size_spin), ("min_occupancy", self._min_counts_spin),
            ("smooth", self._smooth_checkbox), ("smoothing_sigma", self._sigma_spin),
            ("threshold", self._threshold_spin), ("opacity", self._opacity_spin),
            ("colormap", self._colormap_combo), ("fix_range", self._fixed_range_checkbox),
            ("interpolation", self._interpolation_spin), ("show_axes", self._show_axes_checkbox),
            ("grid", self._grid_checkbox),
            ("proxigram_bin_width", self._proxigram_bin_width_spin),
            ("proxigram_max_distance", self._proxigram_max_distance_spin),
            ("proxigram_min_ions", self._proxigram_min_ions_spin),
            ("mode", self._mode_combo), ("iso_smoothing_sigma", self._iso_sigma_spin),
            ("iso_side", self._side_combo), ("margin", self._margin_spin),
            ("iso_min_feature_size", self._min_feature_spin), ("iso_exclude_cut_edge", self._exclude_cut_checkbox),
            ("iso_curve_per_feature", self._curve_per_feature_checkbox),
            ("iso_show_volume", self._show_volume_checkbox),
            ("show_direction", self._show_direction_checkbox),
            # issue #127; the cylinder's center, radius and length start from the dataset
            # (`_set_cylinder_from_dataset`, `ViewSettings.set_default`)
            ("profile", self._profile_combo), ("show_markers", self._show_markers_checkbox),
            *zip(_CYLINDER_KEYS, self._cylinder_spins()),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        # The proxigram's quantities (issue #148), ions and elements by name (`_proxigram_quantities`).
        self._view_settings.add_value(
            "proxigram_quantities", self._quantity_button.selection, self._quantity_button.set_selection,
            selection_problem, [self._quantity_button.changed], controls=[self._quantity_button],
        )  # fmt: skip
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        display_row = QHBoxLayout()
        display_row.addWidget(self._show_volume_checkbox)
        display_row.addWidget(self._show_direction_checkbox)
        display_row.addWidget(QLabel("Opacity:"))
        display_row.addWidget(self._opacity_slider)
        display_row.addWidget(self._opacity_spin)
        display_row.addWidget(QLabel("Color scale:"))
        display_row.addWidget(self._colormap_combo)
        display_row.addWidget(self._fixed_range_checkbox)
        display_row.addWidget(QLabel("Interpolation:"))
        display_row.addWidget(self._interpolation_slider)
        display_row.addWidget(self._interpolation_spin)
        display_row.addWidget(self._show_axes_checkbox)
        display_row.addWidget(self._grid_checkbox)

        region_row = QHBoxLayout()
        region_row.addWidget(self._roi_checkbox)
        for axis in ("x", "y", "z"):
            lo_spin, hi_spin = self._roi_spins[axis]
            region_row.addWidget(QLabel(f"{axis}:"))
            region_row.addWidget(lo_spin)
            region_row.addWidget(QLabel("to"))
            region_row.addWidget(hi_spin)
        region_row.addWidget(QLabel("Margin to surface:"))
        region_row.addWidget(self._margin_spin)

        proxigram_row = QHBoxLayout()
        proxigram_row.addWidget(QLabel("Proxigram quantities:"))
        proxigram_row.addWidget(self._quantity_button)
        proxigram_row.addWidget(QLabel("Proxigram bin width:"))
        proxigram_row.addWidget(self._proxigram_bin_width_spin)
        self._max_distance_label = QLabel("Maximum distance:")  # the proxigram's only: hidden with a cylinder
        proxigram_row.addWidget(self._max_distance_label)
        proxigram_row.addWidget(self._proxigram_max_distance_spin)
        proxigram_row.addWidget(QLabel("Minimum ions per bin:"))
        proxigram_row.addWidget(self._proxigram_min_ions_spin)

        # The isosurface mode's own settings (issue #109), on a row of their own, shown in that mode.
        self._iso_row_widgets = (
            QLabel("Features:"), self._side_combo,
            QLabel("Minimum feature size:"), self._min_feature_spin, self._exclude_cut_checkbox,
            self._curve_per_feature_checkbox,
        )  # fmt: skip
        iso_row = QHBoxLayout()
        for widget in self._iso_row_widgets:
            iso_row.addWidget(widget)

        # The cylinder ROI's settings (issue #127), on two rows of their own, shown with that profile.
        x_spin, y_spin, z_spin = self._cylinder_center_spins
        cylinder_widgets = (
            QLabel("Center x:"), x_spin, QLabel("y:"), y_spin, QLabel("z:"), z_spin,
            QLabel("Radius:"), self._cylinder_radius_spin, QLabel("Length:"), self._cylinder_length_spin,
        )  # fmt: skip
        axis_widgets = (
            QLabel("Axis θ:"), self._cylinder_theta_spin, QLabel("φ:"), self._cylinder_phi_spin,
            self._axis_z_button, self._axis_view_button, self._axis_normal_button, self._show_markers_checkbox,
        )  # fmt: skip
        self._cylinder_row_widgets = (*cylinder_widgets, *axis_widgets)
        cylinder_row = QHBoxLayout()
        for widget in cylinder_widgets:
            cylinder_row.addWidget(widget)
        axis_row = QHBoxLayout()
        for widget in axis_widgets:
            axis_row.addWidget(widget)

        self._explanation_label = CollapsibleExplanation(
            "Locates an interface by a plane fit, or features by their isosurface, with a proxigram across it.",
            "\"Field\" (target species concentration, or local PME) on a grid of cubic "
            "voxels, optionally smoothed, decides where the interface is: the threshold "
            "selects an isosurface through it, and the isosurface points (white) are fit "
            "with a best-fit plane (translucent overlay) to approximate a single, "
            "sufficiently flat interface. This assumes exactly one interface is in view — "
            "a layered specimen with more than one boundary, or a curved/faceted one, will "
            "not be fit well.\n\n"
            "Drag to rotate, right-drag to pan, scroll to zoom; compare the plane against the "
            "isosurface points to judge whether it actually sits on the interface, and "
            "check the RMS distance below against the voxel size. The plane summary below "
            "also breaks the isosurface points down by which grid axis (x, y or z) each "
            "crossing came from: a well-resolved, planar interface concentrates crossings "
            "on whichever axis is most nearly perpendicular to it, while a roughly even "
            "three-way split across all three axes means the field is isotropically noisy "
            "and the plane fit is not meaningful, regardless of how small its RMS distance "
            "looks. \"Restrict to region\" limits the field, the isosurface points and the "
            "plane fit to a cuboid, shown as a wireframe box, instead of the whole dataset. "
            "Voxels closer to the specimen's surface than \"Margin to surface\" do not count "
            "(neither in the field nor, below, in the proxigram): the PME of a specimen's outer "
            "shell is often lower than its inside, which would pull the proxigram's lower plateau "
            "down; set it to 0 to count everything.\n\n"
            "Once a plane is fit, the \"Proxigram quantities\" — any of the local PME, the "
            "concentration of ranged ions among all ranged ions, and the atomic composition of elements "
            "(the ions decomposed into their atoms as in the Composition tab), independently chosen from "
            "\"Field\" above — are plotted (right) as a function "
            "of signed distance to the plane, over the \"Maximum distance\" slab either side, binned by \"Proxigram bin "
            "width\": the PME in the upper plot, ions and elements in at.% in the lower one. Bins with "
            "fewer than \"Minimum ions per bin\" ions (ranged ions for ions and elements) are left out as "
            "unreliable. The distance is positive on the side where the field is higher "
            "(its mean within three voxels of the plane, on either side, decides), so the "
            "axis does not flip between runs; it is negative on the other side. The two are independent on purpose: the most useful combination "
            "for a multiple-event analysis tool is often to define the interface chemically — a "
            "concentration isosurface — and then plot local PME across it, which a "
            "field-linked proxigram could never show. Interpolation smooths the displayed "
            "volume and hides the actual voxel resolution — set it to 0% to see the raw "
            "voxel grid.\n\n"
            "\"Mode: Isosurface\" keeps the surface itself instead of a plane: the field's surface "
            "at the threshold, split into features -- connected regions of voxels above (or below) "
            "the threshold. Voxels with fewer ions than \"Minimum occupancy\", or closer to the "
            "specimen's surface than \"Margin to surface\", do not count: they lie on neither side, "
            "and no surface runs through them. The margin is there because the PME of a specimen's "
            "outer shell can differ from its inside, and the surface would otherwise wrap the "
            "specimen. The table lists every feature with its size, ions, centroid and its field "
            "value as a whole; select one, several or all. Selected features are drawn in color, "
            "the others gray, with the volume of the field behind them (\"Show PME volume\" in Display): "
            "it can veil the surfaces, switch it off to see them more clearly. The proxigram shows the proxigram "
            "quantity over the signed distance "
            "to the nearest selected surface (positive inside), from the ions in voxels that count. "
            "A feature marked \"cut\" touches the edge of the region that counts -- the specimen's "
            "edge, the margin, the chosen region: its surface is cut off there, and ions near that "
            "edge measure their distance to the edge rather than across the surface (\"Leave out "
            "ions at cut edges\"). Smoothing moves a curved surface inwards by about sigma squared "
            "over its radius, so it shrinks small features -- hence the isosurface mode's own, smaller "
            "sigma. Pole and zone lines appear as columnar features along z, running through the "
            "whole specimen: they come from how the ions are evaporated and detected along "
            "crystallographic directions, not from a structure of the specimen.\n\n"
            "\"Profile: Cylinder ROI\" takes the profile along a cylinder you place instead: only the "
            "ions inside it, over their position along its axis -- 0 at the cylinder's center, positive "
            "towards the arrowhead -- with the proxigram's quantity, bin width and error bars. Click the "
            "cylinder to select it; drag it to move it in the plane of the screen, Ctrl+drag to tilt its "
            "axis; a click beside it or Esc deselects it, and a drag beside it turns the camera as "
            "usual. The fields in \"Cylinder ROI\" set the same numbers. The profile is computed once you "
            "let go. Dashed lines (rings in the 3D image) mark where the axis crosses the isosurface. "
            "Unlike the proxigram, the cylinder measures along a direction you choose, not normal to the "
            "surface: a boundary oblique to the axis is smeared over the cylinder's width, a cylinder "
            "normal to it shows it sharp.\n\n"
            "Error bars are statistical errors taken over events rather than ions, since the ions of one event are not independent: each event contributes the ions it has in a bin (ratio estimator over events; user guide: appendix A, \"Local fractions and composition\")."
        )
        self._explanation_label.set_code_reference("Interface analysis")

        self._warning_label = QLabel()
        self._warning_label.setWordWrap(True)
        self._warning_label.setStyleSheet("color: #b45309; font-weight: bold;")
        self._warning_label.setVisible(False)

        self._error_banner = ErrorBanner()

        self._gl_view = OrthographicGLViewWidget()
        self._gl_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._scene = GLVolumeScene(self._gl_view)

        self._volume_item = AdjustableInterpolationVolumeItem(
            sliceDensity=1,
            interpolation=DEFAULT_INTERPOLATION_PERCENT / 100,
            colormap_name=DEFAULT_COLORMAP,
        )
        self._gl_view.addItem(self._volume_item)

        # Every GL item here compiles its shader programs per GL context (issue #77): pyqtgraph's
        # one program for all contexts failed in a view shown in a window of its own (the tests).
        self._points_item = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), size=4.0, pxMode=True, glOptions="translucent"
        )
        per_context_program(self._points_item, gl.GLScatterPlotItem)
        self._gl_view.addItem(self._points_item)

        # A single quad (see _plane_quad_vertices), hidden until the first
        # result has at least 3 isosurface points to fit a plane through.
        self._plane_item = ContextMeshItem(
            meshdata=gl.MeshData(vertexes=np.zeros((4, 3)), faces=_PLANE_QUAD_FACES),
            smooth=False,
            drawFaces=True,
            drawEdges=True,
            glOptions="translucent",
        )
        self._plane_item.setVisible(False)
        self._gl_view.addItem(self._plane_item)

        # The direction of the proxigram's positive side (issue #117): in front of the surfaces and
        # the volume like them (FEATURE_DEPTH_VALUE), opaque.
        self._arrow_item = DirectionArrowItem()
        self._arrow_item.setDepthValue(FEATURE_DEPTH_VALUE)
        self._gl_view.addItem(self._arrow_item)

        # Wireframe box for the ROI (see _roi_checkbox/_roi_spins above and
        # _update_roi_box below), so its position can be judged against the
        # isosurface points and fitted plane rather than only read off the
        # spin box numbers. GLBoxItem draws through GLLinePlotItem's plain
        # glDrawArrays calls, not a paintGL-time QPainter (see "Code conventions" in CONTRIBUTING.md), so it needs no QLabel-overlay workaround —
        # same as _points_item/_plane_item above.
        self._roi_box_item = gl.GLBoxItem()
        per_context_program(self._roi_box_item.lineplot, gl.GLLinePlotItem)
        self._roi_box_item.setVisible(False)
        self._gl_view.addItem(self._roi_box_item)

        # The cylinder ROI (issue #127), drawn before the volume like the surfaces; the mouse on the
        # 3D image goes through `eventFilter` first (select, move, tilt).
        self._cylinder_items = _cylinder_roi.CylinderRoiItems(self._gl_view, FEATURE_DEPTH_VALUE)
        self._gl_view.installEventFilter(self)

        # Same reasoning as PmeVolumeView for keeping the color bar and any
        # side panel in one GraphicsLayoutWidget rather than separate
        # widgets next to the GLViewWidget — see its module docstring.
        self._side_widget = pg.GraphicsLayoutWidget()
        self._side_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # The plots are as large as the panel, whatever their items' minimum: pyqtgraph sets their
        # layout to the panel's size (`GraphicsView.setRange`), and Qt enlarges it to its minimum
        # size -- that of a long hint in a plot's title ("No plane fitted yet — ...") too, or of a
        # row shown before, a cached one even after it is gone. The plots then reached past the
        # panel's right or lower edge, cut off there with the legend, until the next resize of the
        # panel. A long title or axis label is wrapped to the plot's width instead.
        self._side_widget.centralWidget.setMinimumSize(0, 0)
        # The same bar as the 2D views, on a linear scale limited to 0..1: each handle moves its own
        # bound only, the fields "Color min"/"max" set them by number; see
        # `pme_volume_view.PmeVolumeView`, which this mirrors.
        self._color_bar = RangeColorBarItem(
            colorMap=get_colormap(DEFAULT_COLORMAP), label=self._quantity_label(DEFAULT_FIELD_KIND), colorMapMenu=False
        )
        self._side_widget.addItem(self._color_bar, row=0, col=0)
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.set_scale(LINEAR, decimals=2)
        self._color_levels.set_limits(0.0, 1.0)
        self._color_levels.add_to(display_row, symmetric_field=False)
        self._update_auto_text()
        self._color_levels.levels_changed.connect(self._on_levels_changed)
        self._color_bar.handle_moved.connect(self._on_levels_changed)
        self._color_bar.setToolTip(
            "Drag a handle to move that end of the color scale; each moves its own end only. Click on "
            "the bar to move the nearer end there. Double-click (or the context menu) to reset to 0-1, "
            "or to this dataset's own field min/max, according to the \"Fix range to 0-1\" checkbox "
            "above. The fields \"Color min\"/\"max\" above set the same ends by number."
        )

        # Second column of the same GraphicsLayoutWidget as the color bar
        # (not a separate pg.PlotWidget next to it) for the same reason —
        # see the comment above and pme_volume_view.py's own color-bar/
        # profile-plot pair, which this mirrors exactly. bottom/left get
        # ZoomAxisItem instead of the plain default AxisItem, same as
        # mass_spectrum_view.py's own plot, so dragging below/beside the
        # plot zooms that one axis alone (see _plot_common.py); double-
        # clicking an axis then resets that axis alone, while
        # reset_on_double_click below still resets both from anywhere else
        # in the plot. RectMode (below) additionally lets a left-button
        # drag *inside* the plot draw a rectangle to zoom both axes at
        # once to an arbitrary region — none of this collides with
        # pan_with_right_drag, which only ever intercepts the *right*
        # button and leaves left-button dragging (RectMode's rectangle, or
        # ZoomAxisItem's own axis-strip handling) untouched, per its own
        # docstring.
        #
        # Issue #148: two plots stacked in a layout of their own, sharing the distance axis -- the
        # local PME above (`_proxigram_plot`, as before), ions and elements in at.% below
        # (`_concentration_plot`), each shown only when one of its quantities is chosen.
        self._proxigram_area = self._side_widget.addLayout(row=0, col=1)
        # no margins or spacing of its own: its rows' plots have theirs at their axes, and a hidden
        # row (`_show_in_layout`) takes no room
        self._proxigram_area.setContentsMargins(0, 0, 0, 0)
        self._proxigram_area.layout.setSpacing(0)
        self._proxigram_plot, self._concentration_plot = (
            WrappingTitlePlotItem(axisItems={"bottom": _DistanceAxisItem("bottom"), "left": _ValueAxisItem("left")})
            for _ in range(2)
        )
        self._proxigram_area.addItem(self._proxigram_plot, row=0, col=0)
        self._proxigram_area.addItem(self._concentration_plot, row=1, col=0)
        for plot in (self._proxigram_plot, self._concentration_plot):
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.setLabel("bottom", PLANE_AXIS_LABEL, units="nm")
            plot.setToolTip(
                "Ctrl + mouse wheel zooms, also out (the wheel alone scrolls the view). "
                "Double-click to reset the view; drag below the x axis or beside the y axis to "
                "zoom that one axis alone, double-click that axis to reset it alone."
            )
            view_box = plot.getViewBox()
            view_box.setMouseMode(pg.ViewBox.RectMode)
            pan_with_right_drag(view_box)
            reset_on_double_click(view_box, self._reset_proxigram_zoom)
        self._proxigram_plot.setLabel("left", self._quantity_label(_FIELD_PME))
        self._concentration_plot.setLabel("left", "concentration", units="at.%")
        self._concentration_plot.setVisible(False)
        # The legend of the ions and elements in a row of its own below their plot, never over its
        # curves (stacked under the PME's, the plot is short). Its size is the layout's (`size` set:
        # `LegendItem.updateSize` leaves the geometry alone); its entries are those of
        # `_concentration_curves`.
        self._concentration_legend = pg.LegendItem(size=(1, 1), colCount=3)
        self._proxigram_area.addItem(self._concentration_legend, row=2, col=0)
        self._concentration_legend.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        for row, stretch in ((0, 1), (1, 1), (2, 0)):  # the plots share the height, the legend takes its own
            self._proxigram_area.layout.setRowStretchFactor(row, stretch)
        self._concentration_legend.setVisible(False)
        self._proxigram_curve = self._proxigram_plot.plot(
            [], [], pen=pg.mkPen(width=1), symbol="o", symbolSize=5, symbolPen=None
        )
        self._proxigram_errorbars = pg.ErrorBarItem(x=np.array([]), y=np.array([]), beam=0.0)
        self._proxigram_plot.addItem(self._proxigram_errorbars)
        self._table_height = None
        self._show_no_plane_proxigram()

        self._plane_info_label = QLabel("No result yet.")
        self._plane_info_label.setWordWrap(True)
        self._plane_info_label.setAlignment(Qt.AlignmentFlag.AlignTop)

        # The isosurface mode's feature list (issue #109), in place of the plane summary.
        self._feature_panel = self._build_feature_panel()
        self._feature_panel.setVisible(False)

        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(self._side_widget, stretch=3)
        side_layout.addWidget(self._plane_info_label, stretch=1)
        side_layout.addWidget(self._feature_panel, stretch=2)

        # Isosurface mode: the feature table as high as its rows need, the proxigram the rest (#146).
        self._table_height = TableBelowPlot(side_layout, self._side_widget, self._feature_panel, self._feature_table, PROXIGRAM_HEIGHT)

        splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        # The 3D view cannot be dragged shut (see GL_VIEW_MIN_WIDTH).
        splitter.setChildrenCollapsible(False)
        self._gl_view.setMinimumWidth(GL_VIEW_MIN_WIDTH)
        splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._gl_holder = GLViewHolder(self._gl_view)
        splitter.addWidget(self._gl_holder)
        splitter.addWidget(side_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 2)
        # Until the user moves the divider (or a saved split is restored), the side panel is its 4 : 2
        # share or as wide as the feature table's columns need, whichever is more (issue #149).
        self._table_room = TableRoom(splitter, 1, self._feature_table, share=(4, 2))

        layout = page_layout(self)
        self._build_settings_panel(controls, grid_row, region_row, proxigram_row, display_row, iso_row, [cylinder_row, axis_row])
        layout.addWidget(self._settings_panel)
        layout.addWidget(self._warning_label)
        layout.addWidget(self._error_banner)
        layout.addWidget(self._explanation_label)
        layout.addWidget(splitter)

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
        register_plot(self, self._side_widget, "Proxigram", item=self._proxigram_area, data=self._proxigram_table)
        self._migrate_legacy_quantity()
        self._view_settings.restore()
        self._update_mode_visibility()

    def plot_parameters(self) -> dict:
        """The settings that determine the 3D image and the proxigram (issue #27, `_plot_export`)."""
        iso = self._is_isosurface()
        parameters = control_parameters([
            ("Mode", self._mode_combo),
            ("Field", self._field_combo),
            ("Target species", self._species_combo),
            ("Voxel size", self._bin_size_spin),
            ("Minimum occupancy", self._min_counts_spin),
            ("Smooth", self._smooth_checkbox),
            ("Smoothing sigma", self._iso_sigma_spin if iso else self._sigma_spin),
            ("Threshold", self._threshold_spin),
            ("Margin to surface", self._margin_spin),
            ("Opacity", self._opacity_spin),
            ("Color scale", self._colormap_combo),
            ("Fix range to 0–1", self._fixed_range_checkbox),
            ("Interpolation", self._interpolation_spin),
            ("Show axes", self._show_axes_checkbox),
            ("Grid", self._grid_checkbox),
            ("Restrict to region", self._roi_checkbox),
        ])
        if self._roi_checkbox.isChecked():
            for axis, (lo_spin, hi_spin) in self._roi_spins.items():
                parameters.update(control_parameters([(f"region {axis} from", lo_spin), (f"region {axis} to", hi_spin)]))
        cylinder = self._is_cylinder()
        parameters.update(control_parameters([("Profile", self._profile_combo)]))
        parameters["Proxigram quantity"] = describe(self._proxigram_quantities())  # issue #148: all of them
        parameters.update(control_parameters([
            ("Proxigram bin width", self._proxigram_bin_width_spin),
            *([] if cylinder else [("Maximum distance", self._proxigram_max_distance_spin)]),
            ("Minimum ions per bin", self._proxigram_min_ions_spin),
        ]))
        if cylinder:
            parameters.update(self._cylinder_parameters())
        if not iso:
            parameters["fitted plane"] = self._plane_info_label.text()
            return parameters
        parameters.update(control_parameters([
            ("Features", self._side_combo),
            ("Minimum feature size", self._min_feature_spin),
            ("Leave out ions at cut edges", self._exclude_cut_checkbox),
            ("One curve per feature", self._curve_per_feature_checkbox),
            ("Show PME volume", self._show_volume_checkbox),
            ("Show direction", self._show_direction_checkbox),
        ]))
        result = self._last_result if isinstance(self._last_result, IsoResult) else None
        parameters["selected features"] = list(self._selected_labels()) if result is not None else []
        parameters["features"] = self._iso_info_label.text()
        return parameters

    def _apply_theme(self, *_args) -> None:
        self._gl_view.setBackgroundColor(theme_color("background"))
        self._side_widget.setBackground(theme_color("background"))
        restyle_axes(self._color_bar)
        restyle_axes(self._proxigram_plot)
        restyle_axes(self._concentration_plot)
        r, g, b = theme_color("accent")
        self._points_item.setData(color=(r / 255, g / 255, b / 255, 1.0))
        self._roi_box_item.setColor((r, g, b, 200))
        self._proxigram_curve.setPen(pg.mkPen(theme_color("accent"), width=1))
        self._proxigram_curve.setSymbolBrush(theme_color("accent"))
        for plot in (self._proxigram_plot, self._concentration_plot):
            plot.getAxis("bottom").set_color((r, g, b))
            plot.getAxis("left").set_color((r, g, b))
            set_rubber_band_color(plot.getViewBox(), (r, g, b))
        self._concentration_legend.setLabelTextColor(theme_color("foreground"))
        if self._last_proxigram_result is not None:
            # The ions' colors follow the theme (`species_color`), and the legend's text its color:
            # the curves are drawn again, at the range the user zoomed to.
            plots = (self._proxigram_plot, self._concentration_plot)
            ranges = [plot.getViewBox().viewRange() for plot in plots]
            self._redraw_proxigram()
            for plot, (x_range, y_range) in zip(plots, ranges, strict=True):
                plot.getViewBox().setRange(xRange=x_range, yRange=y_range, padding=0.0)
        fg_r, fg_g, fg_b = theme_color("foreground")
        self._plane_item.opts["edgeColor"] = (fg_r / 255, fg_g / 255, fg_b / 255, 0.6)
        self._plane_item.setColor((fg_r / 255, fg_g / 255, fg_b / 255, 0.25))
        self._arrow_item.setColor((fg_r / 255, fg_g / 255, fg_b / 255, 1.0))
        self._cylinder_items.set_colors(
            (r / 255, g / 255, b / 255), tuple(c / 255 for c in SELECTED_CYLINDER_COLOR), tuple(c / 255 for c in MARKER_COLOR)
        )
        self._scene.apply_theme()
        self._restyle_features()

    def _alpha_byte(self) -> int:
        return round(self._opacity_slider.value() / 100 * 255)

    def _on_opacity_changed(self, value: int) -> None:
        sync_percent_controls(self._opacity_slider, self._opacity_spin, value)
        self._rebuild_volume_texture()

    def _on_interpolation_changed(self, value: int) -> None:
        sync_percent_controls(self._interpolation_slider, self._interpolation_spin, value)
        self._volume_item.set_interpolation(value / 100)

    def _on_colormap_changed(self, _name: str) -> None:
        self._rebuild_volume_texture()

    def _rebuild_volume_texture(self) -> None:
        """Recolor the volume and color bar from the cached `_last_result` — no recomputation.

        See `pme_volume_view.PmeVolumeView._rebuild_volume_texture`, which
        this mirrors exactly.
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

        See `pme_volume_view.PmeVolumeView._on_levels_changed`, which this
        mirrors exactly (`result.field` here plays the role `result.volume.pme_volume`
        plays there).
        """
        if self._updating_color_bar_levels or self._last_result is None:
            return
        result = self._last_result
        lo, hi = self._color_levels.levels()
        result.idx, result.valid, result.lo, result.hi = scalar_field_index(result.field, lo, hi)
        self._volume_item.set_colormap(self._colormap_combo.currentText())
        self._volume_item.set_alpha(self._alpha_byte())
        self._volume_item.set_volume(result.idx, result.valid)

    def _default_range(self) -> tuple[float, float] | tuple[None, None]:
        """`(0.0, 1.0)` if "Fix range to 0-1" is checked, else `(None, None)` (auto, the field's own min/max)."""
        return (0.0, 1.0) if self._fixed_range_checkbox.isChecked() else (None, None)

    def _reset_color_bar_levels(self) -> None:
        """Reset to `_default_range()` — see `pme_volume_view.PmeVolumeView._reset_color_bar_levels`, which this mirrors exactly."""
        if self._last_result is None:
            return
        result = self._last_result
        result.idx, result.valid, result.lo, result.hi = scalar_field_index(result.field, *self._default_range())
        self._sync_color_levels()
        self._rebuild_volume_texture()

    def _sync_color_levels(self) -> None:
        """See `PmeVolumeView._sync_color_levels`, which this mirrors exactly."""
        self._updating_color_bar_levels = True
        try:
            self._color_levels.reset_to_auto()
            self._color_levels.set_auto_levels(self._last_result.lo, self._last_result.hi)
        finally:
            self._updating_color_bar_levels = False

    def _update_auto_text(self) -> None:
        """What "auto" means for the color levels: 0 to 1 with "Fix range to 0-1", else the field's own range."""
        self._color_levels.set_auto_text(
            "0 to 1, \"Fix range to 0-1\"" if self._fixed_range_checkbox.isChecked() else "the minimum and maximum of the field"
        )
        # A fixed range is labelled at both ends (0 and 1), the other labels give way to them
        self._color_bar.set_required_ticks((0.0, 1.0) if self._fixed_range_checkbox.isChecked() else None)

    def _on_fixed_range_toggled(self, _checked: bool) -> None:
        """Re-apply `_default_range()` to the already-computed result — see `PmeVolumeView`'s own copy, which this mirrors exactly."""
        self._update_auto_text()
        self._reset_color_bar_levels()

    def _on_show_axes_toggled(self, checked: bool) -> None:
        self._scene.set_show_axes(checked)

    def _on_grid_toggled(self, checked: bool) -> None:
        self._scene.set_show_grid(checked)

    def _on_show_volume_toggled(self, _checked: bool) -> None:
        self._update_volume_visibility()

    def _on_show_direction_toggled(self, _checked: bool) -> None:
        self._update_arrows()

    def _update_arrows(self) -> None:
        """The direction arrows of the result on display (issue #117): in the isosurface mode those on
        the selected features' surfaces (tip on the surface, pointing in), in the plane mode the one along
        the plane's normal."""
        positions = directions = np.zeros((0, 3))
        length = 0.0
        result = self._last_result
        if self._is_isosurface() and isinstance(result, IsoResult) and result.arrows is not None:
            arrows = result.arrows
            keep = np.isin(arrows.labels, list(self._selected_labels()))
            length = ARROW_LENGTH_VOXELS * result.bin_size
            # The tip on the surface, the arrow outside it: inside, the opaque surface would hide it.
            directions = arrows.directions[keep]
            positions = arrows.positions[keep] - directions * length
        elif not self._is_isosurface() and isinstance(result, InterfaceResult) and result.plane is not None:
            positions = np.asarray(result.plane.centroid, dtype=np.float64)[None, :]
            directions = np.asarray(result.plane.normal, dtype=np.float64)[None, :]
            length = PLANE_ARROW_LENGTH_VOXELS * result.bin_size
        self._arrow_item.set_arrows(positions, directions, length)
        self._arrow_item.set_wanted(self._show_direction_checkbox.isChecked())

    def _update_volume_visibility(self) -> None:
        """The volume of the field: always in the plane mode, in the isosurface mode as the switch says."""
        self._volume_item.setVisible(not self._is_isosurface() or self._show_volume_checkbox.isChecked())

    def _reset_camera_view(self) -> None:
        if self._bounds is not None:
            self._scene.reset_camera(self._bounds)

    def _on_smooth_toggled(self, checked: bool) -> None:
        self._sigma_spin.setEnabled(checked)
        self._iso_sigma_spin.setEnabled(checked)
        self._recompute()

    def _quantity_label(self, quantity: str) -> str:
        """Display text for `quantity` (one of `_FIELD_PME`/`_FIELD_CONCENTRATION`): "local PME", or "<species> concentration" once a target species is chosen (plain "concentration" before then, e.g. no range file loaded yet)."""
        if quantity != _FIELD_CONCENTRATION:
            return "local PME"
        species_name = self._species_combo.currentText()
        return f"{species_name} concentration" if species_name else "concentration"

    def _update_color_bar_label(self) -> None:
        self._color_bar.getAxis("left").setLabel(self._quantity_label(self._field_combo.currentData()))

    def _on_field_kind_changed(self, _index: int) -> None:
        self._update_species_combo_availability()
        self._update_color_bar_label()
        self._recompute()

    def _on_proxigram_quantity_changed(self) -> None:
        if self._resolving_target_ion:
            return  # the same quantity, now by name: nothing to recompute (`_resolve_target_ion`)
        self._recompute_proxigram()

    def _proxigram_quantities(self) -> tuple[ShownQuantity, ...]:
        """The proxigram's quantities that can be shown with the dataset's range file, in order
        (`_proxigram_quantities.shown_quantities`). Without a range file, where ions or elements are
        chosen and no PME, the local PME -- shown, not stored, as a "Concentration" fell back before."""
        shown = self._quantity_button.shown()
        if shown:
            return shown
        selection = self._quantity_button.selection()
        has_ranges = self._dataset is not None and self._dataset.ranges is not None
        if not has_ranges and (selection[IONS_KEY] or selection[ELEMENTS_KEY] or selection.get(TARGET_KEY)):
            return PME_ONLY
        return ()

    def _migrate_legacy_quantity(self) -> None:
        """A single "Proxigram quantity" remembered before issue #148 becomes the selection of
        quantities: "Local PME" the local PME (the default, nothing stored), "Concentration" the ion of
        the target species (`TARGET_KEY`, its name filled in once the species are known,
        `_resolve_target_ion`). The old key is removed; a selection stored already wins."""
        settings = make_settings()
        group = self._view_settings.group
        old_key, new_key = f"{group}/{_LEGACY_QUANTITY_KEY}", f"{group}/proxigram_quantities"
        raw = settings.value(old_key)
        if raw is None:
            return
        settings.remove(old_key)
        try:
            old = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            old = None
        if old == _FIELD_CONCENTRATION and settings.value(new_key) is None:
            selection = default_selection()
            selection[PME_KEY] = False
            selection[TARGET_KEY] = True
            settings.setValue(new_key, json.dumps(selection))
        log.info("view settings: %s = %r became the selection of the proxigram's quantities", old_key, raw)
        settings.sync()

    def _update_quantity_choices(self) -> None:
        """The ions and elements of the dataset's range file to choose from (no selection changes,
        except the target species' ion of an old setting, `_resolve_target_ion`)."""
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if ranges is None:
            self._quantity_button.set_choices((), ())
            return
        self._quantity_button.set_choices(ranges.species_names, decomposition_of(ranges.species_composition).elements)
        self._resolve_target_ion()

    def _resolve_target_ion(self) -> None:
        """Replace `TARGET_KEY` of a migrated setting by the target species' name, once there is one."""
        selection = self._quantity_button.selection()
        index = self._species_combo.currentData()
        if not selection.get(TARGET_KEY) or index is None or self._dataset is None or self._dataset.ranges is None:
            return
        name = self._dataset.effective_ranges.species_names[index]
        del selection[TARGET_KEY]
        if name not in selection[IONS_KEY]:
            selection[IONS_KEY].append(name)
        self._resolving_target_ion = True
        try:
            self._quantity_button.set_selection(selection)  # stored, by name, from now on
        finally:
            self._resolving_target_ion = False

    def _on_target_species_changed(self, _index: int) -> None:
        """A target-species change matters for a concentration field only (the proxigram's ions are
        chosen on their own since issue #148): its label, and the full `_recompute()`."""
        if self._field_combo.currentData() == _FIELD_CONCENTRATION:
            self._update_color_bar_label()
            self._recompute()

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
        self._bounds = None
        self._clear_result()  # nothing of another dataset on display: field, plane, features, profile, markers
        self._cylinder_selected = False
        self._update_cylinder_display()  # hidden until the dataset's bounds place it
        self._warning_label.setVisible(False)
        self._error_banner.clear()
        self._populate_species_combo()
        self._update_concentration_option_availability()
        self._set_controls_enabled(False)
        if self._shown_or_deferred("_start_bounds"):
            self._start_bounds()

    def _start_bounds(self) -> None:
        """The dataset's bounding box, then (`_on_bounds`) the analysis: from the first showing."""
        self._bounds_worker = BoundsWorker(self._dataset.epos, self)
        self._bounds_worker.finished_result.connect(self._on_bounds)
        self._bounds_worker.failed.connect(self._on_failed)
        self._bounds_worker.start()

    def _populate_species_combo(self) -> None:
        self._species_combo.blockSignals(True)
        self._species_combo.clear()
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if ranges is not None:
            for index, name in enumerate(ranges.species_names):
                self._species_combo.addItem(display_species_name(name), userData=index)
                self._species_combo.setItemData(self._species_combo.count() - 1, name, EXPORT_TEXT_ROLE)  # export metadata keeps the plain name
        self._species_combo.blockSignals(False)
        self._update_quantity_choices()

    def _update_concentration_option_availability(self) -> None:
        """Disable "Concentration" (falling back to "Local PME") on the field combo when the dataset has no range file, and update the target species combo's own availability to match.

        Mirrors `composition_view.CompositionView`'s "no ranges" handling,
        except only for the one option that needs a range
        file — local PME, like `multiplicity_view.MultiplicityView`, still
        has a meaningful result without one. The proxigram's ions and
        elements need one as well; without one the menu has none to offer
        and `_proxigram_quantities` falls back to the local PME.
        """
        has_ranges = self._dataset is not None and self._dataset.ranges is not None
        combo = self._field_combo
        concentration_item = combo.model().item(combo.findData(_FIELD_CONCENTRATION))
        concentration_item.setEnabled(has_ranges)
        if not has_ranges and combo.currentData() == _FIELD_CONCENTRATION:
            # Shown, not remembered: the next dataset with ranges gets concentration again.
            with self._view_settings.muted():
                combo.setCurrentIndex(combo.findData(_FIELD_PME))
        self._update_species_combo_availability()

    def _update_species_combo_availability(self) -> None:
        """Enable the target species combo exactly when a range file is loaded and the field is a concentration (issue #148: the proxigram's ions are chosen on their own)."""
        has_ranges = self._dataset is not None and self._dataset.ranges is not None
        self._species_combo.setEnabled(has_ranges and self._field_combo.currentData() == _FIELD_CONCENTRATION)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self._field_combo,
            self._quantity_button,
            self._bin_size_spin,
            self._min_counts_spin,
            self._smooth_checkbox,
            self._threshold_spin,
            self._roi_checkbox,
            self._proxigram_bin_width_spin,
            self._proxigram_max_distance_spin,
            self._proxigram_min_ions_spin,
            self._mode_combo,
            self._side_combo,
            self._margin_spin,
            self._min_feature_spin,
            self._exclude_cut_checkbox,
            self._curve_per_feature_checkbox,
            self._profile_combo,
            *self._cylinder_spins(),
            self._axis_z_button,
            self._axis_view_button,
            self._show_markers_checkbox,
        ):
            widget.setEnabled(enabled)
        self._update_axis_normal_button(enabled)
        if enabled:
            self._update_concentration_option_availability()
            self._sigma_spin.setEnabled(self._smooth_checkbox.isChecked())
            self._iso_sigma_spin.setEnabled(self._smooth_checkbox.isChecked())
            self._set_roi_spins_enabled(self._roi_checkbox.isChecked())
        else:
            self._species_combo.setEnabled(False)
            self._sigma_spin.setEnabled(False)
            self._iso_sigma_spin.setEnabled(False)
            self._set_roi_spins_enabled(False)

    def _set_roi_spins_enabled(self, enabled: bool) -> None:
        for lo_spin, hi_spin in self._roi_spins.values():
            lo_spin.setEnabled(enabled)
            hi_spin.setEnabled(enabled)

    def _roi_bounds(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Current ROI spin box values as `((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi))`.

        Read regardless of whether the ROI is actually enabled (see
        `_roi_checkbox`) — callers that only want it when active already
        guard on `_roi_checkbox.isChecked()` themselves (`_recompute`,
        `_update_roi_box`).
        """
        return tuple(
            (lo_spin.value(), hi_spin.value())
            for lo_spin, hi_spin in (self._roi_spins["x"], self._roi_spins["y"], self._roi_spins["z"])
        )

    def _on_roi_toggled(self, checked: bool) -> None:
        self._set_roi_spins_enabled(checked)
        self._update_roi_box()
        self._recompute()

    def _on_roi_bounds_changed(self, _value: float) -> None:
        self._update_roi_box()
        if self._roi_checkbox.isChecked():
            self._recompute()

    def _update_roi_box(self) -> None:
        """Show/hide and resize the ROI wireframe box to match the spin boxes' current values.

        Purely a display update — geometry only, no recomputation — called
        both when a bound is edited and when the checkbox is toggled, so the
        box always mirrors what `_recompute` would actually restrict to
        were the ROI active, even while it currently isn't (`setVisible`
        below keeps it hidden then, matching pme_volume_view.py's `Show
        axes` checkbox precedent of a display toggle with no effect on any
        computation).
        """
        checked = self._roi_checkbox.isChecked()
        self._roi_box_item.setVisible(checked)
        if not checked:
            return
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = self._roi_bounds()
        self._roi_box_item.resetTransform()
        self._roi_box_item.setSize(x=x_hi - x_lo, y=y_hi - y_lo, z=z_hi - z_lo)
        self._roi_box_item.translate(x_lo, y_lo, z_lo)

    def _set_roi_bounds_from_dataset(
        self, bounds: tuple[float, float, float, float, float, float]
    ) -> None:
        """Prefill the six ROI spin boxes with the dataset's own bounding box.

        Signals are blocked while doing this: `_on_roi_bounds_changed` would
        otherwise fire once per spin box (six times) as each is set in turn,
        each potentially triggering a redundant `_recompute` before the
        other five have their final value — `_on_bounds` (the only caller)
        already triggers exactly one recompute itself once every control,
        this one included, is up to date.
        """
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
        for axis, (lo, hi) in (("x", (x_lo, x_hi)), ("y", (y_lo, y_hi)), ("z", (z_lo, z_hi))):
            lo_spin, hi_spin = self._roi_spins[axis]
            for spin, value in ((lo_spin, lo), (hi_spin, hi)):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        self._update_roi_box()

    def _on_bounds(self, bounds: tuple[float, float, float, float, float, float]) -> None:
        self._bounds = bounds
        self._scene.reset_camera(bounds)
        self._update_warning()
        self._set_roi_bounds_from_dataset(bounds)
        self._set_cylinder_from_dataset(bounds)
        self._set_controls_enabled(True)
        self._recompute()

    def _update_warning(self) -> None:
        if self._bounds is None:
            self._warning_label.setVisible(False)
            return

        bin_size = self._bin_size_spin.value()
        nx, ny, nz = voxel_grid_shape(self._bounds, bin_size)
        n_voxels = nx * ny * nz
        too_large = n_voxels > LARGE_VOLUME_VOXELS or max(nx, ny, nz) > LARGE_VOLUME_AXIS_VOXELS

        texts = []
        if too_large:
            texts.append(
                f"Voxel size {bin_size:g} nm gives an estimated {nx}×{ny}×{nz} = "
                f"{format_number(n_voxels, grouped=True)} voxel grid. This may be slow to compute, use a lot "
                "of memory, or fail to fit in a GPU texture. Consider a larger voxel size."
            )
        if self._valid_share_text and self._is_isosurface():  # issue #109, decision: below 10 %
            texts.append(self._valid_share_text)
        if self._lost_selection_text and self._is_isosurface():
            texts.append(self._lost_selection_text)
        if texts:
            self._warning_label.setText("\n".join(texts))
        self._warning_label.setVisible(bool(texts))

    def _needs_species(self) -> bool:
        """Whether the field is a concentration or an ion or element is among the proxigram's quantities, i.e. `assign_species` is needed at all."""
        return self._field_combo.currentData() == _FIELD_CONCENTRATION or _needs_species_index(self._proxigram_quantities())

    def _settings_snapshot(self) -> dict:
        """The computed settings (`_restart_run`): everything a full or proxigram computation reads."""
        return {
            "field": self._field_combo.currentIndex(),
            "species": self._species_combo.currentIndex(),
            "bin_size": self._bin_size_spin.value(),
            "min_counts": self._min_counts_spin.value(),
            "smooth": self._smooth_checkbox.isChecked(),
            "sigma": self._sigma_spin.value(),
            "threshold": self._threshold_spin.value(),
            "roi": self._roi_checkbox.isChecked(),
            "roi_bounds": self._roi_bounds(),
            "proxigram_quantities": self._quantity_button.selection(),
            "proxigram_bin_width": self._proxigram_bin_width_spin.value(),
            "proxigram_max_distance": self._proxigram_max_distance_spin.value(),
            # not a control: the species selected in the species list (`refresh_species_selection`)
            "ranges": species_assignment_key(getattr(self._dataset, "effective_ranges", None)),
            "mode": self._mode_combo.currentIndex(),
            "iso_sigma": self._iso_sigma_spin.value(),
            "side": self._side_combo.currentIndex(),
            "margin": self._margin_spin.value(),
            "min_feature": self._min_feature_spin.value(),
            "exclude_cut": self._exclude_cut_checkbox.isChecked(),
            "per_feature": self._curve_per_feature_checkbox.isChecked(),
            # not a control either: the features selected in the table (isosurface mode)
            "selection": self._selected_labels() if isinstance(self._last_result, IsoResult) else (),
            "profile": self._profile_combo.currentIndex(),
            "cylinder": tuple(spin.value() for spin in self._cylinder_spins()),
        }

    def _apply_settings(self, snapshot: dict) -> None:
        self._field_combo.setCurrentIndex(snapshot["field"])
        self._species_combo.setCurrentIndex(snapshot["species"])
        self._bin_size_spin.setValue(snapshot["bin_size"])
        self._min_counts_spin.setValue(snapshot["min_counts"])
        self._smooth_checkbox.setChecked(snapshot["smooth"])
        self._sigma_spin.setValue(snapshot["sigma"])
        self._threshold_spin.setValue(snapshot["threshold"])
        self._roi_checkbox.setChecked(snapshot["roi"])
        for axis, (lo, hi) in zip("xyz", snapshot["roi_bounds"], strict=True):
            lo_spin, hi_spin = self._roi_spins[axis]
            lo_spin.setValue(lo)
            hi_spin.setValue(hi)
        self._quantity_button.set_selection(snapshot["proxigram_quantities"])
        self._proxigram_bin_width_spin.setValue(snapshot["proxigram_bin_width"])
        self._proxigram_max_distance_spin.setValue(snapshot["proxigram_max_distance"])
        self._mode_combo.setCurrentIndex(snapshot["mode"])
        self._iso_sigma_spin.setValue(snapshot["iso_sigma"])
        self._side_combo.setCurrentIndex(snapshot["side"])
        self._margin_spin.setValue(snapshot["margin"])
        self._min_feature_spin.setValue(snapshot["min_feature"])
        self._exclude_cut_checkbox.setChecked(snapshot["exclude_cut"])
        self._curve_per_feature_checkbox.setChecked(snapshot["per_feature"])
        self._profile_combo.setCurrentIndex(snapshot["profile"])
        self._cylinder_updating = True
        try:
            for spin, value in zip(self._cylinder_spins(), snapshot["cylinder"], strict=True):
                spin.setValue(value)
        finally:
            self._cylinder_updating = False
        self._update_cylinder_display()
        if isinstance(self._last_result, IsoResult):
            self._select_labels(snapshot["selection"])

    def _recompute(self) -> None:
        if self._restoring:
            return
        if self._dataset is None or self._bounds is None or not self._shown_or_deferred("_recompute"):
            return

        needs_species = self._needs_species()
        if needs_species and self._species_combo.count() == 0:
            return  # no range file, or no species in it — nothing to compute yet
        if self._restart_if_running("_recompute"):
            return  # canceled; starts again with the values in force once it has stopped

        self._error_banner.clear()

        epos = self._dataset.epos
        target_species = self._species_combo.currentData()
        smooth_sigma = self._sigma_spin.value() if self._smooth_checkbox.isChecked() else None
        roi = self._roi_bounds() if self._roi_checkbox.isChecked() else None

        if self._is_isosurface():
            self._start_iso_features(epos, needs_species, target_species, roi)
            return

        self._worker = InterfaceWorker(
            epos.x,
            epos.y,
            epos.z,
            self._field_combo.currentData(),
            # m_n/ranges are needed whenever *either* the field is a
            # concentration or an ion or element is among the proxigram's
            # quantities (issue #33's decoupling — see the module
            # docstring), so pass them through on that combined condition
            # rather than the field kind alone.
            epos.m_n if needs_species else None,
            self._dataset.effective_ranges if needs_species else None,
            target_species if target_species is not None else -1,
            epos.mult,
            self._bin_size_spin.value(),
            self._min_counts_spin.value(),
            smooth_sigma,
            self._threshold_spin.value(),
            roi,
            self._proxigram_quantities(),
            self._proxigram_bin_width_spin.value(),
            self._proxigram_max_distance_spin.value(),
            self._fixed_range_checkbox.isChecked(),
            self,
            event=epos.event,
            volume_cache=self._volume_cache,
            volume_key=self._volume_key(roi),
            margin=self._margin_spin.value(),
            cylinder=self._current_cylinder() if self._is_cylinder() else None,
        )
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._start_run("_recompute", self._worker)

    def _volume_key(self, roi) -> tuple:
        """Everything the field's voxel counts depend on (`InterfaceWorker`): the dataset and its
        loaded range file (by identity), the field, voxel size and ROI, and for a concentration
        field the species assignment (`species_assignment_key` of the ranges in use, i.e. with
        deselected species removed) and the target species. Not in it: minimum occupancy,
        smoothing, threshold, the proxigram settings and everything shown only."""
        dataset = self._dataset
        field_kind = self._field_combo.currentData()
        key = (IdentityKey(dataset), IdentityKey(dataset.ranges), field_kind, float(self._bin_size_spin.value()), roi)
        if field_kind == _FIELD_CONCENTRATION:
            target = self._species_combo.currentData()
            key += (species_assignment_key(dataset.effective_ranges), target if target is not None else -1)
        return key

    def _recompute_proxigram(self) -> None:
        """Recompute only the proxigram, against the already-fitted plane — see `ProxigramWorker`.

        A no-op if there is no plane yet to measure distance to (the very
        first recompute, or the last one found fewer than 3 isosurface
        points): there is nothing this could rebuild without a plane, and
        the next full `_recompute()` will produce a proxigram alongside it
        once one exists.
        """
        if self._restoring or self._dataset is None:
            return
        if not self._shown_or_deferred("_recompute_proxigram"):
            return
        quantities = self._proxigram_quantities()
        if self._is_cylinder() and self._bounds is None:
            return  # the cylinder is placed from the bounds; the full computation after them brings its profile
        # a full computation running is restarted (its plane is the one the proxigram needs)
        if self._restart_if_running("_recompute_proxigram"):
            return
        if self._is_cylinder():
            self._start_cylinder_profile(quantities)
            return
        if self._last_result is None:
            # No field on display (the last computation failed, issue #137): the proxigram needs
            # one, so the full computation, which brings its proxigram along.
            self._recompute()
            return
        if self._is_isosurface():
            self._start_iso_proxigram(quantities)
            return
        if not isinstance(self._last_result, InterfaceResult) or self._last_result.plane is None:
            return

        self._error_banner.clear()

        epos = self._dataset.epos
        species = _needs_species_index(quantities)
        self._proxigram_worker = ProxigramWorker(
            epos.x,
            epos.y,
            epos.z,
            epos.mult,
            epos.m_n if species else None,
            self._dataset.effective_ranges if species else None,
            quantities,
            self._last_result.plane,
            self._proxigram_bin_width_spin.value(),
            self._proxigram_max_distance_spin.value(),
            self,
            event=epos.event,
            ion_mask=self._last_result.ion_mask(),
        )
        self._proxigram_worker.finished_result.connect(self._on_proxigram_result)
        self._proxigram_worker.failed.connect(self._on_failed)
        self._start_run("_recompute_proxigram", self._proxigram_worker)

    def _on_proxigram_result(self, proxigram: ProxigramCurves | None) -> None:
        self._note_result_shown()
        if self._last_result is not None:
            self._last_result.proxigram = proxigram
        if proxigram is None:
            self._show_no_plane_proxigram(NO_QUANTITY_NOTE)
            return
        self._show_proxigram(proxigram)

    def _start_cylinder_profile(self, quantities: tuple[ShownQuantity, ...]) -> None:
        """Recompute only the profile along the cylinder (`CylinderProfileWorker`), from
        `_recompute_proxigram`: it needs no full result."""
        self._error_banner.clear()
        epos = self._dataset.epos
        species = _needs_species_index(quantities)
        self._cylinder_worker = CylinderProfileWorker(
            epos.x, epos.y, epos.z, epos.mult,
            epos.m_n if species else None,
            self._dataset.effective_ranges if species else None,
            quantities, self._current_cylinder(),
            self._proxigram_bin_width_spin.value(), self, event=epos.event,
        )  # fmt: skip
        self._cylinder_worker.finished_result.connect(self._on_cylinder_profile_result)
        self._cylinder_worker.failed.connect(self._on_failed)
        self._start_run("_recompute_proxigram", self._cylinder_worker)

    def _on_cylinder_profile_result(self, result: CylinderProfile | None) -> None:
        self._note_result_shown()
        if self._last_result is not None:
            self._last_result.cylinder_profile = result
        self._show_cylinder_profile(result)

    def _show_cylinder_profile(self, result: CylinderProfile | None) -> None:
        """The profile along the cylinder, drawn like a proxigram (`_show_proxigram`: the same curves,
        error bars and "Minimum ions per bin" filter), and the interface markers on it; the hint
        without a quantity (None)."""
        self._clear_feature_curves()
        self._last_iso_proxigrams = None  # "Minimum ions per bin" re-slices this profile, not the features' curves
        self._proxigram_series = None
        if result is None:
            self._show_no_plane_proxigram(NO_QUANTITY_NOTE)
        else:
            self._show_proxigram(result.profile)
        self._update_cylinder_markers()

    def refresh_species_selection(self) -> None:
        """Recompute after a species was (de)selected elsewhere (`species_selector_view.py`).

        Species (de)selection only changes which ions `assign_species` can
        range at all, so it only matters for a concentration field and the
        proxigram's ions and elements — routed through whichever recompute
        actually depends on it: the full one for a concentration field
        (it brings the proxigram along), else only the proxigram.
        """
        if self._field_combo.currentData() == _FIELD_CONCENTRATION:
            self._recompute()
        elif _needs_species_index(self._proxigram_quantities()):
            self._recompute_proxigram()

    def _show_volume(self, result: InterfaceResult | IsoResult) -> None:
        """Place and draw the field of `result` (`_last_result`) as the volume, with the color bar."""
        bin_size = result.bin_size
        transform = pg.Transform3D()
        transform.translate(float(result.x_edges[0]), float(result.y_edges[0]), float(result.z_edges[0]))
        transform.scale(bin_size, bin_size, bin_size)
        self._volume_item.setTransform(transform)
        if result.fixed_range != self._fixed_range_checkbox.isChecked():
            # "Fix range to 0-1" was switched while the field was computed (issue #157): the range of
            # the check box as it is now, set as the check box sets it (`_on_fixed_range_toggled`)
            self._reset_color_bar_levels()
        else:
            self._sync_color_levels()
            self._rebuild_volume_texture()

    def _on_result(self, result: InterfaceResult) -> None:
        self._last_result = result
        self._plane_dataset = self._dataset
        self._note_result_shown()
        self._show_volume(result)
        # what the isosurface mode left on display (issue #109)
        self._set_feature_items(None)
        self._clear_feature_curves()
        self._proxigram_series = None
        self._last_iso_proxigrams = None
        self._set_valid_share_text("")
        self._carry_base = None  # the features of an older isosurface result are not the base of the next
        self._set_lost_selection_text("")
        self._points_item.setVisible(True)

        points = result.points.astype(np.float32) if result.points.size else np.zeros((0, 3), dtype=np.float32)
        self._points_item.setData(pos=points)

        if result.plane is not None:
            vertices = _plane_quad_vertices(result.plane, result.points)
            self._plane_item.setMeshData(vertexes=vertices, faces=_PLANE_QUAD_FACES)
            self._plane_item.setVisible(True)
        else:
            self._plane_item.setVisible(False)

        self._update_arrows()
        self._update_plane_info(result)

        if result.cylinder_profile is not None:
            self._show_cylinder_profile(result.cylinder_profile)
        elif result.proxigram is not None:
            self._show_proxigram(result.proxigram)
        else:
            self._show_no_plane_proxigram()
        self._update_cylinder_display()  # the markers of this result's isosurface
        self._update_axis_normal_button()

    def _update_plane_info(self, result: InterfaceResult) -> None:
        n_points = result.points.shape[0]
        axis_text = _axis_counts_text(result.axis_counts)
        if result.plane is None:
            finite = np.isfinite(result.field)
            if finite.any():
                field_lo = float(np.min(result.field[finite]))
                field_hi = float(np.max(result.field[finite]))
                range_text = f"the field's own valid range is {field_lo:.3f} to {field_hi:.3f}"
            else:
                range_text = "the field has no valid voxels at all"
                if self._margin_spin.value() > 0:
                    range_text += f" -- lower \"Minimum occupancy\" or \"Margin to surface\" ({self._margin_spin.value():g} nm)"
            self._plane_info_label.setText(
                f"Isosurface points: {n_points}. Need at least 3 to fit a plane — "
                f"try a different threshold ({range_text}).\n"
                f"Crossings by axis: {axis_text}"
            )
            return

        plane = result.plane
        cx, cy, cz = plane.centroid
        nx, ny, nz = plane.normal
        ratio = plane.rms_distance / result.bin_size if result.bin_size else float("nan")
        self._plane_info_label.setText(
            f"Isosurface points: {format_number(n_points, grouped=True)} (by axis: {axis_text})\n"
            f"Plane centroid: ({cx:.3f}, {cy:.3f}, {cz:.3f}) nm\n"
            f"Plane normal: ({nx:.3f}, {ny:.3f}, {nz:.3f}), pointing to the higher field\n"
            f"RMS distance to plane: {plane.rms_distance:.4f} nm "
            f"({ratio:.2f}x the voxel size)\n"
            "A large ratio here means the interface is not well approximated by a "
            "single flat plane — curved, faceted, or more than one interface in view."
        )

    def _show_proxigram(self, proxigram: ProxigramCurves) -> None:
        """Plot the proxigram's quantities against signed distance, with error bars over events (issue
        #148): the local PME in the upper plot (`_proxigram_curve`, as before), the ions and elements
        in at.% in the lower one (`_concentration_plot`, with a legend), each plot shown only with a
        quantity of its own.

        Mirrors `correlations_view.CorrelationsView._show_pme_profile` closely (bin centers, the
        same `n_ions >= min_ions` display filter, here for every quantity -- ranged ions for ions and
        elements) -- the two are conceptually the same kind of plot (fraction-vs-one-quantity, with
        error bars), just against a different quantity (signed distance to a plane here, an
        arbitrary per-ion field there).

        Ions and elements are drawn in at.% and exported as fractions (`annotate_export`): one
        quantity alone exports the columns and values it did before there were several ("<species>
        concentration fraction", "error"); several go through `_proxigram_table`.
        """
        self._last_proxigram_result = proxigram
        min_ions = self._proxigram_min_ions_spin.value()
        centers = (proxigram.edges[:-1] + proxigram.edges[1:]) / 2.0
        beam = (centers[1] - centers[0]) * 0.2 if centers.size > 1 else 0.0
        pme = proxigram.curve_of(PME)
        others = [(q, c) for q, c in zip(proxigram.shown, proxigram.curves, strict=True) if q.kind != PME]
        self._set_plots_shown(pme is not None, bool(others))
        if pme is not None:
            finite = shown_bins(pme, min_ions)
            self._proxigram_curve.setData(centers[finite], pme.fraction[finite])
            annotate_export(self._proxigram_curve, name=self._proxigram_series, y_name=proxigram.shown[0].column)
            self._proxigram_errorbars.setData(
                x=centers[finite],
                y=pme.fraction[finite],
                top=pme.fraction_err[finite],
                bottom=pme.fraction_err[finite],
                beam=beam,
            )
        else:
            self._clear_pme_curve()
        self._clear_concentration_curves()
        self._concentration_plot.setLabel("left", _concentration_axis_label([q for q, _c in others]), units="at.%")
        single = len(proxigram.shown) == 1
        n_elements = 0
        for quantity, curve in others:
            if quantity.kind == ELEMENT:
                color = OKABE_ITO[n_elements % len(OKABE_ITO)][1]
                n_elements += 1
            else:
                color = self._ion_color(quantity.quantity.index)
            finite = shown_bins(curve, min_ions)
            items = self._concentration_curve(
                self._concentration_plot, centers[finite], curve.fraction[finite], curve.fraction_err[finite], color,
                "s" if quantity.kind == ELEMENT else "o", quantity.column, beam=beam, legend=quantity.label,
                series=self._proxigram_series if single else quantity.label,
            )  # fmt: skip
            self._concentration_curves.append(items)
        _show_in_layout(self._concentration_legend, bool(self._concentration_legend.items))
        _hide_title(self._proxigram_plot)
        _hide_title(self._concentration_plot)
        self._position_proxigram(proxigram)

    def _concentration_curve(
        self, plot, x, fraction, error, color, symbol, column, *, beam=0.0, legend=None, series=None, size=5,
    ) -> tuple[pg.PlotDataItem, pg.ErrorBarItem]:  # fmt: skip
        """A curve of an ion or element on `plot`, drawn in at.%, exported as the fraction with its error
        (`column`, "error"; the error bars are a hint, not data there)."""
        curve = pg.PlotDataItem(
            x, 100.0 * fraction, pen=pg.mkPen(color, width=1), symbol=symbol, symbolSize=size, symbolPen=None,
            symbolBrush=color, name=legend,
        )  # fmt: skip
        bars = pg.ErrorBarItem(
            x=x, y=100.0 * fraction, top=100.0 * error, bottom=100.0 * error, beam=beam, pen=pg.mkPen(color, width=1)
        )
        annotate_export(curve, name=series, y=fraction, y_name=column, columns={"error": error})
        annotate_export(bars, exclude=True)
        plot.addItem(curve)
        plot.addItem(bars)
        if legend is not None:
            self._concentration_legend.addItem(curve, legend)
        return curve, bars

    def _ion_color(self, species: int):
        """The display color of a species (`species_color`, as everywhere in LIME)."""
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        color_hex = ranges.species_colors[species] if ranges is not None and species < len(ranges.species_colors) else None
        return species_color(color_hex)

    def _set_plots_shown(self, pme: bool, concentration: bool) -> None:
        """Show the PME plot and the ions' and elements' plot as needed; the PME plot alone where
        neither is (for a hint in its title). The upper plot's distance axis keeps its numbers, the
        lower one names it."""
        both = pme and concentration
        _show_in_layout(self._proxigram_plot, pme or not concentration)
        _show_in_layout(self._concentration_plot, concentration)
        _show_in_layout(self._concentration_legend, concentration and bool(self._concentration_legend.items))  # again once drawn
        self._proxigram_plot.getAxis("bottom").showLabel(not both)
        # The distance axes are linked while both plots show only: pyqtgraph aligns linked plots on the
        # screen, and a hidden one, of no size, would shift the range of the one shown.
        self._concentration_plot.setXLink(self._proxigram_plot if both else None)
        if self._table_height is not None:  # built after the plots
            self._table_height.set_plot_count(2 if both else 1)

    def _clear_pme_curve(self) -> None:
        self._proxigram_curve.setData([], [])
        # `ErrorBarItem.setData` merges into its options: x and y alone would leave the error
        # values of the last result behind (issue #81), so every array is emptied together.
        self._proxigram_errorbars.setData(x=np.array([]), y=np.array([]), top=np.array([]), bottom=np.array([]))

    def _clear_concentration_curves(self) -> None:
        for curve, bars in self._concentration_curves:
            self._concentration_plot.removeItem(curve)
            self._concentration_plot.removeItem(bars)
        self._concentration_curves = []
        self._concentration_legend.clear()

    def _show_no_plane_proxigram(self, message: str | None = None) -> None:
        """Clear the proxigram and show a hint instead — no quantity chosen, no plane (yet) to measure
        distance to, or `message` (the isosurface mode: no feature selected, no surface)."""
        self._clear_feature_curves()
        self._last_proxigram_result = None
        self._last_proxigram_edges = None
        self._last_proxigram_y_max = None
        self._last_concentration_y_max = None
        self._clear_pme_curve()
        self._clear_concentration_curves()
        quantities = self._proxigram_quantities()
        self._set_plots_shown(
            any(q.kind == PME for q in quantities), any(q.kind != PME for q in quantities)
        )
        if message is None:
            if not quantities:
                message = NO_QUANTITY_NOTE
            elif self._is_cylinder():
                message = "No profile along the cylinder yet."
            elif self._is_isosurface():
                message = "No features yet — see the feature list below."
            else:
                message = "No plane fitted yet — see the plane fit summary below."
        top = self._proxigram_plot if self._proxigram_plot.isVisible() else self._concentration_plot
        bottom = self._concentration_plot if top is self._proxigram_plot else self._proxigram_plot
        top.setTitle(message)
        _hide_title(bottom)

    def _position_proxigram(self, proxigram: ProxigramCurves) -> None:
        """Frame the proxigram's curves and floor each plot's y-axis pan/zoom limit at 0 — PME and
        concentrations are fractions, never negative.

        The x axis (signed distance) is left free past the edges' own range,
        unlike the y axis: a negative distance is not just possible but
        expected (it is the whole point of the sign), so there is no floor
        to set there — matching `CorrelationsView._position_profile`
        exactly, including why only one axis gets one. Each plot's top is
        that of its highest shown bin plus its error (the PME's, or the
        ions' and elements' in at.%).
        """
        edges = proxigram.edges
        self._last_proxigram_edges = edges
        min_ions = self._proxigram_min_ions_spin.value()

        def top(curves, scale):
            highs = []
            for curve in curves:
                shown = shown_bins(curve, min_ions)
                if shown.any():
                    highs.append(float(np.max(curve.fraction[shown] + curve.fraction_err[shown])))
            return max(highs) * scale * 1.05 if highs else scale

        pme = [c for q, c in zip(proxigram.shown, proxigram.curves, strict=True) if q.kind == PME]
        others = [c for q, c in zip(proxigram.shown, proxigram.curves, strict=True) if q.kind != PME]
        self._last_proxigram_y_max = top(pme, 1.0)
        self._last_concentration_y_max = top(others, 100.0)
        self._reset_proxigram_zoom()
        for plot in (self._proxigram_plot, self._concentration_plot):
            plot.getViewBox().setLimits(yMin=0.0)

    def _reset_proxigram_zoom(self) -> None:
        if self._last_proxigram_edges is None or self._last_proxigram_y_max is None:
            return
        x_lo, x_hi = float(self._last_proxigram_edges[0]), float(self._last_proxigram_edges[-1])
        if self._proxigram_plot.isVisible():
            self._proxigram_plot.getViewBox().setRange(
                xRange=(x_lo, x_hi), yRange=(0.0, self._last_proxigram_y_max), padding=0.02
            )
        if self._concentration_plot.isVisible() and self._last_concentration_y_max is not None:
            view_box = self._concentration_plot.getViewBox()
            if self._proxigram_plot.isVisible():
                # Linked: its distance axis follows the upper plot's (`_set_plots_shown`). A range
                # set here too would go back to the upper plot through the link, mapped on the
                # screen by this plot's geometry, which is stale right after it is shown.
                view_box.setYRange(0.0, self._last_concentration_y_max, padding=0.02)
            else:
                view_box.setRange(xRange=(x_lo, x_hi), yRange=(0.0, self._last_concentration_y_max), padding=0.02)

    def _proxigram_table(self):
        """The data export of the proxigram when it shows several quantities (issue #148,
        `quantities_table`): one column per quantity and its error. None otherwise: one quantity
        is read off its curve as before."""
        curves = self._last_proxigram_result
        if curves is None or len(curves.shown) < 2:
            return None
        return quantities_table(
            curves, self._proxigram_min_ions_spin.value(), self._concentration_plot.getAxis("bottom").labelText, "nm"
        )

    def _on_proxigram_min_ions_changed(self, *_args) -> None:
        # Display-only re-slice of the already computed proxigram (n_ions
        # per bin is already known) — see _show_proxigram's docstring.
        self._redraw_proxigram()

    def _redraw_proxigram(self) -> None:
        """Draw the proxigram on display again (a new "Minimum ions per bin", a new theme)."""
        if self._last_iso_proxigrams is not None and self._is_isosurface():
            self._show_iso_proxigrams(self._last_iso_proxigrams)
        elif self._last_proxigram_result is not None:
            self._show_proxigram(self._last_proxigram_result)

    # -- isosurface mode (issue #109) -------------------------------------------------------------

    def _is_isosurface(self) -> bool:
        return self._mode_combo.currentData() == _MODE_ISOSURFACE

    def _build_feature_panel(self) -> QWidget:
        """The feature list of the isosurface mode: a summary line, the table (multiple selection,
        sortable by any column) and the buttons below it."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self._iso_info_label = QLabel("No features yet.")
        self._iso_info_label.setWordWrap(True)
        self._feature_table = QTableWidget(0, len(_FEATURE_HEADERS))
        install_table_copy(self._feature_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._feature_inside = "PME"  # what the last column's header says the field is
        self._feature_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._feature_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._feature_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._feature_table.verticalHeader().setVisible(False)
        self._feature_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._feature_table.setSortingEnabled(True)
        self._feature_table.horizontalHeader().setSortIndicatorShown(False)  # see _SORT_ARROWS
        self._feature_table.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        self._set_feature_headers(self._feature_inside)
        self._feature_table.horizontalHeader().sortIndicatorChanged.connect(self._on_feature_sort_changed)
        self._feature_table.setToolTip(
            "One row per feature: its number (1 the largest), size, ions, ion-weighted centroid, "
            "whether it touches the edge of the region that counts (\"cut\": its surface is cut off "
            "there) and its field value as a whole (all its ions together). Click, Ctrl+click or "
            "Shift+click to select one or several; the proxigram follows the selection. A selected "
            "feature's number has the color of its surface and of its curve."
        )
        self._feature_table.itemSelectionChanged.connect(self._on_feature_selection_changed)

        self._select_all_button = QPushButton("All")
        self._select_all_button.setToolTip("Select every feature in the list.")
        self._select_all_button.clicked.connect(self._feature_table.selectAll)
        self._export_table_button = QPushButton("Export table…")
        self._export_table_button.setToolTip(
            "Write the feature list as CSV, with the settings it was computed with (the same file "
            "as \"Export data…\" of a plot)."
        )
        self._export_table_button.clicked.connect(self._on_export_table)
        self._export_surface_button = QPushButton("Export surface…")
        self._export_surface_button.setToolTip(
            "Write the surface as a binary PLY file (coordinates in nm, each triangle with the "
            "number of its feature), for ParaView, MeshLab or Blender: of all features or of the "
            "selected ones. The header records the settings it was computed with."
        )
        surface_menu = QMenu(self._export_surface_button)
        surface_menu.addAction("All features…").triggered.connect(self._on_export_all_surfaces)
        surface_menu.addAction("Selected features…").triggered.connect(self._on_export_selected_surfaces)
        self._export_surface_button.setMenu(surface_menu)

        buttons = QHBoxLayout()
        buttons.addWidget(self._select_all_button)
        buttons.addWidget(self._export_table_button)
        buttons.addWidget(self._export_surface_button)
        buttons.addStretch()
        layout.addWidget(self._iso_info_label)
        layout.addWidget(self._feature_table, stretch=1)
        layout.addLayout(buttons)
        return panel

    def _set_feature_headers(self, inside: str) -> None:
        """The headers of the feature table: `inside` ("PME", "conc.") names the last column's field;
        the sorted column carries an arrow (`_SORT_ARROWS`)."""
        self._feature_inside = inside
        table = self._feature_table
        header = table.horizontalHeader()
        arrow = _SORT_ARROWS.get(header.sortIndicatorOrder(), "")
        for column, base in enumerate(_FEATURE_HEADERS):
            text = f"{inside} {base}" if column == len(_FEATURE_HEADERS) - 1 else base
            tip = _FEATURE_HEADER_TIPS[column]
            if column == len(_FEATURE_HEADERS) - 1:
                tip = f"The {'local PME' if inside == 'PME' else 'concentration of the target species'} of the feature as a whole: all its ions together, not the mean of its voxels."
            item = table.horizontalHeaderItem(column)
            if item is None:
                item = QTableWidgetItem()
                table.setHorizontalHeaderItem(column, item)
            item.setText(text + (arrow if column == header.sortIndicatorSection() else ""))
            item.setToolTip(tip)

    def _on_feature_sort_changed(self, _section: int, _order) -> None:
        self._set_feature_headers(self._feature_inside)

    def _update_mode_visibility(self) -> None:
        """Show the controls, panel and 3D items of the mode chosen; hide the other mode's."""
        iso = self._is_isosurface()
        self._sigma_spin.setVisible(not iso)
        self._iso_sigma_spin.setVisible(iso)
        self._show_volume_checkbox.setVisible(iso)
        self._update_volume_visibility()
        self._iso_group.set_available(iso)
        self._plane_info_label.setVisible(not iso)
        self._feature_panel.setVisible(iso)
        self._table_height.set_active(iso)
        plane_result = isinstance(self._last_result, InterfaceResult)
        self._points_item.setVisible(not iso)  # as before issue #109: empty until a plane result
        self._plane_item.setVisible(not iso and plane_result and self._last_result.plane is not None)
        for item in self._feature_items.values():
            item.setVisible(iso)
        self._update_arrows()
        cylinder = self._is_cylinder()
        self._cylinder_group.set_available(cylinder)
        self._max_distance_label.setVisible(not cylinder)
        self._proxigram_max_distance_spin.setVisible(not cylinder)
        if cylinder:
            label = CYLINDER_AXIS_LABEL
        else:
            label = "distance to surface (positive inside)" if iso else PLANE_AXIS_LABEL
        for plot in (self._proxigram_plot, self._concentration_plot):
            plot.setLabel("bottom", label, units="nm")
        self._update_cylinder_display()
        self._update_axis_normal_button()

    def _on_mode_changed(self, _index: int) -> None:
        self._update_mode_visibility()
        if self._restoring:
            return  # a canceled computation's controls going back: the result on display stays
        if not isinstance(self._last_result, IsoResult if self._is_isosurface() else InterfaceResult):
            self._show_no_plane_proxigram()
            self._set_valid_share_text("")
            self._set_lost_selection_text("")
        self._recompute()

    # --- settings groups (issue #113) -------------------------------------------------------

    def _build_settings_panel(self, main_row, grid_row, region_row, proxigram_row, display_row, iso_row, cylinder_rows) -> None:
        """The row of the settings changed most often, and the collapsible groups of the others."""
        panel = self._settings_panel = SettingsPanel(type(self).__name__, self)
        panel.set_main_row(main_row)
        panel.follow(self._view_settings)
        panel.add_group(
            "grid", "Grid and smoothing", self._grid_summary, [grid_row],
            help_text="The minimum occupancy of a voxel and the Gaussian smoothing of the field.",
            watch=[
                self._min_counts_spin, self._smooth_checkbox, self._sigma_spin, self._iso_sigma_spin, self._mode_combo,
            ],
        )  # fmt: skip
        panel.add_group(
            "region", "Region", self._region_summary, [region_row],
            help_text="Restrict the analysis to a box, and the margin kept to the specimen's surface.",
            watch=[self._roi_checkbox, self._margin_spin, *(spin for pair in self._roi_spins.values() for spin in pair)],
        )  # fmt: skip
        panel.add_group(
            "proxigram", "Proxigram", self._proxigram_summary, [proxigram_row],
            help_text="The quantities, bin width and range of the proxigram across the interface.",
            watch=[
                self._quantity_button.changed, self._proxigram_bin_width_spin,
                self._proxigram_max_distance_spin, self._proxigram_min_ions_spin, self._profile_combo,
            ],
        )  # fmt: skip
        self._cylinder_group = panel.add_group(
            "cylinder", "Cylinder ROI", self._cylinder_summary, cylinder_rows,
            help_text=(
                "The cylinder the profile is taken along (Profile: Cylinder ROI): its center, radius, length "
                "and the direction of its axis, and the markers where the axis crosses the isosurface."
            ),
            watch=[*self._cylinder_spins(), self._show_markers_checkbox, self._profile_combo],
        )  # fmt: skip
        self._cylinder_group.set_available(False)  # with the cylinder ROI only (`_update_mode_visibility`)
        panel.add_group(
            "display", "Display", self._display_summary, [display_row],
            help_text="Whether the field's volume is drawn (isosurface mode), its opacity, color scale and range, interpolation, axes and grid of the 3D image.",
            watch=[
                self._show_volume_checkbox, self._show_direction_checkbox, self._opacity_spin, self._colormap_combo,
                self._fixed_range_checkbox, self._interpolation_spin, self._show_axes_checkbox, self._grid_checkbox,
                self._color_levels.levels_changed,
            ],
        )  # fmt: skip
        self._iso_group = panel.add_group(
            "isosurface", "Isosurface options", self._isosurface_summary, [iso_row],
            help_text="The features the isosurface mode finds: which side of the threshold, how small, which curves.",
            watch=[
                self._side_combo, self._min_feature_spin, self._exclude_cut_checkbox,
                self._curve_per_feature_checkbox,
            ],
        )  # fmt: skip
        self._iso_group.set_available(False)  # in the isosurface mode only (`_update_mode_visibility`)

    def settings_groups(self):
        """The collapsible settings groups, in the order shown."""
        return self._settings_panel.groups()

    def _grid_summary(self) -> list[Part]:
        settings = self._view_settings
        iso = self._is_isosurface()
        smooth = self._smooth_checkbox.isChecked()
        sigma = self._iso_sigma_spin if iso else self._sigma_spin
        key = "iso_smoothing_sigma" if iso else "smoothing_sigma"
        # The sigma of the other mode is not part of this group (it belongs to that mode's own view of
        # it); a sigma with the smoothing off does nothing now: listed muted when it differs, not flagged.
        return parts(
            Part(f"minimum occupancy {self._min_counts_spin.value()}", differs(settings, "min_occupancy")),
            Part(f"smoothing σ {sigma.text()}", differs(settings, "smooth") or differs(settings, key))
            if smooth else Part("no smoothing", differs(settings, "smooth")),
            setting_part(settings, key, f"σ {sigma.text()}", active=False) if not smooth else None,
        )  # fmt: skip

    def _region_summary(self) -> list[Part]:
        settings = self._view_settings
        if self._roi_checkbox.isChecked():
            bounds = ", ".join(
                f"{axis} {lo.value():.1f} to {hi.value():.1f}" for axis, (lo, hi) in self._roi_spins.items()
            )
            region = Part("on", True, detail=f"Region: {bounds} nm.")
        else:
            region = Part("off")
        return [region, Part(f"margin {self._margin_spin.text()}", differs(settings, "margin"))]

    def _proxigram_summary(self) -> list[Part]:
        settings = self._view_settings
        return parts(
            Part(self._quantity_button.text(), differs(settings, "proxigram_quantities")),
            Part(f"{self._proxigram_bin_width_spin.text()} bins", differs(settings, "proxigram_bin_width")),
            # the proxigram's range: does nothing for the cylinder's profile, which spans its length
            setting_part(
                settings, "proxigram_max_distance", f"±{self._proxigram_max_distance_spin.text()}",
                active=not self._is_cylinder(),
            ),
            Part(f"at least {self._proxigram_min_ions_spin.value()} ions/bin", differs(settings, "proxigram_min_ions")),
        )  # fmt: skip

    def _cylinder_summary(self) -> list[Part]:
        """The cylinder: acts with the cylinder ROI only, else listed muted where it differs (issue #116)."""
        settings = self._view_settings
        active = self._is_cylinder()
        x, y, z = (spin.value() for spin in self._cylinder_center_spins)
        theta, phi = self._cylinder_theta_spin.value(), self._cylinder_phi_spin.value()
        direction = "along z" if theta == 0.0 else "along -z" if theta == 180.0 else f"θ {theta:.1f}°, φ {phi:.1f}°"
        return parts(
            setting_part(settings, _CYLINDER_KEYS[:3], f"center ({x:.1f}, {y:.1f}, {z:.1f}) nm", active=active),
            setting_part(settings, "cylinder_radius", f"radius {self._cylinder_radius_spin.text()}", active=active),
            setting_part(settings, "cylinder_length", f"length {self._cylinder_length_spin.text()}", active=active),
            setting_part(settings, ("cylinder_theta", "cylinder_phi"), direction, active=active),
            setting_part(
                settings, "show_markers",
                "interface markers" if self._show_markers_checkbox.isChecked() else "no interface markers",
                active=active,
            ),
        )  # fmt: skip

    def _display_summary(self) -> list[Part]:
        settings = self._view_settings
        parts = [
            # a setting of the isosurface mode: in the plane mode (volume always shown) it does nothing
            Part("PME volume hidden", self._is_isosurface(), dimmed=not self._is_isosurface()) if not self._show_volume_checkbox.isChecked() and (
                self._is_isosurface() or differs(settings, "iso_show_volume")
            ) else None,
            Part(
                "direction arrows" if self._show_direction_checkbox.isChecked() else "no direction arrows",
                differs(settings, "show_direction"),
            ),
            Part(f"opacity {self._opacity_spin.text()}", differs(settings, "opacity")),
            Part(self._colormap_combo.currentText(), differs(settings, "colormap")),
            Part(
                "range 0–1" if self._fixed_range_checkbox.isChecked() else "range from the data",
                differs(settings, "fix_range"),
            ),
            Part(f"interpolation {self._interpolation_spin.text()}", differs(settings, "interpolation")),
            Part("axes" if self._show_axes_checkbox.isChecked() else "no axes", differs(settings, "show_axes")),
            Part("grid" if self._grid_checkbox.isChecked() else "no grid", differs(settings, "grid")),
        ]
        if not self._color_levels.is_auto():
            parts.append(Part("color range set", True))
        return [part for part in parts if part is not None]

    def _isosurface_summary(self) -> list[Part]:
        settings = self._view_settings
        return [
            Part(self._side_combo.currentText().lower(), differs(settings, "iso_side")),
            Part(f"at least {self._min_feature_spin.text()}", differs(settings, "iso_min_feature_size")),
            Part(
                "cut-edge ions left out" if self._exclude_cut_checkbox.isChecked() else "cut-edge ions kept",
                differs(settings, "iso_exclude_cut_edge"),
            ),
            Part(
                "one curve per feature" if self._curve_per_feature_checkbox.isChecked() else "one curve",
                differs(settings, "iso_curve_per_feature"),
            ),
        ]

    def mode_hidden_controls(self) -> tuple[QWidget, ...]:
        """The controls of the control rows hidden in the current mode: the isosurface mode's row
        sigma and volume switch in the plane mode, the plane mode's sigma in the isosurface mode; with
        the proxigram the cylinder ROI's rows, with the cylinder ROI the proxigram's "Maximum distance"."""
        # with the cylinder ROI the proxigram's range, else the cylinder's settings
        hidden = (self._max_distance_label, self._proxigram_max_distance_spin) if self._is_cylinder() else self._cylinder_row_widgets
        if self._is_isosurface():
            return (self._sigma_spin, *hidden)
        return (self._iso_sigma_spin, self._show_volume_checkbox, *self._iso_row_widgets, *hidden)

    def _on_margin_changed(self, *_args) -> None:
        """The margin to the specimen's surface: a setting of both modes (it changes the field)."""
        self._recompute()

    def _on_iso_setting_changed(self, *_args) -> None:
        """A setting of the isosurface mode alone: computes only in that mode."""
        if self._is_isosurface():
            self._recompute()

    def _on_iso_proxigram_setting_changed(self, *_args) -> None:
        if self._is_isosurface() and not self._is_cylinder():
            self._recompute_proxigram()

    def _on_max_distance_changed(self, *_args) -> None:
        """The proxigram's range: nothing to compute for the profile along a cylinder, which spans its length."""
        if not self._is_cylinder():
            self._recompute_proxigram()

    def _on_plane_sigma_changed(self, *_args) -> None:
        """The plane mode's sigma (hidden in the isosurface mode, which has its own)."""
        if not self._is_isosurface():
            self._recompute()

    def _selected_labels(self) -> tuple[int, ...]:
        """The numbers of the features selected in the table, in increasing order."""
        rows = {index.row() for index in self._feature_table.selectionModel().selectedRows()}
        labels = []
        for row in rows:
            item = self._feature_table.item(row, 0)
            if item is not None:
                labels.append(int(item.data(Qt.ItemDataRole.UserRole)))
        return tuple(sorted(labels))

    def _row_of(self, label: int) -> int:
        """The table row of feature `label` (-1 if it has none)."""
        for row in range(self._feature_table.rowCount()):
            item = self._feature_table.item(row, 0)
            if item is not None and int(item.data(Qt.ItemDataRole.UserRole)) == label:
                return row
        return -1

    def _select_labels(self, labels) -> None:
        """Select exactly the features `labels` in the table, without starting a computation."""
        labels = set(labels)
        model = self._feature_table.selectionModel()
        selection = QItemSelection()
        last = self._feature_table.columnCount() - 1
        for row in range(self._feature_table.rowCount()):
            item = self._feature_table.item(row, 0)
            if item is not None and int(item.data(Qt.ItemDataRole.UserRole)) in labels:
                selection.select(model.model().index(row, 0), model.model().index(row, last))
        self._selection_updating = True
        try:
            model.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        finally:
            self._selection_updating = False
        self._restyle_features()

    def _on_feature_selection_changed(self) -> None:
        if self._selection_updating:
            return
        self._set_lost_selection_text("")  # about the last computation's selection, which this replaces
        self._restyle_features()
        if not self._is_cylinder():  # the cylinder's profile does not depend on the selection
            self._recompute_proxigram()

    def _start_iso_features(self, epos, needs_species: bool, target_species, roi) -> None:
        """Start the isosurface mode's full computation (`IsoFeatureWorker`), from `_recompute`."""
        smooth_sigma = self._iso_sigma_spin.value() if self._smooth_checkbox.isChecked() else None
        self._feature_table.setEnabled(False)  # its rows are those of the result on display
        self._iso_worker = IsoFeatureWorker(
            epos.x, epos.y, epos.z, self._field_combo.currentData(),
            epos.m_n if needs_species else None,
            self._dataset.effective_ranges if needs_species else None,
            target_species if target_species is not None else -1,
            epos.mult, self._bin_size_spin.value(), self._min_counts_spin.value(), smooth_sigma,
            self._threshold_spin.value(), self._side_combo.currentData(), self._margin_spin.value(),
            self._min_feature_spin.value(), roi, self._proxigram_quantities(),
            self._proxigram_bin_width_spin.value(), self._proxigram_max_distance_spin.value(),
            self._exclude_cut_checkbox.isChecked(), self._curve_per_feature_checkbox.isChecked(),
            self._fixed_range_checkbox.isChecked(), self,
            event=epos.event, volume_cache=self._volume_cache, volume_key=self._volume_key(roi),
            previous=self._selection_to_carry(), cylinder=self._current_cylinder() if self._is_cylinder() else None,
        )  # fmt: skip
        self._iso_worker.finished_result.connect(self._on_iso_result)
        self._iso_worker.failed.connect(self._on_failed)
        self._start_run("_recompute", self._iso_worker)

    def _selection_to_carry(self):
        """What `IsoFeatureWorker` needs to select the features that stand for the ones selected now:
        `(labels, grid, features, selection)` of the result on display, or None -- first result, another
        dataset, the plane mode in between, or the other side of the threshold (the features above and
        below it are different regions, nothing of the old selection would be found): all selected."""
        base = self._carry_base
        if base is None or base.side != self._side_combo.currentData():
            return None
        return base.labels, base.grid, base.features, self._selected_labels()

    def _start_iso_proxigram(self, quantities: tuple[ShownQuantity, ...]) -> None:
        """Recompute only the proxigram(s) of the features shown (`IsoProxigramWorker`), from
        `_recompute_proxigram`. A no-op until a result with features is on display: the next full
        computation brings its proxigram along."""
        result = self._last_result
        if not isinstance(result, IsoResult) or not result.features:
            return
        self._error_banner.clear()
        epos = self._dataset.epos
        species = _needs_species_index(quantities)
        self._iso_proxigram_worker = IsoProxigramWorker(
            epos.x, epos.y, epos.z, epos.mult,
            epos.m_n if species else None,
            self._dataset.effective_ranges if species else None,
            quantities,
            (result.field, result.valid_region, result.level, result.grid, result.labels, result.side),
            self._selected_labels(), self._proxigram_bin_width_spin.value(),
            self._proxigram_max_distance_spin.value(), self._exclude_cut_checkbox.isChecked(),
            self._curve_per_feature_checkbox.isChecked(), self, event=epos.event,
        )  # fmt: skip
        self._iso_proxigram_worker.finished_result.connect(self._on_iso_proxigram_result)
        self._iso_proxigram_worker.failed.connect(self._on_failed)
        self._start_run("_recompute_proxigram", self._iso_proxigram_worker)

    def _on_run_finished(self) -> None:
        """`RestartOnChangeMixin._on_run_finished`, then the feature table usable again unless a
        full isosurface computation (re)started: its rows belong to the result on display."""
        RestartOnChangeMixin._on_run_finished(self)
        self._feature_table.setEnabled(not (self._running_method == "_recompute" and self._is_isosurface()))

    def _on_iso_result(self, result: IsoResult) -> None:
        self._last_result = result
        self._carry_base = result
        self._note_result_shown()
        self._show_volume(result)
        self._points_item.setVisible(False)
        self._plane_item.setVisible(False)
        self._set_feature_items(result)
        self._populate_feature_table(result)
        self._select_labels(result.selection)
        self._set_lost_selection_text(_lost_selection_text(len(result.lost_selection)))
        if self._shown_settings is not None:  # the selection on display is that of the result
            self._shown_settings = dict(self._shown_settings, selection=result.selection)
        self._feature_table.setEnabled(True)
        self._update_iso_info(result)
        if result.cylinder_profile is not None:
            self._show_cylinder_profile(result.cylinder_profile)
        else:
            self._show_iso_proxigrams(result.proxigrams)
        self._update_cylinder_display()  # the markers of this result's surfaces

    def _on_iso_proxigram_result(self, payload) -> None:
        selection, proxigrams = payload
        self._note_result_shown()
        if isinstance(self._last_result, IsoResult):
            self._last_result.selection = selection
            self._last_result.proxigrams = proxigrams
        self._show_iso_proxigrams(proxigrams)

    def _set_feature_items(self, result: IsoResult | None) -> None:
        """One mesh item per feature of `result` in the 3D view (none for None), replacing the last."""
        for item in self._feature_items.values():
            self._gl_view.removeItem(item)
        self._feature_items = {}
        if result is None:
            return
        for feature in result.features:
            sub = result.mesh.select([feature.label])
            if sub.faces.shape[0] == 0:
                continue
            item = ContextMeshItem(
                meshdata=gl.MeshData(vertexes=sub.vertices.astype(np.float32), faces=sub.faces.astype(np.int32)),
                smooth=False, shader="shaded", drawEdges=False, glOptions="translucent",
            )  # fmt: skip
            item.setVisible(self._is_isosurface())
            item.setDepthValue(FEATURE_DEPTH_VALUE)  # before the volume (see FEATURE_DEPTH_VALUE)
            self._gl_view.addItem(item)
            self._feature_items[feature.label] = item
        self._restyle_features()

    def _feature_colors(self) -> dict[int, tuple[int, int, int]]:
        """The color of every selected feature: the palette of the decay tracks, in label order."""
        return {label: OKABE_ITO[k % len(OKABE_ITO)][1] for k, label in enumerate(self._selected_labels())}

    def _restyle_features(self) -> None:
        """Selected features in their colors and opaque, the others gray and translucent; the same
        colors on the numbers in the table."""
        colors = self._feature_colors()
        fg_r, fg_g, fg_b = theme_color("foreground")
        for label, item in self._feature_items.items():
            if label in colors:
                r, g, b = colors[label]
                item.setColor((r / 255, g / 255, b / 255, 1.0))
            else:
                item.setColor((fg_r / 255, fg_g / 255, fg_b / 255, 0.18))
        for row in range(self._feature_table.rowCount()):
            item = self._feature_table.item(row, 0)
            if item is None:
                continue
            color = colors.get(int(item.data(Qt.ItemDataRole.UserRole)))
            item.setData(Qt.ItemDataRole.DecorationRole, QColor(*color) if color is not None else None)
        self._update_arrows()  # the selected features' arrows

    def _populate_feature_table(self, result: IsoResult) -> None:
        table = self._feature_table
        self._selection_updating = True
        try:
            table.setSortingEnabled(False)
            table.clearContents()
            table.setRowCount(len(result.features))
            self._set_feature_headers("PME" if self._field_combo.currentData() == _FIELD_PME else "conc.")
            for row, feature in enumerate(result.features):
                cells = [
                    (str(feature.label), feature.label),
                    (format_number(feature.n_voxels, grouped=False), feature.n_voxels),
                    (format_number(feature.volume_nm3, 0, grouped=False), feature.volume_nm3),
                    (format_number(feature.n_ions, grouped=False), feature.n_ions),
                    *((f"{c:.1f}", float(c)) for c in feature.centroid),
                    ("cut" if feature.touches_edge else "", int(feature.touches_edge)),
                    (f"{feature.mean_inside:.3f}" if np.isfinite(feature.mean_inside) else "", feature.mean_inside),
                ]
                for column, (text, value) in enumerate(cells):
                    item = _NumberItem(text, value)
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, feature.label)
                    if feature.touches_edge:
                        item.setToolTip("Touches the edge of the region that counts: its surface is cut off there.")
                    table.setItem(row, column, item)
            table.setSortingEnabled(True)
            table.horizontalHeader().setSortIndicatorShown(False)  # `setSortingEnabled` shows it
            table.sortItems(0, Qt.SortOrder.AscendingOrder)
        finally:
            self._selection_updating = False

    def _set_valid_share_text(self, text: str) -> None:
        self._valid_share_text = text
        self._update_warning()

    def _set_lost_selection_text(self, text: str) -> None:
        self._lost_selection_text = text
        self._update_warning()

    def _update_iso_info(self, result: IsoResult) -> None:
        n_valid = int(np.count_nonzero(result.valid_region))
        share = n_valid / result.n_specimen_voxels if result.n_specimen_voxels else 0.0
        n_cut = sum(f.touches_edge for f in result.features)
        if result.features:
            text = (
                f"Features: {len(result.features)} of at least {self._min_feature_spin.value()} voxels, "
                f"{n_cut} touching the edge (\"cut\"). "
            )
        else:
            finite = result.field[np.isfinite(result.field)]
            span = f"the field ranges from {finite.min():.3f} to {finite.max():.3f}" if finite.size else "no voxel counts"
            text = f"No feature at this threshold ({span}). "
        text += f"Voxels that count: {format_number(n_valid, grouped=True)} of the specimen's {format_number(result.n_specimen_voxels, grouped=True)} ({share:.0%})."
        self._iso_info_label.setText(text)
        if share < VALID_SHARE_HINT:
            self._set_valid_share_text(
                f"Only {share:.0%} of the specimen's voxels count (at least {self._min_counts_spin.value()} ions, "
                f"{self._margin_spin.value():g} nm from its surface): lower \"Minimum occupancy\" or \"Margin to "
                "surface\", or choose larger voxels."
            )
        else:
            self._set_valid_share_text("")

    def _clear_feature_curves(self) -> None:
        for curve, bars in self._feature_curves:
            for plot in (self._proxigram_plot, self._concentration_plot):
                plot.removeItem(curve)  # nothing where it is not
                plot.removeItem(bars)
        self._feature_curves = []

    def _show_iso_proxigrams(self, proxigrams: IsoProxigrams) -> None:
        """The union curves in their colors (`_show_proxigram`), each feature's own curve in the
        color of its feature (one quantity only), and a note in the title where something is not shown."""
        self._last_iso_proxigrams = proxigrams
        self._clear_feature_curves()
        if proxigrams.union is None:
            self._show_no_plane_proxigram(proxigrams.note)
            self._last_iso_proxigrams = proxigrams
            return
        self._proxigram_series = "selected features" if proxigrams.per_feature else None
        self._show_proxigram(proxigrams.union)
        colors = self._feature_colors()
        min_ions = self._proxigram_min_ions_spin.value()
        quantity = proxigrams.union.shown[0]  # one curve per feature with a single quantity only
        for label, curves in proxigrams.per_feature.items():
            proxigram = curves.first
            centers = (proxigram.edges[:-1] + proxigram.edges[1:]) / 2.0
            finite = shown_bins(proxigram, min_ions)
            color = colors.get(label, (128, 128, 128))
            if quantity.kind != PME:
                items = self._concentration_curve(
                    self._concentration_plot, centers[finite], proxigram.fraction[finite],
                    proxigram.fraction_err[finite], color, "o", quantity.column, series=f"feature {label}", size=4,
                )  # fmt: skip
                self._feature_curves.append(items)
                continue
            curve = pg.PlotDataItem(
                centers[finite], proxigram.fraction[finite], pen=pg.mkPen(color, width=1), symbol="o", symbolSize=4,
                symbolPen=None, symbolBrush=color,
            )  # fmt: skip
            bars = pg.ErrorBarItem(
                x=centers[finite], y=proxigram.fraction[finite], top=proxigram.fraction_err[finite],
                bottom=proxigram.fraction_err[finite], beam=0.0, pen=pg.mkPen(color, width=1),
            )  # fmt: skip
            annotate_export(curve, name=f"feature {label}", y_name=quantity.column)
            self._proxigram_plot.addItem(curve)
            self._proxigram_plot.addItem(bars)
            self._feature_curves.append((curve, bars))
        if proxigrams.note:
            (self._proxigram_plot if self._proxigram_plot.isVisible() else self._concentration_plot).setTitle(
                proxigrams.note
            )

    def _feature_table_columns(self) -> dict:
        """The feature list as columns for the table export (every feature, in number order)."""
        result = self._last_result
        features = result.features if isinstance(result, IsoResult) else []
        selected = set(self._selected_labels())
        quantity = self._quantity_label(self._field_combo.currentData())
        return {
            "feature": np.array([f.label for f in features], dtype=np.int64),
            "voxels": np.array([f.n_voxels for f in features], dtype=np.int64),
            "volume [nm³]": np.array([f.volume_nm3 for f in features], dtype=np.float64),
            "ions": np.array([f.n_ions for f in features], dtype=np.int64),
            "centroid x [nm]": np.array([f.centroid[0] for f in features], dtype=np.float64),
            "centroid y [nm]": np.array([f.centroid[1] for f in features], dtype=np.float64),
            "centroid z [nm]": np.array([f.centroid[2] for f in features], dtype=np.float64),
            "touches edge": np.array([f.touches_edge for f in features], dtype=bool),
            "edge voxels": np.array([f.edge_voxels for f in features], dtype=np.int64),
            f"{quantity} fraction inside": np.array([f.mean_inside for f in features], dtype=np.float64),
            "selected": np.array([f.label in selected for f in features], dtype=bool),
        }

    def _on_export_table(self, _checked: bool = False) -> None:
        if not isinstance(self._last_result, IsoResult):
            QMessageBox.information(self.window(), "Export features", "There are no features yet.")
            return
        open_table_export(self, "Features", self._feature_table_columns, self.plot_parameters())

    def _on_export_all_surfaces(self, _checked: bool = False) -> None:
        self._export_surface(selected_only=False)

    def _on_export_selected_surfaces(self, _checked: bool = False) -> None:
        self._export_surface(selected_only=True)

    def _surface_comments(self, labels) -> list[str]:
        """The settings a surface was computed with, as single ASCII lines for the PLY header: after
        the first line (LIME's version) the commit, the version of the export format and the time
        of the export, after the dataset the range file with its SHA-256 -- from `source_sections`,
        as every other export (issue #139)."""
        parameters = self.plot_parameters()
        keep = (
            "Mode", "Field", "Target species", "Voxel size", "Minimum occupancy", "Smooth", "Smoothing sigma",
            "Threshold", "Features", "Margin to surface", "Minimum feature size", "Restrict to region",
            "region x from", "region x to", "region y from", "region y to", "region z from", "region z to",
        )  # fmt: skip
        dataset = self._dataset.name if self._dataset is not None else "none"
        lime, _dataset_section, range_section = source_sections(self)
        lines = [f"LIME {lime_version()}, isosurface of the interface analysis, coordinates in nm"]
        lines += [f"{key} = {lime[key]}" for key in ("commit", "export format", "exported")]
        lines.append(f"dataset = {dataset}")
        lines.append(f"range file = {range_section.get('name', 'none')}")
        if range_section.get("SHA-256"):
            lines.append(f"range file SHA-256 = {range_section['SHA-256']}")
        lines += [f"{key} = {value}" for key, value in parameters.items() if key.split(" [")[0] in keep]
        lines.append(f"features = {', '.join(str(label) for label in labels)} (face property: the feature's number)")
        return [line.translate(_PLY_ASCII).encode("ascii", "replace").decode("ascii") for line in lines]

    def _export_surface(self, selected_only: bool) -> None:
        result = self._last_result
        title = "Export surface"
        if not isinstance(result, IsoResult) or not result.features:
            QMessageBox.information(self.window(), title, "There is no surface yet.")
            return
        refusal = export_refusal(self)  # issue #137: only a result of this dataset, not under a failure
        if refusal is not None:
            QMessageBox.information(self.window(), title, refusal)
            return
        labels = self._selected_labels() if selected_only else tuple(f.label for f in result.features)
        if not labels:
            QMessageBox.information(self.window(), title, "No feature is selected.")
            return
        mesh = result.mesh.select(labels)
        if mesh.faces.shape[0] == 0:
            # Features without a triangle: no crossing of the threshold between two valid voxels
            # (every valid voxel on one side). A PLY with 0 faces says nothing (issue #139).
            QMessageBox.information(
                self.window(), title,
                "There is no surface to export: the features have no triangles (the threshold is not "
                "crossed between two voxels that count).",
            )  # fmt: skip
            return
        stem = Path(self._dataset.name).stem if self._dataset is not None else "surface"
        name = f"{stem}_isosurface.ply"
        directory = last_export_dir()
        start = str(Path(directory) / name) if directory else name
        path, _ = QFileDialog.getSaveFileName(self.window(), title, start, "PLY (*.ply)")
        if not path:
            return
        try:
            written = write_ply(path, mesh.vertices, mesh.faces, mesh.face_label, self._surface_comments(labels))
        except Exception as exc:  # noqa: BLE001 - shown to the user, not swallowed
            QMessageBox.warning(self.window(), title, f"The surface could not be exported: {exc}")
            return
        remember_export_dir(str(written.parent))

    # -- cylinder ROI (issue #127) --------------------------------------------------------------

    def _is_cylinder(self) -> bool:
        return self._profile_combo.currentData() == _PROFILE_CYLINDER

    def _cylinder_spins(self) -> tuple[QDoubleSpinBox, ...]:
        """The cylinder's fields, in the order of `_CYLINDER_KEYS`."""
        return (
            *self._cylinder_center_spins, self._cylinder_radius_spin, self._cylinder_length_spin,
            self._cylinder_theta_spin, self._cylinder_phi_spin,
        )  # fmt: skip

    def _current_cylinder(self) -> Cylinder:
        """The cylinder its fields describe."""
        x, y, z, radius, length, theta, phi = (spin.value() for spin in self._cylinder_spins())
        return Cylinder.from_angles((x, y, z), radius, length, theta, phi)

    def cylinder(self) -> Cylinder | None:
        """The cylinder ROI shown (None while the profile is the proxigram, or before a dataset's bounds)."""
        return self._current_cylinder() if self._is_cylinder() and self._bounds is not None else None

    def cylinder_selected(self) -> bool:
        return self._cylinder_selected

    def interface_markers(self) -> np.ndarray:
        """Where the cylinder's axis crosses the isosurface on display (nm from its center), as shown:
        empty with "Show interface markers" off."""
        return self._cylinder_items.marker_positions()

    def _on_profile_changed(self, _index: int) -> None:
        self._update_mode_visibility()
        if self._restoring:
            return  # a canceled computation's controls going back: the result on display stays
        self._cylinder_timer.stop()
        self._show_no_plane_proxigram()  # the other profile's curve is not this one's
        self._recompute_proxigram()

    def _on_cylinder_field_changed(self, *_args) -> None:
        """A field of the cylinder: the 3D image and the markers follow at once; the profile once the
        fields have been still for a moment (not while the mouse drags, which computes on release)."""
        if self._cylinder_updating:
            return
        self._update_cylinder_display()
        if self._restoring or self._cylinder_drag is not None or not self._is_cylinder():
            return
        self._cylinder_timer.start()

    def _on_cylinder_timer(self) -> None:
        self._request_cylinder_profile()

    def _request_cylinder_profile(self) -> None:
        """Compute the cylinder's profile unless the computation running, or the result on display,
        is already that of the settings now (a reset or a restore has started it already)."""
        if not self._is_cylinder():
            return
        snapshot = self._settings_snapshot()
        if self._running_method is not None:
            if snapshot == self._running_settings:
                return
        elif snapshot == self._shown_settings:
            return
        self._recompute_proxigram()

    def _on_show_markers_toggled(self, _checked: bool) -> None:
        self._update_cylinder_markers()

    def _update_cylinder_display(self) -> None:
        """The cylinder in the 3D image (only with the cylinder ROI and a dataset placed), and its markers."""
        shown = self._is_cylinder() and self._bounds is not None
        self._cylinder_items.set_cylinder(self._current_cylinder() if shown else None, self._cylinder_selected)
        self._cylinder_items.set_visible(shown)
        self._update_cylinder_markers()

    def _crossings(self) -> np.ndarray:
        """Where the cylinder's axis crosses the isosurface of the result on display, within its length
        (`axis_crossings`): the plane mode's field at its threshold, the isosurface mode's surfaces of
        the features found. Empty without a cylinder, a result of the mode chosen, or a crossing, and
        for a field that is not one of the view's dataset (issue #137): the markers never put the
        previous dataset's field on this dataset's cylinder."""
        result = self._last_result
        if not self._is_cylinder() or self._bounds is None or result is None:
            return np.zeros(0)
        if not shows_result_of_its_dataset(self):
            return np.zeros(0)
        if isinstance(result, IsoResult) != self._is_isosurface():
            return np.zeros(0)  # the result of the other mode: its isosurface is not on display
        labels = result.labels if isinstance(result, IsoResult) else None
        if result.level is None:
            return np.zeros(0)
        edges = (result.x_edges, result.y_edges, result.z_edges)
        return axis_crossings(result.field, edges, result.level, self._current_cylinder(), labels=labels)

    def _update_cylinder_markers(self) -> None:
        """The interface markers: a dashed line with its position in the profile, a ring on the axis in
        the 3D image -- with "Show interface markers" only. Lines are hints, not data, in the export."""
        self._cylinder_markers = self._crossings()
        shown = self._cylinder_markers if self._show_markers_checkbox.isChecked() else np.zeros(0)
        self._cylinder_items.set_markers(shown)
        for line in self._marker_lines:
            for plot in (self._proxigram_plot, self._concentration_plot):
                plot.removeItem(line)  # nothing where it is not
        self._marker_lines = []
        pen = pg.mkPen(MARKER_COLOR, width=1.5, style=Qt.PenStyle.DashLine)
        plots = [plot for plot in (self._proxigram_plot, self._concentration_plot) if plot.isVisible()]
        for position in shown:
            for plot in plots:  # on every plot shown (issue #148)
                line = pg.InfiniteLine(
                    pos=float(position), angle=90, movable=False, pen=pen, label=f"{position:.1f} nm",
                    labelOpts={"position": 0.95, "color": MARKER_COLOR, "anchors": [(0, 1), (0, 1)]},
                )  # fmt: skip
                annotate_export(line, exclude=True)
                plot.addItem(line, ignoreBounds=True)
                self._marker_lines.append(line)

    def _set_cylinder_from_dataset(self, bounds) -> None:
        """Place the cylinder for a dataset of `bounds`: its center fields limited to the box, and the
        start values -- the box's middle, along z, a radius and length that keep it inside -- made the
        defaults of center, radius and length (`ViewSettings.set_default`). A value chosen before (a
        remembered one, or one set for the last dataset) stays; a chosen center outside this box goes
        back to the start, and stays remembered for a dataset it fits. Shown, not stored."""
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
        settings = self._view_settings
        spins = dict(zip(_CYLINDER_KEYS, self._cylinder_spins(), strict=True))
        start = {
            "cylinder_x": round((x_lo + x_hi) / 2, 2),
            "cylinder_y": round((y_lo + y_hi) / 2, 2),
            "cylinder_z": round((z_lo + z_hi) / 2, 2),
            "cylinder_radius": max(round(CYLINDER_START_RADIUS_SHARE * min(x_hi - x_lo, y_hi - y_lo), 1), 0.1),
            "cylinder_length": max(round(CYLINDER_START_LENGTH_SHARE * (z_hi - z_lo), 1), 0.1),
        }
        chosen = {key: settings.value(key) != settings.default(key) for key in start}
        values = {key: settings.value(key) for key in start}
        limits = {"cylinder_x": (x_lo, x_hi), "cylinder_y": (y_lo, y_hi), "cylinder_z": (z_lo, z_hi)}
        # each coordinate chosen stays, the others start; the whole center back to the start if that
        # leaves it outside this box
        new = {key: values[key] if chosen[key] else value for key, value in start.items()}
        if not all(lo <= new[key] <= hi for key, (lo, hi) in limits.items()):
            new.update({key: start[key] for key in limits})
        self._cylinder_updating = True
        try:
            with settings.muted():
                for key, (lo, hi) in limits.items():
                    spins[key].setRange(math.floor(lo * 100) / 100, math.ceil(hi * 100) / 100)
                for key, value in start.items():
                    settings.set_default(key, value)
                    spins[key].setValue(new[key])
        finally:
            self._cylinder_updating = False
        self._cylinder_group.refresh()  # the defaults changed, perhaps not the values
        self._update_cylinder_display()

    def _set_cylinder_fields(self, *, center=None, theta=None, phi=None) -> None:
        """Set several of the cylinder's fields at once, then update once (`_on_cylinder_field_changed`)."""
        self._cylinder_updating = True
        try:
            if center is not None:
                for spin, value in zip(self._cylinder_center_spins, center, strict=True):
                    spin.setValue(float(value))
            if theta is not None:
                self._cylinder_theta_spin.setValue(float(theta))
            if phi is not None:
                self._cylinder_phi_spin.setValue(float(phi))
        finally:
            self._cylinder_updating = False
        self._on_cylinder_field_changed()

    def _set_axis(self, axis) -> None:
        theta, phi = angles_from_axis(axis, phi_hint=self._cylinder_phi_spin.value())
        self._set_cylinder_fields(theta=theta, phi=phi)

    def _on_axis_along_z(self, _checked: bool = False) -> None:
        self._set_axis((0.0, 0.0, 1.0))

    def _on_axis_along_view(self, _checked: bool = False) -> None:
        self._set_axis(_cylinder_roi.camera_forward(self._gl_view))

    def _plane_normal_unavailable(self) -> str:
        """Why there is no plane normal to turn the axis to ("" when there is one)."""
        if self._is_isosurface():
            return "Not in the isosurface mode, which fits no plane."
        result = self._last_result
        if not isinstance(result, InterfaceResult) or self._dataset is None or self._plane_dataset is not self._dataset:
            return "The plane has not been computed yet."
        if result.plane is None:
            return "There is no plane: fewer than three isosurface points to fit one (try another threshold)."
        return ""

    def _update_axis_normal_button(self, controls_enabled: bool = True) -> None:
        reason = self._plane_normal_unavailable()
        self._axis_normal_button.setEnabled(controls_enabled and not reason)
        self._axis_normal_button.setToolTip(
            "Turn the cylinder's axis to the fitted plane's normal (as under the plot, towards the higher "
            "field), about its center." + (f" {reason}" if reason else "")
        )

    def _on_axis_along_plane_normal(self, _checked: bool = False) -> None:
        if not self._plane_normal_unavailable():
            self._set_axis(self._last_result.plane.normal)

    def _set_cylinder_selected(self, selected: bool) -> None:
        if selected != self._cylinder_selected:
            self._cylinder_selected = selected
            self._cylinder_items.set_cylinder(self.cylinder(), selected)

    def eventFilter(self, watched, event) -> bool:
        """The mouse on the 3D image, before the camera gets it: a click on the cylinder selects it, a
        click beside it (or Esc) deselects it; a drag that starts on the selected cylinder moves it
        (Ctrl: tilts it) instead of turning the camera. Everything else goes on to the camera."""
        if watched is self._gl_view:
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress:
                return self._on_gl_press(event)
            if kind == QEvent.Type.MouseMove:
                return self._on_gl_move(event)
            if kind == QEvent.Type.MouseButtonRelease:
                return self._on_gl_release(event)
            if kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape and self._cylinder_selected:
                self._set_cylinder_selected(False)
                return True
        return super().eventFilter(watched, event)

    def _on_gl_press(self, event) -> bool:
        self._cylinder_press = None
        cylinder = self.cylinder()
        if event.button() != Qt.MouseButton.LeftButton or cylinder is None:
            return False
        position = event.position()
        hit = _cylinder_roi.hits(self._gl_view, position.x(), position.y(), cylinder)
        self._cylinder_press = (QPointF(position), hit)
        if not (hit and self._cylinder_selected):
            return False  # the camera's
        self._cylinder_drag = "tilt" if event.modifiers() & Qt.KeyboardModifier.ControlModifier else "move"
        self._cylinder_drag_moved = False
        self._cylinder_drag_start = (np.asarray(cylinder.center), np.asarray(cylinder.axis), self._cylinder_phi_spin.value())
        return True

    def _on_gl_move(self, event) -> bool:
        if self._cylinder_drag is None or self._cylinder_press is None:
            return False
        press = self._cylinder_press[0]
        position = event.position()
        if not self._cylinder_drag_moved:
            if (position - press).manhattanLength() < QApplication.startDragDistance():
                return True
            self._cylinder_drag_moved = True
        center, axis, phi = self._cylinder_drag_start
        if self._cylinder_drag == "move":
            moved = _cylinder_roi.moved_center(self._gl_view, center, (press.x(), press.y()), (position.x(), position.y()))
            if moved is not None:
                self._set_cylinder_fields(center=moved)
        else:
            tilted = _cylinder_roi.tilted_axis(self._gl_view, axis, position.x() - press.x(), position.y() - press.y())
            theta, new_phi = angles_from_axis(tilted, phi_hint=phi)
            self._set_cylinder_fields(theta=theta, phi=new_phi)
        return True

    def _on_gl_release(self, event) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        press, self._cylinder_press = self._cylinder_press, None
        drag, self._cylinder_drag = self._cylinder_drag, None
        if drag is not None:
            if self._cylinder_drag_moved:  # one computation per drag, on release
                self._cylinder_timer.stop()
                self._request_cylinder_profile()
            return True
        if press is not None and (event.position() - press[0]).manhattanLength() < QApplication.startDragDistance():
            self._set_cylinder_selected(press[1])  # a click: on the cylinder selects, beside it deselects
        return False

    def _cylinder_parameters(self) -> dict:
        """The cylinder in the export's header (`plot_parameters`)."""
        cylinder = self._current_cylinder()
        parameters = control_parameters([
            ("Cylinder center x", self._cylinder_center_spins[0]),
            ("Cylinder center y", self._cylinder_center_spins[1]),
            ("Cylinder center z", self._cylinder_center_spins[2]),
            ("Cylinder radius", self._cylinder_radius_spin),
            ("Cylinder length", self._cylinder_length_spin),
            ("Axis polar angle θ", self._cylinder_theta_spin),
            ("Axis azimuth φ", self._cylinder_phi_spin),
            ("Show interface markers", self._show_markers_checkbox),
        ])
        parameters["Axis unit vector"] = [round(float(v), 6) for v in cylinder.axis]
        parameters["Position"] = "measured from the cylinder center, positive along the axis"
        markers = self.interface_markers()
        if markers.size:
            parameters["Interface crossings [nm]"] = [round(float(t), 3) for t in markers]
        return parameters

    def _clear_result(self) -> None:
        """Remove the result on display -- the field's volume, the isosurface points and plane, the
        features with their table, the proxigram or profile and the interface markers -- back to the
        state before the first result: nothing of another dataset, and nothing older under the banner
        of a failed computation (issue #137, `_shown_result`). The settings, the ROI and the cylinder
        stay."""
        self._forget_shown_result()
        self._last_result = None
        self._plane_dataset = None
        self._carry_base = None  # the features of another dataset, or of the result before a failure
        self._last_iso_proxigrams = None
        self._volume_item.set_volume(np.zeros((1, 1, 1), dtype=np.ubyte), np.zeros((1, 1, 1), dtype=bool))
        self._points_item.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self._plane_item.setVisible(False)
        self._set_feature_items(None)
        self._selection_updating = True
        try:
            self._feature_table.setRowCount(0)
        finally:
            self._selection_updating = False
        self._plane_info_label.setText("No result yet.")
        self._iso_info_label.setText("No features yet.")
        self._set_valid_share_text("")
        self._set_lost_selection_text("")
        self._show_no_plane_proxigram()
        self._update_arrows()
        self._update_cylinder_markers()  # none without a result

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute interface analysis", message)
