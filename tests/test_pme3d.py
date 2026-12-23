"""The 3D PME kernel, `lime_apt.analysis.pme3d` (issue #147): free of the GUI, Python 3.10, the same
results as the computation the 3D PME tab ran before, and the multiplicity converters.

The previous computation of the tab is `multiplicity_counts` (with LIME's species index and a tuple
of species) followed by `multiplicity_volume_from_counts`; the kernel must give its results bit for
bit. All data here is synthetic.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from synthetic import make_epos_file

from lime_apt.analysis.multiplicity import (
    multiplicity_counts,
    multiplicity_volume_from_counts,
)
from lime_apt.analysis.pme3d import (
    AMBIGUOUS,
    PME3D_KERNEL_VERSION,
    UNRANGED,
    Pme3dParams,
    compute_pme3d,
    ion_type_from_species_index,
    multiplicity_from_ions_per_pulse,
    multiplicity_from_pulses,
    pme3d_from_counts,
    positions_from_columns,
    species_mask_from_indices,
)
from lime_apt.io.epos import read_epos
from lime_apt.reference import pme_volume as reference

FORBIDDEN = ("PySide6", "pyqtgraph", "OpenGL", "lime_apt.app", "lime_apt.viz")
# The kernel needs NumPy only: SciPy is imported where the efficiency correction needs it (#147).
ALLOWED_THIRD_PARTY = {"numpy", "lime_apt"}

# What the subprocess reports after `import lime_apt.analysis.pme3d`: the modules the import added,
# and the source files of the `lime_apt` modules among them (the whole chain, not the module alone).
_PROBE = """
import json, sys
before = set(sys.modules)
import lime_apt.analysis.pme3d
added = sorted(set(sys.modules) - before)
files = sorted(m.__file__ for name, m in sys.modules.items() if name.split(".")[0] == "lime_apt" and getattr(m, "__file__", None))
after_import = sorted(m for m in sys.modules if m.split(".")[0] == "scipy")
import numpy as np
from lime_apt.analysis.pme3d import Pme3dParams, compute_pme3d
rng = np.random.default_rng(0)
n = 2000
positions = rng.uniform(0, 10, (n, 3)).astype(np.float32)
multiplicity = np.repeat(np.array([1, 2], dtype=np.uint8), [n - 2 * (n // 4), 2 * (n // 4)])
result = compute_pme3d(positions, multiplicity, np.zeros(n, dtype=np.uint8), None, Pme3dParams(), n_threads=1)
after_call = sorted(m for m in sys.modules if m.split(".")[0] == "scipy")
print(json.dumps({"added": added, "files": files, "stdlib": sorted(sys.stdlib_module_names),
                  "scipy_after_import": after_import, "scipy_after_call": after_call,
                  "voxels": int(result.ion_counts.sum())}))
"""


@pytest.fixture(scope="module")
def import_chain():
    done = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=120, check=True)
    return json.loads(done.stdout)


def test_the_kernel_loads_no_scipy_neither_on_import_nor_in_a_call(import_chain):
    """SciPy is needed by the efficiency correction only, which imports it when it runs."""
    assert import_chain["scipy_after_import"] == []
    assert import_chain["scipy_after_call"] == []
    assert import_chain["voxels"] == 2000  # the call did count the ions


def test_importing_the_kernel_loads_nothing_of_the_gui(import_chain):
    """In a fresh interpreter: no Qt, pyqtgraph, OpenGL, `lime_apt.app` or `lime_apt.viz` module
    anywhere in what the import loads, and no third-party package but NumPy."""
    added = import_chain["added"]
    assert [m for m in added if any(m == f or m.startswith(f + ".") for f in FORBIDDEN)] == []
    stdlib = set(import_chain["stdlib"])
    third_party = {m.split(".")[0] for m in added} - stdlib - {"__main__"}
    third_party = {m for m in third_party if not m.startswith("_")}  # private helpers of the stdlib
    assert third_party <= ALLOWED_THIRD_PARTY, sorted(third_party - ALLOWED_THIRD_PARTY)
    assert any(f.replace("\\", "/").endswith("lime_apt/analysis/pme3d.py") for f in import_chain["files"])


# Modules and names of the standard library that came after Python 3.10 (not exhaustive: the ones
# code like this might reach for). The grammar is checked by `ast.parse(feature_version=(3, 10))`.
NEWER_MODULES = {"tomllib", "annotationlib", "compression", "string.templatelib", "concurrent.interpreters", "wsgiref.types"}
NEWER_NAMES = {
    ("typing", "Self"), ("typing", "LiteralString"), ("typing", "Never"), ("typing", "assert_never"),
    ("typing", "assert_type"), ("typing", "reveal_type"), ("typing", "Required"), ("typing", "NotRequired"),
    ("typing", "TypeVarTuple"), ("typing", "Unpack"), ("typing", "dataclass_transform"), ("typing", "override"),
    ("typing", "TypeIs"), ("typing", "ReadOnly"), ("typing", "TypeAliasType"), ("enum", "StrEnum"),
    ("enum", "verify"), ("datetime", "UTC"), ("itertools", "batched"), ("warnings", "deprecated"),
    ("asyncio", "TaskGroup"), ("asyncio", "timeout"), ("contextlib", "chdir"), ("math", "cbrt"), ("math", "exp2"),
    ("hashlib", "file_digest"), ("operator", "call"), ("copy", "replace"),
}  # fmt: skip
NEWER_BUILTINS = {"ExceptionGroup", "BaseExceptionGroup"}


def _newer_uses(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source, feature_version=(3, 10))):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name in NEWER_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module in NEWER_MODULES:
                found.append(node.module)
            found += [f"{node.module}.{a.name}" for a in node.names if (node.module, a.name) in NEWER_NAMES]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if (node.value.id, node.attr) in NEWER_NAMES:
                found.append(f"{node.value.id}.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in NEWER_BUILTINS:
            found.append(node.id)
    return found


def test_the_whole_import_chain_is_python_3_10(import_chain):
    """Every `lime_apt` module the import loads parses with the grammar of Python 3.10 and uses none
    of the newer modules and names above: the kernel may run in an embedded Python that lags."""
    problems = {}
    for file in import_chain["files"]:
        source = Path(file).read_text(encoding="utf-8")
        try:
            newer = _newer_uses(source)
        except SyntaxError as exc:
            newer = [f"syntax: {exc}"]
        if newer:
            problems[file] = newer
    assert problems == {}
    assert len(import_chain["files"]) > 5  # the chain, not just the package


def test_the_parse_check_catches_newer_syntax_and_names():
    with pytest.raises(SyntaxError):
        _newer_uses("try:\n    pass\nexcept* ValueError:\n    pass\n")
    with pytest.raises(SyntaxError):
        _newer_uses("def f[T](x: T) -> T:\n    return x\n")
    assert _newer_uses("import tomllib\nfrom typing import Self\nimport datetime\ndatetime.UTC\n") == [
        "tomllib", "typing.Self", "datetime.UTC"
    ]  # fmt: skip


# --- converters ----------------------------------------------------------------------------------


def test_ions_per_pulse_example():
    """Ions per pulse {1, 1, 2, 3, 1}, stored {1, 1, 2, 0, 3, 0, 0, 1}."""
    mult = multiplicity_from_ions_per_pulse(np.array([1, 1, 2, 0, 3, 0, 0, 1]))
    assert mult.tolist() == [1, 1, 2, 2, 3, 3, 3, 1]
    assert mult.dtype == np.uint8


@pytest.mark.parametrize(
    "stored, expected",
    [
        ([1, 3, 0, 0], [1, 3, 3, 3]),  # a single-ion pulse at the start
        ([3, 0, 0, 1], [3, 3, 3, 1]),  # ... and at the end
        ([1], [1]),
        ([2, 0], [2, 2]),
    ],
)
def test_ions_per_pulse_single_ion_pulses_at_the_ends(stored, expected):
    assert multiplicity_from_ions_per_pulse(np.array(stored, dtype=">u4")).tolist() == expected


@pytest.mark.parametrize(
    "stored, kind",
    [
        ([0, 3, 0, 0], "announced"),  # a leading zero: a subset cut away the first ion of a pulse
        ([0, 2, 0, 2], "structure"),  # a leading zero, the counts add up even so
        ([2, 0, 3, 0, 0][1:], "announced"),  # an ROI cut the first ion away
        ([1, 0, 0, 2, 0], "announced"),  # an orphaned zero after a single-ion pulse
        ([2, 1, 0], "structure"),  # a count disagrees with the zeros after it, the sum agrees
        ([1, 3, 0, 2, 0, 0], "structure"),
        ([2, 0, 0, 1], "announced"),
        ([0, 0, 0], "no_first_ion"),
    ],
)
def test_ions_per_pulse_inconsistent_input_raises(stored, kind):
    with pytest.raises(ValueError) as info:
        multiplicity_from_ions_per_pulse(np.array(stored))
    assert info.value.kind == kind
    assert str(info.value)


def test_ions_per_pulse_types():
    assert multiplicity_from_ions_per_pulse(np.array([256] + [0] * 255)).dtype == np.uint16
    big = np.zeros(65536, dtype=">u4")
    big[0] = 65536
    assert multiplicity_from_ions_per_pulse(big).dtype == np.dtype(">u4")  # as read_epos keeps it
    assert multiplicity_from_ions_per_pulse(np.array([], dtype=np.uint32)).size == 0
    with pytest.raises(ValueError, match="integers"):
        multiplicity_from_ions_per_pulse(np.array([1.0, 2.0, 0.0]))
    with pytest.raises(ValueError, match="negative"):
        multiplicity_from_ions_per_pulse(np.array([2, -1]))


def test_pulse_numbers_group_ions_wherever_they_stand():
    pulse = np.array([12, 10, 12, 11, 10, 12], dtype=np.float32)
    mult = multiplicity_from_pulses(pulse, np.zeros(6, dtype=np.int16))
    assert mult.tolist() == [3, 2, 3, 1, 2, 3]
    # in order, single-ion pulses at both ends
    assert multiplicity_from_pulses(np.array([5, 7, 7, 9], np.float32), np.zeros(4, np.int16)).tolist() == [1, 2, 2, 1]


def test_large_pulse_numbers_need_the_delta():
    """Beyond 2**24 float32 merges neighboring pulse numbers; pulse + pulse delta tells them apart."""
    true = np.array([2**25, 2**25 + 1, 2**25 + 1, 2**25 + 2, 2**25 + 3, 2**25 + 3, 2**25 + 3], dtype=np.int64)
    pulse = true.astype(np.float32)
    delta = (true - pulse.astype(np.int64)).astype(np.int16)
    assert np.unique(pulse).size < np.unique(true).size  # float32 alone merges pulses
    merged = multiplicity_from_pulses(pulse, np.zeros_like(delta))
    assert merged.tolist() != [1, 2, 2, 1, 3, 3, 3]
    assert multiplicity_from_pulses(pulse, delta).tolist() == [1, 2, 2, 1, 3, 3, 3]
    far = np.array([2**40, 2**40 + 1], dtype=np.float64)  # a float64 pulse number is taken as it is
    assert multiplicity_from_pulses(far, np.zeros(2, np.int16)).tolist() == [1, 1]


@pytest.mark.parametrize("bad", [10.5, np.nan, np.inf])
def test_a_pulse_number_that_is_not_whole_raises(bad):
    pulse = np.array([10, bad, 11], dtype=np.float32)
    with pytest.raises(ValueError, match="ion 1"):
        multiplicity_from_pulses(pulse, np.zeros(3, np.int16))


def test_pulse_arrays_of_different_shapes_raise():
    with pytest.raises(ValueError):
        multiplicity_from_pulses(np.zeros(3, np.float32), np.zeros(2, np.int16))
    with pytest.raises(ValueError):
        multiplicity_from_pulses(np.zeros((3, 1), np.float32), np.zeros((3, 1), np.int16))
    assert multiplicity_from_pulses(np.zeros(0, np.float32), np.zeros(0, np.int16)).size == 0


def test_the_converters_agree_on_pulses_in_order():
    rng = np.random.default_rng(3)
    sizes = rng.choice([1, 2, 3, 4], size=500, p=[0.5, 0.3, 0.15, 0.05])
    stored = np.zeros(sizes.sum(), dtype=np.uint32)
    stored[np.concatenate(([0], np.cumsum(sizes)[:-1]))] = sizes
    pulse = np.repeat(np.cumsum(rng.integers(1, 5, size=sizes.size)), sizes).astype(np.float32)
    assert np.array_equal(multiplicity_from_ions_per_pulse(stored), multiplicity_from_pulses(pulse, np.zeros(pulse.size, np.int16)))


# --- the kernel ----------------------------------------------------------------------------------


def _ions(n=8000, seed=5):
    """Coordinates as `read_epos` gives them (big-endian float32), events of 1-3 ions, per-ion
    multiplicity (uint8), event index, LIME species index -2 ... 3."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    sizes = sizes[: np.searchsorted(np.cumsum(sizes), n, side="right")]
    event = np.repeat(np.arange(sizes.size), sizes)
    mult = np.repeat(sizes, sizes).astype(np.uint8)
    m = event.size
    x, y, z = ((lo + rng.random(m) * span).astype(">f4") for lo, span in ((-6.0, 5.0), (1.0, 4.0), (-20.0, 8.0)))
    species = rng.integers(-2, 4, size=m).astype(np.int16)
    return x, y, z, mult, event, species


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True) and a.dtype == b.dtype


def _previous(x, y, z, mult, bin_size, min_counts, species_index=None, species=None):
    """The 3D PME tab's computation before the kernel: its counts and volume."""
    selection = {} if species is None else {"species_index": species_index, "species": species}
    counts = multiplicity_counts(x, y, z, mult, bin_size, **selection)
    return counts, multiplicity_volume_from_counts(counts, min_counts)


SELECTIONS = [None, (0,), (3,), (-1,), (-2,), (0, 2), (-1, 1)]


@pytest.mark.parametrize("species", SELECTIONS)
@pytest.mark.parametrize("bin_size, min_counts", [(0.5, 1), (0.5, 3), (1.0, 2), (0.3, 5)])
def test_bit_identical_to_the_previous_computation(species, bin_size, min_counts):
    x, y, z, mult, _, species_index = _ions()
    counts, volume = _previous(x, y, z, mult, bin_size, min_counts, species_index, species)
    ion_type = ion_type_from_species_index(species_index, 4)
    mask = None if species is None else species_mask_from_indices(species)
    result = compute_pme3d(
        positions_from_columns(x, y, z), mult, None if species is None else ion_type, mask,
        Pme3dParams(voxel_size=bin_size, min_occupancy=min_counts),
    )  # fmt: skip
    for got, expected in (
        (result.x_edges, counts.x_edges), (result.y_edges, counts.y_edges), (result.z_edges, counts.z_edges),
        (result.ion_counts, counts.count_volume), (result.multi_counts, counts.multi_volume),
        (result.pme, volume.pme_volume),
    ):  # fmt: skip
        assert _equal(got, expected)
    assert np.array_equal(result.valid, np.isfinite(volume.pme_volume))


@pytest.mark.parametrize("species", [None, (1,), (-1,)])
def test_the_same_as_the_reference(species):
    """Against the plain-NumPy reference (`lime_apt.reference.pme_volume`)."""
    x, y, z, mult, event, species_index = _ions(seed=9)
    selected = None if species is None else np.isin(species_index, species)
    expected = reference.multiplicity_volume(x, y, z, mult, event, 0.5, 3, selected=selected)
    result = compute_pme3d(
        positions_from_columns(x, y, z), mult, ion_type_from_species_index(species_index, 4),
        None if species is None else species_mask_from_indices(species), Pme3dParams(0.5, 3),
    )  # fmt: skip
    assert np.array_equal(result.x_edges, expected["x_edges"]) and np.array_equal(result.z_edges, expected["z_edges"])
    assert np.array_equal(result.ion_counts, expected["count_volume"])
    assert np.array_equal(result.pme, expected["pme_volume"], equal_nan=True)


def test_positions_as_a_view_and_contiguous_give_the_same_result(tmp_path):
    """A view into the records of an .epos file (strides of 44 bytes, big-endian) and a contiguous
    (N, 3) array of the same float32 numbers, either byte order, give the same result bit for bit."""
    rng = np.random.default_rng(1)
    path = tmp_path / "a.epos"
    make_epos_file(path, rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=2)
    data = read_epos(path)
    view = positions_from_columns(data.x, data.y, data.z)
    assert view.strides == (44, 4) and np.shares_memory(view, data.x) and not view.flags.writeable
    params = Pme3dParams(voxel_size=7.0, min_occupancy=2)
    ion_type = (np.arange(data.x.size) % 5).astype(np.uint8)
    mask = species_mask_from_indices([1, 3])
    results = [
        compute_pme3d(positions, data.mult, ion_type, mask, params)
        for positions in (view, np.ascontiguousarray(view), np.ascontiguousarray(view).astype("<f4"))
    ]
    first = results[0]
    assert first.ion_counts.sum() > 0 and np.isfinite(first.pme).any()
    for other in results[1:]:
        for name in ("x_edges", "y_edges", "z_edges", "ion_counts", "multi_counts", "pme", "valid"):
            assert np.array_equal(getattr(first, name), getattr(other, name), equal_nan=True), name


def test_positions_from_separate_arrays_are_a_copy():
    x, y, z, *_ = _ions(n=100)
    positions = positions_from_columns(x, y, z)
    assert positions.shape == (x.size, 3) and positions.dtype == x.dtype
    assert np.array_equal(positions[:, 1], y) and not np.shares_memory(positions, x)
    with pytest.raises(ValueError, match="one type"):
        positions_from_columns(x, y.astype(np.float64), z)
    with pytest.raises(ValueError):
        positions_from_columns(x, y[:-1], z)


def test_counts_kept_give_the_result_for_another_minimum_occupancy():
    x, y, z, mult, _, species_index = _ions()
    positions = positions_from_columns(x, y, z)
    ion_type = ion_type_from_species_index(species_index, 4)
    mask = species_mask_from_indices([2])
    first = compute_pme3d(positions, mult, ion_type, mask, Pme3dParams(0.5, 1))
    for min_occupancy in (1, 2, 4):
        params = Pme3dParams(0.5, min_occupancy)
        again = pme3d_from_counts(first.counts(), params, mask)
        direct = compute_pme3d(positions, mult, ion_type, mask, params)
        for name in ("ion_counts", "multi_counts", "pme", "valid", "x_edges"):
            assert _equal(getattr(again, name), getattr(direct, name)), name
        assert again.params == params
    with pytest.raises(ValueError, match="voxel size"):
        pme3d_from_counts(first.counts(), Pme3dParams(1.0, 1))


def test_the_result_records_its_grid_and_what_it_was_computed_with():
    x, y, z, mult, _, species_index = _ions()
    params = Pme3dParams(voxel_size=0.5, min_occupancy=4)
    mask = species_mask_from_indices([-1, 0])
    result = compute_pme3d(positions_from_columns(x, y, z), mult, ion_type_from_species_index(species_index, 4), mask, params)
    assert result.params is params and result.kernel_version == PME3D_KERNEL_VERSION
    assert result.voxel_size == 0.5
    assert result.origin == (float(x.min()), float(y.min()), float(z.min()))
    assert result.shape == (result.x_edges.size - 1, result.y_edges.size - 1, result.z_edges.size - 1)
    assert result.ion_counts.shape == result.multi_counts.shape == result.pme.shape == result.valid.shape == result.shape
    for edges, lo in zip((result.x_edges, result.y_edges, result.z_edges), result.origin, strict=True):
        assert np.array_equal(edges, lo + np.arange(edges.size) * 0.5)
    assert np.array_equal(result.valid, result.ion_counts >= 4)
    assert np.array_equal(result.valid, np.isfinite(result.pme))
    assert np.flatnonzero(result.species_mask).tolist() == [0, UNRANGED]
    assert not result.species_mask.flags.writeable
    mask[5] = True  # the result keeps its own copy
    assert np.flatnonzero(result.species_mask).tolist() == [0, UNRANGED]
    assert result.ion_counts.sum() == np.count_nonzero(np.isin(species_index, (-1, 0)))


def test_a_selection_without_ions_gives_zeros_and_nan():
    x, y, z, mult, *_ = _ions(n=300)
    ion_type = np.zeros(x.size, np.uint8)
    result = compute_pme3d(positions_from_columns(x, y, z), mult, ion_type, species_mask_from_indices([7]), Pme3dParams())
    assert not result.ion_counts.any() and np.isnan(result.pme).all() and not result.valid.any()


def test_parameters_and_defaults_of_the_tab():
    assert (Pme3dParams().voxel_size, Pme3dParams().min_occupancy) == (1.0, 3)
    for bad in ({"voxel_size": 0.0}, {"voxel_size": -1.0}, {"voxel_size": float("nan")}, {"voxel_size": "1"},
                {"min_occupancy": 0}, {"min_occupancy": 2.5}, {"min_occupancy": True}):  # fmt: skip
        with pytest.raises(ValueError):
            Pme3dParams(**bad)
    with pytest.raises(AttributeError):
        Pme3dParams().voxel_size = 2.0  # frozen


def test_invalid_input_raises_value_error():
    x, y, z, mult, _, species_index = _ions(n=200)
    positions = positions_from_columns(x, y, z)
    ion_type = ion_type_from_species_index(species_index, 4)
    mask = species_mask_from_indices([0])
    params = Pme3dParams()
    cases = [
        (positions[:, :2], mult, None, None, params, "shape"),
        (positions.astype(np.int32), mult, None, None, params, "float32 or float64"),
        (positions[:0], mult[:0], None, None, params, "no ion"),
        (positions, mult[:-1], None, None, params, "multiplicity"),
        (positions, mult.astype(np.float64), None, None, params, "integers"),
        (positions, np.where(np.arange(mult.size) == 3, 0, mult), None, None, params, "multiplicity_from_ions_per_pulse"),
        (positions, mult, ion_type.astype(np.int16), mask, params, "uint8"),
        (positions, mult, ion_type[:-1], mask, params, "uint8"),
        (positions, mult, None, mask, params, "needs ion_type"),
        (positions, mult, ion_type, mask[:255], params, "256"),
        (positions, mult, ion_type, mask.astype(np.uint8), params, "bool"),
        (positions, mult, None, None, {"voxel_size": 1.0}, "Pme3dParams"),
    ]
    for *arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            compute_pme3d(*arguments)


def test_ion_types_from_lime_species_indices():
    species_index = np.array([-2, -1, 0, 5, 253, -1], dtype=np.int16)
    assert ion_type_from_species_index(species_index, 254).tolist() == [AMBIGUOUS, UNRANGED, 0, 5, 253, UNRANGED]
    with pytest.raises(ValueError, match="254"):
        ion_type_from_species_index(np.zeros(3, np.int16), 255)
    with pytest.raises(ValueError, match="outside"):
        ion_type_from_species_index(np.array([0, 4]), 4)
    with pytest.raises(ValueError, match="outside"):
        ion_type_from_species_index(np.array([-3]), 4)
    assert np.flatnonzero(species_mask_from_indices([-2, -1, 3])).tolist() == [3, AMBIGUOUS, UNRANGED]
    with pytest.raises(ValueError):
        species_mask_from_indices([254])
