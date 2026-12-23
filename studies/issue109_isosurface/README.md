# Isosurface mode of the interface view (#109, step 1)

A one-off study and prototype, not part of LIME itself: no application code, not part of the test
suite's application tests (the prototype's functions are tested in `tests/test_issue109_isosurface.py`,
which loads them from this directory), checked by ruff like the rest of the repository. The full
report, with the measurements and the plan for step 2, is outside the repository (German).

The question: instead of one plane through the points at the PME threshold, build the isosurface
itself, split it into connected features, and give a proxigram per selected feature. What decides
whether that works: which voxels count, how much smoothing, how features are cut, how accurate a
distance on the voxel grid is against the exact distance to the triangles, and what it costs on
about 120 million ions.

## Running

Copy `config.example.toml` to `config.local.toml` (ignored by git) and set the paths, or point
`LIME_ISO109_CONFIG` at another file. Then, from this directory:

    uv run python 00_overview.py [keys]     # PME field slices; stores the voxel counts per dataset
    uv run python 01_synthetic.py           # sphere and cylinder with known PME, 5 seeds
    uv run python 02_valid_region.py [keys] # occupancy, holes, PME against the depth below the surface
    uv run python 03_distance.py            # grid distance against the exact distance to the triangles
    uv run python 04_plane_vs_iso.py        # plane mode against isosurface mode on a clear interface
    uv run python 05_features.py [key]      # features against smoothing, size, connectivity; proxigrams
    uv run python 06_large.py               # run time and memory per step, 2 nm and 1 nm voxels
    uv run python 07_refine_passes.py       # refinement passes of the grid distance

Results go to `output_dir/<key>/` (tables as JSON), figures to `figure_dir`.

## Prototype (`isosurface.py`)

- **Valid region** (`valid_region`): at least `min_counts` ions per voxel, and more than `margin` nm
  from the exterior (the region below the occupancy connected to a face of the grid). Holes inside
  the specimen are invalid but keep no margin. Invalid voxels are on neither side of the threshold.
- **Features** (`find_features`): `scipy.ndimage.label` with 26-connectivity on the valid voxels at
  or above (or below) the threshold; with 26-connectivity all same-side corners of a marching cube
  belong to one feature, so every triangle has exactly one. Size in voxels and ions, ion-weighted
  centroid, `touches_edge` (next to an invalid voxel or a face of the grid).
- **Surface** (`isosurface_mesh`): `pyqtgraph.functions.isosurface` on the field with the invalid
  voxels filled from their valid neighbours (`fill_invalid`); a triangle is kept if a vertex of it
  lies on a grid edge between two valid voxels.
- **Signed distance** (`SignedDistance`, positive inside): `"gradient"` (the default) finds, for the
  voxels at the surface, the nearest surface point by Newton steps on the trilinear field (with the
  linear crossing on the voxel's own crossing edge where they fail), carries it to every voxel by the
  feature transform of `distance_transform_edt`, refines it twice over the 26 neighbours
  (`_refine_owners`), and interpolates trilinearly to the ions. `"mesh"` takes the surface points
  from the triangles instead, `"binary"` uses distance transforms of the voxel masks only.
  `mesh_distance` is the exact distance to the triangles (k-d tree), the reference.
- **Proxigram** (`proxigram`): the ions in valid voxels (optionally not those whose nearest surface
  point is at a cut edge) binned by that distance, with the counts and the error over events of the
  plane mode (`lime_apt.analysis.interface.proxigram_one_pass`).
- `write_ply`: binary PLY with a feature label per triangle. `synth.py`: sphere and cylinder of PME
  0.8 in a box of PME 0.4 at constant ion density.
