# Comparison of several measurements (#114, step 1)

A one-off study and prototype, not part of LIME itself: no application code; the prototype's
functions are tested in `tests/test_issue114_meta.py`, which loads them from this directory. The
full report, with the measurements, the cross-check against the colleague's script and the plan for
step 2, is outside the repository (German).

The question: one point per measurement (mean field against PME or PMI, or a hand-entered quantity
such as the laser pulse energy), the local values of the same measurement as a point cloud, fits
to the means, and a session that keeps only the extracted results. What decides whether that works:
whether the means and the local points are exactly those LIME shows and exports today, whether the
fits are those of the script, and what an extraction costs on the largest dataset.

## Running

Copy `config.example.toml` to `config.local.toml` (ignored by git) and set the paths, or point
`LIME_META114_CONFIG` at another file. Then, from this directory:

    uv run python 01_extract.py [keys]     # extracts every measurement, saves the session
    uv run python 02_app_export.py [keys]  # the maps and means as the app's views export them (offscreen)
    uv run python 03_script_check.py       # the script's computation on those exports, against the session
    uv run python 04_figures.py            # the plot of the script from the session; weighted vs unweighted
    uv run python 05_large.py              # run time and memory on the largest dataset; size of ten

Results go to `output_dir`, figures to `figure_dir`. `02_app_export.py` keeps the views' settings
in a temporary folder (`isolate_settings`), not in the user's store.

## Prototype (`meta.py`)

- **Extraction** (`extract`): the means -- PME (`multiplicity_statistics`), PMI, mean fragment size
  and atomic composition (the composition view's functions), the field of the whole measurement
  (one-bin `field_map`, the field view's value) -- and the local counts on the top view at the
  field view's pixel size (`projection_edges`; `field_projection_map`, `multiplicity_map_counts`,
  `molecular_ion_map_counts`), in one pass for the field. Species as int16 in blocks.
- **Pair** (`PairChoice`, `resolve_pair`): element and lower charge, fixed for all measurements,
  found in each range file; isotopes as chosen or as the field view proposes them.
- **Local values** (`local_values`, `local_points`, `MinCounts`): the minimum occupancy is applied on
  use, from the stored counts, per quantity (field: ions of both charge states; PME: all ions; PMI:
  ranged ions).
- **Fits** (`poly_fit`, `q_value`): polynomials p0 + p1 x + ... by least squares (QR on scaled
  columns), unweighted (covariance scaled like `curve_fit`) or weighted with absolute errors of y;
  R² (weighted with the weighted mean). q with the sign of p1, p2 or the straight line's slope.
- **Session** (`save_session`, `load_session`): ZIP of `session.json` (format, version, settings,
  measurements with metadata, files, means) and `maps/<id>.npz`.
- **Table** (`measurement_table`, `write_table_csv`): one row per measurement.
