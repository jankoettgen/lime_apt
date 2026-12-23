"""Cross-check against the colleague's script: its computation rebuilt from the maps and means LIME
exports today (02_app_export.py), against the prototype's session (01_extract.py).

The script as described (its code is not in this repository): one point per measurement, the mean
field against the mean PME (or PMI); the local values from the exported PME map and field map of
the same projection as a point cloud, the pixels present in both; fits to the means with
`scipy.optimize.curve_fit` -- linear a*x + b, "quadratic" a*(b*x + c*x**2) + d, cubic
a*x**3 + b*x**2 + c*x + d --, R² = 1 - SS_res / SS_tot, and q = (R²_quad / R²_lin - 1) * sign(b).

Checked: the same means, the same local points (pixel by pixel, also the counts the PME and PMI
maps export), and the same fit curves and R². Also: the sign of b is not determined by the
script's fit (a and b can change sign together), shown by starting curve_fit from two points.
Usage: uv run python 03_script_check.py"""

from __future__ import annotations

import csv
import json
import warnings

import meta
import numpy as np
from common import (
    ANALYSIS,
    MEASUREMENTS,
    min_counts,
    output_dir,
    save_json,
    session_path,
)
from scipy.optimize import OptimizeWarning, curve_fit


def read_map(path):
    """(columns as arrays, header names) of a LIME map export; an empty field is NaN."""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    names, body = rows[0], rows[1:]
    columns = {}
    for k, name in enumerate(names):
        values = [r[k] for r in body]
        try:
            columns[name] = np.array([float(v) if v != "" else np.nan for v in values])
        except ValueError:
            columns[name] = np.array(values, dtype=object)
    return columns


def first(columns, prefix):
    return next(v for k, v in columns.items() if k.startswith(prefix))


def script_points(folder, quantity):
    """The script's local points: (field, PME or PMI) of every pixel present in both maps."""
    field = read_map(folder / "field_map.csv")
    other = read_map(folder / f"{quantity}_map.csv")
    key = lambda c, i: (round(first(c, "x_low")[i], 3), round(first(c, "y_low")[i], 3))
    by_pixel = {key(other, i): other["value"][i] for i in range(other["value"].size)}
    fv = next(v for k, v in field.items() if k.startswith("value"))
    xs, ys = [], []
    for i in range(fv.size):
        y = by_pixel.get(key(field, i), np.nan)
        if np.isfinite(fv[i]) and np.isfinite(y):
            xs.append(fv[i])
            ys.append(y)
    return np.array(xs), np.array(ys), field, other


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - np.mean(y)) ** 2)


def lin(x, a, b):
    return a * x + b


def quad(x, a, b, c, d):
    return a * (b * x + c * x**2) + d


def cubic(x, a, b, c, d):
    return a * x**3 + b * x**2 + c * x + d


def script_fits(x, y, p0_quad=None):
    """The script's three fits (default starting point of curve_fit: all ones), their R² and q."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        for name, model, p0 in (("linear", lin, None), ("quadratic", quad, p0_quad), ("cubic", cubic, None)):
            p, _ = curve_fit(model, x, y, p0=p0, maxfev=100000)
            out[name] = {"params": p.tolist(), "r2": float(r2(y, model(x, *p))), "model": model}
    out["q"] = float((out["quadratic"]["r2"] / out["linear"]["r2"] - 1) * np.sign(out["quadratic"]["params"][1]))
    return out


def main() -> None:
    session = meta.load_session(session_path())
    by_label = {m.metadata["label"]: m for m in session.measurements}
    minimum = min_counts()
    report = {"measurements": {}, "fits": {}}
    for entry in MEASUREMENTS:
        folder = output_dir("app_export", entry["key"])
        app_means = json.loads((folder / "means.json").read_text(encoding="utf-8"))
        proto = by_label[entry["metadata"]["label"]].result
        diffs = {k: (proto.means[k], app_means[k]) for k in ("field", "field_err", "csr", "n_high", "n_low", "pme",
                                                              "pme_err", "pmi", "pmi_err", "mean_fragment_size")}  # fmt: skip
        record = {"means_equal": all(a == b for a, b in diffs.values()),
                  "means_max_rel_diff": max(abs(a - b) / abs(b) if b else abs(a - b) for a, b in diffs.values()),
                  "pair_rows_at_start": app_means["pair_rows_at_start"],
                  "pair_isotopes_app": app_means["pair_isotopes"], "pair_isotopes_proto": proto.settings["pair"]["isotopes"]}  # fmt: skip
        for quantity in ("pme", "pmi"):
            xs, ys, field, other = script_points(folder, quantity)
            px, py = meta.local_points(proto, "field", quantity, minimum)
            # pixel grids: the export's edges are the image's rectangle (linspace), the prototype's those of
            # projection_edges
            h = np.unique(np.round(first(field, "x_low"), 6))
            grid_diff = float(np.max(np.abs(h - proto.maps.h_edges[:-1]))) if h.size == proto.maps.h_edges.size - 1 else None
            counts_name = "selected ions" if quantity == "pme" else "ranged ions"
            exported_counts = np.sort(other[counts_name][other[counts_name] > 0])
            proto_counts = np.sort((proto.maps.n_ions if quantity == "pme" else proto.maps.n_ranged).ravel())
            proto_counts = proto_counts[proto_counts > 0]
            record[quantity] = {
                "script_points": int(xs.size), "prototype_points": int(px.size),
                "points_equal": bool(xs.size == px.size and np.array_equal(np.sort(xs), np.sort(px))
                                     and np.array_equal(np.sort(ys), np.sort(py))),
                "max_abs_diff_x": float(np.max(np.abs(np.sort(xs) - np.sort(px)))) if xs.size == px.size and xs.size else None,
                "max_abs_diff_y": float(np.max(np.abs(np.sort(ys) - np.sort(py)))) if ys.size == py.size and ys.size else None,
                "grid_max_abs_diff_nm": grid_diff,
                "counts_equal": bool(np.array_equal(exported_counts, proto_counts)),
            }  # fmt: skip
        report["measurements"][entry["key"]] = record
        print(entry["key"], json.dumps(meta._plain({k: v for k, v in record.items() if k != "pair_rows_at_start"})))

    # fits to the means: the script (curve_fit, its forms) against the prototype (poly_fit)
    for quantity in ("pme", "pmi"):
        x = np.array([json.loads((output_dir("app_export", e["key"]) / "means.json").read_text(encoding="utf-8"))["field"] for e in MEASUREMENTS])
        y = np.array([json.loads((output_dir("app_export", e["key"]) / "means.json").read_text(encoding="utf-8"))[quantity] for e in MEASUREMENTS])
        script = script_fits(x, y)
        flipped = script_fits(x, y, p0_quad=[-1.0, -1.0, -1.0, 1.0])
        # the same script on x - mean(x): curve_fit then starts near the solution's scale
        centre = float(np.mean(x))
        centred = script_fits(x - centre, y)
        grid = np.linspace(x.min(), x.max(), 200)
        fits = {}
        for degree, name in ((1, "linear"), (2, "quadratic"), (3, "cubic")):
            proto_fit = meta.poly_fit(x, y, degree)
            curve = script[name]["model"](grid, *script[name]["params"])
            curve_centred = centred[name]["model"](grid - centre, *centred[name]["params"])
            residual = lambda f, y=y: float(np.sum((y - f) ** 2))
            fits[name] = {
                "prototype": proto_fit.to_json(), "script_params": script[name]["params"], "script_r2": script[name]["r2"],
                "max_abs_curve_diff": float(np.max(np.abs(proto_fit(grid) - curve))),
                "y_range": float(np.ptp(y)), "r2_diff": float(proto_fit.r2 - script[name]["r2"]),
                "ssr_prototype": residual(proto_fit(x)),
                "ssr_script": residual(script[name]["model"](x, *script[name]["params"])),
                "centred_script_r2": centred[name]["r2"],
                "centred_max_abs_curve_diff": float(np.max(np.abs(proto_fit(grid) - curve_centred))),
            }  # fmt: skip
        lin_fit, quad_fit = meta.poly_fit(x, y, 1), meta.poly_fit(x, y, 2)
        fits["q"] = {
            "script": script["q"], "script_other_start": flipped["q"],
            "script_quadratic_params": script["quadratic"]["params"], "other_start_params": flipped["quadratic"]["params"],
            "other_start_curve_diff": float(np.max(np.abs(quad(grid, *script["quadratic"]["params"]) - quad(grid, *flipped["quadratic"]["params"])))),
            **{f"prototype_{s}": meta.q_value(lin_fit, quad_fit, s) for s in meta.Q_SIGNS},
        }  # fmt: skip
        report["fits"][quantity] = fits
        print(quantity, json.dumps(meta._plain({k: {kk: vv for kk, vv in v.items() if kk != "prototype"} for k, v in fits.items()})))
    report["pixel_size"] = ANALYSIS["pixel_size"]
    save_json(output_dir() / "script_check.json", report)


if __name__ == "__main__":
    main()
