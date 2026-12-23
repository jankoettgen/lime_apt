"""Figures and fit numbers of the report, from the prototype's session alone (01_extract.py): the
plot of the colleague's script -- one point per measurement with its errors, the local values as a
point cloud in the same color, fits -- for PME and PMI against the field; the weighted against the
unweighted fit. Usage: uv run python 04_figures.py"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meta
import numpy as np
from common import (
    figure_path,
    min_counts,
    output_dir,
    save_json,
    session_path,
)

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (light)
MARKERS = ["o", "s", "D", "^"]  # secondary encoding: two slots are below 3:1 against the surface
INK, MUTED = "#0b0b0b", "#52514e"
FIT_STYLES = {1: ("-", "linear"), 2: ("--", "quadratic"), 3: (":", "cubic")}
CLOUD_ALPHA = 0.25  # the script's 0.01 is for thousands of points; a 5 nm top view has ~100 per measurement


def style(ax):
    ax.grid(True, color="#e6e5e1", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fit_record(fit):
    return None if fit is None else fit.to_json()


def safe_fit(x, y, degree, sigma=None):
    try:
        return meta.poly_fit(x, y, degree, sigma=sigma)
    except ValueError:
        return None


def main() -> None:
    session = meta.load_session(session_path())
    done = [m for m in session.measurements if m.result is not None]
    minimum = min_counts()
    numbers = {"min_counts": minimum.__dict__, "quantities": {}}
    for y_key in ("pme", "pmi"):
        q = meta.quantity(y_key)
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
        clouds_x, clouds_y = [], []
        for k, m in enumerate(done):
            cx, cy = meta.local_points(m.result, "field", y_key, minimum)
            clouds_x.append(cx)
            clouds_y.append(cy)
            left.scatter(cx, cy, s=14, color=COLORS[k], marker=MARKERS[k], alpha=CLOUD_ALPHA, linewidths=0)
        means = np.array([[*meta.mean_value(m, "field"), *meta.mean_value(m, y_key)] for m in done])
        for ax in (left, right):
            for k, m in enumerate(done):
                fx, fe, yv, ye = means[k]
                ax.errorbar(fx, yv, xerr=fe, yerr=ye, fmt=MARKERS[k], ms=8, color=COLORS[k], mec="white", mew=1.2,
                            ecolor=COLORS[k], elinewidth=1.2, capsize=2, zorder=5,
                            label=f"{m.metadata.get('label', m.id)} ({clouds_x[k].size} local points)")  # fmt: skip
        x, xe, y, ye = means.T
        pooled_x, pooled_y = np.concatenate(clouds_x), np.concatenate(clouds_y)
        record = {"means": {"x": x, "x_err": xe, "y": y, "y_err": ye}, "means_unweighted": {}, "means_weighted": {},
                  "clouds_pooled": {}, "cloud_points": [int(c.size) for c in clouds_x]}  # fmt: skip
        grid_means = np.linspace(x.min(), x.max(), 200)
        grid_cloud = np.linspace(np.nanmin(pooled_x), np.nanmax(pooled_x), 200)
        for degree, (ls, name) in FIT_STYLES.items():
            unweighted = safe_fit(x, y, degree)
            weighted = safe_fit(x, y, degree, sigma=ye)
            cloud = safe_fit(pooled_x, pooled_y, degree)
            record["means_unweighted"][name] = fit_record(unweighted)
            record["means_weighted"][name] = fit_record(weighted)
            record["clouds_pooled"][name] = fit_record(cloud)
            if unweighted is not None:
                r2 = "1 (through the points)" if unweighted.dof == 0 else f"{unweighted.r2:.4f}"
                right.plot(grid_means, unweighted(grid_means), ls, color=INK, lw=1.4, label=f"{name}, R² = {r2}")
            if cloud is not None and degree < 3:
                left.plot(grid_cloud, cloud(grid_cloud), ls, color=INK, lw=1.4, label=f"{name} on all local points, R² = {cloud.r2:.3f}")
        lin, quad = (safe_fit(x, y, d) for d in (1, 2))
        record["q_means"] = {s: meta.q_value(lin, quad, s) for s in meta.Q_SIGNS}
        lin_c, quad_c = (safe_fit(pooled_x, pooled_y, d) for d in (1, 2))
        record["q_clouds"] = {s: meta.q_value(lin_c, quad_c, s) for s in meta.Q_SIGNS}
        numbers["quantities"][y_key] = record
        for ax, title in ((left, f"Local values (top view, {session.settings.pixel_size:g} nm pixels) and means"),
                          (right, "Means with fits (unweighted)")):  # fmt: skip
            style(ax)
            ax.set_xlabel("Field (V/nm), Sb ++/+ (¹²¹Sb)", color=INK, fontsize=9)
            ax.set_ylabel(q.name, color=INK, fontsize=9)
            ax.set_title(title, color=INK, fontsize=10, loc="left")
            ax.legend(fontsize=7, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(figure_path(f"field_{y_key}.png"), dpi=150)
        plt.close(fig)

    # weighted against unweighted, quadratic and linear, on the means
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, y_key in zip(axes, ("pme", "pmi"), strict=True):
        rec = numbers["quantities"][y_key]
        x, xe, y, ye = (np.asarray(rec["means"][k]) for k in ("x", "x_err", "y", "y_err"))
        grid = np.linspace(x.min(), x.max(), 200)
        for k, m in enumerate(done):
            ax.errorbar(x[k], y[k], xerr=xe[k], yerr=ye[k], fmt=MARKERS[k], ms=8, color=COLORS[k], mec="white", mew=1.2,
                        capsize=2, zorder=5, label=m.metadata.get("label", m.id))  # fmt: skip
        for degree in (1, 2):
            ls, name = FIT_STYLES[degree]
            for weighted, color in ((False, INK), (True, MUTED)):
                fit = safe_fit(x, y, degree, sigma=ye if weighted else None)
                chi = f", χ²/dof = {fit.chi2 / fit.dof:.3g}" if weighted and fit.dof > 0 else ""
                ax.plot(grid, fit(grid), ls, color=color, lw=2.2 if weighted else 1.2,
                        label=f"{name}, {'weighted' if weighted else 'unweighted'}: R² = {fit.r2:.4f}{chi}")  # fmt: skip
        style(ax)
        ax.set_xlabel("Field (V/nm)", color=INK, fontsize=9)
        ax.set_ylabel(meta.quantity(y_key).name, color=INK, fontsize=9)
        ax.set_title(f"{meta.quantity(y_key).name}: weighted (1/σ² of y) against unweighted", color=INK, fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(figure_path("weighted_vs_unweighted.png"), dpi=150)
    plt.close(fig)
    save_json(output_dir() / "fits.json", numbers)
    for y_key, rec in numbers["quantities"].items():
        print(y_key, "q means", rec["q_means"], "q clouds", rec["q_clouds"])
        for kind in ("means_unweighted", "means_weighted", "clouds_pooled"):
            for name, fit in rec[kind].items():
                if fit is not None:
                    print(f"  {kind:<17} {name:<9} R2 {fit['r2']:.5f}  coeff {np.round(fit['coefficients'], 5).tolist()}  "
                          f"chi2/dof {fit['chi2'] / fit['dof'] if fit['dof'] else float('nan'):.3g}")  # fmt: skip


if __name__ == "__main__":
    main()
