"""Reference: the meta analysis, comparing several measurements.

Page "Meta analysis". Fast version: `lime_apt.analysis.compare`: `extract`, `local_values`,
`poly_fit`, `q_value`, `derivatives_at_center`. Method: docs/user_guide.md#meta-analysis-method.

The mean values of a measurement are those of the other tabs (their references: multiplicity,
composition, field). What is new here: the local values on the pixels of the top view, read from
counts per pixel, and the fits across measurements.
"""

import numpy as np


def local_fraction(numerator_counts, denominator_counts, min_counts):
    """Local PME (ions of multiple events / ions) or PMI (molecular / ranged ions) of every pixel,
    NaN where the pixel has fewer than `min_counts` ions in the denominator."""
    numerator_counts = np.asarray(numerator_counts, dtype=float)
    denominator_counts = np.asarray(denominator_counts, dtype=float)
    out = np.full(denominator_counts.shape, np.nan)
    enough = denominator_counts >= max(min_counts, 1)
    out[enough] = numerator_counts[enough] / denominator_counts[enough]
    return out


def poly_fit(x, y, degree, sigma=None):
    """y = p0 + p1*x + ... + pk*x**k by least squares, from the normal equations        (methods 17)

    Weights w = 1/sigma**2 if `sigma` is given, else 1. The covariance of the parameters is
    (X^T W X)^-1 scaled by chi2/dof, chi2 the weighted sum of squared residuals and
    dof = n - (k + 1); with dof = 0 there is none (NaN). R² = 1 - chi2 / sum w (y - weighted mean)²,
    and the adjusted R² = 1 - (1 - R²)(n - 1)/dof.
    (The normal equations lose precision when x**k spans many orders or x varies little far from 0;
    the fast version solves the same least-squares problem in the centred and scaled x by a singular
    value decomposition and carries the coefficients back to x.)
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(y) if sigma is None else 1.0 / np.asarray(sigma, dtype=float) ** 2
    X = np.vander(x, degree + 1, increasing=True)  # columns 1, x, x**2, ...
    XtWX = X.T @ (w[:, None] * X)
    p = np.linalg.solve(XtWX, X.T @ (w * y))
    residual = y - X @ p
    chi2 = np.sum(w * residual**2)
    dof = x.size - (degree + 1)
    covariance = np.linalg.inv(XtWX) * (chi2 / dof) if dof > 0 else np.full(XtWX.shape, np.nan)
    mean = np.sum(w * y) / np.sum(w)
    r2 = 1.0 - chi2 / np.sum(w * (y - mean) ** 2)
    r2_adjusted = 1.0 - (1.0 - r2) * (x.size - 1) / dof if dof > 0 else np.nan
    return {"coefficients": p, "covariance": covariance, "r2": r2, "r2_adjusted": r2_adjusted, "chi2": chi2, "dof": dof}


def q_value(linear, quadratic):
    """q = (R²quadratic / R²linear - 1) * sign(p2 of the quadratic)        (methods 17)

    The measure of an earlier evaluation script, with the sign of the curvature (issue #128). The
    script took sign(b) of its quadratic a*(b*x + c*x**2) + d, i.e. the sign of p1, the slope at x = 0.
    """
    return (quadratic["r2"] / linear["r2"] - 1.0) * np.sign(quadratic["coefficients"][2])


def derivatives_at_center(fit, x):
    """Slope p'(x̄) and curvature p''(x̄) of a fit at the mean x̄ of its x, with errors        (methods 17)

    From the coefficients in x: p'(x̄) = sum k p_k x̄^(k-1), p''(x̄) = sum k (k-1) p_k x̄^(k-2), each a
    linear function g . p of the coefficients, so its variance is g^T C g with C their covariance.
    (Loses digits where x varies little far from 0; the fast version evaluates in the centred x.)
    """
    p, covariance = fit["coefficients"], fit["covariance"]
    center = float(np.mean(np.asarray(x, dtype=float)))
    k = np.arange(p.size, dtype=float)
    g1 = np.array([j * center ** (j - 1) if j >= 1 else 0.0 for j in k])
    g2 = np.array([j * (j - 1) * center ** (j - 2) if j >= 2 else 0.0 for j in k])
    return {
        "center": center,
        "slope": float(g1 @ p), "slope_error": float(np.sqrt(g1 @ covariance @ g1)),
        "curvature": float(g2 @ p), "curvature_error": float(np.sqrt(max(g2 @ covariance @ g2, 0.0))),
    }  # fmt: skip
